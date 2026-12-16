//! Deterministic in-memory benchmark suite for billboard image loading & churn.
//!
//! Runs the production [`ImageLoadingState`] scheduler (`schedule_image_loads_with_dispatcher`)
//! and receiver (`receive_image_loads`) against synthetic in-memory datasets spanning
//! point densities, spatial distributions, image-size mixes, probe completeness,
//! texture-side caps, score weights, VRAM tightness, and camera trajectories.
//!
//! Instead of disk I/O and GPU uploads, decodes complete on a deterministic simulated
//! clock at 60 FPS with size-proportional latencies, measuring user-feel metrics:
//!
//! - **Visual stability / churn**: short-lived flashes (`< 1s` and `< 3s` dwell),
//!   far-image flashes, steady-state eviction/load rate after fill, reload counts,
//!   evicted dwell-time percentiles, and wasted decode worker-time fraction.
//! - **Perceived responsiveness & quality**: near-field coverage (nearest 64 in-view
//!   points), time-to-80% near-field fill (or post-turn recovery), mean holes in the
//!   16 closest in-front points, and achieved-vs-optimal cache utility ratio.
//! - **Budget & CPU discipline**: peak resident bytes / VRAM budget ratio and
//!   per-frame scheduling CPU microseconds (mean and p99).
//!
//! Run the full release benchmark report with:
//! `cargo test --release -p spatial_viewer --bin spatial_viewer image_loading_bench::full_benchmark_suite -- --ignored --nocapture`

use std::{
    cmp::Ordering,
    collections::{BinaryHeap, HashMap, HashSet},
    time::Instant,
};

use bevy::prelude::*;
use spatial_api::PointStatus;
use spatial_geometry::normalized_or;
use spatial_viewer_ui::{BillboardControls, NavigationSettings, PauseMenuState};

use crate::{
    background_work::CancelToken,
    decode_budget::DecodeBudget,
    image_loading::{
        receive_image_loads, schedule_image_loads_with_dispatcher, BillboardMesh, BillboardPoint,
        BillboardWorldSize, ImageLoadingState, SimulatedCompletion, BILLBOARD_VIDEO_TEXTURE_SIDE,
    },
    media_decode::{
        billboard_surface_bytes, block_aligned_side, BillboardTextureEncoding,
        BillboardTextureFormat,
    },
    point_cloud::{PointCloud, PointCloudMaterial, PointCloudPoint, ViewBounds},
    FlyCamera,
};

const SIM_FPS: f64 = 60.0;
const SIM_DT: f64 = 1.0 / SIM_FPS;
const REF_DISTANCE: f32 = 4.68;
const DEFAULT_CONCURRENCY: usize = 12;
const NEAR_FIELD_K: usize = 64;
const IMMEDIATE_FIELD_K: usize = 16;
const FAR_FLASH_DISTANCE_STEPS: f32 = 8.0;
const FLASH_SHORT_SECS: f64 = 1.0;
const FLASH_MEDIUM_SECS: f64 = 3.0;
const VIEW_CONE_COS: f32 = 0.5; // 60° half-angle
const MIB: usize = 1024 * 1024;

#[derive(Clone, Copy)]
struct SplitMix64(u64);

impl SplitMix64 {
    fn new(seed: u64) -> Self {
        Self(seed ^ 0x9e37_79b9_7f4a_7c15)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f32(&mut self) -> f32 {
        ((self.next_u64() >> 40) as f32 + 0.5) / (1u32 << 24) as f32
    }

    /// Standard normal sample via Box-Muller.
    fn next_gaussian(&mut self) -> f32 {
        let u1 = self.next_f32().clamp(1e-7, 1.0 - 1e-7);
        let u2 = self.next_f32();
        (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
    }
}

#[derive(Clone, Copy, Debug)]
enum SpatialDistribution {
    /// Regular 3D lattice spaced by `spacing_steps * REF_DISTANCE`.
    UniformGrid { spacing_steps: f32 },
    /// Multiple tight Gaussian clusters plus a handful of far outliers.
    ClusteredWithOutliers {
        clusters: usize,
        cluster_spread_steps: f32,
        cluster_span_steps: f32,
        outlier_count: usize,
        outlier_span_steps: f32,
    },
    /// Flat 2D sheet in XZ (like a 2-axis Dimensions projection).
    FlatSheet2D { spacing_steps: f32 },
}

#[derive(Clone, Copy, Debug)]
enum SizeDistribution {
    Uniform(u32),
    /// Realistic mixed square + non-square images from 128px to 3072px.
    MixedRealistic,
    /// Extreme bimodal skew: 50% tiny fast images (128px), 50% huge slow images (3072px).
    BimodalExtreme,
}

#[derive(Clone, Copy, Debug)]
enum CameraTrajectory {
    /// Stationary inside the catalog looking along +X.
    ParkedInside,
    /// Stationary outside the catalog bounding box looking back at the center.
    ParkedOutside,
    /// Parked at center facing +X until `turn_at_s`, then turns 180° to -X.
    Turn180 { turn_at_s: f64 },
    /// Smooth continuous cruise through the catalog along +X with gentle sway.
    SlowCruise { speed_steps_per_s: f32 },
    /// Alternates brisk flight (2s) with abrupt stops (3s) to stress lookahead transitions.
    StopAndGo { speed_steps_per_s: f32 },
}

#[derive(Clone, Debug)]
struct BenchScenario {
    name: &'static str,
    point_count: usize,
    distribution: SpatialDistribution,
    size_distribution: SizeDistribution,
    /// When true, `BillboardPoint::source_size` is `None` (simulating unprobed media)
    /// while the actual decoded surface uses the generated true dimensions.
    unprobed: bool,
    /// Global `BillboardControls::max_texture_side` (`0` = source resolution).
    max_texture_side: u32,
    /// Texture VRAM budget in MiB.
    budget_mib: u32,
    /// Fraction of points carrying a match score in `[0.5, 1.0]`.
    scored_fraction: f32,
    trajectory: CameraTrajectory,
    duration_s: f64,
    seed: u64,
}

#[derive(Clone)]
struct GeneratedPoint {
    point: BillboardPoint,
    /// True source dimensions on disk (even when `point.source_size` is `None`).
    true_source_size: UVec2,
    /// Simulated decode + BC7 encode duration in seconds.
    decode_secs: f64,
}

struct PendingSimulatedDecode {
    ready_at: f64,
    started_at: f64,
    seq: u64,
    point: BillboardPoint,
    texture_limit: u32,
    cancel: CancelToken,
    true_source_size: UVec2,
}

impl Eq for PendingSimulatedDecode {}
impl PartialEq for PendingSimulatedDecode {
    fn eq(&self, other: &Self) -> bool {
        self.ready_at.to_bits() == other.ready_at.to_bits() && self.seq == other.seq
    }
}
impl Ord for PendingSimulatedDecode {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap by ready_at, then seq.
        other
            .ready_at
            .total_cmp(&self.ready_at)
            .then_with(|| other.seq.cmp(&self.seq))
    }
}
impl PartialOrd for PendingSimulatedDecode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct BenchMetrics {
    pub scenario: &'static str,
    pub point_count: usize,
    pub budget_mib: u32,
    pub loaded_final: usize,
    pub total_loads: usize,
    pub total_evictions: usize,
    pub evicted_for_arrivals: usize,
    pub evicted_over_budget: usize,
    pub discarded_decodes: usize,
    pub cancelled_decodes: usize,
    pub reloads: usize,
    pub reloads_into_free_room: usize,
    pub max_loads_per_image: usize,
    pub flashes_1s: usize,
    pub flashes_3s: usize,
    pub far_flashes: usize,
    pub steady_window_s: f64,
    pub steady_evictions: usize,
    pub steady_loads: usize,
    pub steady_flashes: usize,
    pub steady_evictions_per_s: f64,
    pub dwell_p10_s: Option<f64>,
    pub dwell_median_s: Option<f64>,
    pub wasted_decode_fraction: f64,
    pub near_cov_mean: f64,
    pub near_cov_final: f64,
    pub tt_near_80_s: Option<f64>,
    pub near16_holes_mean: f64,
    pub utility_ratio_final: f64,
    pub far_inversions_frames: usize,
    pub peak_vram_ratio: f64,
    pub over_budget_frames: usize,
    pub sched_us_mean: f64,
    pub sched_us_p99: f64,
}

fn generate_dataset(scenario: &BenchScenario) -> (Vec<GeneratedPoint>, Vec3, Vec3) {
    let mut rng = SplitMix64::new(scenario.seed);
    let mut positions = Vec::with_capacity(scenario.point_count);

    match scenario.distribution {
        SpatialDistribution::UniformGrid { spacing_steps } => {
            let side = (scenario.point_count as f32).cbrt().ceil().max(1.0) as usize;
            let center = (side as f32 - 1.0) * 0.5;
            let step = spacing_steps * REF_DISTANCE;
            for i in 0..scenario.point_count {
                let x = (i % side) as f32 - center;
                let y = ((i / side) % side) as f32 - center;
                let z = (i / (side * side)) as f32 - center;
                // Offset by half a step so no point sits directly on the origin.
                positions.push(Vec3::new(x + 0.5, y + 0.5, z + 0.5) * step);
            }
        }
        SpatialDistribution::ClusteredWithOutliers {
            clusters,
            cluster_spread_steps,
            cluster_span_steps,
            outlier_count,
            outlier_span_steps,
        } => {
            let mut centers = Vec::with_capacity(clusters);
            // Put cluster 0 near the origin so the camera starts inside a dense core.
            centers.push(Vec3::ZERO);
            for _ in 1..clusters {
                centers.push(
                    Vec3::new(
                        rng.next_f32() * 2.0 - 1.0,
                        rng.next_f32() * 2.0 - 1.0,
                        rng.next_f32() * 2.0 - 1.0,
                    ) * (cluster_span_steps * REF_DISTANCE),
                );
            }
            let clustered = scenario.point_count.saturating_sub(outlier_count);
            for i in 0..clustered {
                let c = centers[i % clusters];
                let offset = Vec3::new(
                    rng.next_gaussian(),
                    rng.next_gaussian(),
                    rng.next_gaussian(),
                ) * (cluster_spread_steps * REF_DISTANCE);
                positions.push(c + offset);
            }
            for _ in clustered..scenario.point_count {
                let dir = Vec3::new(
                    rng.next_f32() * 2.0 - 1.0,
                    rng.next_f32() * 2.0 - 1.0,
                    rng.next_f32() * 2.0 - 1.0,
                )
                .normalize_or(Vec3::X);
                let dist = (0.5 + 0.5 * rng.next_f32()) * outlier_span_steps * REF_DISTANCE;
                positions.push(dir * dist);
            }
        }
        SpatialDistribution::FlatSheet2D { spacing_steps } => {
            let side = (scenario.point_count as f32).sqrt().ceil().max(1.0) as usize;
            let center = (side as f32 - 1.0) * 0.5;
            let step = spacing_steps * REF_DISTANCE;
            for i in 0..scenario.point_count {
                let x = (i % side) as f32 - center;
                let z = (i / side) as f32 - center;
                positions.push(Vec3::new((x + 0.5) * step, 0.0, (z + 0.5) * step));
            }
        }
    }

    let mut min_p = Vec3::splat(f32::INFINITY);
    let mut max_p = Vec3::splat(f32::NEG_INFINITY);
    for &p in &positions {
        min_p = min_p.min(p);
        max_p = max_p.max(p);
    }

    let realistic_sizes: [UVec2; 8] = [
        UVec2::new(128, 128),
        UVec2::new(512, 512),
        UVec2::new(768, 1024),
        UVec2::new(1024, 1024),
        UVec2::new(1536, 1024),
        UVec2::new(2048, 2048),
        UVec2::new(2048, 3072),
        UVec2::new(3072, 3072),
    ];

    let mut generated = Vec::with_capacity(scenario.point_count);
    for (image_id, position) in positions.into_iter().enumerate() {
        let true_source_size = match scenario.size_distribution {
            SizeDistribution::Uniform(side) => UVec2::splat(side),
            SizeDistribution::MixedRealistic => {
                realistic_sizes[(rng.next_u64() as usize) % realistic_sizes.len()]
            }
            SizeDistribution::BimodalExtreme => {
                if rng.next_u64() & 1 == 0 {
                    UVec2::splat(128)
                } else {
                    UVec2::splat(3072)
                }
            }
        };
        let score = if scenario.scored_fraction > 0.0 && rng.next_f32() < scenario.scored_fraction {
            Some(0.5 + 0.5 * rng.next_f32())
        } else {
            None
        };
        let megapixels = (true_source_size.x as f64 * true_source_size.y as f64) / 1_000_000.0;
        // Realistic decode + BC7 encode latency: ~12 ms floor + ~18 ms/MP with ±20% jitter.
        let jitter = 0.8 + 0.4 * rng.next_f32() as f64;
        let decode_secs = ((0.012 + 0.018 * megapixels) * jitter).clamp(0.008, 0.45);

        let point = BillboardPoint {
            semantic_target_eligible: false,
            image_id,
            point_key: None,
            status: PointStatus::Ready,
            path: format!("mem://{image_id}.png").into(),
            display_face_path: Some(format!("mem://{image_id}.png").into()),
            position,
            metric_position: None,
            scale: 1.0,
            score,
            is_query: false,
            is_video: false,
            duration_seconds: None,
            source_size: (!scenario.unprobed).then_some(true_source_size),
            coordinate_labels: [None, None, None],
            media_rev: 0,
            primary_rev: 0,
            tile: None,
        };
        generated.push(GeneratedPoint {
            point,
            true_source_size,
            decode_secs,
        });
    }
    (generated, min_p, max_p)
}

/// Computes the exact fitted dimensions and BC7 surface byte size that
/// `fit_image_to_square` + `encode_billboard_surface` produces for `source`
/// under `texture_limit`.
fn simulated_decoded_surface(
    source: UVec2,
    texture_limit: u32,
    is_video: bool,
    format: BillboardTextureFormat,
) -> (u32, u32, u32, usize) {
    if is_video {
        let limit = if texture_limit == 0 {
            BILLBOARD_VIDEO_TEXTURE_SIDE
        } else {
            texture_limit.min(BILLBOARD_VIDEO_TEXTURE_SIDE)
        };
        let side = block_aligned_side(limit.max(1));
        return (side, side, side, format.surface_bytes(side, side));
    }
    let source_side = source.x.max(source.y).max(1);
    let target_side_limit = if texture_limit == 0 {
        source_side
    } else {
        texture_limit.max(1)
    };
    let unaligned_side = source_side.min(target_side_limit);
    let side = block_aligned_side(unaligned_side);
    let scale = unaligned_side as f32 / source_side as f32;
    let w = ((source.x as f32 * scale).round() as u32).clamp(1, side);
    let h = ((source.y as f32 * scale).round() as u32).clamp(1, side);
    let bytes = billboard_surface_bytes(UVec2::new(w, h), format);
    (side, w, h, bytes)
}

fn camera_pose_at(
    trajectory: CameraTrajectory,
    t: f64,
    min_p: Vec3,
    max_p: Vec3,
) -> (Transform, Vec3) {
    let center = (min_p + max_p) * 0.5;
    let extent = (max_p - min_p).max(Vec3::splat(REF_DISTANCE));
    match trajectory {
        CameraTrajectory::ParkedInside => {
            let pos = Vec3::new(center.x, center.y + REF_DISTANCE * 0.5, center.z);
            let mut transform = Transform::from_translation(pos);
            transform.look_to(Vec3::X, Vec3::Y);
            (transform, Vec3::ZERO)
        }
        CameraTrajectory::ParkedOutside => {
            // 6 reference distances outside the +X/+Y/+Z corner looking back in.
            let margin = REF_DISTANCE * 6.0;
            let pos = Vec3::new(max_p.x + margin, max_p.y + margin * 0.5, max_p.z + margin);
            let mut transform = Transform::from_translation(pos);
            transform.look_at(center, Vec3::Y);
            (transform, Vec3::ZERO)
        }
        CameraTrajectory::Turn180 { turn_at_s } => {
            let pos = Vec3::new(center.x, center.y + REF_DISTANCE * 0.5, center.z);
            let mut transform = Transform::from_translation(pos);
            let dir = if t < turn_at_s { Vec3::X } else { Vec3::NEG_X };
            transform.look_to(dir, Vec3::Y);
            (transform, Vec3::ZERO)
        }
        CameraTrajectory::SlowCruise { speed_steps_per_s } => {
            let speed = speed_steps_per_s * REF_DISTANCE;
            let half_x = (extent.x * 0.45).max(REF_DISTANCE * 4.0);
            let span = half_x * 2.0;
            let dist = (t as f32 * speed) % (span * 2.0);
            let (x, dir_x) = if dist <= span {
                (center.x - half_x + dist, 1.0_f32)
            } else {
                (center.x + half_x - (dist - span), -1.0_f32)
            };
            let z = center.z + (t as f32 * 0.35).sin() * REF_DISTANCE * 2.0;
            let y = center.y + REF_DISTANCE * 0.5;
            let vel = Vec3::new(
                dir_x * speed,
                0.0,
                (t as f32 * 0.35).cos() * 0.35 * REF_DISTANCE * 2.0,
            );
            let mut transform = Transform::from_translation(Vec3::new(x, y, z));
            transform.look_to(vel.normalize_or(Vec3::X), Vec3::Y);
            (transform, vel)
        }
        CameraTrajectory::StopAndGo { speed_steps_per_s } => {
            // 5s cycle: fly for 2s, abruptly stop for 3s.
            let cycle = 5.0;
            let phase = t % cycle;
            let full_cycles = (t / cycle).floor();
            let speed = speed_steps_per_s * REF_DISTANCE;
            let moved_in_cycle = phase.min(2.0);
            let total_dist = (full_cycles * 2.0 + moved_in_cycle) as f32 * speed;
            let half_x = (extent.x * 0.45).max(REF_DISTANCE * 4.0);
            let span = half_x * 2.0;
            let wrapped = total_dist % (span * 2.0);
            let (x, dir_x) = if wrapped <= span {
                (center.x - half_x + wrapped, 1.0_f32)
            } else {
                (center.x + half_x - (wrapped - span), -1.0_f32)
            };
            let moving = phase < 2.0;
            let vel = if moving {
                Vec3::new(dir_x * speed, 0.0, 0.0)
            } else {
                Vec3::ZERO
            };
            let mut transform =
                Transform::from_translation(Vec3::new(x, center.y + REF_DISTANCE * 0.5, center.z));
            transform.look_to(Vec3::new(dir_x, 0.0, 0.0), Vec3::Y);
            (transform, vel)
        }
    }
}

fn percentile_f64(sorted: &[f64], q: f64) -> Option<f64> {
    if sorted.is_empty() {
        return None;
    }
    let idx = ((sorted.len() - 1) as f64 * q.clamp(0.0, 1.0)).round() as usize;
    Some(sorted[idx])
}

/// Runs one in-memory scenario using the production scheduler and receiver.
fn run_scenario(scenario: &BenchScenario) -> BenchMetrics {
    let (generated, min_p, max_p) = generate_dataset(scenario);
    let budget_bytes = scenario.budget_mib as usize * MIB;
    let format = BillboardTextureFormat::Bc7;
    let encoding = BillboardTextureEncoding {
        format,
        max_texture_side: 16_384,
    };
    let controls = BillboardControls::new(scenario.budget_mib, scenario.max_texture_side);
    let navigation = NavigationSettings::new(4.0, REF_DISTANCE);

    let meta_by_id: HashMap<usize, (Vec3, UVec2, f64)> = generated
        .iter()
        .map(|g| {
            (
                g.point.image_id,
                (g.point.position, g.true_source_size, g.decode_secs),
            )
        })
        .collect();
    let points: Vec<BillboardPoint> = generated.iter().map(|g| g.point.clone()).collect();

    let mut loading_state = ImageLoadingState::new(
        points.clone(),
        budget_bytes,
        DEFAULT_CONCURRENCY,
        scenario.max_texture_side,
    );
    loading_state.set_texture_format(format);
    loading_state.set_quiet_progress_logs(true);
    loading_state.set_ignore_receive_time_budget(true);

    let mut pause_menu = PauseMenuState::default();
    pause_menu.resume();

    let mut app = App::new();
    app.insert_resource(loading_state)
        .insert_resource(controls)
        .insert_resource(pause_menu)
        .insert_resource(navigation)
        .insert_resource(ViewBounds::default())
        .insert_resource(encoding)
        .insert_resource(DecodeBudget::new(DEFAULT_CONCURRENCY))
        .insert_resource(BillboardMesh(Handle::default()))
        .insert_resource(BillboardWorldSize(REF_DISTANCE))
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<Image>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<PointCloudMaterial>>()
        .init_resource::<Assets<bevy::render::storage::ShaderStorageBuffer>>()
        .init_resource::<crate::point_cloud::PointCloudRenderBridge>()
        .init_resource::<PointCloud>()
        .init_resource::<crate::tier_classifier::BillboardTierStore>()
        .add_systems(Update, receive_image_loads);

    // Populate PointCloud + ViewBounds for ultra-dense catalogs (> 60k points)
    // so ViewBounds engagement matches production.
    if scenario.point_count > 60_000 {
        let cloud_points: Vec<PointCloudPoint> = points
            .iter()
            .map(|p| PointCloudPoint {
                image_id: p.image_id,
                position: p.position,
                color: [1.0, 1.0, 1.0, 1.0],
            })
            .collect();
        let world = app.world_mut();
        world.resource_scope(|world, mut cloud: Mut<PointCloud>| {
            world.resource_scope(|world, mut meshes: Mut<Assets<Mesh>>| {
                world.resource_scope(
                    |world, buffers: Mut<Assets<bevy::render::storage::ShaderStorageBuffer>>| {
                        world.resource_scope(
                            |world, mut materials: Mut<Assets<PointCloudMaterial>>| {
                                world.resource_scope(
                                    |world,
                                     mut bridge: Mut<
                                        crate::point_cloud::PointCloudRenderBridge,
                                    >| {
                                        let mut queue = bevy::ecs::world::CommandQueue::default();
                                        let mut commands = Commands::new(&mut queue, world);
                                        cloud.rebuild(
                                            &mut commands,
                                            &mut meshes,
                                            &buffers,
                                            &mut materials,
                                            &mut bridge,
                                            cloud_points,
                                            0.25,
                                        );
                                        queue.apply(world);
                                    },
                                );
                            },
                        );
                    },
                );
            });
        });
    }

    let (init_transform, init_vel) = camera_pose_at(scenario.trajectory, 0.0, min_p, max_p);
    let camera_entity = app
        .world_mut()
        .spawn((
            init_transform,
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.0025,
                velocity: init_vel,
                velocity_response: 6.5,
            },
        ))
        .id();

    let total_frames = (scenario.duration_s * SIM_FPS).round() as usize;
    let mut decode_queue: BinaryHeap<PendingSimulatedDecode> = BinaryHeap::new();
    let mut seq = 0u64;

    // Lifecycle & user-feel tracking.
    let mut prev_loaded: HashSet<usize> = HashSet::new();
    let mut loaded_at: HashMap<usize, (f64, f32)> = HashMap::new(); // id -> (t, dist_at_load)
    let mut load_counts: HashMap<usize, usize> = HashMap::new();
    let mut dwell_times: Vec<f64> = Vec::new();
    let mut total_loads = 0usize;
    let mut flashes_1s = 0usize;
    let mut flashes_3s = 0usize;
    let mut far_flashes = 0usize;
    let mut cancelled_decodes = 0usize;
    let mut total_worker_s = 0.0f64;
    let mut wasted_worker_s = 0.0f64;
    let mut last_decode_secs: HashMap<usize, f64> = HashMap::new();

    // Steady-state begins once cache reaches >= 90% of budget (or after 3s if catalog fits)
    // and after any turn event settles for parked trajectories.
    let mut steady_start_s: Option<f64> = None;
    let mut steady_evictions = 0usize;
    let mut steady_loads = 0usize;
    let mut steady_flashes = 0usize;

    let mut near_cov_samples: Vec<f64> = Vec::new();
    let mut near16_holes_samples: Vec<f64> = Vec::new();
    let mut tt_near_80_s: Option<f64> = None;
    let mut far_inversions_frames = 0usize;
    let mut peak_vram_ratio = 0.0f64;
    let mut over_budget_frames = 0usize;
    let mut sched_us_samples: Vec<f64> = Vec::with_capacity(total_frames);

    // For Turn180, measure tt_near_80_s relative to the turn moment.
    let cov_epoch_s = match scenario.trajectory {
        CameraTrajectory::Turn180 { turn_at_s } => turn_at_s,
        _ => 0.0,
    };

    for frame in 0..total_frames {
        let t = frame as f64 * SIM_DT;

        // 1. Advance camera pose.
        let (cam_transform, cam_velocity) = camera_pose_at(scenario.trajectory, t, min_p, max_p);
        {
            let world = app.world_mut();
            *world.get_mut::<Transform>(camera_entity).unwrap() = cam_transform;
            world.get_mut::<FlyCamera>(camera_entity).unwrap().velocity = cam_velocity;
        }

        // Update ViewBounds radius for ultra-dense scenarios when camera moves.
        if scenario.point_count > 60_000 && (frame == 0 || frame % 15 == 0) {
            let mut dists: Vec<f32> = points
                .iter()
                .map(|p| {
                    let d = (p.position - cam_transform.translation).abs();
                    d.x.max(d.y).max(d.z)
                })
                .collect();
            dists.sort_by(f32::total_cmp);
            app.world_mut().resource_mut::<ViewBounds>().radius = dists[60_000];
        }

        // 2. Deliver simulated decodes that finished by `t`.
        while let Some(next) = decode_queue.peek() {
            if next.ready_at > t {
                break;
            }
            let job = decode_queue.pop().unwrap();
            let elapsed = (job.ready_at - job.started_at).max(0.0);
            total_worker_s += elapsed;
            if job.cancel.is_cancelled() {
                cancelled_decodes += 1;
                wasted_worker_s += elapsed;
            } else {
                last_decode_secs.insert(job.point.image_id, elapsed);
            }
            let (side, width, height, bytes) = simulated_decoded_surface(
                job.true_source_size,
                job.texture_limit,
                job.point.is_video,
                format,
            );
            let world = app.world_mut();
            world.resource_scope(|world, mut state: Mut<ImageLoadingState>| {
                world.resource_scope(|world, mut images: Mut<Assets<Image>>| {
                    world.resource_scope(|_, mut materials: Mut<Assets<StandardMaterial>>| {
                        state.push_simulated_completion(
                            SimulatedCompletion {
                                point: job.point,
                                texture_limit: job.texture_limit,
                                cancel: job.cancel,
                                decoded_side: side,
                                decoded_width: width,
                                decoded_height: height,
                                resident_bytes: bytes,
                            },
                            &mut images,
                            &mut materials,
                        );
                    });
                });
            });
        }

        // 3. Update DecodeBudget identically to production.
        {
            let world = app.world_mut();
            let demand = {
                let state = world.resource::<ImageLoadingState>();
                let nav = world.resource::<NavigationSettings>();
                let bounds = world.resource::<ViewBounds>();
                let transform = world.get::<Transform>(camera_entity).unwrap();
                let fly = world.get::<FlyCamera>(camera_entity).unwrap();
                state.pending_demand(Some((transform, fly)), nav, bounds)
            };
            let in_flight = world.resource::<ImageLoadingState>().in_flight_count();
            world
                .resource_mut::<DecodeBudget>()
                .update(demand, in_flight, SIM_DT as f32);
        }

        // 4. Run production scheduler with our simulated in-memory dispatcher.
        let sched_start = Instant::now();
        {
            let world = app.world_mut();
            let controls_copy =
                BillboardControls::new(scenario.budget_mib, scenario.max_texture_side);
            let mut pause_copy = PauseMenuState::default();
            pause_copy.resume();
            let nav_copy = NavigationSettings::new(4.0, REF_DISTANCE);
            let bounds_radius = world.resource::<ViewBounds>().radius;
            let mut bounds_copy = ViewBounds::default();
            bounds_copy.radius = bounds_radius;
            let encoding_copy = *world.resource::<BillboardTextureEncoding>();
            let cam_t = *world.get::<Transform>(camera_entity).unwrap();
            let cam_fly = FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.0025,
                velocity: cam_velocity,
                velocity_response: 6.5,
            };
            let mut queue = bevy::ecs::world::CommandQueue::default();
            world.resource_scope(|world, mut state: Mut<ImageLoadingState>| {
                world.resource_scope(|world, mut budget: Mut<DecodeBudget>| {
                    world.resource_scope(|world, mut images: Mut<Assets<Image>>| {
                        world.resource_scope(
                            |world, mut materials: Mut<Assets<StandardMaterial>>| {
                                world.resource_scope(|world, mut cloud: Mut<PointCloud>| {
                                    let mut commands = Commands::new(&mut queue, world);
                                    schedule_image_loads_with_dispatcher(
                                        &mut commands,
                                        &mut state,
                                        &controls_copy,
                                        &pause_copy,
                                        None,
                                        &nav_copy,
                                        &bounds_copy,
                                        encoding_copy,
                                        &mut budget,
                                        |_| None,
                                        Some((&cam_t, &cam_fly)),
                                        &mut images,
                                        &mut materials,
                                        &mut cloud,
                                        |state,
                                         point,
                                         texture_limit,
                                         _video_still,
                                         reserved_victims| {
                                            let (_, true_size, decode_secs) =
                                                meta_by_id[&point.image_id];
                                            let cancel = state.register_simulated_in_flight(
                                                point.clone(),
                                                texture_limit,
                                                reserved_victims,
                                            );
                                            seq += 1;
                                            decode_queue.push(PendingSimulatedDecode {
                                                ready_at: t + decode_secs,
                                                started_at: t,
                                                seq,
                                                point,
                                                texture_limit,
                                                cancel,
                                                true_source_size: true_size,
                                            });
                                        },
                                    );
                                });
                            },
                        );
                    });
                });
            });
            queue.apply(world);
        }
        sched_us_samples.push(sched_start.elapsed().as_secs_f64() * 1.0e6);

        // 5. Run production `receive_image_loads` system.
        let discarded_before = app
            .world()
            .resource::<ImageLoadingState>()
            .cache_churn()
            .discarded_decodes;
        app.update();
        let discarded_after = app
            .world()
            .resource::<ImageLoadingState>()
            .cache_churn()
            .discarded_decodes;
        if discarded_after > discarded_before {
            // Approximate wasted worker time for discarded decodes.
            let delta = discarded_after - discarded_before;
            wasted_worker_s += delta as f64 * 0.05;
        }

        // 6. Observe state transitions for user-feel metrics.
        let state = app.world().resource::<ImageLoadingState>();
        let current_loaded: HashSet<usize> = state.loaded_ids().collect();
        let resident_bytes = state.resident_bytes();
        let vram_ratio = resident_bytes as f64 / budget_bytes.max(1) as f64;
        if vram_ratio > peak_vram_ratio {
            peak_vram_ratio = vram_ratio;
        }
        if resident_bytes > budget_bytes {
            over_budget_frames += 1;
        }

        // Track steady-state window onset for parked scenarios (once >= 90% filled or t >= 4s).
        if steady_start_s.is_none() {
            let filled = resident_bytes * 10 >= budget_bytes * 9
                || (state.pending_len() == 0 && state.in_flight_count() == 0);
            let past_turn = match scenario.trajectory {
                CameraTrajectory::Turn180 { turn_at_s } => t >= turn_at_s + 2.5,
                _ => true,
            };
            if past_turn && (filled || t >= 4.0) {
                steady_start_s = Some(t);
            }
        }
        let in_steady = steady_start_s.is_some_and(|start| t > start);

        let cam_pos = cam_transform.translation;
        let cam_fwd = cam_transform.rotation.mul_vec3(Vec3::NEG_Z);

        // Newly loaded images.
        let mut newly_loaded_far = false;
        for &id in current_loaded.difference(&prev_loaded) {
            total_loads += 1;
            *load_counts.entry(id).or_insert(0) += 1;
            let dist = meta_by_id[&id].0.distance(cam_pos);
            loaded_at.insert(id, (t, dist));
            if in_steady {
                steady_loads += 1;
            }
            if dist > REF_DISTANCE * FAR_FLASH_DISTANCE_STEPS {
                newly_loaded_far = true;
            }
        }

        // Evicted images.
        for &id in prev_loaded.difference(&current_loaded) {
            if in_steady {
                steady_evictions += 1;
            }
            if let Some((born, dist_at_load)) = loaded_at.remove(&id) {
                let dwell = (t - born).max(0.0);
                dwell_times.push(dwell);
                if dwell < FLASH_SHORT_SECS {
                    flashes_1s += 1;
                    if in_steady {
                        steady_flashes += 1;
                    }
                    if let Some(&dur) = last_decode_secs.get(&id) {
                        wasted_worker_s += dur;
                    }
                }
                if dwell < FLASH_MEDIUM_SECS {
                    flashes_3s += 1;
                    let dist_now = meta_by_id[&id].0.distance(cam_pos);
                    if dist_at_load.min(dist_now) > REF_DISTANCE * FAR_FLASH_DISTANCE_STEPS {
                        far_flashes += 1;
                    }
                }
            }
        }
        prev_loaded = current_loaded;

        // Sample perceived coverage every 6 frames (10 Hz) and on final frame.
        if frame % 6 == 0 || frame + 1 == total_frames || newly_loaded_far {
            let bounds = app.world().resource::<ViewBounds>();
            let mut in_view: Vec<(f32, usize)> = points
                .iter()
                .filter_map(|p| {
                    if bounds.is_beyond(cam_pos, p.position, p.scale) {
                        return None;
                    }
                    let offset = p.position - cam_pos;
                    let dist = offset.length();
                    let align = normalized_or(offset, cam_fwd).dot(cam_fwd);
                    (align >= VIEW_CONE_COS).then_some((dist, p.image_id))
                })
                .collect();
            in_view.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(&b.1)));

            let near_k = in_view.len().min(NEAR_FIELD_K);
            let near_loaded = in_view[..near_k]
                .iter()
                .filter(|(_, id)| prev_loaded.contains(id))
                .count();
            let near_cov = if near_k == 0 {
                1.0
            } else {
                near_loaded as f64 / near_k as f64
            };

            let imm_k = in_view.len().min(IMMEDIATE_FIELD_K);
            let imm_holes = in_view[..imm_k]
                .iter()
                .filter(|(_, id)| !prev_loaded.contains(id))
                .count();

            if newly_loaded_far && imm_holes > 0 {
                far_inversions_frames += 1;
            }
            if (frame % 6 == 0 || frame + 1 == total_frames) && t >= cov_epoch_s {
                near_cov_samples.push(near_cov);
                near16_holes_samples.push(imm_holes as f64);
                if tt_near_80_s.is_none() && near_cov >= 0.80 {
                    tt_near_80_s = Some(t - cov_epoch_s);
                }
            }
        }
    }

    // Final utility efficiency vs oracle greedy-by-utility within VRAM budget.
    let (cam_t_final, cam_v_final) =
        camera_pose_at(scenario.trajectory, scenario.duration_s, min_p, max_p);
    let cam_fly_final = FlyCamera {
        yaw: 0.0,
        pitch: 0.0,
        sensitivity: 0.0025,
        velocity: cam_v_final,
        velocity_response: 6.5,
    };
    let state = app.world().resource::<ImageLoadingState>();
    let nav = app.world().resource::<NavigationSettings>();
    let bounds = app.world().resource::<ViewBounds>();
    let controls = app.world().resource::<BillboardControls>();

    let mut achieved_utility = 0.0f64;
    let mut valued_points: Vec<(f32, usize)> = points
        .iter()
        .map(|p| {
            let v = state.point_value(p, Some((&cam_t_final, &cam_fly_final)), nav, bounds);
            if prev_loaded.contains(&p.image_id) {
                achieved_utility += v as f64;
            }
            let (_, true_size, _) = meta_by_id[&p.image_id];
            let limit = if controls.max_texture_side == 0 {
                encoding.max_texture_side
            } else {
                controls.max_texture_side.min(encoding.max_texture_side)
            };
            let (_, _, _, actual_bytes) =
                simulated_decoded_surface(true_size, limit, p.is_video, format);
            (v, actual_bytes)
        })
        .collect();
    valued_points.sort_unstable_by(|a, b| b.0.total_cmp(&a.0));
    let mut oracle_bytes = 0usize;
    let mut oracle_utility = 0.0f64;
    for (v, bytes) in valued_points {
        if v <= 0.0 {
            break;
        }
        if oracle_bytes + bytes <= budget_bytes {
            oracle_bytes += bytes;
            oracle_utility += v as f64;
        }
    }
    let utility_ratio_final = if oracle_utility > 0.0 {
        (achieved_utility / oracle_utility).min(1.0)
    } else {
        1.0
    };

    dwell_times.sort_by(f64::total_cmp);
    sched_us_samples.sort_by(f64::total_cmp);
    let sched_us_mean = if sched_us_samples.is_empty() {
        0.0
    } else {
        sched_us_samples.iter().sum::<f64>() / sched_us_samples.len() as f64
    };
    let sched_us_p99 = percentile_f64(&sched_us_samples, 0.99).unwrap_or(0.0);

    let churn = state.cache_churn();
    let steady_window_s = steady_start_s.map_or(0.0, |s| (scenario.duration_s - s).max(0.0));
    let steady_evictions_per_s = if steady_window_s > 0.0 {
        steady_evictions as f64 / steady_window_s
    } else {
        0.0
    };
    let wasted_decode_fraction = if total_worker_s > 0.0 {
        (wasted_worker_s / total_worker_s).min(1.0)
    } else {
        0.0
    };

    BenchMetrics {
        scenario: scenario.name,
        point_count: scenario.point_count,
        budget_mib: scenario.budget_mib,
        loaded_final: state.loaded_len(),
        total_loads,
        total_evictions: churn.evictions(),
        evicted_for_arrivals: churn.evicted_for_arrivals,
        evicted_over_budget: churn.evicted_over_budget,
        discarded_decodes: churn.discarded_decodes,
        cancelled_decodes,
        reloads: churn.reloads,
        reloads_into_free_room: churn.reloads_into_free_room,
        max_loads_per_image: load_counts.values().copied().max().unwrap_or(0),
        flashes_1s,
        flashes_3s,
        far_flashes,
        steady_window_s,
        steady_evictions,
        steady_loads,
        steady_flashes,
        steady_evictions_per_s,
        dwell_p10_s: percentile_f64(&dwell_times, 0.10),
        dwell_median_s: percentile_f64(&dwell_times, 0.50),
        wasted_decode_fraction,
        near_cov_mean: if near_cov_samples.is_empty() {
            0.0
        } else {
            near_cov_samples.iter().sum::<f64>() / near_cov_samples.len() as f64
        },
        near_cov_final: near_cov_samples.last().copied().unwrap_or(0.0),
        tt_near_80_s,
        near16_holes_mean: if near16_holes_samples.is_empty() {
            0.0
        } else {
            near16_holes_samples.iter().sum::<f64>() / near16_holes_samples.len() as f64
        },
        utility_ratio_final,
        far_inversions_frames,
        peak_vram_ratio,
        over_budget_frames,
        sched_us_mean,
        sched_us_p99,
    }
}

fn benchmark_matrix() -> Vec<BenchScenario> {
    vec![
        BenchScenario {
            name: "sparse_parked_uniform",
            point_count: 500,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 4.0 },
            size_distribution: SizeDistribution::Uniform(1024),
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 48,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 12.0,
            seed: 101,
        },
        BenchScenario {
            name: "medium_parked_mixed",
            point_count: 3_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 128,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 12.0,
            seed: 102,
        },
        BenchScenario {
            name: "dense_parked_mixed",
            point_count: 20_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 0.6 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 256,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 12.0,
            seed: 103,
        },
        BenchScenario {
            name: "ultra_dense_viewbounds",
            point_count: 65_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 0.6 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 256,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 10.0,
            seed: 104,
        },
        BenchScenario {
            name: "parked_outside_looking_in",
            point_count: 5_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 128,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedOutside,
            duration_s: 12.0,
            seed: 105,
        },
        BenchScenario {
            name: "unprobed_mixed_parked",
            point_count: 5_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: true,
            max_texture_side: 0,
            budget_mib: 128,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 12.0,
            seed: 106,
        },
        BenchScenario {
            name: "capped_max_side_parked",
            point_count: 5_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 1024,
            budget_mib: 64,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 12.0,
            seed: 107,
        },
        BenchScenario {
            name: "clustered_outliers_parked",
            point_count: 10_000,
            distribution: SpatialDistribution::ClusteredWithOutliers {
                clusters: 8,
                cluster_spread_steps: 3.0,
                cluster_span_steps: 35.0,
                outlier_count: 20,
                outlier_span_steps: 500.0,
            },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 128,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 12.0,
            seed: 108,
        },
        BenchScenario {
            name: "flat_2d_sheet_parked",
            point_count: 10_000,
            distribution: SpatialDistribution::FlatSheet2D { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 128,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 12.0,
            seed: 109,
        },
        BenchScenario {
            name: "turn_180_dense_mixed",
            point_count: 10_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 128,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::Turn180 { turn_at_s: 5.0 },
            duration_s: 13.0,
            seed: 110,
        },
        BenchScenario {
            name: "slow_cruise_mixed",
            point_count: 10_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 128,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::SlowCruise {
                speed_steps_per_s: 2.0,
            },
            duration_s: 14.0,
            seed: 111,
        },
        BenchScenario {
            name: "stop_and_go_flight",
            point_count: 10_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 128,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::StopAndGo {
                speed_steps_per_s: 4.0,
            },
            duration_s: 15.0,
            seed: 112,
        },
        BenchScenario {
            name: "scored_search_mixed",
            point_count: 10_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 128,
            scored_fraction: 0.05,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 12.0,
            seed: 113,
        },
        BenchScenario {
            name: "bimodal_size_skew_parked",
            point_count: 5_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::BimodalExtreme,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 128,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 12.0,
            seed: 114,
        },
    ]
}

fn print_report_table(results: &[BenchMetrics]) {
    println!(
        "{:<26} {:>6} {:>4} {:>4} {:>5} {:>5} {:>5} {:>5} {:>5} {:>6} {:>6} {:>6} {:>5} {:>5} {:>6} {:>6} {:>6} {:>6} {:>7}",
        "scenario",
        "pts",
        "evic",
        "ovBg",
        "fl1s",
        "fl3s",
        "farFl",
        "reld",
        "disc",
        "stEv/s",
        "dwP10",
        "waste%",
        "near%",
        "tt80s",
        "h16",
        "util%",
        "farInv",
        "vram%",
        "us/fr"
    );
    println!("{}", "-".repeat(156));
    for m in results {
        let tt80 = m
            .tt_near_80_s
            .map_or_else(|| "  -  ".to_owned(), |s| format!("{s:5.2}"));
        let dwell_p10 = m
            .dwell_p10_s
            .map_or_else(|| "  -   ".to_owned(), |s| format!("{s:5.2}s"));
        println!(
            "{:<26} {:>6} {:>4} {:>4} {:>5} {:>5} {:>5} {:>5} {:>5} {:>6.2} {:>6} {:>5.1}% {:>5.1}% {:>5} {:>5.2} {:>5.1}% {:>6} {:>5.1}% {:>7.1}",
            m.scenario,
            m.point_count,
            m.total_evictions,
            m.evicted_over_budget,
            m.flashes_1s,
            m.flashes_3s,
            m.far_flashes,
            m.reloads,
            m.discarded_decodes,
            m.steady_evictions_per_s,
            dwell_p10,
            m.wasted_decode_fraction * 100.0,
            m.near_cov_final * 100.0,
            tt80,
            m.near16_holes_mean,
            m.utility_ratio_final * 100.0,
            m.far_inversions_frames,
            m.peak_vram_ratio * 100.0,
            m.sched_us_mean,
        );
    }
}

/// Runs the full 14-scenario in-memory benchmark matrix across point densities
/// and dataset characteristics and prints user-feel metrics.
///
/// Run with:
/// `cargo test --release -p spatial_viewer --bin spatial_viewer image_loading_bench::full_benchmark_suite -- --ignored --nocapture`
#[test]
#[ignore = "full benchmark sweep; run explicitly with --release -- --ignored --nocapture"]
fn full_benchmark_suite() {
    let results: Vec<BenchMetrics> = benchmark_matrix().iter().map(run_scenario).collect();
    print_report_table(&results);
}

#[test]
fn in_memory_benchmark_harness_is_deterministic() {
    let scenario = BenchScenario {
        name: "determinism_check",
        point_count: 1_000,
        distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
        size_distribution: SizeDistribution::MixedRealistic,
        unprobed: false,
        max_texture_side: 0,
        budget_mib: 128,
        scored_fraction: 0.0,
        trajectory: CameraTrajectory::ParkedInside,
        duration_s: 3.0,
        seed: 77,
    };
    let a = run_scenario(&scenario);
    let b = run_scenario(&scenario);
    assert_eq!(a.total_loads, b.total_loads);
    assert_eq!(a.total_evictions, b.total_evictions);
    assert_eq!(a.flashes_1s, b.flashes_1s);
    assert_eq!(a.far_flashes, b.far_flashes);
    assert_eq!(a.reloads, b.reloads);
    assert_eq!(a.loaded_final, b.loaded_final);
    assert!(a.loaded_final > 0);
}

#[test]
fn parked_mixed_sizes_and_bimodal_skew_have_zero_churn_and_no_vram_overshoot() {
    for scenario in [
        BenchScenario {
            name: "reg_mixed_parked",
            point_count: 2_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 64,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 6.0,
            seed: 201,
        },
        BenchScenario {
            name: "reg_bimodal_parked",
            point_count: 2_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::BimodalExtreme,
            unprobed: false,
            max_texture_side: 0,
            // Scaled ~4/3x for mipmapped 3072px BC7 surfaces (~12 MiB each) so
            // 7 large images fill 84 MiB with 1 MiB slack, matching the original
            // 7 x 9 MiB + 1 MiB packing geometry.
            budget_mib: 85,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 6.0,
            seed: 202,
        },
        BenchScenario {
            name: "reg_parked_outside",
            point_count: 2_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 64,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedOutside,
            duration_s: 6.0,
            seed: 203,
        },
        BenchScenario {
            name: "reg_clustered_outliers",
            point_count: 2_000,
            distribution: SpatialDistribution::ClusteredWithOutliers {
                clusters: 6,
                cluster_spread_steps: 2.0,
                cluster_span_steps: 20.0,
                outlier_count: 8,
                outlier_span_steps: 400.0,
            },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 0,
            budget_mib: 64,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 6.0,
            seed: 204,
        },
        BenchScenario {
            name: "reg_capped_max_side",
            point_count: 2_000,
            distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
            size_distribution: SizeDistribution::MixedRealistic,
            unprobed: false,
            max_texture_side: 1024,
            budget_mib: 64,
            scored_fraction: 0.0,
            trajectory: CameraTrajectory::ParkedInside,
            duration_s: 6.0,
            seed: 205,
        },
    ] {
        let m = run_scenario(&scenario);
        assert_eq!(
            m.total_evictions, 0,
            "{}: expected 0 evictions while parked, got {}",
            m.scenario, m.total_evictions
        );
        assert_eq!(
            m.far_flashes, 0,
            "{}: expected 0 far flashes, got {}",
            m.scenario, m.far_flashes
        );
        assert_eq!(
            m.reloads, 0,
            "{}: expected 0 reloads, got {}",
            m.scenario, m.reloads
        );
        assert_eq!(
            m.over_budget_frames,
            0,
            "{}: expected 0 over-budget frames, got {} (peak {:.1}%)",
            m.scenario,
            m.over_budget_frames,
            m.peak_vram_ratio * 100.0
        );
        assert!(
            m.utility_ratio_final >= 0.90,
            "{}: utility ratio {:.1}% too low",
            m.scenario,
            m.utility_ratio_final * 100.0
        );
    }
}

#[test]
fn moving_camera_avoids_far_flashes_and_stays_within_vram_budget() {
    let scenario = BenchScenario {
        name: "reg_slow_cruise",
        point_count: 3_000,
        distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
        size_distribution: SizeDistribution::MixedRealistic,
        unprobed: false,
        max_texture_side: 0,
        budget_mib: 128,
        scored_fraction: 0.0,
        trajectory: CameraTrajectory::SlowCruise {
            speed_steps_per_s: 2.0,
        },
        duration_s: 8.0,
        seed: 206,
    };
    let m = run_scenario(&scenario);
    assert_eq!(
        m.over_budget_frames, 0,
        "VRAM budget overshot while cruising"
    );
    assert_eq!(m.far_flashes, 0, "far images flashed while cruising");
    assert_eq!(
        m.far_inversions_frames, 0,
        "far images inverted over near images while cruising"
    );
    assert!(
        m.near16_holes_mean < 2.0,
        "too many near-16 holes while cruising: {:.2}",
        m.near16_holes_mean
    );
}

#[test]
fn fifty_thousand_tiered_billboards_stay_within_vram_with_fast_scheduling() {
    use crate::base_atlas::{
        point_visual_hash, BaseAtlasRenderBridge, BaseBillboardAtlas, BaseBillboardMaterial,
    };
    use crate::image_loading::schedule_tiered_billboard_loads_with_dispatch_3tier;
    use crate::media_decode::{
        EncodedBaseTile, EncodedMidTile, BASE_TILE_BC1_BYTES, MID_TILE_BC7_BYTES,
    };
    use crate::mid_tile_loader::{receive_mid_tiles, MidTileLoader};
    use crate::tier_classifier::{
        audit_state_consistency_full, BillboardTierStore, CameraMotionTracker,
    };

    let point_count = 50_000usize;
    let budget_mib = 6144u32; // 6 GiB default slider
    let budget_bytes = budget_mib as usize * MIB;
    let (generated, min_p, max_p) = generate_dataset(&BenchScenario {
        name: "tiered_50k_cruise",
        point_count,
        distribution: SpatialDistribution::UniformGrid { spacing_steps: 1.0 },
        size_distribution: SizeDistribution::MixedRealistic,
        unprobed: false,
        max_texture_side: 0,
        budget_mib,
        scored_fraction: 0.0,
        trajectory: CameraTrajectory::SlowCruise {
            speed_steps_per_s: 2.0,
        },
        duration_s: 4.0,
        seed: 50_000,
    });
    let points: Vec<BillboardPoint> = generated.iter().map(|g| g.point.clone()).collect();
    let meta_by_id: HashMap<usize, (Vec3, UVec2, f64, u64)> = generated
        .iter()
        .map(|g| {
            (
                g.point.image_id,
                (
                    g.point.position,
                    g.true_source_size,
                    g.decode_secs,
                    point_visual_hash(&g.point),
                ),
            )
        })
        .collect();

    let mut app = App::new();
    let encoding = BillboardTextureEncoding {
        format: BillboardTextureFormat::Bc7,
        max_texture_side: 16_384,
    };
    let mut state = ImageLoadingState::new(points.clone(), budget_bytes, DEFAULT_CONCURRENCY, 0);
    state.configure_encoding(encoding, 0);
    state.set_quiet_progress_logs(true);
    state.set_ignore_receive_time_budget(true);
    let mut pause_menu = PauseMenuState::default();
    pause_menu.resume();

    let mut atlas = BaseBillboardAtlas::default();
    atlas.configure_device(encoding, 256);
    let mut bridge = BaseAtlasRenderBridge::default();
    let mut tiers = BillboardTierStore::default();
    tiers.rebuild_for_points(&points, false, |p| state.point_texture_bytes(p));
    let mut meshes = Assets::<Mesh>::default();
    let images = Assets::<Image>::default();
    let buffers = Assets::<bevy::render::storage::ShaderStorageBuffer>::default();
    let mut base_mats = Assets::<BaseBillboardMaterial>::default();
    let mut queue = bevy::ecs::world::CommandQueue::default();
    {
        let mut commands = Commands::new(&mut queue, app.world());
        atlas.rebuild_for_points_with_cap(
            &mut commands,
            &mut meshes,
            &images,
            &buffers,
            &mut base_mats,
            &mut bridge,
            &points,
            REF_DISTANCE,
            budget_bytes,
            0,
            false,
            &mut tiers,
        );
    }
    queue.apply(app.world_mut());
    // Hydrate all 50,000 points into the Tier-0 BC1 Texture2DArray (~523 MiB).
    for id in 0..point_count {
        let tile = EncodedBaseTile {
            source_size: meta_by_id[&id].1,
            avg_rgba: [120, 120, 120, 255],
            has_alpha: false,
            bc1: true,
            mips: vec![0u8; BASE_TILE_BC1_BYTES],
        };
        atlas.install_tile(id, tile, &mut bridge, None, Vec3::ZERO, &mut tiers);
    }
    assert_eq!(atlas.resident_tile_count(), point_count);
    let base_vram = atlas.base_allocated_vram_bytes();
    assert!(
        base_vram < 600 * MIB,
        "50k BC1 base atlas should sit around ~525 MiB, got {} MiB",
        base_vram / MIB
    );
    let mut mid_loader = MidTileLoader::new();
    mid_loader.reset_for_points(&points, None, &atlas, &mut tiers);

    let camera_entity = app
        .world_mut()
        .spawn((
            Transform::IDENTITY,
            FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.0025,
                velocity: Vec3::ZERO,
                velocity_response: 6.5,
            },
            Projection::Perspective(PerspectiveProjection::default()),
        ))
        .id();
    app.insert_resource(state)
        .insert_resource(atlas)
        .insert_resource(bridge)
        .insert_resource(mid_loader)
        .insert_resource(tiers)
        .insert_resource(BillboardControls::new(budget_mib, 0))
        .insert_resource(pause_menu)
        .insert_resource(BillboardMesh(Handle::default()))
        .insert_resource(BillboardWorldSize(REF_DISTANCE))
        .insert_resource(NavigationSettings::new(4.0, REF_DISTANCE))
        .insert_resource(ViewBounds::default())
        .insert_resource(encoding)
        .insert_resource(DecodeBudget::new(DEFAULT_CONCURRENCY))
        .insert_resource(PointCloud::default())
        .insert_resource(meshes)
        .insert_resource(images)
        .insert_resource(buffers)
        .insert_resource(base_mats)
        .init_resource::<Assets<StandardMaterial>>()
        .add_systems(Update, (receive_image_loads, receive_mid_tiles).chain());

    let focal_length_px = (1440.0 * 0.5) / (60.0f32.to_radians() * 0.5).tan();

    let mut decode_queue: BinaryHeap<PendingSimulatedDecode> = BinaryHeap::new();
    let mut motion_tracker = CameraMotionTracker::default();
    let mut seq = 0u64;
    let total_frames = (4.0 * SIM_FPS) as usize;
    let mut sched_us_total = 0.0f64;
    let mut peak_combined_bytes = 0usize;
    let mut peak_mid_tiled = 0usize;
    let mut peak_mid_vram = 0usize;

    for frame in 0..total_frames {
        let t = frame as f64 * SIM_DT;
        let (cam_t, cam_v) = camera_pose_at(
            CameraTrajectory::SlowCruise {
                speed_steps_per_s: 2.0,
            },
            t,
            min_p,
            max_p,
        );
        let motion_rate = motion_tracker.update(
            cam_t.translation,
            *cam_t.forward(),
            REF_DISTANCE,
            SIM_DT as f32,
        );
        {
            let mut entity = app.world_mut().entity_mut(camera_entity);
            *entity.get_mut::<Transform>().unwrap() = cam_t;
            entity.get_mut::<FlyCamera>().unwrap().velocity = cam_v;
        }
        while decode_queue.peek().is_some_and(|item| item.ready_at <= t) {
            let item = decode_queue.pop().unwrap();
            let world = app.world_mut();
            let (side, w, h, bytes) = simulated_decoded_surface(
                item.true_source_size,
                item.texture_limit,
                item.point.is_video,
                encoding.format,
            );
            world.resource_scope(|world, mut state: Mut<ImageLoadingState>| {
                world.resource_scope(|world, mut images: Mut<Assets<Image>>| {
                    world.resource_scope(|_, mut materials: Mut<Assets<StandardMaterial>>| {
                        state.push_simulated_completion(
                            SimulatedCompletion {
                                point: item.point,
                                texture_limit: item.texture_limit,
                                cancel: item.cancel,
                                decoded_side: side,
                                decoded_width: w,
                                decoded_height: h,
                                resident_bytes: bytes,
                            },
                            &mut images,
                            &mut materials,
                        );
                    });
                });
            });
        }
        {
            let world = app.world_mut();
            let demand = world
                .resource::<ImageLoadingState>()
                .pending_len()
                .saturating_add(world.resource::<MidTileLoader>().pending_demand())
                .min(DEFAULT_CONCURRENCY);
            let in_flight = world
                .resource::<ImageLoadingState>()
                .in_flight_count()
                .saturating_add(world.resource::<MidTileLoader>().in_flight_count());
            world
                .resource_mut::<DecodeBudget>()
                .update(demand, in_flight, SIM_DT as f32);
        }

        let sched_start = Instant::now();
        {
            let world = app.world_mut();
            let controls_copy = BillboardControls::new(budget_mib, 0);
            let mut pause_copy = PauseMenuState::default();
            pause_copy.resume();
            let nav_copy = NavigationSettings::new(4.0, REF_DISTANCE);
            let bounds_copy = ViewBounds::default();
            let cam_fly = FlyCamera {
                yaw: 0.0,
                pitch: 0.0,
                sensitivity: 0.0025,
                velocity: cam_v,
                velocity_response: 6.5,
            };
            let mut queue = bevy::ecs::world::CommandQueue::default();
            world.resource_scope(|world, mut state: Mut<ImageLoadingState>| {
                world.resource_scope(|world, mut atlas: Mut<BaseBillboardAtlas>| {
                    world.resource_scope(|world, mut mid_loader: Mut<MidTileLoader>| {
                        world.resource_scope(|world, mut tiers: Mut<BillboardTierStore>| {
                            world.resource_scope(|world, mut budget: Mut<DecodeBudget>| {
                                world.resource_scope(|world, mut images: Mut<Assets<Image>>| {
                                    world.resource_scope(
                                        |world, mut materials: Mut<Assets<StandardMaterial>>| {
                                            world.resource_scope(
                                                |world, mut cloud: Mut<PointCloud>| {
                                                    let mut commands =
                                                        Commands::new(&mut queue, world);
                                                    schedule_tiered_billboard_loads_with_dispatch_3tier(
                                                        &mut commands,
                                                        &mut state,
                                                        &controls_copy,
                                                        &pause_copy,
                                                        None,
                                                        &nav_copy,
                                                        &bounds_copy,
                                                        encoding,
                                                        &mut budget,
                                                        |_| None,
                                                        Some((&cam_t, &cam_fly)),
                                                        focal_length_px,
                                                        REF_DISTANCE,
                                                        None,
                                                        motion_rate,
                                                        true,
                                                        &mut images,
                                                        &mut materials,
                                                        &mut cloud,
                                                        Some(&mut atlas),
                                                        None,
                                                        Some(&mut mid_loader),
                                                        &mut tiers,
                                                        |state,
                                                         point,
                                                         texture_limit,
                                                         _,
                                                         victims,
                                                         _,
                                                         _mid_pb| {
                                                            let (_, true_size, decode_secs, _) =
                                                                meta_by_id[&point.image_id];
                                                            let cancel = state
                                                                .register_simulated_in_flight(
                                                                    point.clone(),
                                                                    texture_limit,
                                                                    victims,
                                                                );
                                                            seq += 1;
                                                            decode_queue.push(
                                                                PendingSimulatedDecode {
                                                                    ready_at: t + decode_secs,
                                                                    started_at: t,
                                                                    seq,
                                                                    point,
                                                                    texture_limit,
                                                                    cancel,
                                                                    true_source_size: true_size,
                                                                },
                                                            );
                                                        },
                                                        |_, _, _, _| false,
                                                        |loader, image_id, use_bc7, _, tiers| {
                                                            let (_, true_size, _, _) =
                                                                meta_by_id[&image_id];
                                                            let tile = EncodedMidTile {
                                                                source_size: true_size,
                                                                avg_rgba: [128, 128, 128, 255],
                                                                has_alpha: false,
                                                                bc7: use_bc7,
                                                                mips: vec![0u8; MID_TILE_BC7_BYTES],
                                                            };
                                                            loader.mock_dispatch_image_id(
                                                                image_id,
                                                                tiers,
                                                                Some(tile),
                                                                None,
                                                            )
                                                        },
                                                    );
                                                },
                                            );
                                        },
                                    );
                                });
                            });
                        });
                    });
                });
            });
            queue.apply(world);
        }
        sched_us_total += sched_start.elapsed().as_secs_f64() * 1.0e6;
        app.update();

        let state = app.world().resource::<ImageLoadingState>();
        let atlas = app.world().resource::<BaseBillboardAtlas>();
        let mid_loader = app.world().resource::<MidTileLoader>();
        let tiers = app.world().resource::<BillboardTierStore>();
        if frame % 40 == 0 || frame + 1 == total_frames {
            audit_state_consistency_full(tiers, state, atlas, None, Some(mid_loader), None, true);
        }
        peak_mid_tiled = peak_mid_tiled.max(atlas.mid_resident_tile_count());
        peak_mid_vram = peak_mid_vram.max(atlas.mid_allocated_vram_bytes());
        let combined = state.resident_bytes() + atlas.allocated_vram_bytes();
        peak_combined_bytes = peak_combined_bytes.max(combined);
    }

    let state = app.world().resource::<ImageLoadingState>();
    let atlas = app.world().resource::<BaseBillboardAtlas>();
    assert_eq!(atlas.resident_tile_count(), point_count);
    assert!(
        peak_mid_tiled > 20,
        "mid-field images should populate Tier-1 Mid during 50k cruise, got {peak_mid_tiled}"
    );
    assert!(
        state.loaded_len() > 20,
        "near images should promote to full-res Hero during 50k cruise, got {}",
        state.loaded_len()
    );
    assert!(
        peak_combined_bytes <= budget_bytes,
        "combined Base + Mid + Hero VRAM exceeded slider: {} > {}",
        peak_combined_bytes,
        budget_bytes
    );
    let mean_sched_us = sched_us_total / total_frames as f64;
    println!(
        "50k 3-tier cruise: base_tiles={} ({:.1} MiB), mid_tiles={} ({:.1} MiB), hero_loaded={}, peak_combined={:.1}/{:.1} MiB, mean_sched={mean_sched_us:.1} us/fr",
        atlas.resident_tile_count(),
        atlas.base_allocated_vram_bytes() as f64 / MIB as f64,
        peak_mid_tiled,
        peak_mid_vram as f64 / MIB as f64,
        state.loaded_len(),
        peak_combined_bytes as f64 / MIB as f64,
        budget_bytes as f64 / MIB as f64,
    );
}
