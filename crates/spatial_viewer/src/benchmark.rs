//! In-app catalog benchmark: "why is this catalog slow, on this machine?"
//!
//! The `tests/performance` harness answers that for synthetic fixtures, from
//! outside the process, against a scripted timeline. This module answers it
//! for the catalog the user actually has open, from the Debug pill, while
//! they fly through it — the case where the bottleneck depends on their real
//! image sizes, disk and GPU.
//!
//! It records three things per frame and reduces them at the end:
//!
//! * **Where main-thread time goes.** The [`FrameStageProbe`] stamps already
//!   bracket every scene system; the benchmark accumulates them per stage so
//!   the report ranks systems by total and worst-frame cost. This is the
//!   flamegraph-equivalent: attribution by stage rather than by call stack,
//!   which is the granularity the schedule actually has.
//! * **Where the pipeline is starved.** Decode workers busy, GPU upload bytes
//!   and queue depth, pending/loaded counts, and how often the loader could
//!   have used a worker but had none. Together these separate "the disk is
//!   the limit" from "the upload budget is the limit" from "we are not even
//!   asking for work".
//! * **Hardware utilization.** CPU and memory come from Bevy's
//!   `SystemInformationDiagnosticsPlugin`; GPU pass timings come from
//!   `RenderDiagnosticsPlugin` where the backend supports timestamp queries
//!   (Vulkan and DX12 — elsewhere those read as CPU-side pass time). Both are
//!   sampled through `DiagnosticsStore`, so nothing here polls the OS itself.
//!
//! The result is written next to the viewer's session state as JSON and
//! summarized in the Debug pill. Recording costs one resource write per
//! frame and allocates only when a run is active.

use std::{
    collections::HashMap,
    fs,
    path::PathBuf,
    time::{Duration, Instant},
};

use bevy::{
    diagnostic::{DiagnosticPath, DiagnosticsStore, SystemInformationDiagnosticsPlugin},
    ecs::system::SystemParam,
    prelude::*,
    render::renderer::RenderAdapterInfo,
    window::PrimaryWindow,
};
use serde_json::{json, Value};
use spatial_viewer_ui::{
    BenchmarkControls, BenchmarkPhase, BenchmarkReport, BenchmarkStageRow, BillboardCacheChurn,
    BillboardControls, BillboardStats, NavigationSettings,
};

use crate::{
    base_atlas::BaseBillboardAtlas,
    catalog_session::user_state_directory,
    decode_budget::{DecodeBudget, DecodeSlots},
    image_loading::ImageLoadingState,
    performance::FrameStageProbe,
    point_cloud::ViewBounds,
    run_environment::{build_json, DisplayProbe},
    ExplorerScene, FlyCamera,
};

/// Frames dropped from the front of a run. Starting a benchmark toggles UI,
/// and the first frames after that are dominated by the panel relayout rather
/// than by the catalog.
const BENCHMARK_WARMUP_FRAMES: usize = 30;
/// Slowest frames retained with their full stage breakdown.
const BENCHMARK_WORST_FRAMES: usize = 12;
/// Stages listed in the on-screen summary; the JSON report keeps all of them.
const BENCHMARK_SUMMARY_STAGES: usize = 5;
/// Bevy reports render-pass timings under this diagnostic prefix.
const RENDER_PASS_DIAGNOSTIC_PREFIX: &str = "render";

#[derive(Resource, Default)]
pub struct BenchmarkRun {
    active: Option<ActiveRun>,
}

/// Set by `--benchmark <seconds>`: start one run as soon as the catalog has
/// finished loading, then exit with the report path on stdout. Makes the same
/// measurement the Debug pill button makes scriptable.
#[derive(Resource)]
pub struct HeadlessBenchmark {
    duration: Duration,
    /// Set once the catalog has settled and the measured run has begun.
    /// Also gates the camera sweep, so the two stay in step.
    started: bool,
    quiet_frames: usize,
    missing_sidecar_frames: usize,
    /// When the wait for a quiet loader began, so it can be given up on.
    waiting_since: Option<Instant>,
    /// Whether the run began on the timeout rather than on a quiet loader,
    /// which the report has to disclose: those numbers include the tail of
    /// the initial fill.
    settled_before_start: bool,
    /// Which way along the sweep axis the camera is currently travelling;
    /// flipped each time it reaches the far side.
    sweep_direction: f32,
    /// When set via `VIEWER_BENCH_IMMEDIATE=1`, starts measuring immediately
    /// without waiting for initial catalog fill to settle.
    immediate_start: bool,
    /// Headless flight path (`VIEWER_BENCH_TRAJECTORY=cube_center` flies straight
    /// into the catalog center and orbits inside the dense core).
    trajectory: HeadlessTrajectory,
    /// Elapsed trajectory seconds for `cube_center` flight.
    trajectory_elapsed_s: f32,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum HeadlessTrajectory {
    #[default]
    AxisSweep,
    CubeCenter,
}

impl HeadlessTrajectory {
    fn from_env() -> Self {
        match std::env::var("VIEWER_BENCH_TRAJECTORY").ok().as_deref() {
            Some("cube_center") => Self::CubeCenter,
            _ => Self::AxisSweep,
        }
    }
}

fn benchmark_immediate_from_env() -> bool {
    matches!(
        std::env::var("VIEWER_BENCH_IMMEDIATE").ok().as_deref(),
        Some("1" | "true" | "TRUE" | "yes")
    )
}

impl HeadlessBenchmark {
    pub fn new(seconds: u64) -> Self {
        Self {
            duration: Duration::from_secs(seconds.max(1)),
            started: false,
            quiet_frames: 0,
            missing_sidecar_frames: 0,
            waiting_since: None,
            settled_before_start: true,
            sweep_direction: 1.0,
            immediate_start: benchmark_immediate_from_env(),
            trajectory: HeadlessTrajectory::from_env(),
            trajectory_elapsed_s: 0.0,
        }
    }
}

/// Consecutive frames with no decode in flight and nothing waiting to upload
/// before the headless run treats the catalog as settled. A single quiet
/// frame happens routinely between batches.
const HEADLESS_SETTLE_FRAMES: usize = 30;

/// Override for `HEADLESS_SETTLE_FRAMES`, for diagnosing a capture that fired
/// before pipelines finished compiling.
fn headless_settle_frames() -> usize {
    std::env::var("VIEWER_SETTLE_FRAMES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(HEADLESS_SETTLE_FRAMES)
}
/// How long to wait for that quiet loader before starting anyway.
///
/// A configuration whose decodes are expensive enough never goes quiet at
/// all — every worker stays busy indefinitely. Waiting forever there means
/// the one configuration most worth measuring is the one that produces no
/// measurement, which reads as a crash rather than as a result. Starting
/// late is a worse measurement; starting never is no measurement.
const HEADLESS_SETTLE_TIMEOUT: Duration = Duration::from_secs(90);
/// Fraction of the catalog's extent the headless sweep crosses per second.
/// Fast enough that loading, quality refresh and eviction all stay busy for
/// the whole run; slow enough that the camera does not outrun the loader so
/// far that it only ever measures an empty view.
const HEADLESS_SWEEP_EXTENTS_PER_SECOND: f32 = 0.25;

/// Flies the camera back and forth *through* the catalog for the duration of
/// a headless run.
///
/// A benchmark taken from a stationary camera measures rendering a resident
/// set and nothing else — exactly the case where the loader cannot be the
/// bottleneck. Equally, a sweep that simply flies along the camera's initial
/// heading leaves the catalog within seconds and then measures empty space,
/// which reads as a permanently starved loader. So the sweep tracks a target
/// on the far side of the catalog centre, turns around when it arrives, and
/// always keeps the camera pointed at where the images are.
pub fn sweep_camera_for_headless_benchmark(
    mut headless: ResMut<HeadlessBenchmark>,
    controls: Res<BenchmarkControls>,
    scene: Res<ExplorerScene>,
    time: Res<Time>,
    mut camera: Query<(&mut Transform, &mut FlyCamera)>,
) {
    if !headless.started || controls.phase != BenchmarkPhase::Recording {
        return;
    }
    let Ok((mut transform, mut fly_camera)) = camera.single_mut() else {
        return;
    };

    let centre = scene.bounds.center;
    let extent = scene.bounds.max_extent.max(1.0);
    let dt = time.delta_secs().clamp(0.0, 0.1);
    headless.trajectory_elapsed_s += dt;

    if headless.trajectory == HeadlessTrajectory::CubeCenter {
        // Phase 1: fly straight from the outer start position into the exact
        // middle of the catalog cube; Phase 2: smoothly orbit/pan inside the
        // dense center so surrounding billboards enter and leave close view.
        let to_center = centre - transform.translation;
        let dist_to_center = to_center.length();
        let core_radius = extent * 0.12;
        if dist_to_center > core_radius && headless.trajectory_elapsed_s < 4.5 {
            let heading = normalized_or_forward(to_center);
            transform.look_to(heading, Vec3::Y);
            let (yaw, pitch) = crate::yaw_pitch_from_rotation(transform.rotation);
            fly_camera.yaw = yaw;
            fly_camera.pitch = pitch;
            let speed = extent * 0.35;
            fly_camera.velocity = heading * speed;
            transform.translation += heading * (speed * dt).min(dist_to_center);
        } else {
            let angle = (headless.trajectory_elapsed_s * 0.65) % std::f32::consts::TAU;
            let orbit_offset = Vec3::new(
                angle.cos() * core_radius,
                (angle * 1.5).sin() * (core_radius * 0.35),
                angle.sin() * core_radius,
            );
            let target_pos = centre + orbit_offset;
            let step = target_pos - transform.translation;
            let step_len = step.length();
            let max_step = extent * 0.20 * dt;
            let next_pos = if step_len > max_step && max_step > 0.0 {
                transform.translation + step * (max_step / step_len)
            } else {
                target_pos
            };
            fly_camera.velocity = if dt > 1e-4 {
                (next_pos - transform.translation) / dt
            } else {
                Vec3::ZERO
            };
            transform.translation = next_pos;
            // Look outward/tangentially across the dense cube core so new
            // close billboards continuously sweep through the view frustum.
            let look_dir = Vec3::new(
                (angle + 0.9).cos(),
                (angle * 0.7).sin() * 0.25,
                (angle + 0.9).sin(),
            )
            .normalize_or(Vec3::NEG_Z);
            transform.look_to(look_dir, Vec3::Y);
            let (yaw, pitch) = crate::yaw_pitch_from_rotation(transform.rotation);
            fly_camera.yaw = yaw;
            fly_camera.pitch = pitch;
        }
        return;
    }

    // Traverse along the catalog's longest axis, from one side to the other
    // through the middle, so the camera spends the run inside the point
    // cloud rather than approaching it from outside.
    let axis = sweep_axis(scene.bounds.maximum - scene.bounds.minimum);
    let reach = extent * 0.5;
    let target = centre + axis * reach * headless.sweep_direction;
    let to_target = target - transform.translation;
    if to_target.length() <= extent * 0.05 {
        headless.sweep_direction = -headless.sweep_direction;
    }

    // Look along the direction of travel: billboard orientation, LOD and
    // scheduling all key off the view vector, so a sweep that flew sideways
    // would exercise none of them the way real navigation does.
    let heading = normalized_or_forward(to_target);
    transform.look_to(heading, Vec3::Y);
    let (yaw, pitch) = crate::yaw_pitch_from_rotation(transform.rotation);
    fly_camera.yaw = yaw;
    fly_camera.pitch = pitch;

    let speed = extent * HEADLESS_SWEEP_EXTENTS_PER_SECOND;
    // The loader reads the camera's velocity for its lookahead, so it must
    // reflect the sweep rather than stay at the zero the fly controls leave.
    fly_camera.velocity = heading * speed;
    transform.translation += heading * speed * time.delta_secs();
}

/// Unit vector along the longest axis of the catalog's bounding box.
fn sweep_axis(extent: Vec3) -> Vec3 {
    if extent.x >= extent.y && extent.x >= extent.z {
        Vec3::X
    } else if extent.y >= extent.z {
        Vec3::Y
    } else {
        Vec3::Z
    }
}

fn normalized_or_forward(vector: Vec3) -> Vec3 {
    vector.try_normalize().unwrap_or(Vec3::NEG_Z)
}

/// Captures the window once the catalog has settled, then exits.
///
/// Shares the benchmark's settle logic deliberately: "the loader has gone
/// quiet" is the same condition in both cases, and a screenshot taken before
/// it would show a half-filled scene.
#[allow(clippy::too_many_arguments)]
pub fn drive_headless_screenshot(
    mut commands: Commands,
    mut headless: ResMut<HeadlessScreenshot>,
    stats: Res<BillboardStats>,
    splat_active: Option<Res<crate::splat::SplatActive>>,
    splat_stats: Option<Res<crate::splat::SplatStats>>,
    mut camera: Query<(&mut Transform, &mut FlyCamera)>,
    mut exit: MessageWriter<AppExit>,
) {
    if headless.captured {
        // The capture is copied back asynchronously, so exiting too eagerly
        // races the readback and silently writes no file. Measured: 2 frames
        // is enough without DLSS and is NOT enough with it.
        headless.frames_since_capture += 1;
        if headless.frames_since_capture > 30 {
            exit.write(AppExit::Success);
        }
        return;
    }
    let waiting_since = *headless.waiting_since.get_or_insert_with(Instant::now);
    let (anything_loaded, loader_quiet) =
        settle_progress(&stats, splat_active.as_deref(), splat_stats.as_deref());
    if no_usable_sidecars(splat_active.as_deref(), splat_stats.as_deref()) {
        headless.missing_sidecar_frames += 1;
        if headless.missing_sidecar_frames >= headless_settle_frames() {
            eprintln!(
                "screenshot aborted: no usable .splat sidecars found for this catalog \
                 ({} missing/unreadable); run splat_encode over the catalog first",
                splat_stats
                    .as_deref()
                    .map(|s| s.images_without_sidecars)
                    .unwrap_or(0)
            );
            exit.write(AppExit::error());
            return;
        }
    } else {
        headless.missing_sidecar_frames = 0;
    }
    if !anything_loaded && waiting_since.elapsed() >= HEADLESS_SETTLE_TIMEOUT {
        eprintln!(
            "screenshot aborted: no catalog images loaded within {}s",
            HEADLESS_SETTLE_TIMEOUT.as_secs()
        );
        exit.write(AppExit::error());
        return;
    }
    headless.quiet_frames = if loader_quiet {
        headless.quiet_frames + 1
    } else {
        0
    };
    let settled = headless.quiet_frames >= headless_settle_frames();
    let gave_up = anything_loaded && waiting_since.elapsed() >= HEADLESS_SETTLE_TIMEOUT;
    if !(settled || gave_up) && headless.frames_swept == 0 {
        return;
    }
    // Sweep only AFTER the scene settles, so the pose at capture is the start
    // pose plus exactly `frames` steps -- independent of how long loading took.
    if let Some(sweep) = headless.sweep {
        if headless.frames_swept < sweep.frames {
            if let Ok((mut transform, mut fly_camera)) = camera.single_mut() {
                sweep.step(&mut transform, &mut fly_camera);
            }
            headless.frames_swept += 1;
            return;
        }
        // Then stand still, so a capture can show the same pose settled --
        // the reference a mid-motion capture of that pose is judged against.
        if headless.frames_held < headless.hold_frames {
            headless.frames_held += 1;
            return;
        }
    }
    let path = headless.path.clone();
    println!("screenshot: {}", path.display());
    commands
        .spawn(bevy::render::view::screenshot::Screenshot::primary_window())
        .observe(bevy::render::view::screenshot::save_to_disk(path));
    headless.captured = true;
}

/// Marker for a `--screenshot` run.
#[derive(Resource)]
pub struct HeadlessScreenshot {
    path: std::path::PathBuf,
    captured: bool,
    frames_since_capture: usize,
    quiet_frames: usize,
    missing_sidecar_frames: usize,
    waiting_since: Option<Instant>,
    /// Camera motion to apply between settling and capturing, if any.
    sweep: Option<ScreenshotSweep>,
    frames_swept: u32,
    /// Stationary frames between the end of the sweep and the capture, from
    /// `VIEWER_SWEEP_HOLD_FRAMES` (default 0: capture mid-motion).
    hold_frames: u32,
    frames_held: u32,
}

impl HeadlessScreenshot {
    pub fn new(path: std::path::PathBuf) -> Self {
        Self {
            path,
            captured: false,
            frames_since_capture: 0,
            quiet_frames: 0,
            missing_sidecar_frames: 0,
            waiting_since: None,
            sweep: ScreenshotSweep::from_env(),
            frames_swept: 0,
            hold_frames: std::env::var("VIEWER_SWEEP_HOLD_FRAMES")
                .ok()
                .map(|value| {
                    value
                        .parse()
                        .expect("VIEWER_SWEEP_HOLD_FRAMES must be a frame count")
                })
                .unwrap_or(0),
            frames_held: 0,
        }
    }
}

/// Moves the camera a fixed amount per frame before a `--screenshot` capture,
/// putting deterministic frame-to-frame motion into the captured frame so
/// temporal upscaling / motion vectors can be compared at identical poses.
///
/// Controlled via `VIEWER_SWEEP_SCREENSHOT=yaw:<degrees>` or `strafe:<units>`,
/// `VIEWER_SWEEP_FRAMES` (default 60), and `VIEWER_SWEEP_HOLD_FRAMES` (default 0).
#[derive(Clone, Copy, Debug, PartialEq)]
struct ScreenshotSweep {
    motion: SweepMotion,
    frames: u32,
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum SweepMotion {
    /// Radians of yaw per frame.
    Yaw(f32),
    /// World units along the camera's right vector per frame.
    Strafe(f32),
}

/// Frames of motion before the capture when `VIEWER_SWEEP_FRAMES` is unset.
const DEFAULT_SWEEP_FRAMES: u32 = 60;

impl ScreenshotSweep {
    fn from_env() -> Option<Self> {
        let spec = std::env::var("VIEWER_SWEEP_SCREENSHOT").ok()?;
        let frames = std::env::var("VIEWER_SWEEP_FRAMES")
            .ok()
            .map(|value| {
                value
                    .parse()
                    .expect("VIEWER_SWEEP_FRAMES must be a frame count")
            })
            .unwrap_or(DEFAULT_SWEEP_FRAMES);
        Some(Self::parse(&spec, frames).unwrap_or_else(|| {
            panic!("VIEWER_SWEEP_SCREENSHOT must be yaw:<degrees> or strafe:<units>, got {spec}")
        }))
    }

    fn parse(spec: &str, frames: u32) -> Option<Self> {
        let (kind, amount) = spec.split_once(':')?;
        let amount: f32 = amount.parse().ok()?;
        let motion = match kind {
            "yaw" => SweepMotion::Yaw(amount.to_radians()),
            "strafe" => SweepMotion::Strafe(amount),
            _ => return None,
        };
        Some(Self { motion, frames })
    }

    fn step(&self, transform: &mut Transform, fly_camera: &mut FlyCamera) {
        match self.motion {
            SweepMotion::Yaw(radians) => {
                fly_camera.yaw += radians;
                transform.rotation = crate::fly_camera_rotation(fly_camera.yaw, fly_camera.pitch);
            }
            SweepMotion::Strafe(units) => {
                let right = transform.rotation * Vec3::X;
                transform.translation += right * units;
            }
        }
    }
}

fn settle_progress(
    stats: &BillboardStats,
    splat_active: Option<&crate::splat::SplatActive>,
    splat_stats: Option<&crate::splat::SplatStats>,
) -> (bool, bool) {
    if splat_active.is_some_and(|active| active.0) {
        if let Some(splat) = splat_stats {
            return (
                splat.resident_images > 0,
                splat.resident_images > 0 && splat.loads_in_flight == 0,
            );
        }
    }
    let has_rendered = crate::performance::has_billboard_texture(stats);
    (
        has_rendered,
        has_rendered
            && stats.in_flight == 0
            && stats.upload_queue == 0
            && stats.base_in_flight == 0
            && !stats.base_busy
            && stats.mid_in_flight == 0
            && !stats.mid_busy,
    )
}

fn no_usable_sidecars(
    splat_active: Option<&crate::splat::SplatActive>,
    splat_stats: Option<&crate::splat::SplatStats>,
) -> bool {
    splat_active.is_some_and(|active| active.0)
        && splat_stats.is_some_and(|splat| {
            splat.resident_images == 0
                && splat.loads_in_flight == 0
                && splat.eligible_images > 0
                && splat.images_without_sidecars >= splat.eligible_images
        })
}

/// Starts the `--benchmark` run once the catalog has actually settled, and
/// exits when its report is ready. Waiting for a quiet loader keeps the
/// measurement about steady-state behaviour rather than about the initial
/// fill, which is dominated by catalog streaming.
pub fn drive_headless_benchmark(
    mut headless: ResMut<HeadlessBenchmark>,
    mut controls: ResMut<BenchmarkControls>,
    stats: Res<BillboardStats>,
    scene: Res<ExplorerScene>,
    splat_active: Option<Res<crate::splat::SplatActive>>,
    splat_stats: Option<Res<crate::splat::SplatStats>>,
    mut exit: MessageWriter<AppExit>,
) {
    if !headless.started {
        if headless.immediate_start {
            if !scene.image_points.is_empty() {
                headless.settled_before_start = false;
                controls.request_start_for(headless.duration);
                headless.started = true;
            }
            return;
        }
        // `pending` never reaches zero on a real catalog: points behind the
        // camera stay deferred in the pending index by design. A quiet
        // loader — nothing decoding, nothing waiting to upload — is the
        // observable that actually means "the initial fill is done".
        // Measuring from here means the run reflects steady-state flight
        // rather than the one-off initial fill.
        let waiting_since = *headless.waiting_since.get_or_insert_with(Instant::now);
        let (anything_loaded, loader_quiet) =
            settle_progress(&stats, splat_active.as_deref(), splat_stats.as_deref());
        if no_usable_sidecars(splat_active.as_deref(), splat_stats.as_deref()) {
            headless.missing_sidecar_frames += 1;
            if headless.missing_sidecar_frames >= headless_settle_frames() {
                eprintln!(
                    "benchmark aborted: no usable .splat sidecars found for this catalog \
                     ({} missing/unreadable); run splat_encode over the catalog first",
                    splat_stats
                        .as_deref()
                        .map(|s| s.images_without_sidecars)
                        .unwrap_or(0)
                );
                exit.write(AppExit::error());
                return;
            }
        } else {
            headless.missing_sidecar_frames = 0;
        }
        if !anything_loaded && waiting_since.elapsed() >= HEADLESS_SETTLE_TIMEOUT {
            eprintln!(
                "benchmark aborted: no catalog images loaded within {}s",
                HEADLESS_SETTLE_TIMEOUT.as_secs()
            );
            exit.write(AppExit::error());
            return;
        }
        headless.quiet_frames = if loader_quiet {
            headless.quiet_frames + 1
        } else {
            0
        };
        let settled = headless.quiet_frames >= headless_settle_frames();
        let gave_up = anything_loaded && waiting_since.elapsed() >= HEADLESS_SETTLE_TIMEOUT;
        if settled || gave_up {
            if gave_up && !settled {
                headless.settled_before_start = false;
                eprintln!(
                    "benchmark: loader still busy after {}s; measuring anyway",
                    HEADLESS_SETTLE_TIMEOUT.as_secs()
                );
            }
            controls.request_start_for(headless.duration);
            headless.started = true;
        }
        return;
    }
    if controls.phase != BenchmarkPhase::Complete {
        return;
    }
    if let Some(report) = controls.report.as_ref() {
        if !headless.settled_before_start {
            println!(
                "note: loader had not settled after {}s, so these numbers include the initial fill",
                HEADLESS_SETTLE_TIMEOUT.as_secs()
            );
        }
        println!("{}", report.summary);
        match &report.report_path {
            Ok(path) => println!("benchmark report: {}", path.display()),
            Err(error) => eprintln!("benchmark report not written: {error}"),
        }
    }
    exit.write(AppExit::Success);
}

struct ActiveRun {
    started: Instant,
    duration: Duration,
    warmup_frames: usize,
    frames_seen: usize,
    /// Per-stage totals and worst observed frame, keyed by stage name.
    stages: HashMap<&'static str, StageAccumulator>,
    frame_times_ms: Vec<f64>,
    worst_frames: Vec<WorstFrame>,
    pipeline: PipelineAccumulator,
    hardware: HardwareAccumulator,
    latency: LatencyTracker,
}

/// Tracks wall-clock time from a billboard entering the camera view until it
/// becomes textured at Base quality (`>= 8 px` in view) and at Hero quality
/// (`>= 120 px` close view). Only active while a benchmark runs.
///
/// Uses flat dense slot arrays (zero per-point hash lookups) sampled at ~30 Hz
/// so tracking overhead stays negligible even on 50k+ catalogs, and clears
/// pending `first_seen` timestamps if a point leaves view before filling so
/// off-screen intervals are never counted as load latency.
#[derive(Default)]
struct LatencyTracker {
    last_sample_ms: f64,
    base_first_seen_ms: Vec<f64>,
    base_ever_seen: Vec<u8>,
    base_filled: Vec<u8>,
    base_latencies_ms: Vec<f64>,
    mid_first_seen_ms: Vec<f64>,
    mid_ever_seen: Vec<u8>,
    mid_filled: Vec<u8>,
    mid_latencies_ms: Vec<f64>,
    hero_first_seen_ms: Vec<f64>,
    hero_ever_seen: Vec<u8>,
    hero_filled: Vec<u8>,
    hero_latencies_ms: Vec<f64>,
}

impl LatencyTracker {
    fn sync_len(&mut self, len: usize) {
        let cur = self.base_first_seen_ms.len();
        if cur == len {
            return;
        }
        if len > cur {
            // Preserve existing slot tracking when points stream in.
            self.base_first_seen_ms.resize(len, f64::NAN);
            self.base_ever_seen.resize(len, 0);
            self.base_filled.resize(len, 0);
            self.mid_first_seen_ms.resize(len, f64::NAN);
            self.mid_ever_seen.resize(len, 0);
            self.mid_filled.resize(len, 0);
            self.hero_first_seen_ms.resize(len, f64::NAN);
            self.hero_ever_seen.resize(len, 0);
            self.hero_filled.resize(len, 0);
        } else {
            self.base_first_seen_ms.clear();
            self.base_first_seen_ms.resize(len, f64::NAN);
            self.base_ever_seen.clear();
            self.base_ever_seen.resize(len, 0);
            self.base_filled.clear();
            self.base_filled.resize(len, 0);
            self.base_latencies_ms.clear();
            self.mid_first_seen_ms.clear();
            self.mid_first_seen_ms.resize(len, f64::NAN);
            self.mid_ever_seen.clear();
            self.mid_ever_seen.resize(len, 0);
            self.mid_filled.clear();
            self.mid_filled.resize(len, 0);
            self.mid_latencies_ms.clear();
            self.hero_first_seen_ms.clear();
            self.hero_first_seen_ms.resize(len, f64::NAN);
            self.hero_ever_seen.clear();
            self.hero_ever_seen.resize(len, 0);
            self.hero_filled.clear();
            self.hero_filled.resize(len, 0);
            self.hero_latencies_ms.clear();
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn sample(
        &mut self,
        elapsed_ms: f64,
        force: bool,
        scene: &ExplorerScene,
        loading: Option<&ImageLoadingState>,
        base_atlas: Option<&BaseBillboardAtlas>,
        camera: Option<&Transform>,
        focal_length_px: f32,
        bounds: Option<&ViewBounds>,
    ) {
        if !force && elapsed_ms - self.last_sample_ms < 32.0 {
            return;
        }
        let Some(cam) = camera else {
            return;
        };
        let Some(loading) = loading else {
            return;
        };
        self.last_sample_ms = elapsed_ms;
        self.sync_len(scene.image_points.len());
        let cam_pos = cam.translation;
        let cam_fwd = cam.rotation.mul_vec3(Vec3::NEG_Z);
        let world_size = scene.billboard_world_size.max(0.1);
        let focal = if focal_length_px > 0.0 {
            focal_length_px
        } else {
            1000.0
        };
        for (idx, point) in scene.image_points.iter().enumerate() {
            if !point.is_decodable() {
                continue;
            }
            let in_bounds =
                !bounds.is_some_and(|b| b.is_beyond(cam_pos, point.position, point.scale));
            let spx = if in_bounds {
                let to_pt = point.position - cam_pos;
                let dist = to_pt.length().max(1e-3);
                let cam_cos = to_pt.dot(cam_fwd) / dist;
                if cam_cos >= 0.45 {
                    (world_size * point.scale.max(0.0) * focal) / dist
                } else {
                    0.0
                }
            } else {
                0.0
            };

            if spx < 8.0 {
                // Point left view before filling: clear active timer so off-screen
                // time is never charged to load latency if it re-enters view later.
                if self.base_filled[idx] == 0 {
                    self.base_first_seen_ms[idx] = f64::NAN;
                }
                if self.mid_filled[idx] == 0 {
                    self.mid_first_seen_ms[idx] = f64::NAN;
                }
                if self.hero_filled[idx] == 0 {
                    self.hero_first_seen_ms[idx] = f64::NAN;
                }
                continue;
            }

            let id = point.image_id;
            let has_hero = loading.is_loaded(id);
            let has_mid = has_hero || base_atlas.is_some_and(|a| a.has_mid_tile(id));
            let has_base = has_hero || base_atlas.is_some_and(|a| a.has_any_tile(id));
            if self.base_filled[idx] == 0 {
                self.base_ever_seen[idx] = 1;
                if !self.base_first_seen_ms[idx].is_finite() {
                    self.base_first_seen_ms[idx] = elapsed_ms;
                }
                if has_base {
                    self.base_filled[idx] = 1;
                    self.base_latencies_ms
                        .push((elapsed_ms - self.base_first_seen_ms[idx]).max(0.0));
                }
            }
            if spx >= 96.0 {
                if self.mid_filled[idx] == 0 {
                    self.mid_ever_seen[idx] = 1;
                    if !self.mid_first_seen_ms[idx].is_finite() {
                        self.mid_first_seen_ms[idx] = elapsed_ms;
                    }
                    if has_mid {
                        self.mid_filled[idx] = 1;
                        self.mid_latencies_ms
                            .push((elapsed_ms - self.mid_first_seen_ms[idx]).max(0.0));
                    }
                }
            } else if self.mid_filled[idx] == 0 {
                self.mid_first_seen_ms[idx] = f64::NAN;
            }
            if spx >= 120.0 {
                if self.hero_filled[idx] == 0 {
                    self.hero_ever_seen[idx] = 1;
                    if !self.hero_first_seen_ms[idx].is_finite() {
                        self.hero_first_seen_ms[idx] = elapsed_ms;
                    }
                    if has_hero {
                        self.hero_filled[idx] = 1;
                        self.hero_latencies_ms
                            .push((elapsed_ms - self.hero_first_seen_ms[idx]).max(0.0));
                    }
                }
            } else if self.hero_filled[idx] == 0 {
                self.hero_first_seen_ms[idx] = f64::NAN;
            }
        }
    }

    fn base_seen_count(&self) -> usize {
        self.base_ever_seen.iter().filter(|&&v| v != 0).count()
    }

    fn base_filled_count(&self) -> usize {
        self.base_filled.iter().filter(|&&v| v != 0).count()
    }

    fn mid_seen_count(&self) -> usize {
        self.mid_ever_seen.iter().filter(|&&v| v != 0).count()
    }

    fn mid_filled_count(&self) -> usize {
        self.mid_filled.iter().filter(|&&v| v != 0).count()
    }

    fn hero_seen_count(&self) -> usize {
        self.hero_ever_seen.iter().filter(|&&v| v != 0).count()
    }

    fn hero_filled_count(&self) -> usize {
        self.hero_filled.iter().filter(|&&v| v != 0).count()
    }

    fn summary_json(seen: usize, filled: usize, latencies: &[f64]) -> Value {
        let mut sorted = latencies.to_vec();
        sorted.sort_by(f64::total_cmp);
        json!({
            "seen": seen,
            "filled": filled,
            "filled_fraction": fraction(filled, seen),
            "median_ms": percentile(&sorted, 0.50),
            "p95_ms": percentile(&sorted, 0.95),
            "p99_ms": percentile(&sorted, 0.99),
            "max_ms": sorted.last().copied().unwrap_or(0.0),
        })
    }
}

#[derive(Default, Clone, Copy)]
struct StageAccumulator {
    total_ms: f64,
    worst_ms: f64,
    samples: usize,
}

/// Loader/upload counters, accumulated so the report can say which stage of
/// the pipeline ran out of capacity first.
#[derive(Default)]
struct PipelineAccumulator {
    decode_worker_frames: usize,
    decode_worker_busy_frames: usize,
    /// Frames where every decode slot was taken and more loads were waiting,
    /// and frames where the scheduler could not say.
    decode_limited_frames: usize,
    decode_limit_unknown_frames: usize,
    /// Decode slots in the last frame the scheduler ran.
    decode_slots: Option<usize>,
    /// Frames where work was pending but no decode was in flight — the
    /// loader wanted to progress and could not.
    starved_frames: usize,
    uploaded_textures: usize,
    uploaded_bytes: usize,
    upload_queue_total: usize,
    /// Frames with nothing decoding and nothing schedulable: the catalog is
    /// fully resident for this view and the loader has no work to do.
    idle_frames: usize,
    peak_upload_queue: usize,
    peak_in_flight: usize,
    peak_loaded: usize,
    peak_base_tiled: usize,
    peak_base_vram_bytes: usize,
    peak_mid_tiled: usize,
    peak_mid_vram_bytes: usize,
    peak_pending: usize,
    /// Peak VRAM the resident textures reached over the run.
    peak_texture_bytes: usize,
    orientation_updated: usize,
    /// Frames on which at least one billboard was close enough and in front
    /// of the camera to be oriented — i.e. frames where something was
    /// actually in view.
    frames_with_visible_billboards: usize,
    /// Summed per frame: points in view, and how many of those had a
    /// texture. Their ratio is the coverage the user actually perceives
    /// while flying, which residency counts cannot express — they include
    /// every texture in memory, most of it behind the camera.
    visible_billboard_samples: u64,
    visible_textured_samples: u64,
    visible_mid_samples: u64,
    visible_hero_samples: u64,
    perceptual_quality_sum: f64,
    perceptual_quality_frames: usize,
    outside_update_ms_sum: f64,
    outside_update_ms_worst: f64,
    /// Splat-renderer counters. Recorded only while Gaussian splats are active.
    splat_frames: u64,
    splat_visible_samples: u64,
    splat_active_gaussians: u64,
    peak_resident_splats: usize,
    peak_resident_gaussians: u32,
    splat_gaussian_capacity: u32,
    splat_images_without_sidecars: usize,
    /// Final reading of the loader's cumulative tile-encode split. Cumulative
    /// since the catalog loaded, so the run's total is the last value seen
    /// rather than a sum over frames.
    encode_opaque_surfaces: usize,
    encode_mixed_surfaces: usize,
    encode_opaque_texels: u64,
    encode_mixed_texels: u64,
    encode_opaque_nanos: u64,
    encode_mixed_nanos: u64,
    /// The loader's cumulative churn counters at the first sampled frame and
    /// at the latest one. Their difference is the run's churn; the counters
    /// themselves also include the initial fill and earlier navigation.
    cache_churn_at_start: Option<BillboardCacheChurn>,
    cache_churn_latest: BillboardCacheChurn,
}

impl PipelineAccumulator {
    /// Counts one frame of loading activity. `slots` is what the scheduler
    /// reported, or `None` if it did not run.
    fn record_loading(&mut self, stats: &BillboardStats, slots: Option<DecodeSlots>) {
        self.decode_worker_frames += 1;
        if stats.in_flight > 0 || stats.base_in_flight > 0 || stats.mid_in_flight > 0 {
            self.decode_worker_busy_frames += 1;
        } else if stats.schedulable_pending > 0 {
            // Only *schedulable* pending counts as a stall. Deferred points
            // (behind the camera) sit in `pending` forever at a fixed pose, and
            // counting them made every idle catalog look starved.
            self.starved_frames += 1;
        } else {
            self.idle_frames += 1;
        }
        self.decode_slots = slots.map(|slots| slots.capacity).or(self.decode_slots);
        match slots.and_then(DecodeSlots::limits_loading) {
            Some(true) => self.decode_limited_frames += 1,
            Some(false) => {}
            None => self.decode_limit_unknown_frames += 1,
        }
    }

    fn cache_churn(&self) -> BillboardCacheChurn {
        self.cache_churn_latest
            .since(self.cache_churn_at_start.unwrap_or(self.cache_churn_latest))
    }
}

#[derive(Default)]
struct HardwareAccumulator {
    cpu_samples: Vec<f64>,
    memory_samples: Vec<f64>,
    /// Render pass name to accumulated GPU (or CPU-fallback) milliseconds.
    render_passes: HashMap<String, (f64, usize)>,
    /// Timestamp of the newest measurement already recorded, per diagnostic.
    ///
    /// These diagnostics refresh on their own cadence (CPU sampling is
    /// throttled to sysinfo's minimum interval, GPU timestamps arrive with
    /// the render world), which is far slower than the frame rate. Reading
    /// the latest value every frame would re-record one measurement hundreds
    /// of times and turn the summary into "whatever was current longest".
    last_sample_times: HashMap<String, Instant>,
}

impl HardwareAccumulator {
    /// Returns a diagnostic's value only when it is one this accumulator has
    /// not already counted.
    fn take_new_measurement(
        &mut self,
        diagnostics: &DiagnosticsStore,
        path: &DiagnosticPath,
    ) -> Option<f64> {
        let measurement = diagnostics.get_measurement(path)?;
        let seen = self.last_sample_times.get(path.as_str());
        if seen.is_some_and(|last| *last >= measurement.time) {
            return None;
        }
        self.last_sample_times
            .insert(path.as_str().to_owned(), measurement.time);
        Some(measurement.value)
    }
}

struct WorstFrame {
    frame_ms: f64,
    outside_update_ms: f64,
    elapsed_seconds: f64,
    loaded: usize,
    base_tiled: usize,
    in_flight: usize,
    base_in_flight: usize,
    pending: usize,
    upload_queue: usize,
    uploaded_bytes: usize,
    stages: Vec<(&'static str, f64)>,
}

impl BenchmarkRun {
    fn start(&mut self, duration: Duration, immediate: bool) {
        self.active = Some(ActiveRun {
            started: Instant::now(),
            duration,
            warmup_frames: if immediate {
                2
            } else {
                BENCHMARK_WARMUP_FRAMES
            },
            frames_seen: 0,
            stages: HashMap::new(),
            frame_times_ms: Vec::with_capacity(4096),
            worst_frames: Vec::with_capacity(BENCHMARK_WORST_FRAMES + 1),
            pipeline: PipelineAccumulator::default(),
            hardware: HardwareAccumulator::default(),
            latency: LatencyTracker::default(),
        });
    }
}

#[derive(SystemParam)]
pub struct BenchmarkSceneContext<'w, 's> {
    loading: Option<Res<'w, ImageLoadingState>>,
    base_atlas: Option<Res<'w, BaseBillboardAtlas>>,
    decode_budget: Option<Res<'w, DecodeBudget>>,
    view_bounds: Option<Res<'w, ViewBounds>>,
    headless: Option<Res<'w, HeadlessBenchmark>>,
    windows: Query<'w, 's, &'static Window, With<PrimaryWindow>>,
    camera_proj: Query<'w, 's, &'static Projection, With<FlyCamera>>,
    display: DisplayProbe<'w, 's>,
}

impl BenchmarkSceneContext<'_, '_> {
    fn focal_length_px(&self) -> f32 {
        let viewport_h = self
            .windows
            .single()
            .map_or(0.0, |w| w.resolution.physical_height() as f32);
        match self.camera_proj.single().ok() {
            Some(Projection::Perspective(p)) if viewport_h > 0.0 && p.fov > 0.0 => {
                (viewport_h * 0.5) / (p.fov * 0.5).tan().max(1e-4)
            }
            Some(Projection::Orthographic(o)) if viewport_h > 0.0 && o.area.height() > 0.0 => {
                viewport_h / o.area.height()
            }
            _ => 0.0,
        }
    }
}

/// Drives an active benchmark: samples this frame, and finishes the run when
/// its duration elapses. Does nothing at all while no run is active.
#[allow(clippy::too_many_arguments)]
pub fn run_benchmark(
    mut run: ResMut<BenchmarkRun>,
    mut controls: ResMut<BenchmarkControls>,
    probe: Res<FrameStageProbe>,
    time: Res<Time<Real>>,
    diagnostics: Res<DiagnosticsStore>,
    stats: Res<BillboardStats>,
    splat_active: Option<Res<crate::splat::SplatActive>>,
    splat_stats: Option<Res<crate::splat::SplatStats>>,
    billboard_controls: Res<BillboardControls>,
    navigation: Res<NavigationSettings>,
    scene: Res<ExplorerScene>,
    adapter: Option<Res<RenderAdapterInfo>>,
    camera: Query<&Transform, With<FlyCamera>>,
    ctx: BenchmarkSceneContext,
) {
    if let Some(requested) = controls.take_start_request() {
        let immediate = ctx.headless.as_deref().is_some_and(|h| h.immediate_start);
        run.start(requested, immediate);
        controls.phase = BenchmarkPhase::Recording;
    }
    let Some(active) = run.active.as_mut() else {
        return;
    };

    let slots = ctx.decode_budget.as_deref().and_then(|budget| budget.slots);
    sample_frame(active, &probe, &time, &diagnostics, &stats, slots);
    let elapsed = active.started.elapsed();
    let finishing = elapsed >= active.duration;
    if active.frames_seen > active.warmup_frames {
        active.latency.sample(
            elapsed.as_secs_f64() * 1_000.0,
            finishing || active.frames_seen == active.warmup_frames + 1,
            &scene,
            ctx.loading.as_deref(),
            ctx.base_atlas.as_deref(),
            camera.single().ok(),
            ctx.focal_length_px(),
            ctx.view_bounds.as_deref(),
        );
    }
    if active.frames_seen > active.warmup_frames && splat_active.is_some_and(|active| active.0) {
        if let Some(splat_stats) = splat_stats.as_deref() {
            sample_splats(&mut active.pipeline, splat_stats);
        }
    }

    controls.progress = (elapsed.as_secs_f32() / active.duration.as_secs_f32()).clamp(0.0, 1.0);
    if !finishing {
        return;
    }

    let active = run.active.take().expect("run was active above");
    let report = finish_run(
        active,
        &scene,
        &billboard_controls,
        &navigation,
        adapter.as_deref(),
        camera.single().ok(),
        ctx.display.to_json(),
    );
    controls.phase = BenchmarkPhase::Complete;
    controls.progress = 1.0;
    controls.report = Some(report);
}

fn sample_frame(
    active: &mut ActiveRun,
    probe: &FrameStageProbe,
    time: &Time<Real>,
    diagnostics: &DiagnosticsStore,
    stats: &BillboardStats,
    slots: Option<DecodeSlots>,
) {
    active.frames_seen += 1;
    // Hardware diagnostics refresh on their own cadence and are cheap to
    // read, so they are sampled even during warmup.
    sample_hardware(&mut active.hardware, diagnostics);
    if active.frames_seen <= active.warmup_frames {
        return;
    }

    let frame_ms = time.delta_secs_f64().max(0.0) * 1_000.0;
    active.frame_times_ms.push(frame_ms);

    let stages = probe.frame_stage_durations_ms();
    let mut stage_sum_ms = 0.0;
    for (stage, stage_ms) in &stages {
        stage_sum_ms += *stage_ms;
        let entry = active.stages.entry(stage).or_default();
        entry.total_ms += stage_ms;
        entry.worst_ms = entry.worst_ms.max(*stage_ms);
        entry.samples += 1;
    }
    let outside_update_ms = (frame_ms - stage_sum_ms).max(0.0);

    let pipeline = &mut active.pipeline;
    pipeline.record_loading(stats, slots);
    pipeline.uploaded_textures += stats.uploaded_textures;
    pipeline.uploaded_bytes += stats.uploaded_bytes;
    pipeline.upload_queue_total += stats.upload_queue;
    pipeline.peak_upload_queue = pipeline.peak_upload_queue.max(stats.upload_queue);
    pipeline.peak_in_flight = pipeline.peak_in_flight.max(
        stats
            .in_flight
            .saturating_add(stats.base_in_flight)
            .saturating_add(stats.mid_in_flight),
    );
    pipeline.peak_loaded = pipeline.peak_loaded.max(stats.loaded);
    pipeline.peak_base_tiled = pipeline.peak_base_tiled.max(stats.base_tiled);
    pipeline.peak_base_vram_bytes = pipeline.peak_base_vram_bytes.max(stats.base_vram_bytes);
    pipeline.peak_mid_tiled = pipeline.peak_mid_tiled.max(stats.mid_tiled);
    pipeline.peak_mid_vram_bytes = pipeline.peak_mid_vram_bytes.max(stats.mid_vram_bytes);
    pipeline.peak_pending = pipeline.peak_pending.max(stats.pending);
    pipeline.peak_texture_bytes = pipeline.peak_texture_bytes.max(stats.texture_bytes_used);
    // Counters are cumulative since the catalog loaded, so the run's totals
    // are the final reading rather than a sum over frames.
    pipeline.orientation_updated += stats.orientation_updated;
    if stats.orientation_updated > 0 || stats.visible_textured > 0 {
        pipeline.frames_with_visible_billboards += 1;
    }
    pipeline.visible_billboard_samples += stats.visible_billboards as u64;
    pipeline.visible_textured_samples += stats.visible_textured as u64;
    pipeline.visible_mid_samples += stats.visible_mid as u64;
    pipeline.visible_hero_samples += stats.visible_hero as u64;
    if stats.visible_billboards > 0 {
        pipeline.perceptual_quality_sum += f64::from(stats.perceptual_quality);
        pipeline.perceptual_quality_frames += 1;
    }
    pipeline.outside_update_ms_sum += outside_update_ms;
    pipeline.outside_update_ms_worst = pipeline.outside_update_ms_worst.max(outside_update_ms);
    pipeline.encode_opaque_surfaces = stats.encode_opaque_surfaces;
    pipeline.encode_mixed_surfaces = stats.encode_mixed_surfaces;
    pipeline.encode_opaque_texels = stats.encode_opaque_texels;
    pipeline.encode_mixed_texels = stats.encode_mixed_texels;
    pipeline.encode_opaque_nanos = stats.encode_opaque_nanos;
    pipeline.encode_mixed_nanos = stats.encode_mixed_nanos;
    pipeline
        .cache_churn_at_start
        .get_or_insert(stats.cache_churn);
    pipeline.cache_churn_latest = stats.cache_churn;

    record_worst_frame(
        &mut active.worst_frames,
        WorstFrame {
            frame_ms,
            outside_update_ms,
            elapsed_seconds: active.started.elapsed().as_secs_f64(),
            loaded: stats.loaded,
            base_tiled: stats.base_tiled,
            in_flight: stats.in_flight,
            base_in_flight: stats.base_in_flight,
            pending: stats.pending,
            upload_queue: stats.upload_queue,
            uploaded_bytes: stats.uploaded_bytes,
            stages,
        },
    );
}

fn sample_hardware(hardware: &mut HardwareAccumulator, diagnostics: &DiagnosticsStore) {
    if let Some(cpu) = hardware.take_new_measurement(
        diagnostics,
        &SystemInformationDiagnosticsPlugin::PROCESS_CPU_USAGE,
    ) {
        hardware.cpu_samples.push(cpu);
    }
    if let Some(memory) = hardware.take_new_measurement(
        diagnostics,
        &SystemInformationDiagnosticsPlugin::PROCESS_MEM_USAGE,
    ) {
        hardware.memory_samples.push(memory);
    }
    // Render-pass timings arrive as one diagnostic per pass. Their names are
    // backend- and feature-dependent, so they are discovered rather than
    // enumerated; on backends without timestamp queries these carry CPU-side
    // pass time instead, which the report labels accordingly.
    let render_pass_paths = diagnostics
        .iter()
        .map(|diagnostic| diagnostic.path().clone())
        .filter(|path| path.as_str().starts_with(RENDER_PASS_DIAGNOSTIC_PREFIX))
        .collect::<Vec<_>>();
    for path in render_pass_paths {
        let Some(value) = hardware.take_new_measurement(diagnostics, &path) else {
            continue;
        };
        let entry = hardware
            .render_passes
            .entry(path.as_str().to_owned())
            .or_insert((0.0, 0));
        entry.0 += value;
        entry.1 += 1;
    }
}

fn record_worst_frame(worst: &mut Vec<WorstFrame>, frame: WorstFrame) {
    let position = worst
        .iter()
        .position(|existing| existing.frame_ms < frame.frame_ms)
        .unwrap_or(worst.len());
    if position >= BENCHMARK_WORST_FRAMES {
        return;
    }
    worst.insert(position, frame);
    worst.truncate(BENCHMARK_WORST_FRAMES);
}

fn finish_run(
    active: ActiveRun,
    scene: &ExplorerScene,
    controls: &BillboardControls,
    navigation: &NavigationSettings,
    adapter: Option<&RenderAdapterInfo>,
    camera: Option<&Transform>,
    display: Value,
) -> BenchmarkReport {
    let mut frame_times = active.frame_times_ms.clone();
    frame_times.sort_by(f64::total_cmp);
    let frames = frame_times.len();
    let median = percentile(&frame_times, 0.50);
    let p95 = percentile(&frame_times, 0.95);
    let p99 = percentile(&frame_times, 0.99);
    let p99_9 = percentile(&frame_times, 0.999);
    let max_ms = frame_times.last().copied().unwrap_or(0.0);
    let frames_over_16_7ms = frame_times.iter().filter(|&&ms| ms > 16.7).count();
    let frames_over_33_3ms = frame_times.iter().filter(|&&ms| ms > 33.3).count();
    let frames_over_50ms = frame_times.iter().filter(|&&ms| ms > 50.0).count();
    let mean = if frames == 0 {
        0.0
    } else {
        frame_times.iter().sum::<f64>() / frames as f64
    };
    let fps = if mean > 0.0 { 1_000.0 / mean } else { 0.0 };

    let mut stages = active
        .stages
        .iter()
        .map(|(stage, accumulator)| BenchmarkStageRow {
            stage: (*stage).to_owned(),
            mean_ms: if accumulator.samples == 0 {
                0.0
            } else {
                accumulator.total_ms / accumulator.samples as f64
            },
            worst_ms: accumulator.worst_ms,
            share: if mean > 0.0 && accumulator.samples > 0 {
                (accumulator.total_ms / accumulator.samples as f64) / mean
            } else {
                0.0
            },
        })
        .collect::<Vec<_>>();
    stages.sort_by(|left, right| right.mean_ms.total_cmp(&left.mean_ms));

    let pipeline = &active.pipeline;
    let sampled_frames = pipeline.decode_worker_frames.max(1);
    let bottleneck = diagnose_bottleneck(&stages, pipeline, sampled_frames, controls);
    let visible_quality = visible_coverage_fraction(pipeline);
    let mean_visible = pipeline.visible_billboard_samples as f64 / sampled_frames as f64;
    let encoded_surfaces = pipeline.encode_opaque_surfaces + pipeline.encode_mixed_surfaces;
    let encode_line = if encoded_surfaces == 0 {
        String::new()
    } else {
        format!(
            "
         surfaces: {:.0}% opaque of {encoded_surfaces}, {:.1}s encoding",
            fraction(pipeline.encode_opaque_surfaces, encoded_surfaces) * 100.0,
            (pipeline.encode_opaque_nanos + pipeline.encode_mixed_nanos) as f64 / 1.0e9,
        )
    };
    let cache_churn = pipeline.cache_churn();
    let churn_line = if cache_churn.evictions() == 0 && cache_churn.discarded_decodes == 0 {
        String::new()
    } else {
        format!(
            "
         cache: {} evictions, {} reloads, {} decodes discarded",
            cache_churn.evictions(),
            cache_churn.reloads,
            cache_churn.discarded_decodes,
        )
    };
    let coverage_line = if pipeline.splat_frames > 0 {
        let frames = pipeline.splat_frames.max(1) as f64;
        format!(
            "         {} of {:.0} in-view splat images resident, {:.1}M gaussians/frame",
            pipeline.peak_resident_splats,
            pipeline.splat_visible_samples as f64 / frames,
            pipeline.splat_active_gaussians as f64 / frames / 1.0e6,
        )
    } else {
        format!(
            "         {:.0}% of {mean_visible:.0} in-view points textured{encode_line}{churn_line}",
            visible_quality * 100.0
        )
    };
    let summary = format!(
        "{fps:.0} fps  p95 {p95:.1} ms  p99 {p99:.1} ms  p99.9 {p99_9:.1} ms  max {max_ms:.1} ms\n\n{coverage_line}\n\n         {bottleneck}"
    );

    let mut json = json!({
        "schema": "spatial_viewer.benchmark/1",
        "catalog": {
            "projected_points": scene.projection.points.len(),
            "cube_size": scene.billboard_world_size,
            "texture_budget_mib": controls.texture_budget_mib,
            "max_texture_side": controls.max_texture_side,
            "reference_distance": navigation.reference_distance,
            "camera": camera.map(|transform| json!({
                "position": transform.translation.to_array(),
            })),
        },
        "hardware": {
            "gpu": adapter.map(|info| json!({
                "name": info.name,
                "backend": format!("{:?}", info.backend),
                "device_type": format!("{:?}", info.device_type),
                "driver": info.driver_info,
            })),
            "cpu_usage_percent": summarize(&active.hardware.cpu_samples),
            // Bevy's system CPU diagnostic reports 0 on some platforms
            // (observed on Windows 11 with sysinfo 0.32). Say so in the
            // report rather than presenting a flat zero as a measurement.
            "cpu_usage_available": active.hardware.cpu_samples.iter().any(|value| *value > 0.0),
            "memory_usage_percent": summarize(&active.hardware.memory_samples),
            "render_passes_ms": render_pass_json(&active.hardware),
        },
        "frames": {
            "sampled": frames,
            "warmup_skipped": active.warmup_frames.min(active.frames_seen),
            "fps": fps,
            "mean_ms": mean,
            "median_ms": median,
            "p95_ms": p95,
            "p99_ms": p99,
            "p99_9_ms": p99_9,
            "max_ms": max_ms,
            "frames_over_16_7ms": frames_over_16_7ms,
            "frames_over_33_3ms": frames_over_33_3ms,
            "frames_over_50ms": frames_over_50ms,
            "mean_outside_update_ms": pipeline.outside_update_ms_sum / sampled_frames as f64,
            "worst_outside_update_ms": pipeline.outside_update_ms_worst,
        },
        "stages_ms": stages.iter().map(|row| json!({
            "stage": row.stage,
            "mean_ms": row.mean_ms,
            "worst_ms": row.worst_ms,
            "share_of_frame": row.share,
        })).collect::<Vec<_>>(),
        "pipeline": {
            "decode_busy_fraction": pipeline.decode_worker_busy_frames as f64 / sampled_frames as f64,
            "decode_slots": pipeline.decode_slots,
            "decode_limited_fraction": pipeline.decode_limited_frames as f64 / sampled_frames as f64,
            "decode_limit_unknown_fraction":
                pipeline.decode_limit_unknown_frames as f64 / sampled_frames as f64,
            "starved_fraction": pipeline.starved_frames as f64 / sampled_frames as f64,
            "idle_fraction": pipeline.idle_frames as f64 / sampled_frames as f64,
            "frames_with_visible_billboards_fraction":
                pipeline.frames_with_visible_billboards as f64 / sampled_frames as f64,
            "uploaded_textures": pipeline.uploaded_textures,
            "uploaded_mib": pipeline.uploaded_bytes as f64 / (1024.0 * 1024.0),
            "upload_mib_per_second": upload_rate_mib(pipeline, active.duration),
            "mean_upload_queue": pipeline.upload_queue_total as f64 / sampled_frames as f64,
            "peak_upload_queue": pipeline.peak_upload_queue,
            "peak_in_flight": pipeline.peak_in_flight,
            "peak_loaded": pipeline.peak_loaded,
            "peak_base_tiled": pipeline.peak_base_tiled,
            "peak_base_vram_mib": pipeline.peak_base_vram_bytes as f64 / (1024.0 * 1024.0),
            "peak_mid_tiled": pipeline.peak_mid_tiled,
            "peak_mid_vram_mib": pipeline.peak_mid_vram_bytes as f64 / (1024.0 * 1024.0),
            "peak_pending": pipeline.peak_pending,
            "peak_texture_mib": pipeline.peak_texture_bytes as f64 / (1024.0 * 1024.0),
            "visible_textured_fraction": visible_coverage_fraction(pipeline),
            "visible_mid_fraction": if pipeline.visible_billboard_samples > 0 {
                pipeline.visible_mid_samples as f64 / pipeline.visible_billboard_samples as f64
            } else {
                0.0
            },
            "visible_hero_fraction": if pipeline.visible_billboard_samples > 0 {
                pipeline.visible_hero_samples as f64 / pipeline.visible_billboard_samples as f64
            } else {
                0.0
            },
            "mean_perceptual_quality": if pipeline.perceptual_quality_frames > 0 {
                pipeline.perceptual_quality_sum / pipeline.perceptual_quality_frames as f64
            } else {
                0.0
            },
            "time_to_base_ms": LatencyTracker::summary_json(
                active.latency.base_seen_count(),
                active.latency.base_filled_count(),
                &active.latency.base_latencies_ms,
            ),
            "time_to_mid_ms": LatencyTracker::summary_json(
                active.latency.mid_seen_count(),
                active.latency.mid_filled_count(),
                &active.latency.mid_latencies_ms,
            ),
            "time_to_hero_ms": LatencyTracker::summary_json(
                active.latency.hero_seen_count(),
                active.latency.hero_filled_count(),
                &active.latency.hero_latencies_ms,
            ),
            "mean_visible_billboards": pipeline.visible_billboard_samples as f64
                / pipeline.decode_worker_frames.max(1) as f64,
            "orientation_updates": pipeline.orientation_updated,
            "cache_churn": {
                "evicted_for_arrivals": cache_churn.evicted_for_arrivals,
                "evicted_over_budget": cache_churn.evicted_over_budget,
                "discarded_decodes": cache_churn.discarded_decodes,
                "reloads": cache_churn.reloads,
                "reloads_into_free_room": cache_churn.reloads_into_free_room,
            },
        },
        "surface_encoding": surface_encoding_json(pipeline),
        "splat": splat_json(pipeline),
        "worst_frames": active.worst_frames.iter().map(|frame| json!({
            "frame_ms": frame.frame_ms,
            "outside_update_ms": frame.outside_update_ms,
            "elapsed_seconds": frame.elapsed_seconds,
            "loaded": frame.loaded,
            "base_tiled": frame.base_tiled,
            "in_flight": frame.in_flight,
            "base_in_flight": frame.base_in_flight,
            "pending": frame.pending,
            "upload_queue": frame.upload_queue,
            "uploaded_bytes": frame.uploaded_bytes,
            "stage_ms": frame.stages.iter()
                .map(|(stage, ms)| (stage.to_string(), json!(ms)))
                .collect::<serde_json::Map<_, _>>(),
        })).collect::<Vec<_>>(),
        "bottleneck": bottleneck,
    });

    json["build"] = build_json();
    json["display"] = display;

    let report_path = write_report(&json);
    BenchmarkReport {
        summary,
        bottleneck,
        stages: stages.into_iter().take(BENCHMARK_SUMMARY_STAGES).collect(),
        fps: fps as f32,
        p95_ms: p95 as f32,
        p99_ms: p99 as f32,
        sampled_frames: frames,
        decode_busy_fraction: (pipeline.decode_worker_busy_frames as f64 / sampled_frames as f64)
            as f32,
        starved_fraction: (pipeline.starved_frames as f64 / sampled_frames as f64) as f32,
        upload_mib_per_second: upload_rate_mib(pipeline, active.duration) as f32,
        report_path,
    }
}

/// Names the first limit the run actually hit, in the order the pipeline
/// would hit them. This is a heuristic summary of the numbers below it in the
/// report, not a substitute for reading them.
fn diagnose_bottleneck(
    stages: &[BenchmarkStageRow],
    pipeline: &PipelineAccumulator,
    sampled_frames: usize,
    controls: &BillboardControls,
) -> &'static str {
    if pipeline.splat_frames > 0 {
        return diagnose_splat_bottleneck(pipeline, stages);
    }
    let starved = pipeline.starved_frames as f64 / sampled_frames as f64;
    let busy = pipeline.decode_worker_busy_frames as f64 / sampled_frames as f64;
    let idle = pipeline.idle_frames as f64 / sampled_frames as f64;
    let visible = pipeline.frames_with_visible_billboards as f64 / sampled_frames as f64;
    let mean_queue = pipeline.upload_queue_total as f64 / sampled_frames as f64;
    // A camera that is not looking at anything produces a plausible-looking
    // report in which every loader number is an artefact: nothing is near
    // enough to schedule, so the loader reads as permanently starved. Say the
    // run is invalid rather than diagnose the pipeline from an empty view.
    if visible < 0.25 {
        return "INVALID: the camera saw almost no billboards; re-run pointing into the catalog";
    }
    // Nothing to load means nothing here can be the limit; frame time is
    // whatever rendering the resident set costs.
    if idle >= 0.9 {
        return "none: the catalog was fully resident, so this measures render cost only";
    }
    // A persistently deep upload queue means decodes are finishing faster
    // than the per-frame GPU upload budget drains them.
    if mean_queue >= 4.0 {
        return "GPU upload budget: decoded tiles are queueing faster than they upload";
    }
    if starved >= 0.25 {
        return "scheduler: work was pending with no decode running";
    }
    let limited = pipeline.decode_limited_frames as f64 / sampled_frames as f64;
    let limit_unknown = pipeline.decode_limit_unknown_frames as f64 / sampled_frames as f64;
    if limited >= 0.9 {
        return "decode workers: saturated, raise --image-concurrency or lower texture size";
    }
    if busy >= 0.9 && limited + limit_unknown >= 0.9 {
        return "decode workers: busy, but this run cannot say whether they were the limit";
    }
    if pipeline.peak_texture_bytes >= controls.texture_budget_bytes() {
        return "VRAM budget: the resident set is full, so loads evict each other";
    }
    if let Some(dominant) = stages.first() {
        if dominant.share >= 0.30 {
            return "main thread: one update stage dominates the frame";
        }
    }
    "GPU or present: frame time is not explained by loading or update work"
}

/// How alpha classification split this run's encode work.
///
/// The opaque BC7 preset is ~5x faster than the alpha-aware one. That is not
/// visible in a throughput number when a later stage is the binding
/// constraint, so the split and the time each group actually cost are
/// reported directly.
fn surface_encoding_json(pipeline: &PipelineAccumulator) -> serde_json::Value {
    let opaque_surfaces = pipeline.encode_opaque_surfaces;
    let mixed_surfaces = pipeline.encode_mixed_surfaces;
    let encoded_surfaces = opaque_surfaces + mixed_surfaces;
    let opaque_ms = pipeline.encode_opaque_nanos as f64 / 1.0e6;
    let mixed_ms = pipeline.encode_mixed_nanos as f64 / 1.0e6;
    let opaque_texels = pipeline.encode_opaque_texels;
    let mixed_texels = pipeline.encode_mixed_texels;
    let total_texels = opaque_texels + mixed_texels;

    // Per-megatexel rates make the two presets directly comparable even
    // though they encoded different images at different sizes.
    let rate = |ms: f64, texels: u64| {
        if texels == 0 {
            None
        } else {
            Some(ms / (texels as f64 / 1.0e6))
        }
    };
    let opaque_rate = rate(opaque_ms, opaque_texels);
    let mixed_rate = rate(mixed_ms, mixed_texels);

    json!({
        "opaque_surfaces": opaque_surfaces,
        "mixed_surfaces": mixed_surfaces,
        "opaque_surface_fraction": fraction(opaque_surfaces, encoded_surfaces),
        "opaque_encode_ms": opaque_ms,
        "mixed_encode_ms": mixed_ms,
        "opaque_ms_per_megatexel": opaque_rate,
        "mixed_ms_per_megatexel": mixed_rate,
        // How much faster the opaque preset ran, measured rather than assumed.
        "opaque_speedup": match (opaque_rate, mixed_rate) {
            (Some(opaque), Some(mixed)) if opaque > 0.0 => Some(mixed / opaque),
            _ => None,
        },
        // What the same texels would have cost with everything encoded
        // alpha-aware — the pipeline before the per-surface preset.
        "estimated_encode_ms_without_policy": mixed_rate
            .map(|rate| rate * (total_texels as f64 / 1.0e6)),
        "actual_encode_ms": opaque_ms + mixed_ms,
    })
}

fn fraction(part: usize, whole: usize) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 / whole as f64
    }
}

/// Fraction of in-view point-frames that had a texture. This is the
/// perceptual measure: 1.0 means the user never looked at a hole.
fn visible_coverage_fraction(pipeline: &PipelineAccumulator) -> f64 {
    if pipeline.visible_billboard_samples == 0 {
        return 0.0;
    }
    pipeline.visible_textured_samples as f64 / pipeline.visible_billboard_samples as f64
}

/// The splat renderer's own verdict.
fn diagnose_splat_bottleneck(
    pipeline: &PipelineAccumulator,
    stages: &[BenchmarkStageRow],
) -> &'static str {
    let mean_visible = pipeline.splat_visible_samples as f64 / pipeline.splat_frames.max(1) as f64;
    if pipeline.splat_images_without_sidecars > 0 && pipeline.peak_resident_splats == 0 {
        return "no sidecars: run splat_encode over this catalog first";
    }
    if mean_visible < 1.0 {
        return "INVALID: no splat images were in view; re-run pointing into the catalog";
    }
    if pipeline.peak_resident_gaussians >= pipeline.splat_gaussian_capacity {
        return "gaussian budget: the buffer is full, so images evict each other";
    }
    if let Some(dominant) = stages.first() {
        if dominant.share >= 0.30 {
            return "main-thread stage: see the stage breakdown below";
        }
    }
    "GPU: frame time is the splat passes themselves"
}

/// Records one frame of splat-renderer counters.
fn sample_splats(pipeline: &mut PipelineAccumulator, stats: &crate::splat::SplatStats) {
    pipeline.splat_frames += 1;
    pipeline.splat_visible_samples += stats.visible_billboards as u64;
    pipeline.splat_active_gaussians += stats.active_gaussians;
    pipeline.peak_resident_splats = pipeline.peak_resident_splats.max(stats.resident_images);
    pipeline.peak_resident_gaussians = pipeline
        .peak_resident_gaussians
        .max(stats.resident_gaussians);
    pipeline.splat_gaussian_capacity = stats.gaussian_capacity;
    pipeline.splat_images_without_sidecars = stats.images_without_sidecars;
}

fn splat_json(pipeline: &PipelineAccumulator) -> Value {
    if pipeline.splat_frames == 0 {
        return Value::Null;
    }
    let frames = pipeline.splat_frames as f64;
    json!({
        "frames": pipeline.splat_frames,
        "peak_resident_images": pipeline.peak_resident_splats,
        "mean_visible_billboards": pipeline.splat_visible_samples as f64 / frames,
        "mean_active_gaussians": pipeline.splat_active_gaussians as f64 / frames,
        "peak_resident_gaussians": pipeline.peak_resident_gaussians,
        "gaussian_capacity": pipeline.splat_gaussian_capacity,
        "images_without_sidecars": pipeline.splat_images_without_sidecars,
    })
}

fn upload_rate_mib(pipeline: &PipelineAccumulator, duration: Duration) -> f64 {
    let seconds = duration.as_secs_f64().max(f64::EPSILON);
    pipeline.uploaded_bytes as f64 / (1024.0 * 1024.0) / seconds
}

fn render_pass_json(hardware: &HardwareAccumulator) -> Value {
    hardware
        .render_passes
        .iter()
        .map(|(pass, (total, samples))| {
            (
                pass.clone(),
                json!(if *samples == 0 {
                    0.0
                } else {
                    total / *samples as f64
                }),
            )
        })
        .collect::<serde_json::Map<_, _>>()
        .into()
}

fn summarize(samples: &[f64]) -> Value {
    if samples.is_empty() {
        return Value::Null;
    }
    let mut sorted = samples.to_vec();
    sorted.sort_by(f64::total_cmp);
    json!({
        "mean": samples.iter().sum::<f64>() / samples.len() as f64,
        "median": percentile(&sorted, 0.50),
        "peak": sorted.last().copied().unwrap_or(0.0),
        "samples": samples.len(),
    })
}

/// Linear-interpolated percentile of an already-sorted slice.
fn percentile(sorted: &[f64], quantile: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let position = quantile.clamp(0.0, 1.0) * (sorted.len() - 1) as f64;
    let lower = position.floor() as usize;
    let upper = position.ceil() as usize;
    let fraction = position - lower as f64;
    sorted[lower] + (sorted[upper] - sorted[lower]) * fraction
}

/// Writes the full report beside the viewer's other per-user state. Returns
/// the path, or a message explaining why nothing was written — a failed write
/// must not discard the on-screen summary the run just produced.
fn write_report(report: &Value) -> Result<PathBuf, String> {
    let Some(directory) = user_state_directory() else {
        return Err("no per-user state directory available".to_owned());
    };
    let directory = directory.join("benchmarks");
    fs::create_dir_all(&directory).map_err(|error| error.to_string())?;
    let path = directory.join(format!("benchmark-{}.json", report_timestamp()));
    let contents = serde_json::to_string_pretty(report).map_err(|error| error.to_string())?;
    fs::write(&path, contents).map_err(|error| error.to_string())?;
    Ok(path)
}

/// Seconds since the Unix epoch, as a filename-safe run identifier. A
/// wall-clock date would need a calendar dependency the viewer does not
/// otherwise carry, and ordering is all the filename has to convey.
fn report_timestamp() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|since| since.as_secs())
        .unwrap_or(0)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stage(stage: &str, mean_ms: f64, share: f64) -> BenchmarkStageRow {
        BenchmarkStageRow {
            stage: stage.to_owned(),
            mean_ms,
            worst_ms: mean_ms * 3.0,
            share,
        }
    }

    fn pipeline(busy: usize, starved: usize, queue_total: usize) -> PipelineAccumulator {
        PipelineAccumulator {
            decode_worker_frames: 100,
            decode_worker_busy_frames: busy,
            starved_frames: starved,
            upload_queue_total: queue_total,
            // Every diagnosis below assumes a camera that was actually
            // looking at the catalog; the empty-view case has its own test.
            frames_with_visible_billboards: 100,
            ..Default::default()
        }
    }

    #[test]
    fn percentiles_interpolate_between_samples() {
        let sorted = [10.0, 20.0, 30.0, 40.0];

        assert_eq!(percentile(&sorted, 0.0), 10.0);
        assert_eq!(percentile(&sorted, 1.0), 40.0);
        assert_eq!(percentile(&sorted, 0.5), 25.0);
        assert_eq!(percentile(&[], 0.5), 0.0);
        assert_eq!(percentile(&[7.0], 0.9), 7.0);
    }

    #[test]
    fn a_run_that_saw_no_billboards_is_reported_as_invalid() {
        let controls = BillboardControls::new(2048, 1024);
        // The exact shape of the first broken sweep: workers idle, work
        // "pending", and nothing whatsoever on screen.
        let blind = PipelineAccumulator {
            decode_worker_frames: 100,
            starved_frames: 88,
            frames_with_visible_billboards: 0,
            ..Default::default()
        };

        assert_eq!(
            diagnose_bottleneck(&[], &blind, 100, &controls),
            "INVALID: the camera saw almost no billboards; re-run pointing into the catalog",
            "an empty view must not be diagnosed as a starved scheduler"
        );
    }

    #[test]
    fn sweep_axis_follows_the_catalog_s_longest_dimension() {
        assert_eq!(sweep_axis(Vec3::new(10.0, 2.0, 3.0)), Vec3::X);
        assert_eq!(sweep_axis(Vec3::new(1.0, 9.0, 3.0)), Vec3::Y);
        assert_eq!(sweep_axis(Vec3::new(1.0, 2.0, 8.0)), Vec3::Z);
        // A degenerate (zero-extent) catalog still yields a unit axis rather
        // than a zero vector the sweep could not travel along.
        assert_eq!(sweep_axis(Vec3::ZERO), Vec3::X);
    }

    #[test]
    fn a_deep_upload_queue_is_reported_before_worker_saturation() {
        let controls = BillboardControls::new(2048, 1024);
        // Workers are saturated too, but the queue behind them is the
        // limit that is actually holding frames back.
        let accumulator = pipeline(95, 0, 800);

        assert_eq!(
            diagnose_bottleneck(&[], &accumulator, 100, &controls),
            "GPU upload budget: decoded tiles are queueing faster than they upload"
        );
    }

    #[test]
    fn idle_workers_with_pending_work_are_reported_as_a_scheduler_stall() {
        let controls = BillboardControls::new(2048, 1024);

        assert_eq!(
            diagnose_bottleneck(&[], &pipeline(10, 40, 0), 100, &controls),
            "scheduler: work was pending with no decode running"
        );
    }

    /// 100 frames, with a load in flight in 95 of them and the same decode
    /// slots each time.
    fn loading_run(slots: Option<DecodeSlots>) -> PipelineAccumulator {
        let mut accumulator = pipeline(0, 0, 0);
        accumulator.decode_worker_frames = 0;
        for frame in 0..100 {
            let in_flight = if frame < 95 {
                slots.map_or(1, |slots| slots.used)
            } else {
                0
            };
            let stats = BillboardStats {
                in_flight,
                ..Default::default()
            };
            accumulator.record_loading(&stats, slots.filter(|_| frame < 95));
        }
        assert_eq!(accumulator.decode_worker_busy_frames, 95);
        accumulator
    }

    #[test]
    fn one_load_in_eight_slots_is_not_a_decode_limit() {
        let controls = BillboardControls::new(2048, 1024);
        let slots = DecodeSlots {
            capacity: 8,
            used: 1,
            waiting: Some(0),
        };

        assert_eq!(
            diagnose_bottleneck(&[], &loading_run(Some(slots)), 100, &controls),
            "GPU or present: frame time is not explained by loading or update work"
        );
    }

    #[test]
    fn full_slots_with_loads_waiting_are_reported_when_nothing_upstream_is_stalled() {
        let controls = BillboardControls::new(2048, 1024);
        let slots = DecodeSlots {
            capacity: 8,
            used: 8,
            waiting: Some(3),
        };

        assert_eq!(
            diagnose_bottleneck(&[], &loading_run(Some(slots)), 100, &controls),
            "decode workers: saturated, raise --image-concurrency or lower texture size"
        );
    }

    #[test]
    fn busy_workers_of_unknown_capacity_get_no_advice_to_add_more() {
        let controls = BillboardControls::new(2048, 1024);
        let unsure = DecodeSlots {
            capacity: 8,
            used: 8,
            waiting: None,
        };

        for slots in [None, Some(unsure)] {
            assert_eq!(
                diagnose_bottleneck(&[], &loading_run(slots), 100, &controls),
                "decode workers: busy, but this run cannot say whether they were the limit"
            );
        }
    }

    #[test]
    fn a_dominant_update_stage_is_named_once_the_pipeline_is_healthy() {
        let controls = BillboardControls::new(2048, 1024);
        let stages = [
            stage("schedule_image_loads", 6.0, 0.45),
            stage("ui", 1.0, 0.1),
        ];

        assert_eq!(
            diagnose_bottleneck(&stages, &pipeline(10, 0, 0), 100, &controls),
            "main thread: one update stage dominates the frame"
        );
    }

    #[test]
    fn an_unexplained_frame_time_falls_through_to_gpu_or_present() {
        let controls = BillboardControls::new(2048, 1024);
        let stages = [stage("schedule_image_loads", 0.4, 0.05)];

        assert_eq!(
            diagnose_bottleneck(&stages, &pipeline(10, 0, 0), 100, &controls),
            "GPU or present: frame time is not explained by loading or update work"
        );
    }

    #[test]
    fn worst_frames_are_kept_slowest_first_and_bounded() {
        let mut worst = Vec::new();
        for index in 0..(BENCHMARK_WORST_FRAMES * 2) {
            record_worst_frame(
                &mut worst,
                WorstFrame {
                    frame_ms: index as f64,
                    outside_update_ms: 0.0,
                    elapsed_seconds: 0.0,
                    loaded: 0,
                    base_tiled: 0,
                    in_flight: 0,
                    base_in_flight: 0,
                    pending: 0,
                    upload_queue: 0,
                    uploaded_bytes: 0,
                    stages: Vec::new(),
                },
            );
        }

        assert_eq!(worst.len(), BENCHMARK_WORST_FRAMES);
        assert!(worst
            .windows(2)
            .all(|pair| pair[0].frame_ms >= pair[1].frame_ms));
        assert_eq!(
            worst[0].frame_ms,
            (BENCHMARK_WORST_FRAMES * 2 - 1) as f64,
            "the slowest frame seen must be kept"
        );
    }

    #[test]
    fn summarize_reports_nothing_when_a_diagnostic_never_arrived() {
        assert_eq!(summarize(&[]), Value::Null);
        let summary = summarize(&[10.0, 20.0, 30.0]);
        assert_eq!(summary["peak"], json!(30.0));
        assert_eq!(summary["median"], json!(20.0));
        assert_eq!(summary["samples"], json!(3));
    }

    #[test]
    fn screenshot_sweep_parses_yaw_and_strafe_specs() {
        assert_eq!(
            ScreenshotSweep::parse("yaw:0.5", 45),
            Some(ScreenshotSweep {
                motion: SweepMotion::Yaw(0.5_f32.to_radians()),
                frames: 45,
            })
        );
        assert_eq!(
            ScreenshotSweep::parse("strafe:-0.2", 30),
            Some(ScreenshotSweep {
                motion: SweepMotion::Strafe(-0.2),
                frames: 30,
            })
        );
        assert_eq!(ScreenshotSweep::parse("roll:1.0", 10), None);
    }

    #[test]
    fn settle_progress_tracks_whichever_renderer_is_active() {
        let billboards = BillboardStats {
            loaded: 5,
            in_flight: 0,
            upload_queue: 0,
            ..Default::default()
        };
        let splats = crate::splat::SplatStats {
            resident_images: 0,
            loads_in_flight: 2,
            ..Default::default()
        };
        assert_eq!(
            settle_progress(
                &billboards,
                Some(&crate::splat::SplatActive(false)),
                Some(&splats),
            ),
            (true, true)
        );
        assert_eq!(
            settle_progress(
                &billboards,
                Some(&crate::splat::SplatActive(true)),
                Some(&splats),
            ),
            (false, false)
        );
        assert!(!no_usable_sidecars(
            Some(&crate::splat::SplatActive(true)),
            Some(&splats),
        ));
        let partial_missing = crate::splat::SplatStats {
            resident_images: 0,
            loads_in_flight: 0,
            eligible_images: 50,
            images_without_sidecars: 24,
            ..Default::default()
        };
        assert!(
            !no_usable_sidecars(
                Some(&crate::splat::SplatActive(true)),
                Some(&partial_missing),
            ),
            "must not abort while untried eligible sidecars still await scheduling"
        );
        let all_missing = crate::splat::SplatStats {
            resident_images: 0,
            loads_in_flight: 0,
            eligible_images: 12,
            images_without_sidecars: 12,
            ..Default::default()
        };
        assert!(no_usable_sidecars(
            Some(&crate::splat::SplatActive(true)),
            Some(&all_missing),
        ));
        assert!(!no_usable_sidecars(
            Some(&crate::splat::SplatActive(false)),
            Some(&all_missing),
        ));
    }

    #[test]
    fn settle_progress_counts_mid_textures_and_waits_for_mid_work() {
        let mut stats = BillboardStats {
            mid_tiled: 1,
            ..Default::default()
        };
        assert_eq!(settle_progress(&stats, None, None), (true, true));
        stats.mid_in_flight = 1;
        assert_eq!(settle_progress(&stats, None, None), (true, false));
        stats.mid_in_flight = 0;
        stats.mid_busy = true;
        stats.loaded = 1;
        assert_eq!(settle_progress(&stats, None, None), (true, false));
    }

    #[test]
    fn settle_progress_waits_for_base_tile_work_before_settling() {
        let mid_fill = BillboardStats {
            base_tiled: 1,
            base_in_flight: 4,
            base_busy: true,
            ..Default::default()
        };
        assert_eq!(settle_progress(&mid_fill, None, None), (true, false));

        let hydrating = BillboardStats {
            base_tiled: 1,
            base_in_flight: 0,
            base_busy: true,
            ..Default::default()
        };
        assert_eq!(settle_progress(&hydrating, None, None), (true, false));

        let quiet = BillboardStats {
            base_tiled: 1,
            base_in_flight: 0,
            base_busy: false,
            ..Default::default()
        };
        assert_eq!(settle_progress(&quiet, None, None), (true, true));
    }
}
