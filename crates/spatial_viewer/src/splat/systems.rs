//! The per-frame main-world work: schedule loads, admit and evict images,
//! choose each billboard's level of detail, and hand the result to the render
//! world.
//!
//! Eviction policy mirrors the billboard path deliberately — distance from the
//! camera, furthest first — so an A/B comparison measures the renderer rather
//! than two different caching strategies.

use std::collections::{HashMap, HashSet};

use bevy::prelude::*;

use bevy::render::MainWorld;

use super::loading::{
    billboard_extent, spawn_sidecar_load, LoadedSplat, SplatLoadError, SplatLoadResult,
};
use super::lod;
use super::pipeline::BillboardInstance;
use super::{ExtractedSplats, SplatResidency, SplatStats};
use crate::background_work::{CancelToken, CompletedWork};
use crate::image_loading::{BillboardPoint, BillboardWorldSize};
use crate::point_cloud::PointCloud;

/// Sidecar reads in flight, and the queue they report back through.
#[derive(Resource)]
pub struct SplatLoadQueue {
    completed: CompletedWork<SplatLoadResult>,
    in_flight: std::collections::HashMap<usize, CancelToken>,
    /// Images with no sidecar, or whose sidecar failed to parse or cannot fit
    /// the buffer even when empty. Remembered so a missing or unusable file is
    /// not re-read every frame for the rest of the session.
    unavailable: std::collections::HashSet<usize>,
    /// Valid sidecars that did not outrank current residents when the buffer
    /// was full, mapped to their gaussian count. Re-checked only once room
    /// opens up or the camera moves closer than the furthest resident, so
    /// residency settles instead of thrashing.
    deferred: std::collections::HashMap<usize, u32>,
    max_in_flight: usize,
}

impl SplatLoadQueue {
    pub fn new(max_in_flight: usize) -> Self {
        Self {
            completed: CompletedWork::default(),
            in_flight: std::collections::HashMap::new(),
            unavailable: std::collections::HashSet::new(),
            deferred: std::collections::HashMap::new(),
            max_in_flight: max_in_flight.max(1),
        }
    }

    pub fn in_flight(&self) -> usize {
        self.in_flight.len()
    }

    pub fn unavailable_count(&self) -> usize {
        self.unavailable.len()
    }

    fn can_schedule(&self) -> bool {
        self.in_flight.len() < self.max_in_flight
    }

    fn is_known_bad(&self, image_id: usize) -> bool {
        self.unavailable.contains(&image_id)
    }

    /// Cancels every sidecar read currently in flight and detaches the
    /// completion channel so late worker results from a previous catalog or
    /// renderer session can never land in the fresh queue.
    pub fn clear(&mut self) {
        for cancel in self.in_flight.values() {
            cancel.cancel();
        }
        self.in_flight.clear();
        self.completed = CompletedWork::default();
        self.unavailable.clear();
        self.deferred.clear();
    }
}

/// Drops all resident splats, cancels in-flight sidecar reads, and restores
/// every point-cloud placeholder marker so the billboard renderer can take
/// back over cleanly.
pub fn clear_splat_state(
    residency: &mut SplatResidency,
    queue: &mut SplatLoadQueue,
    points: &mut SplatPointList,
    stats: &mut SplatStats,
    cloud: &mut PointCloud,
) {
    queue.clear();
    let resident: Vec<usize> = residency.iter().map(|(id, _)| *id).collect();
    for image_id in resident {
        residency.remove(image_id);
        cloud.set_point_visible(image_id, true);
    }
    let _ = residency.take_pending_uploads();
    points.0.clear();
    *stats = SplatStats {
        gaussian_capacity: residency.capacity(),
        largest_free_run: residency.largest_free_run(),
        ..Default::default()
    };
}

/// Whether a catalog point can have a local `.splat` sidecar on disk.
fn supports_splat_sidecar(point: &BillboardPoint) -> bool {
    point.is_decodable()
        && !point.is_video
        && point.tile.is_none()
        && !point.path.is_empty()
        && !point.path.starts_with("http://")
        && !point.path.starts_with("https://")
}

/// Camera-relative view of one catalog point, used for admission and LOD.
struct BillboardView {
    image_id: usize,
    distance: f32,
    /// Approximate screen area in pixels, which is what the LOD budget is
    /// expressed against.
    screen_pixels: f32,
    transform: Mat4,
    /// Whether the billboard's bounding sphere reaches the frustum at all.
    ///
    /// A billboard that does not is given a zero prefix below, which drops it
    /// from the instance list entirely rather than dispatching a preprocess
    /// invocation per gaussian that each rediscovers it is off screen.
    visible: bool,
}

/// Mirrors the catalog's point list into the splat renderer.
///
/// `ExplorerScene` is the authoritative list and is replaced whenever the
/// catalog or projection reloads. Copying from it -- rather than being handed
/// points at the reset site -- means there is exactly one source of truth, and
/// a reload can never leave the splat renderer holding stale positions that
/// disagree with where the billboards actually are.
pub fn sync_splat_points(
    mut points: ResMut<SplatPointList>,
    scene: Res<crate::ExplorerScene>,
    mut residency: ResMut<SplatResidency>,
    mut queue: ResMut<SplatLoadQueue>,
    mut stats: ResMut<SplatStats>,
    mut cloud: ResMut<PointCloud>,
) {
    if !scene.is_changed() && !points.0.is_empty() {
        return;
    }
    let existing: HashMap<_, _> = points
        .0
        .iter()
        .map(|point| (point.image_id, point))
        .collect();
    let kept: HashSet<_> = scene
        .image_points
        .iter()
        .filter_map(|point| {
            let previous = existing.get(&point.image_id)?;
            (point.same_item(previous)
                && point.path == previous.path
                && point.media_rev == previous.media_rev
                && supports_splat_sidecar(point))
            .then_some(point.image_id)
        })
        .collect();
    let removed: Vec<_> = residency
        .iter()
        .filter_map(|(&id, _)| {
            if kept.contains(&id) {
                cloud.set_point_visible(id, false);
                None
            } else {
                Some(id)
            }
        })
        .collect();
    for id in removed {
        residency.remove(id);
        cloud.set_point_visible(id, true);
    }
    queue.in_flight.retain(|id, cancel| {
        if kept.contains(id) {
            true
        } else {
            cancel.cancel();
            false
        }
    });
    queue.unavailable.retain(|id| kept.contains(id));
    queue.deferred.retain(|id, _| kept.contains(id));
    points.0 = scene.image_points.clone();
    stats.eligible_images = points
        .0
        .iter()
        .filter(|point| supports_splat_sidecar(point))
        .count();
    stats.loads_in_flight = queue.in_flight();
    stats.images_without_sidecars = queue.unavailable.len();
}

fn resident_distances_descending(
    residency: &SplatResidency,
    points: &SplatPointList,
    eye: Vec3,
) -> Vec<(usize, f32)> {
    let mut residents: Vec<(usize, f32)> = residency
        .iter()
        .filter_map(|(&image_id, _)| {
            let point = points.0.iter().find(|point| point.image_id == image_id)?;
            Some((image_id, point.position.distance_squared(eye)))
        })
        .collect();
    residents.sort_by(|a, b| b.1.total_cmp(&a.1));
    residents
}

/// Returns candidate images worth loading right now, sorted nearest-first.
///
/// Never schedules an image that cannot fit into free space and cannot fit by
/// displacing strictly-farther residents, so a stationary camera over a catalog
/// larger than the residency budget settles instead of thrashing disk or VRAM.
fn select_load_candidates<'a>(
    points: &'a SplatPointList,
    queue: &SplatLoadQueue,
    residency: &SplatResidency,
    eye: Vec3,
) -> Vec<(usize, f32, &'a BillboardPoint)> {
    let residents_desc = resident_distances_descending(residency, points, eye);
    let furthest_resident_dist_sq = residents_desc.first().map(|(_, dist_sq)| *dist_sq);
    // Uses `SpanAllocator`'s aligned fit rule (even 1 record requires 2 aligned
    // slots), so a 1-slot trailing sliver cannot look allocatable and restart
    // disk reads indefinitely.
    let has_any_free_space = residency.can_fit(1);

    // Nearest-first: the same order the billboard path admits textures in, so
    // an A/B comparison measures the renderer and not the caching policy.
    let mut candidates: Vec<(usize, f32, &'a BillboardPoint)> = points
        .0
        .iter()
        .filter_map(|point| {
            if !supports_splat_sidecar(point) {
                return None;
            }
            let id = point.image_id;
            if residency.contains(id) || queue.in_flight.contains_key(&id) || queue.is_known_bad(id)
            {
                return None;
            }
            let dist_sq = point.position.distance_squared(eye);
            if let Some(&needed) = queue.deferred.get(&id) {
                let fits_free = residency.can_fit(needed);
                if !fits_free {
                    let outranks_resident =
                        furthest_resident_dist_sq.is_some_and(|furthest| furthest > dist_sq);
                    if !outranks_resident {
                        return None;
                    }
                    let farther_ids: Vec<usize> = residents_desc
                        .iter()
                        .take_while(|(_, resident_dist_sq)| *resident_dist_sq > dist_sq)
                        .map(|(resident_id, _)| *resident_id)
                        .collect();
                    if !residency.can_fit_after_removing(&farther_ids, needed) {
                        return None;
                    }
                }
            } else if !has_any_free_space
                && !furthest_resident_dist_sq.is_some_and(|furthest| furthest > dist_sq)
            {
                return None;
            }
            Some((id, dist_sq, point))
        })
        .collect();
    candidates.sort_by(|a, b| a.1.total_cmp(&b.1));
    candidates
}

/// Schedules sidecar reads for the nearest images that are not yet resident.
pub fn schedule_splat_loads(
    points: Res<SplatPointList>,
    mut queue: ResMut<SplatLoadQueue>,
    residency: Res<SplatResidency>,
    mut stats: ResMut<SplatStats>,
    camera: Query<&GlobalTransform, With<crate::FlyCamera>>,
) {
    let Ok(camera) = camera.single() else {
        return;
    };
    let eye = camera.translation();
    let max_gaussians = residency.usable_capacity();
    let candidates = select_load_candidates(&points, &queue, &residency, eye);

    for (image_id, _, point) in candidates {
        if !queue.can_schedule() {
            break;
        }
        let cancel = CancelToken::new();
        queue.in_flight.insert(image_id, cancel.clone());
        spawn_sidecar_load(
            image_id,
            point.path.clone(),
            max_gaussians,
            cancel,
            queue.completed.clone(),
        );
    }

    stats.loads_in_flight = queue.in_flight();
    stats.eligible_images = points
        .0
        .iter()
        .filter(|point| supports_splat_sidecar(point))
        .count();
}

/// The catalog's points, cloned once per scene load so the scheduler does not
/// need to walk the whole ECS every frame.
#[derive(Resource, Default)]
pub struct SplatPointList(pub Vec<BillboardPoint>);

/// Admits finished sidecar reads into the gaussian buffer.
pub fn receive_splat_loads(
    mut queue: ResMut<SplatLoadQueue>,
    mut residency: ResMut<SplatResidency>,
    mut stats: ResMut<SplatStats>,
    mut cloud: ResMut<PointCloud>,
    world_size: Option<Res<BillboardWorldSize>>,
    points: Res<SplatPointList>,
    camera: Query<&GlobalTransform, With<crate::FlyCamera>>,
) {
    let world_size = world_size.map(|size| size.0).unwrap_or(1.0);
    let eye = camera.single().map(|c| c.translation()).ok();

    for (image_id, result) in queue.completed.drain() {
        queue.in_flight.remove(&image_id);
        let loaded = match result {
            Ok(loaded) => loaded,
            Err(SplatLoadError::Cancelled) => continue,
            Err(error) => {
                // Remembered rather than retried: a missing sidecar stays
                // missing, and re-reading it every frame would spend the whole
                // load budget discovering that.
                if !matches!(error, SplatLoadError::Missing) {
                    warn!("splat sidecar for image {image_id}: {error}");
                }
                queue.unavailable.insert(image_id);
                continue;
            }
        };

        let Some(point) = points.0.iter().find(|point| point.image_id == image_id) else {
            // The catalog changed under the load; dropping is correct.
            continue;
        };

        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            loaded,
            point,
            world_size,
            eye,
            &points,
        );
    }

    stats.loads_in_flight = queue.in_flight();
    stats.images_without_sidecars = queue.unavailable_count();
}

/// Inserts an image, evicting only strictly-farther resident images when room
/// is needed, and never evicting anything if the incoming sidecar cannot fit.
///
/// Also owns the placeholder marker for every image it admits or evicts. The
/// point cloud draws a coloured cube at each coordinate whose image is not
/// being shown; the billboard path hides one as its texture lands and restores
/// it on eviction, and the splat path has to do the same or every image renders
/// with a cube sitting in front of it.
#[allow(clippy::too_many_arguments)]
fn admit_or_evict(
    residency: &mut SplatResidency,
    queue: &mut SplatLoadQueue,
    cloud: &mut PointCloud,
    loaded: LoadedSplat,
    point: &BillboardPoint,
    world_size: f32,
    eye: Option<Vec3>,
    points: &SplatPointList,
) {
    let image_id = loaded.image_id;
    let records = loaded.records;
    let gaussian_count = (records.len() / spatial_splat::BYTES_PER_GAUSSIAN) as u32;
    if !residency.can_ever_fit(gaussian_count) {
        warn!(
            "splat image {image_id} ({gaussian_count} gaussians) does not fit the gaussian buffer \
             usable capacity ({})",
            residency.usable_capacity()
        );
        queue.unavailable.insert(image_id);
        return;
    }

    let extent = billboard_extent(loaded.source_size, world_size) * point.scale.max(0.0);
    let transform = Mat4::from_translation(point.position);

    if residency
        .insert(image_id, &records, extent, transform)
        .is_some()
    {
        cloud.set_point_visible(image_id, false);
        queue.deferred.remove(&image_id);
        return;
    }

    let Some(eye) = eye else {
        queue.deferred.insert(image_id, gaussian_count);
        return;
    };
    let incoming_dist_sq = point.position.distance_squared(eye);

    // Only residents strictly farther than the incoming image may be displaced,
    // furthest first, so a full catalog settles on the nearest images instead
    // of alternating evictions while the camera stands still.
    let mut farther_residents: Vec<(usize, f32)> = residency
        .iter()
        .filter_map(|(&resident_id, _)| {
            if resident_id == image_id {
                return None;
            }
            let resident_point = points.0.iter().find(|p| p.image_id == resident_id)?;
            let dist_sq = resident_point.position.distance_squared(eye);
            (dist_sq > incoming_dist_sq).then_some((resident_id, dist_sq))
        })
        .collect();
    farther_residents.sort_by(|a, b| b.1.total_cmp(&a.1));

    // Plan the minimal prefix of strictly-farther victims before removing
    // anything so we never evict residents for an image that still won't fit.
    let mut victims: Vec<usize> = Vec::new();
    let mut fits = false;
    for (resident_id, _) in farther_residents {
        victims.push(resident_id);
        if residency.can_fit_after_removing(&victims, gaussian_count) {
            fits = true;
            break;
        }
    }
    if !fits {
        queue.deferred.insert(image_id, gaussian_count);
        return;
    }

    for victim in victims {
        residency.remove(victim);
        cloud.set_point_visible(victim, true);
    }
    if residency
        .insert(image_id, &records, extent, transform)
        .is_some()
    {
        cloud.set_point_visible(image_id, false);
        queue.deferred.remove(&image_id);
    } else {
        queue.deferred.insert(image_id, gaussian_count);
    }
}

/// The read-only inputs `update_splat_placements` needs.
///
/// Bundled like `SplatPrepareContext`: the system otherwise takes more
/// parameters than clippy's threshold allows, and a `SystemParam` groups them
/// without changing what is borrowed.
#[derive(bevy::ecs::system::SystemParam)]
pub struct PlacementContext<'w, 's> {
    points: Res<'w, SplatPointList>,
    settings: Res<'w, super::SplatSettings>,
    facing: Res<'w, spatial_viewer_ui::BillboardFacingSettings>,
    camera: Query<'w, 's, (&'static GlobalTransform, &'static Projection), With<crate::FlyCamera>>,
    windows: Query<'w, 's, &'static Window, With<bevy::window::PrimaryWindow>>,
    render_resolution: Option<Res<'w, spatial_viewer_ui::RenderResolutionSettings>>,
    /// Sets the LOD budget's pixel count, which is the RENDER resolution.
    dlss_state: Res<'w, super::dlss::DlssState>,
}

/// Refreshes each resident image's transform and LOD prefix for this frame.
pub fn update_splat_placements(
    mut residency: ResMut<SplatResidency>,
    mut stats: ResMut<SplatStats>,
    context: PlacementContext,
) {
    let PlacementContext {
        points,
        settings,
        facing,
        camera,
        windows,
        render_resolution,
        dlss_state,
    } = context;
    let Ok((camera_transform, projection)) = camera.single() else {
        return;
    };
    // The RENDER resolution, not the window's.
    //
    // The LOD budget is gaussians per covered screen PIXEL, so it has to count
    // the pixels actually being rendered. Under DLSS those are fewer than the
    // window's, and using the window size instead budgets the full-resolution
    // gaussian count into a quarter of the pixels -- which is exactly why the
    // first DLSS run upscaled correctly and yet cost the same as native: the
    // pixels shrank but the work did not.
    let window_size = windows
        .single()
        .map(|window| window.resolution.physical_size())
        .unwrap_or(UVec2::new(1600, 1000));
    let target_size = render_resolution
        .as_deref()
        .map(|settings| settings.target_size(window_size))
        .unwrap_or(window_size);
    let viewport = dlss_state.render_size(target_size).as_vec2();

    let eye = camera_transform.translation();
    let camera_up = camera_transform.up().as_vec3();
    let viewport_normal = camera_transform.back().as_vec3();

    // One view-projection for the whole frame, so the frustum test is a few
    // dot products per billboard rather than a matrix build each.
    let view_from_world = camera_transform.to_matrix().inverse();
    let clip_from_world = projection.get_clip_from_view() * view_from_world;

    let vertical_fov = match projection {
        Projection::Perspective(perspective) => perspective.fov,
        // Orthographic has no perspective divide, so screen area does not fall
        // off with distance; a fixed value keeps the LOD budget sane. A custom
        // projection does not expose a field of view at all, so it takes the
        // same fallback -- this viewer only ever spawns a perspective camera.
        Projection::Orthographic(_) | Projection::Custom(_) => std::f32::consts::FRAC_PI_4,
    };

    let views: Vec<BillboardView> = residency
        .iter()
        .filter_map(|(image_id, resident)| {
            let point = points.0.iter().find(|point| point.image_id == *image_id)?;
            let to_camera = eye - point.position;
            let distance = to_camera.length().max(1e-3);
            let rotation = crate::image_loading::billboard_rotation(
                to_camera.normalize_or_zero(),
                viewport_normal,
                camera_up,
                facing.axis,
            );
            // Fallback screen area, from the world size and the perspective
            // scale at this distance. Used only when the projected rectangle
            // is unavailable (a billboard straddling the eye plane).
            //
            // It is a poor estimate on its own: it squares the LONGER extent,
            // so a 1344x2048 image is overestimated 1.5x face-on, and it
            // ignores tilt entirely -- a quad seen 85 degrees edge-on was
            // given 17x the gaussians it can show. The real projected
            // rectangle below fixes both.
            let world_side = resident.extent.max_element();
            let pixels_per_world_unit =
                viewport.y / (2.0 * distance * (vertical_fov * 0.5).tan()).max(1e-6);
            let screen_side = world_side * pixels_per_world_unit;
            // The quad is `extent` across, so its circumscribed sphere has the
            // half-diagonal as its radius. A sphere rather than the corners
            // because the billboard rotates to face the camera every frame --
            // its corners move, its bound does not.
            let radius = resident.extent.length() * 0.5;
            // The same transform the shader splats against, so the occlusion
            // rectangle describes the quad that is actually drawn. Passing the
            // camera's axes instead was correct only for camera-facing mode.
            let transform = Mat4::from_rotation_translation(rotation, point.position);
            let rect = lod::screen_rect(
                &clip_from_world,
                &view_from_world,
                &transform,
                point.position,
                resident.extent * 0.5,
            );
            // Prefer the REAL projected rectangle for the LOD budget. It
            // already accounts for the aspect ratio, for perspective, and for
            // foreshortening under axis-locked facing, none of which the
            // distance estimate above can see. Consumed here and not stored:
            // the occlusion pass that also wanted it is gone.
            let screen_pixels = rect
                .map(|rect| {
                    let ndc_size = rect.max - rect.min;
                    // NDC spans -1..1, so half the viewport per unit.
                    (ndc_size.x * viewport.x * 0.5) * (ndc_size.y * viewport.y * 0.5)
                })
                .unwrap_or(screen_side * screen_side);
            Some(BillboardView {
                image_id: *image_id,
                distance,
                screen_pixels,
                transform,
                visible: lod::is_billboard_visible(&clip_from_world, point.position, radius),
            })
        })
        .collect();

    // Occlusion culling used to run here and has been REMOVED. It measured as
    // roughly 12% of frame time, and it cost more than that in correctness:
    //
    // A screen-rectangle containment test needs the occluder to be a solid
    // rectangle, and a splatted billboard is not one -- stochastic sampling
    // leaves pinholes. So a partially-occluding billboard showed the images
    // behind it THROUGH its own holes, while a fully-occluding one looked
    // right only because the background happens to be black.
    //
    // It also cannot be made safe under axis-locked facing. A quad seen
    // edge-on projects to a sliver a few pixels wide, and a sliver is
    // trivially contained by any neighbouring rectangle, so genuinely visible
    // billboards were culled. The depth guard catches that only when the two
    // are well separated in depth.
    //
    // The paper's own position is that none of this is needed: it renders
    // hundreds of millions of gaussians with no level-of-detail mechanism and
    // no occlusion structure, because the stochastic splat is already bounded
    // by SCREEN AREA rather than by gaussian count. A billboard hidden behind
    // another still costs only the pixels it covers, and every point it splats
    // loses the depth test -- which is the atomicMin doing exactly the job it
    // exists for. Frustum culling stays, because an off-screen billboard
    // covers no pixels at all and that is a different claim entirely.
    let mut active_gaussians = 0u64;
    let mut culled = 0usize;
    for view in views.iter() {
        let available = residency
            .get(view.image_id)
            .map(|resident| resident.gaussian_count)
            .unwrap_or(0);
        // Off screen: a zero prefix, which `extract_splats` filters out, so
        // the billboard costs nothing at all this frame. It stays RESIDENT --
        // culling is per frame and reversible, eviction is not.
        let prefix = if view.visible {
            lod::prefix_for_screen_area(available, view.screen_pixels, settings.gaussians_per_pixel)
        } else {
            culled += 1;
            0
        };
        residency.update_placement(view.image_id, view.transform, prefix);
        active_gaussians += u64::from(prefix);
        let _ = view.distance;
    }

    // One line per second under SPLAT_DIAGNOSTICS, so a headless run can
    // confirm the renderer is actually resident and splatting rather than
    // merely not crashing -- the two are indistinguishable from frame rate
    // alone, and the difference cost a long debugging session once.
    if std::env::var_os("SPLAT_DIAGNOSTICS").is_some() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static LAST: AtomicU64 = AtomicU64::new(0);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs())
            .unwrap_or(0);
        static LAST_N: AtomicU64 = AtomicU64::new(u64::MAX);
        let n = residency.resident_count() as u64;
        if LAST.swap(now, Ordering::Relaxed) != now || LAST_N.swap(n, Ordering::Relaxed) != n {
            println!(
                "splat: {} resident, {} gaussians allocated of {}, {} drawn \
                 ({} off screen), {} active",
                residency.resident_count(),
                residency.allocated_gaussians(),
                residency.capacity(),
                views.len() - culled,
                culled,
                active_gaussians,
            );
        }
    }

    stats.resident_images = residency.resident_count();
    stats.resident_gaussians = residency.allocated_gaussians();
    stats.gaussian_capacity = residency.capacity();
    stats.visible_billboards = views.len() - culled;
    stats.active_gaussians = active_gaussians;
    stats.largest_free_run = residency.largest_free_run();
}

/// Copies the frame's instance list and pending uploads into the render world.
/// `Extract<T>` borrows `MainWorld` internally, so it cannot be combined with
/// an explicit `ResMut<MainWorld>` in one system -- Bevy rejects that at
/// startup as a conflicting access. The pending uploads have to be *taken*
/// from the main world (leaving it empty), so this reaches through
/// `ResMut<MainWorld>` for everything rather than mixing the two styles.
pub fn extract_splats(mut world: ResMut<MainWorld>, mut extracted: ResMut<ExtractedSplats>) {
    if !world
        .get_resource::<super::SplatActive>()
        .is_some_and(|active| active.0)
    {
        extracted.instances.clear();
        extracted.uploads.clear();
        extracted.active_gaussians = 0;
        return;
    }
    let mut cameras =
        world.query_filtered::<(&GlobalTransform, &Projection), With<crate::FlyCamera>>();
    let Some((camera_transform, projection)) = cameras.iter(&world).next() else {
        extracted.instances.clear();
        extracted.uploads.clear();
        extracted.active_gaussians = 0;
        return;
    };
    let camera_transform = *camera_transform;
    let projection = projection.clone();
    let frame = world
        .get_resource::<super::dlss::DlssConfig>()
        .map(|config| config.frame)
        .unwrap_or_else(|| extracted.frame.wrapping_add(1));

    let mut residency = world.resource_mut::<SplatResidency>();

    extracted.uploads.extend(
        residency
            .take_pending_uploads()
            .into_iter()
            .map(|(span, records)| (span.start, records)),
    );

    // Sorted by buffer offset so the shader's binary search over instance
    // offsets is valid -- an unsorted list would silently attribute gaussians
    // to the wrong image.
    let mut instances: Vec<BillboardInstance> = residency
        .iter()
        .filter(|(_, resident)| resident.active_count > 0)
        .map(|(_, resident)| BillboardInstance {
            transform: resident.transform.to_cols_array_2d(),
            gaussian_offset: resident.span.start,
            gaussian_count: resident.active_count,
            extent: resident.extent.to_array(),
        })
        .collect();
    instances.sort_by_key(|instance| instance.gaussian_offset);

    extracted.active_gaussians = instances
        .iter()
        .map(|instance| u64::from(instance.gaussian_count))
        .sum();
    extracted.instances = instances;

    let view = camera_transform.to_matrix().inverse();
    let (near, far) = match &projection {
        Projection::Perspective(perspective) => (perspective.near, perspective.far),
        Projection::Orthographic(orthographic) => (orthographic.near, orthographic.far),
        // A custom projection exposes no near/far. These feed the depth
        // packing range, so a wrong guess would quantise depth badly rather
        // than fail loudly; the widest sane range is the honest fallback.
        Projection::Custom(_) => (0.1, 1000.0),
    };
    extracted.projection = projection.get_clip_from_view();
    extracted.view = view;
    extracted.view_projection = extracted.projection * view;
    extracted.near_plane = near;
    extracted.far_plane = far;
    extracted.frame = frame;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_failed_sidecar_is_not_retried_every_frame() {
        // Most images have no sidecar until the encoder has run. Retrying
        // would spend the entire load budget rediscovering that.
        let mut queue = SplatLoadQueue::new(4);
        assert!(!queue.is_known_bad(1));
        queue.unavailable.insert(1);
        assert!(queue.is_known_bad(1));
    }

    #[test]
    fn scheduling_respects_the_concurrency_limit() {
        let mut queue = SplatLoadQueue::new(2);
        assert!(queue.can_schedule());
        queue.in_flight.insert(1, CancelToken::new());
        assert!(queue.can_schedule());
        queue.in_flight.insert(2, CancelToken::new());
        assert!(!queue.can_schedule(), "must stop at the limit");
    }

    /// Builds a point cloud holding `ids`, for the marker tests below.
    fn cloud_with(ids: &[usize]) -> PointCloud {
        use crate::point_cloud::{PointCloudMaterial, PointCloudPoint, PointCloudRenderBridge};
        let mut world = World::new();
        world.init_resource::<Assets<Mesh>>();
        world.init_resource::<Assets<bevy::render::storage::ShaderStorageBuffer>>();
        world.init_resource::<Assets<PointCloudMaterial>>();
        world.init_resource::<PointCloudRenderBridge>();
        let points: Vec<PointCloudPoint> = ids
            .iter()
            .enumerate()
            .map(|(index, &image_id)| PointCloudPoint {
                image_id,
                position: Vec3::new(index as f32, 0.0, 0.0),
                color: [1.0, 1.0, 1.0, 1.0],
            })
            .collect();
        let mut cloud = PointCloud::default();
        world.resource_scope(|world, mut meshes: Mut<Assets<Mesh>>| {
            world.resource_scope(
                |world, buffers: Mut<Assets<bevy::render::storage::ShaderStorageBuffer>>| {
                    world.resource_scope(
                        |world, mut materials: Mut<Assets<PointCloudMaterial>>| {
                            world.resource_scope(
                                |world, mut bridge: Mut<PointCloudRenderBridge>| {
                                    let mut queue = bevy::ecs::world::CommandQueue::default();
                                    let mut commands = Commands::new(&mut queue, world);
                                    cloud.rebuild(
                                        &mut commands,
                                        &mut meshes,
                                        &buffers,
                                        &mut materials,
                                        &mut bridge,
                                        points,
                                        0.2,
                                    );
                                    queue.apply(world);
                                },
                            );
                        },
                    );
                },
            );
        });
        cloud
    }

    fn splat_point(image_id: usize, x: f32) -> BillboardPoint {
        BillboardPoint {
            semantic_target_eligible: false,
            image_id,
            point_key: None,
            status: spatial_api::PointStatus::Ready,
            path: "test.png".into(),
            display_face_path: Some("test.png".into()),
            position: Vec3::new(x, 0.0, 0.0),
            metric_position: None,
            scale: 1.0,
            score: None,
            is_query: false,
            is_video: false,
            duration_seconds: None,
            source_size: Some(UVec2::new(64, 64)),
            coordinate_labels: [None, None, None],
            media_rev: 0,
            primary_rev: 0,
            tile: None,
        }
    }

    fn loaded_splat_with_count(image_id: usize, count: u32) -> LoadedSplat {
        LoadedSplat {
            image_id,
            header: spatial_splat::SplatHeader {
                gaussian_count: count,
                source_width: 64,
                source_height: 64,
                quality_fraction: 0.04,
                fit_mse: 0.001,
                records_crc32: 0,
            },
            records: vec![0u8; count as usize * spatial_splat::BYTES_PER_GAUSSIAN],
            source_size: UVec2::new(64, 64),
        }
    }

    fn loaded_splat(image_id: usize) -> LoadedSplat {
        loaded_splat_with_count(image_id, 10)
    }

    #[test]
    fn catalog_swap_remove_keeps_other_splats_and_invalidates_changed_media() {
        let mut app = App::new();
        let mut scene = crate::tests::test_scene();
        scene.image_points = vec![
            splat_point(1, 1.0),
            splat_point(2, 2.0),
            splat_point(3, 3.0),
        ];
        let mut residency = SplatResidency::new(&crate::splat::SplatSettings {
            gaussian_capacity: 1_000,
            ..Default::default()
        });
        let mut queue = SplatLoadQueue::new(4);
        let mut cloud = cloud_with(&[1, 2, 3]);
        let points = SplatPointList(scene.image_points.clone());
        for point in &points.0 {
            admit_or_evict(
                &mut residency,
                &mut queue,
                &mut cloud,
                loaded_splat(point.image_id),
                point,
                1.0,
                Some(Vec3::ZERO),
                &points,
            );
        }
        scene.image_points.swap_remove(0);
        scene.image_points[1].media_rev += 1;
        app.insert_resource(scene)
            .insert_resource(points)
            .insert_resource(residency)
            .insert_resource(queue)
            .insert_resource(cloud)
            .init_resource::<SplatStats>()
            .add_systems(Update, sync_splat_points);
        app.update();
        let residency = app.world().resource::<SplatResidency>();
        assert!(!residency.contains(1));
        assert!(!residency.contains(2));
        assert!(residency.contains(3));
        assert!(!app.world().resource::<PointCloud>().is_point_visible(3));
    }

    #[test]
    fn admitting_an_image_hides_its_placeholder_marker() {
        let mut residency = SplatResidency::new(&crate::splat::SplatSettings {
            gaussian_capacity: 1_000,
            ..Default::default()
        });
        let mut queue = SplatLoadQueue::new(4);
        let mut cloud = cloud_with(&[7]);
        assert!(cloud.is_point_visible(7), "starts as a placeholder");

        let loaded = loaded_splat(7);
        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            loaded,
            &splat_point(7, 0.0),
            1.0,
            Some(Vec3::ZERO),
            &SplatPointList(vec![splat_point(7, 0.0)]),
        );

        assert!(residency.contains(7));
        assert!(
            !cloud.is_point_visible(7),
            "a resident image must not also show its placeholder"
        );
    }

    #[test]
    fn evicting_an_image_restores_its_placeholder_marker() {
        let mut residency = SplatResidency::new(&crate::splat::SplatSettings {
            gaussian_capacity: 10,
            ..Default::default()
        });
        let mut queue = SplatLoadQueue::new(4);
        let points = SplatPointList(vec![splat_point(1, 0.0), splat_point(2, 100.0)]);
        let mut cloud = cloud_with(&[1, 2]);

        let fill = loaded_splat(2);
        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            fill,
            &points.0[1],
            1.0,
            Some(Vec3::ZERO),
            &points,
        );
        assert!(!cloud.is_point_visible(2));

        let near = loaded_splat(1);
        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            near,
            &points.0[0],
            1.0,
            Some(Vec3::ZERO),
            &points,
        );

        assert!(residency.contains(1), "the near image is admitted");
        assert!(!residency.contains(2), "the far image was evicted");
        assert!(
            cloud.is_point_visible(2),
            "an evicted image must show its placeholder again"
        );
    }

    #[test]
    fn a_farther_image_cannot_evict_a_nearer_resident() {
        let mut residency = SplatResidency::new(&crate::splat::SplatSettings {
            gaussian_capacity: 10,
            ..Default::default()
        });
        let mut queue = SplatLoadQueue::new(4);
        let points = SplatPointList(vec![splat_point(1, 5.0), splat_point(2, 100.0)]);
        let mut cloud = cloud_with(&[1, 2]);

        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            loaded_splat(1),
            &points.0[0],
            1.0,
            Some(Vec3::ZERO),
            &points,
        );
        assert!(residency.contains(1));

        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            loaded_splat(2),
            &points.0[1],
            1.0,
            Some(Vec3::ZERO),
            &points,
        );
        assert!(residency.contains(1), "the nearer resident must stay");
        assert!(!residency.contains(2), "the farther image must be deferred");
        assert_eq!(queue.deferred.get(&2), Some(&10));
        assert!(!cloud.is_point_visible(1));
    }

    #[test]
    fn an_oversized_sidecar_is_rejected_without_evicting_residents() {
        let mut residency = SplatResidency::new(&crate::splat::SplatSettings {
            gaussian_capacity: 10,
            ..Default::default()
        });
        let mut queue = SplatLoadQueue::new(4);
        let points = SplatPointList(vec![splat_point(1, 100.0), splat_point(2, 1.0)]);
        let mut cloud = cloud_with(&[1, 2]);

        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            loaded_splat(1),
            &points.0[0],
            1.0,
            Some(Vec3::ZERO),
            &points,
        );
        assert!(residency.contains(1));

        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            loaded_splat_with_count(2, 20),
            &points.0[1],
            1.0,
            Some(Vec3::ZERO),
            &points,
        );
        assert!(
            residency.contains(1),
            "an oversized sidecar must not evict existing residents"
        );
        assert!(
            queue.is_known_bad(2),
            "an oversized sidecar must not be retried every frame"
        );
    }

    #[test]
    fn stationary_scheduler_settles_without_reloading_non_displacing_candidates() {
        // Capacity 100 holds A (dist 1, 80 gaussians) + B (dist 3, 10 gaussians).
        // C (dist 2, 50 gaussians) is closer than B, but even evicting B only
        // frees 20 slots (< 50), so C must stay deferred and not re-schedule
        // while the camera stands still.
        let mut residency = SplatResidency::new(&crate::splat::SplatSettings {
            gaussian_capacity: 100,
            ..Default::default()
        });
        let mut queue = SplatLoadQueue::new(4);
        let points = SplatPointList(vec![
            splat_point(1, 1.0),
            splat_point(2, 3.0),
            splat_point(3, 2.0),
        ]);
        let mut cloud = cloud_with(&[1, 2, 3]);

        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            loaded_splat_with_count(1, 80),
            &points.0[0],
            1.0,
            Some(Vec3::ZERO),
            &points,
        );
        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            loaded_splat_with_count(2, 10),
            &points.0[1],
            1.0,
            Some(Vec3::ZERO),
            &points,
        );
        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            loaded_splat_with_count(3, 50),
            &points.0[2],
            1.0,
            Some(Vec3::ZERO),
            &points,
        );
        assert!(residency.contains(1));
        assert!(residency.contains(2));
        assert!(!residency.contains(3));
        assert_eq!(queue.deferred.get(&3), Some(&50));

        assert!(
            select_load_candidates(&points, &queue, &residency, Vec3::ZERO).is_empty(),
            "stationary camera must not re-schedule a deferred image that cannot displace residents"
        );

        // Moving the camera next to C makes it outrank both A and B, so it now
        // becomes schedulable.
        let moved_candidates =
            select_load_candidates(&points, &queue, &residency, Vec3::new(2.05, 0.0, 0.0));
        assert_eq!(
            moved_candidates
                .iter()
                .map(|(id, _, _)| *id)
                .collect::<Vec<_>>(),
            vec![3]
        );
    }

    #[test]
    fn trailing_unaligned_free_slot_does_not_reschedule_deferred_loads() {
        // Capacity 3 holds image 1 (1 record -> 2 padded slots) and leaves a
        // 1-slot trailing hole. Image 2 (1 record, farther) must NOT be treated
        // as fitting into that 1-slot hole or re-scheduled while stationary.
        let mut residency = SplatResidency::new(&crate::splat::SplatSettings {
            gaussian_capacity: 3,
            ..Default::default()
        });
        let mut queue = SplatLoadQueue::new(4);
        let points = SplatPointList(vec![splat_point(1, 1.0), splat_point(2, 5.0)]);
        let mut cloud = cloud_with(&[1, 2]);

        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            loaded_splat_with_count(1, 1),
            &points.0[0],
            1.0,
            Some(Vec3::ZERO),
            &points,
        );
        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            loaded_splat_with_count(2, 1),
            &points.0[1],
            1.0,
            Some(Vec3::ZERO),
            &points,
        );
        assert_eq!(residency.largest_free_run(), 1);
        assert!(residency.contains(1));
        assert!(!residency.contains(2));
        assert_eq!(queue.deferred.get(&2), Some(&1));

        assert!(
            select_load_candidates(&points, &queue, &residency, Vec3::ZERO).is_empty(),
            "a 1-slot trailing free run cannot satisfy a 2-slot aligned allocation"
        );
    }

    #[test]
    fn clearing_the_load_queue_detaches_old_worker_completions() {
        let mut queue = SplatLoadQueue::new(4);
        let stale_sender = queue.completed.clone();
        queue.clear();
        stale_sender.push((7, Err(SplatLoadError::Missing)));
        assert!(
            queue.completed.drain().is_empty(),
            "completions from detached workers must never enter the fresh queue"
        );
    }

    #[test]
    fn a_zero_limit_still_allows_one_load() {
        // A zero would otherwise deadlock the loader: nothing could ever be
        // scheduled, so nothing would ever become resident.
        let queue = SplatLoadQueue::new(0);
        assert!(queue.can_schedule());
    }

    #[test]
    fn clearing_splat_state_cancels_loads_and_restores_placeholders() {
        let mut residency = SplatResidency::new(&crate::splat::SplatSettings {
            gaussian_capacity: 1_000,
            ..Default::default()
        });
        let mut points = SplatPointList(vec![splat_point(7, 0.0)]);
        let mut cloud = cloud_with(&[7]);
        let mut queue = SplatLoadQueue::new(4);
        admit_or_evict(
            &mut residency,
            &mut queue,
            &mut cloud,
            loaded_splat(7),
            &points.0[0],
            1.0,
            Some(Vec3::ZERO),
            &points,
        );
        assert!(!cloud.is_point_visible(7));

        let cancel = CancelToken::new();
        queue.in_flight.insert(9, cancel.clone());
        queue.unavailable.insert(11);
        let mut stats = SplatStats {
            resident_images: 1,
            loads_in_flight: 1,
            images_without_sidecars: 1,
            ..Default::default()
        };

        clear_splat_state(
            &mut residency,
            &mut queue,
            &mut points,
            &mut stats,
            &mut cloud,
        );

        assert!(cancel.is_cancelled());
        assert_eq!(queue.in_flight(), 0);
        assert_eq!(queue.unavailable_count(), 0);
        assert_eq!(residency.resident_count(), 0);
        assert!(points.0.is_empty());
        assert_eq!(stats.resident_images, 0);
        assert!(cloud.is_point_visible(7));
    }

    #[test]
    fn non_local_and_video_points_skip_sidecar_loads() {
        let mut remote = splat_point(1, 0.0);
        remote.path = "https://example.com/a.png".into();
        assert!(!supports_splat_sidecar(&remote));

        let mut video = splat_point(2, 0.0);
        video.is_video = true;
        assert!(!supports_splat_sidecar(&video));

        assert!(supports_splat_sidecar(&splat_point(3, 0.0)));
    }
}
