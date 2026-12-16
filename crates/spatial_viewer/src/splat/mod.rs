//! Gaussian point splatting renderer.
//!
//! An alternative to the BC7 billboard path, selected with `--renderer splats`.
//! Instead of uploading a compressed texture per image, it uploads a fitted
//! gaussian mixture (a `.splat` sidecar produced by the `splat_encode` tool)
//! and rasterizes it with the stochastic, sort-free technique from Rijsdijk et
//! al., "Gaussian Point Splatting", ACM ToG 45(4), 2026
//! (<https://jorisar.nl/gaussian_point_splatting/>, reference CUDA at
//! <https://github.com/JorisAR/gaussian-point-splatting>).
//!
//! **Why.** The motivation is VRAM residency, not raster throughput. Once the
//! texture budget fills, frame rate degrades; a sidecar at the default quality
//! is ~0.22x the bytes of BC7, so ~4.4x more images stay resident in the same
//! budget. The cost is fidelity: ~25.7 dB at that setting against BC7's 50.7 dB
//! on this catalog. That trade is the whole point of the flag — block
//! compression wins per byte on flat 2D images, and this wins on how many
//! images fit at once.
//!
//! **Structure.**
//! - [`residency`] — free-list allocator over one big gaussian buffer.
//! - [`lod`] — how many gaussians a billboard is worth, and the spatial
//!   ordering that makes a prefix a valid render.
//! - [`pipeline`] — GPU buffers, bind group layouts, compute pipelines.
//! - `shaders/` — the WGSL passes.

pub mod composite;
pub mod dlss;
pub mod dlss5;
#[cfg(feature = "dlss")]
mod dlss_guides;
pub mod loading;
pub mod lod;
pub mod pipeline;
pub mod residency;
pub mod systems;

use std::collections::{HashMap, HashSet};

use bevy::asset::uuid_handle;
use bevy::prelude::*;
use bevy::render::{
    extract_resource::{ExtractResource, ExtractResourcePlugin},
    render_asset::RenderAssets,
    render_graph::{Node, NodeRunError, RenderGraph, RenderGraphContext, RenderLabel},
    render_resource::*,
    renderer::{RenderContext, RenderDevice, RenderQueue},
    texture::GpuImage,
    ExtractSchedule, MainWorld, Render, RenderApp, RenderSystems,
};

use pipeline::{BillboardInstance, SplatBuffers, SplatPipelines, SplatUniforms, WORKGROUP_SIZE};
use residency::{SpanAllocator, SplatSpan};

/// Whether the Gaussian splat renderer is currently active for catalog images.
///
/// Extracted to the render world so the compute/composite passes and GPU buffer
/// allocations stay completely idle (zero VRAM and zero GPU work) while off.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq, ExtractResource)]
pub struct SplatActive(pub bool);

/// Whether the negotiated render device supports 64-bit atomics required for
/// stochastic Gaussian point splatting, along with its negotiated buffer limits.
#[derive(Resource, Clone, Copy, Debug, Default)]
pub struct SplatCapability {
    pub probed: bool,
    pub supported: bool,
    pub max_storage_buffer_binding_size: u64,
    pub max_buffer_size: u64,
}

/// System set grouping the main-world splat update systems so `main.rs` can
/// order settings sync and renderer handoff cleanly ahead of them.
#[derive(SystemSet, Debug, Hash, PartialEq, Eq, Clone)]
pub struct SplatUpdateSet;

/// Does this device support the 64-bit atomics the technique requires?
///
/// The whole depth resolve is one `atomicMin` over a u64 packing depth above
/// colour. Without it there is no fallback that preserves the technique, so
/// the caller reverts to the billboard renderer rather than rendering wrongly.
pub fn device_supports_splatting(device: &RenderDevice) -> bool {
    let features = device.features();
    features.contains(WgpuFeatures::SHADER_INT64)
        && features.contains(WgpuFeatures::SHADER_INT64_ATOMIC_MIN_MAX)
}

/// Tuning for the splat renderer, fixed at startup.
#[derive(Resource, Clone, Debug, ExtractResource)]
pub struct SplatSettings {
    /// Gaussian slots in the shared buffer. At 18 B each this is the real VRAM
    /// budget for image data.
    pub gaussian_capacity: u32,
    /// Simultaneously resident images.
    pub billboard_capacity: u32,
    /// Work list capacity — the ceiling on points splatted in one frame.
    ///
    /// The frame-time governor: `preprocess` claims slots with an atomic bump
    /// and simply stops writing past this, so a dense view degrades by
    /// dropping points rather than by stalling the GPU.
    pub max_points: u32,
    /// Ceiling on points from a single gaussian, so one huge near billboard
    /// cannot consume the entire work list.
    pub max_points_per_gaussian: u32,
    /// Render resolution multiplier.
    ///
    /// The reference defaults to 2. Set to 1 here after measuring the
    /// alternatives on a real sidecar: supersampling costs `ss^2` in both the
    /// image buffer and the splat pass, and buying the same coverage with more
    /// passes is far cheaper for this content.
    ///
    ///   ss=2, 8 passes : 18.31 dB, 27.2 ms, 391 MiB buffer at 1600x1000
    ///   ss=1, 16 passes: 17.49 dB,  9.5 ms, 195 MiB
    ///
    /// 0.8 dB for a third of the frame time and half the VRAM is the wrong
    /// trade in a viewer whose entire premise is fitting more images into that
    /// VRAM.
    pub supersampling_factor: u32,
    /// Independent sample sets averaged per pixel.
    ///
    /// The reference defaults to 1. Passes and `point_density` both buy
    /// coverage, but they cost differently in a full scene: a pass multiplies
    /// the image buffer AND the resolve loop, while density only adds points
    /// to a dispatch that is already parallel. Measured on the 270-image
    /// catalog at 1600x1000:
    ///
    /// Measured against the encoder's own forward model on a real sidecar,
    /// which separates NOISE from encoding error:
    ///
    ///   density  passes   points    ms     dB
    ///         8       8    22.6M   4.9   22.05
    ///         4       8    11.3M   3.3   20.92
    ///         4      16    11.3M   5.6   22.66
    ///         4      32    11.3M  11.5   23.85
    ///
    /// Passes and density are NOT interchangeable, which the earlier reading
    /// of this table missed. A pass re-samples every gaussian into a separate
    /// image-buffer slice, so it costs buffer and resolve time but claims NO
    /// additional work-list slots; density multiplies the point count and thus
    /// the work list directly. Since the work list is the resource that
    /// overflows first -- it saturates at roughly one screen of overdraw --
    /// buying quality with passes and spending less on density strictly
    /// dominates: 4/16 beats 8/8 on quality AND halves the points.
    ///
    /// The cost is VRAM: at 8 B per pixel per pass, 16 passes is 195 MiB at
    /// 1600x1000 and 1012 MiB at 3840x2160. That is charged against the same
    /// budget the resident gaussians want, so this is the knob to lower first
    /// on a memory-constrained device.
    pub pass_count: u32,
    /// Use the paper's opacity-corrected sampler, where opacity is the
    /// probability a point is splatted at all.
    ///
    /// Off by default, and that is a deliberate departure from the reference.
    /// The corrected sampler is right for semi-transparent 3D gaussians; the
    /// encoder here fits a normalized weighted average of opaque image
    /// content, where opacity is a blending weight. Gating each point on it
    /// left 12.6% of a real frame speckled with pixels no sample reached, and
    /// 8x the point density only reached 96.1% coverage because the ceiling is
    /// the opacity, not the sample count.
    pub unbiased_sampling: bool,
    /// Multiplier on each gaussian's expected point count.
    ///
    /// The Poisson estimator is unbiased at 1.0, and the reference divides
    /// further by `ss^2`. Both are right for a 3D scene, where a gaussian is
    /// one of many along a ray and a missed sample is hidden by its
    /// neighbours. Flat opaque billboards are the opposite case: a pixel that
    /// draws no sample shows whatever is *behind* the image through a hole.
    ///
    /// Held at 1.0, the estimator's unbiased value, after measuring that
    /// raising it is a straight loss on real content.
    ///
    /// It used to sit at 4.0, justified by a synthetic two-billboard probe
    /// where 72 of 4096 pixels leaked at 1.0 and none at 4.0. Re-measured on a
    /// real 275k-gaussian sidecar against the encoder's own forward model,
    /// with the colour spaces finally matched:
    ///
    ///   density  passes   points    ms      dB   coverage @2x zoom
    ///         1      16    11.2M  13.2   29.79              100.0%
    ///         2      16    22.4M  15.2   30.08               99.7%
    ///         4      16    44.8M  21.7   30.10               92.6%
    ///         8      16    89.5M  24.6   21.89                   -
    ///
    /// 4.0 bought 0.31 dB for 4x the points and 64% more frame time, and it
    /// made close-range coverage WORSE: 141M points demanded against a 64M
    /// work list is 2.2x oversubscribed, so the thinning discards over half of
    /// them and punches holes exactly where the user sees them. Density 8
    /// collapses outright for the same reason.
    ///
    /// The synthetic probe was not wrong, it was run at the wrong setting: it
    /// only ever swept density at ONE pass, and the renderer ships 16. Sweeping
    /// both (render_probe now does) shows the leak is a pass_count=1 artifact:
    ///
    ///   passes   density 1   density 2   density 4
    ///        1     1 leaked      clean       clean
    ///        4        clean      clean       clean
    ///       16        clean      clean       clean
    ///
    /// An occluded pixel has to win EVERY pass to show through, so passes
    /// suppress leakage geometrically -- and unlike density they claim no
    /// work-list slots. See [`SplatSettings::pass_count`].
    pub point_density: f32,
    /// Weight on the reprojected previous frame when resolving, in [0, 1).
    ///
    /// Stochastic splatting resolves a NOISY estimate of the image: every frame
    /// draws an independent point set, so a pixel's colour flickers frame to
    /// frame even with the camera still. That is the jitter, and it is inherent
    /// to the technique rather than a bug in it.
    ///
    /// More samples per frame suppress it as 1/sqrt(n) at linear cost.
    /// Averaging across frames suppresses it the same way for almost nothing,
    /// because the previous frame's result already exists -- so this is the
    /// cheapest quality knob in the renderer. 0.9 keeps an effective ~10-frame
    /// average; higher trails visibly behind motion, and 0 disables it.
    ///
    /// `None` means "whatever suits the frame's consumer", which is what
    /// [`SplatSettings::history_blend`] decides: 0 under DLSS and
    /// [`DEFAULT_HISTORY_BLEND`] otherwise. `Some` is an explicit
    /// `--splat-history-blend`, and it wins in both cases -- that override is
    /// the only way to A/B the two accumulators against each other, so it must
    /// not be quietly overruled by the DLSS rule.
    pub history_blend_override: Option<f32>,
    /// How far the resolve pass searches for cover when filling an interior
    /// hole, in output pixels. 0 disables the fill.
    ///
    /// Stochastic splatting cannot cover every pixel: a pixel is painted only
    /// if some point lands in it, and 16 passes reaches 99.5%, not 100%. The
    /// misses inside an opaque photograph let whatever sits behind the
    /// billboard show through it, so they are filled from surrounding samples.
    ///
    /// The radius has to be a knob rather than a constant because hole SIZE
    /// scales with the projected gaussian size, and so with how close the
    /// camera is. Measured on a real sidecar, the furthest a hole pixel sits
    /// from covered pixels:
    ///
    ///   zoom   holes   max distance to cover   largest cluster
    ///   0.5x       2                       1                 1
    ///     1x     215                       1                 9
    ///     2x    5875                       3                78
    ///     4x   49808                       5               282
    ///
    /// That is about 1.3 * zoom, so no fixed radius works at every distance.
    /// 8 covers past the 4x case; the search exits at the first covered pixel
    /// it finds, so the usual cost is the same as a 3x3 kernel regardless.
    pub fill_radius: i32,
    /// Gaussians budgeted per covered screen pixel, the level-of-detail knob.
    ///
    /// Trades frame rate against TEMPORAL STABILITY. A fitted gaussian seen
    /// from a distance is far smaller than a pixel, so the stochastic sampler
    /// places its couple of points almost at random; too few gaussians per
    /// pixel and the pixel alternates between the billboard and whatever is
    /// behind it, frame to frame, which reads as see-through fizzle.
    ///
    /// See [`lod::prefix_for_screen_area`] for the measurements behind the
    /// default.
    pub gaussians_per_pixel: f32,
    /// Offset the camera by a sub-pixel amount each frame.
    ///
    /// Required by any external temporal upscaler (DLSS, FSR, XeSS): the
    /// upscaler reconstructs detail by combining frames that sampled the scene
    /// at DIFFERENT sub-pixel positions, and with a still camera and no jitter
    /// every frame samples the identical positions, leaving it nothing to
    /// reconstruct from. It also sharpens the built-in history blend, which
    /// otherwise only averages noise away.
    ///
    /// On by default because it costs nothing and helps both consumers, and a
    /// flag because it must be switchable off to A/B a suspected temporal
    /// artifact against it.
    pub jitter: bool,
}

/// Temporal accumulation weight when nothing else decides it.
///
/// An effective ~10-frame average, which is what makes a stochastic frame look
/// resolved rather than noisy. Far above Bevy's own TAA (0.1) because the input
/// is genuinely noisy rather than merely aliased.
pub const DEFAULT_HISTORY_BLEND: f32 = 0.9;

impl Default for SplatSettings {
    fn default() -> Self {
        Self {
            // 6 GiB / 18 B ~ 358M, far past what a frame can splat. 96M
            // gaussians is ~1.7 GiB and holds ~7300 images at the default
            // quality, which is already past the BC7 budget's image count.
            gaussian_capacity: 96_000_000,
            billboard_capacity: 16_384,
            max_points: 48_000_000,
            max_points_per_gaussian: 1 << 16,
            supersampling_factor: 1,
            pass_count: 16,
            unbiased_sampling: false,
            point_density: 1.0,
            history_blend_override: None,
            fill_radius: 8,
            gaussians_per_pixel: 8.0,
            jitter: true,
        }
    }
}

impl SplatSettings {
    /// Temporal accumulation weight to resolve with, given who consumes the
    /// frame.
    ///
    /// DLSS is a temporal accumulator, and a better one than ours. Running both
    /// over the same jittered frames leaves DLSS reconstructing from sub-pixel
    /// offsets our blend has already partly resolved -- it is told an
    /// `InJitterOffset` the frame no longer honours -- and that mismatch is
    /// what wobbles billboard edges. So under DLSS ours stands down entirely
    /// and the upscaler does the accumulating.
    ///
    /// Only the TEMPORAL half stands down. The hole fill
    /// (`fill_from_neighbours`) is spatial, and DLSS wants holes closed before
    /// it sees them, so it keeps running either way.
    ///
    /// An explicit `--splat-history-blend` overrides both branches, because
    /// A/B-ing our accumulator against DLSS's is exactly what that flag is for.
    pub fn history_blend(&self, dlss_state: &dlss::DlssState) -> f32 {
        if let Some(explicit) = self.history_blend_override {
            return explicit;
        }
        if dlss_state.is_active() {
            0.0
        } else {
            DEFAULT_HISTORY_BLEND
        }
    }

    /// Bytes the gaussian buffer will occupy.
    pub fn gaussian_buffer_bytes(&self) -> u64 {
        u64::from(self.gaussian_capacity) * spatial_splat::BYTES_PER_GAUSSIAN as u64
    }

    /// Sizes the gaussian buffer to a VRAM budget in MiB, leaving the other
    /// buffers' fixed cost out of the way.
    pub fn with_budget_mib(mut self, budget_mib: u32) -> Self {
        let budget = u64::from(budget_mib) * 1024 * 1024;
        let capacity = budget / spatial_splat::BYTES_PER_GAUSSIAN as u64;
        self.gaussian_capacity = capacity.min(u64::from(u32::MAX)) as u32;
        // The work list is 4 B per point and is a frame-time bound, not a
        // storage bound, so it is capped independently of the budget.
        self.max_points = self
            .max_points
            .min(self.gaussian_capacity.saturating_mul(4));
        self
    }
}

/// Sub-pixel camera offset for `frame`, in pixels, within [-0.5, 0.5].
///
/// A Halton sequence rather than random offsets: it is low-discrepancy, so any
/// prefix of it covers the pixel evenly instead of clumping the way independent
/// uniform draws do. Clumping would leave parts of the pixel unsampled for
/// several frames running, which is exactly the sub-pixel information a
/// temporal upscaler exists to recover. Bases 2 and 3 on the two axes is the
/// standard choice, and matches what `dlss_wgpu` itself suggests.
///
/// `phase_count` sets the period. 8 is right at native resolution and is what
/// DLSS itself uses there; upscaling needs more, because each output pixel is
/// reconstructed from a larger area and therefore needs more distinct
/// sub-pixel positions to pin down. See [`jitter_phase_count`].
pub(crate) fn halton_jitter(frame: u32, phase_count: u32) -> Vec2 {
    let index = frame % phase_count.max(1);
    Vec2::new(halton(index, 2) - 0.5, halton(index, 3) - 0.5)
}

/// The jitter this frame was rendered with, in render pixels.
///
/// Called from three places that MUST agree: the splat uniform build, the mesh
/// `TemporalJitter` prepare system, and the DLSS node reporting to NGX.
/// Deriving it from the same inputs guarantees they match without a frame of
/// staleness creeping in.
pub(crate) fn frame_jitter_for(jitter_enabled: bool, state: &dlss::DlssState, frame: u32) -> Vec2 {
    if !jitter_enabled {
        return Vec2::ZERO;
    }
    halton_jitter(frame, jitter_phase_count(state))
}

pub(crate) fn frame_jitter(settings: &SplatSettings, state: &dlss::DlssState, frame: u32) -> Vec2 {
    frame_jitter_for(settings.jitter, state, frame)
}

/// How many distinct sub-pixel offsets the jitter sequence should cycle
/// through.
///
/// Native rendering wants 8. DLSS wants `8 * ratio^2` where ratio is the
/// upscale factor -- NVIDIA's own recommendation, and exactly the rule
/// `dlss_wgpu`'s own `suggested_jitter` implements. The square is the point:
/// upscaling by 2x in each axis means each output pixel draws on 4x the input
/// area, so it needs 4x the distinct positions to resolve.
///
/// Reimplemented rather than called because the jitter has to be known where
/// the projection is sheared, which is in the splat prepare step, and the SDK
/// feature lives in the render graph node. Deriving it from the resolutions --
/// which both places have -- keeps the two in lockstep without threading the
/// feature through.
///
/// Capped because the sequence also sets how long the image takes to converge
/// after a camera cut, and an extreme performance mode would otherwise ask for
/// a period long enough to be visible as slow sharpening.
///
/// Ray Reconstruction raises the floor to 32 whatever the ratio -- see
/// `DlssFeature::min_jitter_phases` -- so DLAA under RR does not cycle through
/// the native 8.
pub(crate) fn jitter_phase_count(state: &dlss::DlssState) -> u32 {
    const NATIVE_PHASES: u32 = 8;
    const MAX_PHASES: u32 = 64;
    let Some(resolutions) = state.active else {
        return NATIVE_PHASES;
    };
    let min_phases = resolutions.feature.min_jitter_phases();
    if resolutions.render.x == 0 {
        return min_phases;
    }
    let ratio = resolutions.upscaled.x as f32 / resolutions.render.x as f32;
    ((NATIVE_PHASES as f32 * ratio * ratio).ceil() as u32).clamp(min_phases, MAX_PHASES)
}

/// The `index`th value of the radical-inverse (van der Corput) sequence in
/// `base`, in [0, 1).
///
/// Index 0 maps to 0.0, so the first frame of each period is unjittered.
fn halton(index: u32, base: u32) -> f32 {
    let mut result = 0.0f32;
    let mut fraction = 1.0f32 / base as f32;
    let mut remaining = index;
    while remaining > 0 {
        result += (remaining % base) as f32 * fraction;
        remaining /= base;
        fraction /= base as f32;
    }
    result
}

/// Applies a pixel-space jitter to a projection matrix.
///
/// The offset goes on the clip-space translation terms, which is a shear of
/// the view frustum rather than a movement of the camera: the eye stays put
/// and only the sampling grid shifts, so the jitter introduces no parallax.
/// Moving the camera transform instead would.
///
/// Pixels convert to clip units as `2 / dimension`, because clip space spans
/// [-1, 1] across the whole image.
///
/// Both terms are negated relative to the naive reading, for two independent
/// reasons that must not be confused. X is negated because a right-handed
/// projection puts `-z_view` in `w`, so adding to `z_axis` contributes
/// `offset * z_view` to a clip coordinate that is then divided by `-z_view` --
/// the divide flips the sign. Y is negated a SECOND time on top of that,
/// because pixel Y grows downwards while clip Y grows upwards; the two
/// cancel, which is why the Y term ends up positive.
///
/// A sign error here is not a compile error and does not look broken -- it
/// samples the mirror-image sub-pixel positions, which an upscaler reads as
/// motion that disagrees with the motion vectors. `jitter_shifts_the_projected_image_by_exactly_that_many_pixels`
/// measures the actual shift for exactly this reason, and caught this.
fn jittered_clip_from_view(projection: Mat4, jitter_pixels: Vec2, size: UVec2) -> Mat4 {
    if jitter_pixels == Vec2::ZERO || size.x == 0 || size.y == 0 {
        return projection;
    }
    let mut jittered = projection;
    jittered.z_axis.x -= 2.0 * jitter_pixels.x / size.x as f32;
    jittered.z_axis.y += 2.0 * jitter_pixels.y / size.y as f32;
    jittered
}

/// One resident image: its span in the gaussian buffer and how it is placed.
#[derive(Clone, Copy, Debug)]
pub struct ResidentSplat {
    pub span: SplatSpan,
    /// True number of uploaded gaussian records (may be 1 less than `span.len`
    /// when `SpanAllocator` rounded the reservation up to `SLOT_ALIGNMENT`).
    pub gaussian_count: u32,
    /// Aspect-corrected extent of the billboard quad in world units.
    pub extent: Vec2,
    /// World transform, refreshed each frame as billboards turn to face the
    /// camera.
    pub transform: Mat4,
    /// Gaussians to splat this frame, from the LOD selection
    /// (`<= gaussian_count`).
    pub active_count: u32,
}

/// Everything resident on the GPU right now, and the allocator that placed it.
#[derive(Resource)]
pub struct SplatResidency {
    allocator: SpanAllocator,
    max_billboards: usize,
    images: HashMap<usize, ResidentSplat>,
    /// Uploads waiting for the render world to copy them into the buffer.
    /// Drained every frame during extraction.
    pending_uploads: Vec<(SplatSpan, Vec<u8>)>,
}

impl SplatResidency {
    pub fn new(settings: &SplatSettings) -> Self {
        Self {
            allocator: SpanAllocator::new(settings.gaussian_capacity),
            max_billboards: (settings.billboard_capacity as usize).max(1),
            images: HashMap::new(),
            pending_uploads: Vec::new(),
        }
    }

    pub fn resident_count(&self) -> usize {
        self.images.len()
    }

    pub fn allocated_gaussians(&self) -> u32 {
        self.allocator.allocated_slots()
    }

    pub fn capacity(&self) -> u32 {
        self.allocator.capacity()
    }

    /// Maximum single-image record count that can ever be allocated after
    /// `SLOT_ALIGNMENT` rounding.
    pub fn usable_capacity(&self) -> u32 {
        self.allocator.usable_capacity()
    }

    /// Whether a single image with `gaussian_count` records could ever fit in
    /// an empty residency buffer under `SpanAllocator`'s alignment rules.
    pub fn can_ever_fit(&self, gaussian_count: u32) -> bool {
        SpanAllocator::required_slots(gaussian_count)
            .is_some_and(|slots| slots <= self.allocator.capacity())
    }

    /// Whether one additional billboard carrying `gaussian_count` records fits
    /// into currently free space without evicting any resident.
    pub fn can_fit(&self, gaussian_count: u32) -> bool {
        self.images.len() < self.max_billboards && self.allocator.can_allocate(gaussian_count)
    }

    /// Largest span that could still be allocated; see [`SplatStats`].
    pub fn largest_free_run(&self) -> u32 {
        self.allocator.largest_free_run()
    }

    pub fn contains(&self, image_id: usize) -> bool {
        self.images.contains_key(&image_id)
    }

    pub fn get(&self, image_id: usize) -> Option<&ResidentSplat> {
        self.images.get(&image_id)
    }

    /// Returns true if releasing the unique resident `victims` leaves room for
    /// one additional billboard carrying `gaussian_count` gaussians.
    pub fn can_fit_after_removing(&self, victims: &[usize], gaussian_count: u32) -> bool {
        if !self.can_ever_fit(gaussian_count) {
            return false;
        }
        let mut seen = HashSet::with_capacity(victims.len());
        let mut removed = 0usize;
        let mut simulated = self.allocator.clone();
        for &victim in victims {
            if !seen.insert(victim) {
                continue;
            }
            if let Some(resident) = self.images.get(&victim) {
                simulated.release(resident.span);
                removed += 1;
            }
        }
        let remaining = self.images.len().saturating_sub(removed);
        if remaining >= self.max_billboards {
            return false;
        }
        simulated.allocate(gaussian_count).is_some()
    }

    /// Admits an image, reserving space and queueing its records for upload.
    ///
    /// Returns `None` when no single free run is large enough or the resident
    /// billboard instance buffer is already at capacity. The caller evicts and
    /// retries rather than this silently dropping the image.
    pub fn insert(
        &mut self,
        image_id: usize,
        records: &[u8],
        extent: Vec2,
        transform: Mat4,
    ) -> Option<ResidentSplat> {
        let count = u32::try_from(records.len() / spatial_splat::BYTES_PER_GAUSSIAN).ok()?;
        if count == 0 {
            return None;
        }
        // Re-admitting a resident image would leak its previous span.
        if let Some(existing) = self.images.get(&image_id) {
            return Some(*existing);
        }
        if self.images.len() >= self.max_billboards {
            return None;
        }
        let span = self.allocator.allocate(count)?;
        let resident = ResidentSplat {
            span,
            gaussian_count: count,
            extent,
            transform,
            active_count: count,
        };
        self.images.insert(image_id, resident);
        self.pending_uploads.push((span, records.to_vec()));
        Some(resident)
    }

    /// Evicts an image and returns its span to the free list.
    pub fn remove(&mut self, image_id: usize) -> bool {
        let Some(resident) = self.images.remove(&image_id) else {
            return false;
        };
        // An upload still queued for a span being freed must not land: it
        // would write into whatever image is admitted there next.
        self.pending_uploads
            .retain(|(span, _)| *span != resident.span);
        self.allocator.release(resident.span);
        true
    }

    /// Updates the per-frame placement of a resident image.
    pub fn update_placement(&mut self, image_id: usize, transform: Mat4, active_count: u32) {
        if let Some(resident) = self.images.get_mut(&image_id) {
            resident.transform = transform;
            // Never past the true uploaded record count: `span.len` may include
            // a 1-slot alignment padding record containing stale bytes from an
            // evicted image.
            resident.active_count = active_count.min(resident.gaussian_count);
        }
    }

    pub fn iter(&self) -> impl Iterator<Item = (&usize, &ResidentSplat)> {
        self.images.iter()
    }

    pub fn take_pending_uploads(&mut self) -> Vec<(SplatSpan, Vec<u8>)> {
        std::mem::take(&mut self.pending_uploads)
    }
}

/// The instance list and uploads for one frame, handed to the render world.
#[derive(Resource, Default, Clone)]
pub struct ExtractedSplats {
    pub instances: Vec<BillboardInstance>,
    pub uploads: Vec<(u32, Vec<u8>)>,
    pub view: Mat4,
    pub view_projection: Mat4,
    pub projection: Mat4,
    pub near_plane: f32,
    pub far_plane: f32,
    pub frame: u32,
    /// Total gaussians the instance list references, for the metrics panel.
    pub active_gaussians: u64,
}

/// Live counters for the debug panel and the benchmark report.
#[derive(Resource, Default, Clone, Copy, Debug)]
pub struct SplatStats {
    pub resident_images: usize,
    pub resident_gaussians: u32,
    pub gaussian_capacity: u32,
    pub visible_billboards: usize,
    pub active_gaussians: u64,
    /// Largest span still allocatable.
    ///
    /// Reported separately from free space because fragmentation can leave
    /// plenty free in total but nothing large enough for one image, and the
    /// two want different responses -- raise the budget versus compact.
    pub largest_free_run: u32,
    /// Sidecar reads in flight.
    pub loads_in_flight: usize,
    /// Local non-video catalog images eligible to load `.splat` sidecars.
    pub eligible_images: usize,
    /// Images with no sidecar, or whose sidecar failed to parse. A large value
    /// here means the encoder has not been run over this catalog, which
    /// otherwise looks identical to a renderer that is simply not working.
    pub images_without_sidecars: usize,
}

/// Fixed handle for the splat shader.
///
/// The WGSL is compiled into the binary rather than loaded from disk: it is
/// part of the renderer, not user content, and a missing file at runtime would
/// be a much worse failure than a larger executable.
const SPLAT_SHADER_HANDLE: Handle<Shader> = uuid_handle!("53504c41-545f-4d41-494e-5f5348414445");

/// Fixed handle for the composite shader, for the same reason.
const SPLAT_COMPOSITE_SHADER_HANDLE: Handle<Shader> =
    uuid_handle!("53504c41-545f-434f-4d50-4f5349544501");

/// Carries the composite shader handle into the render world, where the
/// pipeline that uses it is built.
#[derive(Resource, Clone, ExtractResource)]
pub struct SplatCompositeShader(pub Handle<Shader>);

/// Fixed handle for the motion-field debug shader.
#[cfg(feature = "dlss")]
const SPLAT_MOTION_DEBUG_SHADER_HANDLE: Handle<Shader> =
    uuid_handle!("53504c41-545f-4d4f-5449-4f4e44454201");

/// Carries the motion-debug shader handle into the render world.
#[cfg(feature = "dlss")]
#[derive(Resource, Clone, ExtractResource)]
pub struct SplatMotionDebugShader(pub Handle<Shader>);

#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
struct SplatPassLabel;

/// Render-graph node running the five compute passes.
struct SplatNode;

impl Node for SplatNode {
    fn run(
        &self,
        _graph: &mut RenderGraphContext,
        render_context: &mut RenderContext,
        world: &World,
    ) -> Result<(), NodeRunError> {
        if !world
            .get_resource::<SplatActive>()
            .is_some_and(|active| active.0)
        {
            return Ok(());
        }
        let Some(resources) = world.get_resource::<SplatRenderResources>() else {
            return Ok(());
        };
        let Some(extracted) = world.get_resource::<ExtractedSplats>() else {
            return Ok(());
        };
        let pipelines = world.resource::<SplatPipelines>();
        let cache = world.resource::<PipelineCache>();
        let settings = world.resource::<SplatSettings>();

        // Pipelines compile asynchronously; until every one is ready the pass
        // is skipped rather than run half-built.
        let (Some(clear), Some(preprocess), Some(splat), Some(resolve)) = (
            cache.get_compute_pipeline(pipelines.clear),
            cache.get_compute_pipeline(pipelines.preprocess),
            cache.get_compute_pipeline(pipelines.splat),
            cache.get_compute_pipeline(pipelines.resolve),
        ) else {
            return Ok(());
        };
        let Some(bind_groups) = resources.bind_groups.as_ref() else {
            return Ok(());
        };

        let encoder = render_context.command_encoder();
        let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
            label: Some("gaussian splat passes"),
            timestamp_writes: None,
        });
        pass.set_bind_group(0, &bind_groups.data, &[]);
        pass.set_bind_group(1, &bind_groups.output, &[]);

        let buffer_pixels = resources.buffer_size.x * resources.buffer_size.y;

        // Each 1D pass is spread over a 2D grid: a dispatch beyond 65535
        // workgroups in one dimension is rejected outright, and a supersampled
        // frame or a full work list is far past that.
        let dispatch_1d = |pass: &mut ComputePass, threads: u32| {
            let (x, y) =
                pipeline::dispatch_grid(pipeline::workgroup_count(threads, WORKGROUP_SIZE));
            pass.dispatch_workgroups(x, y, 1);
        };

        pass.set_pipeline(clear);
        dispatch_1d(
            &mut pass,
            buffer_pixels * resources.buffers.image_pass_count,
        );

        // Nothing resident: the clear still ran, so the resolve below writes a
        // fully transparent frame and the scene composites unchanged.
        let gaussian_extent = resources.dispatch_gaussians;
        if gaussian_extent > 0 {
            pass.set_pipeline(preprocess);
            dispatch_1d(&mut pass, gaussian_extent);

            // The real point count is only known on the GPU, so the dispatch
            // covers the work list capacity and each thread exits early past
            // the counter. An indirect dispatch would avoid the empty threads;
            // they cost a bounds check each, which is not worth the extra
            // buffer and barrier.
            pass.set_pipeline(splat);
            dispatch_1d(&mut pass, settings.max_points);
        }

        pass.set_pipeline(resolve);
        pass.dispatch_workgroups(
            resources.output_size.x.div_ceil(8),
            resources.output_size.y.div_ceil(8),
            1,
        );

        drop(pass);

        let _ = extracted;
        Ok(())
    }
}

/// Bind groups, rebuilt only when the textures they reference change.
struct SplatBindGroups {
    data: BindGroup,
    output: BindGroup,
}

/// Render-world GPU state.
#[derive(Resource)]
struct SplatRenderResources {
    buffers: SplatBuffers,
    bind_groups: Option<SplatBindGroups>,
    color_texture: Handle<Image>,
    depth_texture: Handle<Image>,
    buffer_size: UVec2,
    output_size: UVec2,
    /// Highest gaussian slot any instance references, so the preprocess
    /// dispatch covers the resident set rather than the whole capacity.
    dispatch_gaussians: u32,
    /// Last frame's JITTERED view-projection, for reprojecting the history
    /// buffer -- which was rendered with that jitter applied.
    previous_view_projection: Mat4,
    /// Last frame's UNJITTERED view-projection, for motion vectors, which an
    /// external upscaler wants in unjittered screen space.
    previous_unjittered_view_projection: Mat4,
    /// Which history textures the current bind group was built against, so a
    /// swap rebuilds it.
    history_color_texture: Handle<Image>,
}

/// Concurrent sidecar reads.
///
/// Higher than the billboard path's decode concurrency because a sidecar read
/// has no decode behind it, so these threads spend their time waiting on the
/// disk -- which is exactly where this design wants the bottleneck.
const SPLAT_LOAD_CONCURRENCY: usize = 24;

/// Whether the splat layer needs its own target-sized output texture.
///
/// Only the LAYER-ONLY DLSS path does, and only once DLSS has been configured
/// for the current `target_size`. When the whole view is upscaled the composite
/// runs before the upscale and draws into the view target, so a second
/// full-size texture would be allocated, written and never read.
fn needs_upscaled_texture(
    dlss_state: &dlss::DlssState,
    dlss_config: &dlss::DlssConfig,
    target_size: UVec2,
) -> bool {
    !dlss_config.view_upscaling
        && dlss_state
            .active
            .is_some_and(|resolutions| resolutions.upscaled == target_size)
}

/// Creates, resizes, or frees the storage textures the resolve pass writes
/// into. Kept absent while Gaussian splats are disabled so default billboard
/// sessions allocate zero splat textures.
#[allow(clippy::too_many_arguments)]
fn manage_splat_textures(
    mut commands: Commands,
    mut images: ResMut<Assets<Image>>,
    active: Res<SplatActive>,
    textures: Option<Res<SplatTextures>>,
    windows: Query<&Window, With<bevy::window::PrimaryWindow>>,
    render_resolution: Option<Res<spatial_viewer_ui::RenderResolutionSettings>>,
    dlss_state: Res<dlss::DlssState>,
    dlss_config: Res<dlss::DlssConfig>,
) {
    if !active.0 {
        if let Some(previous) = textures {
            remove_splat_textures(&mut images, &previous);
            commands.remove_resource::<SplatTextures>();
        }
        return;
    }

    let window_size = windows
        .single()
        .map(|window| window.resolution.physical_size())
        .unwrap_or(UVec2::new(1600, 1000));
    let target_size = render_resolution
        .as_deref()
        .map(|settings| settings.target_size(window_size))
        .unwrap_or(window_size);
    if target_size.x == 0 || target_size.y == 0 {
        return;
    }

    let size = dlss_state.render_size(target_size);
    let upscale = needs_upscaled_texture(&dlss_state, &dlss_config, target_size);
    if let Some(existing) = textures {
        // All three have to match: DLSS turning on changes the render size AND
        // adds the upscaled target, and DLSS turning off removes it again.
        if existing.size == size
            && existing.window_size == target_size
            && existing.upscaled.is_some() == upscale
        {
            return;
        }
        remove_splat_textures(&mut images, &existing);
    }

    commands.insert_resource(new_splat_textures(&mut images, size, target_size, upscale));
}

fn remove_splat_textures(images: &mut Assets<Image>, textures: &SplatTextures) {
    images.remove(textures.color.id());
    images.remove(textures.depth.id());
    images.remove(textures.history_color.id());
    images.remove(textures.history_depth.id());
    images.remove(textures.motion.id());
    if let Some(upscaled) = &textures.upscaled {
        images.remove(upscaled.id());
    }
}

/// Builds the texture set for a given render and window resolution.
///
/// The two differ only under DLSS, which renders small and presents large.
/// `upscaled` exists only in that case: without DLSS the composite reads
/// `color` and a second full-size texture would be pure waste.
fn new_splat_textures(
    images: &mut Assets<Image>,
    size: UVec2,
    window_size: UVec2,
    upscale: bool,
) -> SplatTextures {
    let size = size.max(UVec2::ONE);
    let window_size = window_size.max(UVec2::ONE);
    let extent = Extent3d {
        width: size.x,
        height: size.y,
        depth_or_array_layers: 1,
    };
    let make = |format, fill: &[u8]| {
        let mut image = Image::new_fill(
            extent,
            TextureDimension::D2,
            fill,
            format,
            bevy::asset::RenderAssetUsages::RENDER_WORLD,
        );
        image.texture_descriptor.usage = TextureUsages::STORAGE_BINDING
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_SRC;
        image
    };
    let upscaled = upscale.then(|| {
        let mut image = Image::new_fill(
            Extent3d {
                width: window_size.x,
                height: window_size.y,
                depth_or_array_layers: 1,
            },
            TextureDimension::D2,
            &[0, 0, 0, 0],
            TextureFormat::Rgba8Unorm,
            bevy::asset::RenderAssetUsages::RENDER_WORLD,
        );
        // DLSS clears and writes this as a storage image, the composite samples
        // it, and `COPY_DST` also allows a fallback blit if DLSS encode fails.
        image.texture_descriptor.usage = TextureUsages::STORAGE_BINDING
            | TextureUsages::TEXTURE_BINDING
            | TextureUsages::COPY_DST;
        images.add(image)
    });
    let zero_motion = [0u8; 8];
    SplatTextures {
        color: images.add(make(TextureFormat::Rgba8Unorm, &[0, 0, 0, 0])),
        depth: images.add(make(TextureFormat::R32Float, &0f32.to_le_bytes())),
        // Rg32Float rather than the Rg16Float a rasterizer would use: this is
        // a screen-space delta in PIXELS, and half precision has only ~11 bits
        // of mantissa, which quantises a sub-pixel motion at 4K badly enough
        // to matter to an upscaler working at that scale.
        motion: images.add(make(TextureFormat::Rg32Float, &zero_motion)),
        history_color: images.add(make(TextureFormat::Rgba8Unorm, &[0, 0, 0, 0])),
        history_depth: images.add(make(TextureFormat::R32Float, &0f32.to_le_bytes())),
        upscaled,
        size,
        window_size,
    }
}

/// Swaps the write pair with the history pair.
///
/// Runs in the main world once per frame, so the resolve pass always samples
/// the pair it wrote last frame. Alpha 0 in a freshly created history texture
/// means the first frame's reprojection finds no valid sample and falls back to
/// the un-accumulated estimate, which is correct rather than a special case.
fn swap_splat_history(textures: Option<ResMut<SplatTextures>>) {
    let Some(mut textures) = textures else {
        return;
    };
    let textures = &mut *textures;
    std::mem::swap(&mut textures.color, &mut textures.history_color);
    std::mem::swap(&mut textures.depth, &mut textures.history_depth);
}

/// The read-only resources `prepare_composite_bind_group` needs.
///
/// Bundled for the same reason `SplatPrepareContext` is: the system otherwise
/// takes more parameters than clippy's threshold allows, and a `SystemParam`
/// groups them without changing what is borrowed.
#[derive(bevy::ecs::system::SystemParam)]
struct CompositePrepareContext<'w, 's> {
    active: Option<Res<'w, SplatActive>>,
    device: Res<'w, RenderDevice>,
    queue: Res<'w, RenderQueue>,
    pipeline: Res<'w, composite::SplatCompositePipeline>,
    resources: Option<Res<'w, SplatRenderResources>>,
    textures: Option<Res<'w, SplatTextures>>,
    extracted: Res<'w, ExtractedSplats>,
    gpu_images: Res<'w, RenderAssets<GpuImage>>,
    dlss_config: Option<Res<'w, dlss::DlssConfig>>,
    dlss_state: Option<Res<'w, dlss::DlssState>>,
    views: Query<
        'w,
        's,
        Option<&'static bevy::camera::MainPassResolutionOverride>,
        With<composite::SplatCompositeCamera>,
    >,
}

/// Builds the composite bind group from the current splat textures.
fn prepare_composite_bind_group(
    mut commands: Commands,
    context: CompositePrepareContext,
    mut uniform_buffer: Local<Option<Buffer>>,
) {
    let CompositePrepareContext {
        active,
        device,
        queue,
        pipeline,
        resources,
        textures,
        extracted,
        gpu_images,
        dlss_config,
        dlss_state,
        views,
    } = context;
    if !active.as_deref().is_some_and(|active| active.0) {
        commands.remove_resource::<composite::SplatCompositeBindGroup>();
        *uniform_buffer = None;
        return;
    }
    if resources
        .as_deref()
        .is_none_or(|res| res.bind_groups.is_none())
    {
        commands.remove_resource::<composite::SplatCompositeBindGroup>();
        return;
    }
    let Some(textures) = textures else {
        commands.remove_resource::<composite::SplatCompositeBindGroup>();
        return;
    };
    // Only sample `textures.upscaled` on frames where layer-only DLSS is
    // actually configured to write it (between `SplatPassLabel` and
    // `CameraDriverLabel`) AND all textures have landed on the GPU. On a
    // transition frame where DLSS changed size or turned off before `MainWorld`
    // resized `SplatTextures`, fall back to THIS frame's `textures.color`
    // scaled to the composite viewport so color and depth stay paired.
    let layer_gpu_ready = dlss::splat_textures_ready_on_gpu(&textures, &gpu_images, true);
    let layer_dlss_ready = cfg!(feature = "dlss")
        && dlss::layer_upscale_ready_for_frame(
            dlss_config.as_deref(),
            dlss_state.as_deref(),
            active.as_deref(),
            Some(textures.as_ref()),
            layer_gpu_ready,
        )
        .is_some();
    let color_handle = if layer_dlss_ready {
        textures.upscaled.as_ref().unwrap_or(&textures.color)
    } else {
        &textures.color
    };
    let (Some(color), Some(depth), Some(motion)) = (
        gpu_images.get(color_handle),
        gpu_images.get(&textures.depth),
        gpu_images.get(&textures.motion),
    ) else {
        commands.remove_resource::<composite::SplatCompositeBindGroup>();
        return;
    };

    let buffer = uniform_buffer.get_or_insert_with(|| {
        device.create_buffer(&BufferDescriptor {
            label: Some("splat composite uniforms"),
            // near, far, color_scale.xy, depth_scale.xy
            size: 24,
            usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    });
    let (color_scale, depth_scale) = if layer_dlss_ready {
        let depth_scale = if textures.window_size.x > 0 && textures.window_size.y > 0 {
            textures.size.as_vec2() / textures.window_size.as_vec2()
        } else {
            Vec2::ONE
        };
        (Vec2::ONE, depth_scale)
    } else {
        let present_size = if dlss_config.as_deref().is_some_and(|cfg| cfg.view_upscaling) {
            views
                .iter()
                .next()
                .flatten()
                .map(|ov| ov.0)
                .unwrap_or(textures.window_size)
        } else {
            textures.window_size
        };
        let scale = if present_size.x > 0 && present_size.y > 0 {
            textures.size.as_vec2() / present_size.as_vec2()
        } else {
            Vec2::ONE
        };
        (scale, scale)
    };
    let uniforms = [
        extracted.near_plane.to_bits(),
        extracted.far_plane.to_bits(),
        color_scale.x.to_bits(),
        color_scale.y.to_bits(),
        depth_scale.x.to_bits(),
        depth_scale.y.to_bits(),
    ];
    queue.write_buffer(buffer, 0, bytemuck::cast_slice(&uniforms));

    commands.insert_resource(composite::SplatCompositeBindGroup(
        device.create_bind_group(
            Some("splat composite"),
            &pipeline.layout,
            &[
                BindGroupEntry {
                    binding: 0,
                    resource: BindingResource::TextureView(&color.texture_view),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&depth.texture_view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: buffer.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 3,
                    resource: BindingResource::TextureView(&motion.texture_view),
                },
            ],
        ),
    ));
}

/// Extracts [`SplatTextures`] into the render world and removes it as soon as
/// the main world drops it.
///
/// Bevy's built-in `ExtractResourcePlugin` only copies when the source resource
/// exists, leaving the render-world copy alive with strong `Handle<Image>`
/// clones after `MainWorld` removes the resource -- which prevents
/// `Assets<Image>::remove` from evicting the GPU textures when splats turn off.
fn extract_splat_textures(mut commands: Commands, main_world: Res<MainWorld>) {
    if let Some(textures) = main_world.get_resource::<SplatTextures>() {
        commands.insert_resource(textures.clone());
    } else {
        commands.remove_resource::<SplatTextures>();
    }
}

/// Handles to the textures the resolve pass writes and the composite reads.
///
/// Two colour/depth pairs, not one. The resolve pass reads the PREVIOUS frame's
/// result while writing this one's, and a texture cannot be bound for storage
/// write and sampled read in the same dispatch. `history` is last frame's pair;
/// the two swap after every frame.
#[derive(Resource, Clone)]
pub struct SplatTextures {
    pub color: Handle<Image>,
    pub depth: Handle<Image>,
    pub history_color: Handle<Image>,
    pub history_depth: Handle<Image>,
    /// Per-pixel screen-space motion, in output pixels, pointing from this
    /// frame's position back to the previous frame's.
    ///
    /// Written by the resolve pass from the same reprojection the history
    /// blend uses, so an external upscaler and the internal accumulator agree
    /// about where a surface point came from. Not swapped: only the current
    /// frame's motion is ever read.
    pub motion: Handle<Image>,
    /// DLSS's upscaled output, at window resolution, read by the composite.
    ///
    /// Present only when DLSS is driving; otherwise the composite reads
    /// `color` directly and this is `None`. Keeping it separate from `color`
    /// rather than resizing that one in place is what lets the two paths
    /// coexist: `color` is always at RENDER resolution, this is always at
    /// window resolution, and neither changes meaning depending on a flag.
    pub upscaled: Option<Handle<Image>>,
    /// Resolution the splat passes render at.
    ///
    /// Equal to `window_size` normally. Under DLSS it is the smaller size DLSS
    /// asked for -- which is the entire point, since the splat passes are the
    /// frame's cost.
    pub size: UVec2,
    /// Resolution the composite presents at, i.e. the window.
    pub window_size: UVec2,
}

pub struct SplatPlugin {
    pub settings: SplatSettings,
    pub initially_active: bool,
}

impl Plugin for SplatPlugin {
    fn build(&self, app: &mut App) {
        // `common.wgsl` is prepended rather than `#import`ed so the shared
        // math lives in one file without depending on Bevy's import resolver,
        // which would need the sources registered as separate assets.
        let source = format!(
            "{}\n{}",
            include_str!("shaders/common.wgsl"),
            include_str!("shaders/splat.wgsl")
        );
        {
            let mut shaders = app.world_mut().resource_mut::<Assets<Shader>>();
            // `insert` can only fail on an index handle whose generation went
            // stale. Both of these are fixed UUID handles, which Bevy
            // documents as never erroring, so the result carries no
            // information -- but it is asserted rather than dropped, because a
            // silently missing shader would show up as an empty screen.
            shaders
                .insert(
                    SPLAT_SHADER_HANDLE.id(),
                    Shader::from_wgsl(source, "spatial_viewer/src/splat/shaders/splat.wgsl"),
                )
                .expect("the splat shader's UUID handle cannot have a stale generation");
            shaders
                .insert(
                    SPLAT_COMPOSITE_SHADER_HANDLE.id(),
                    Shader::from_wgsl(
                        include_str!("shaders/composite.wgsl"),
                        "spatial_viewer/src/splat/shaders/composite.wgsl",
                    ),
                )
                .expect("the composite shader's UUID handle cannot have a stale generation");
            #[cfg(feature = "dlss")]
            shaders
                .insert(
                    SPLAT_MOTION_DEBUG_SHADER_HANDLE.id(),
                    Shader::from_wgsl(
                        include_str!("shaders/motion_debug.wgsl"),
                        "spatial_viewer/src/splat/shaders/motion_debug.wgsl",
                    ),
                )
                .expect("the motion debug shader's UUID handle cannot have a stale generation");
        }

        app.insert_resource(SplatActive(self.initially_active))
            .init_resource::<SplatCapability>()
            .insert_resource(self.settings.clone())
            .insert_resource(SplatResidency::new(&self.settings))
            .init_resource::<SplatStats>()
            .insert_resource(SplatCompositeShader(SPLAT_COMPOSITE_SHADER_HANDLE))
            .init_resource::<systems::SplatPointList>()
            .insert_resource(systems::SplatLoadQueue::new(SPLAT_LOAD_CONCURRENCY))
            .add_plugins(bevy::render::extract_component::ExtractComponentPlugin::<
                composite::SplatCompositeCamera,
            >::default())
            .add_plugins(ExtractResourcePlugin::<SplatActive>::default())
            .add_plugins(ExtractResourcePlugin::<SplatSettings>::default())
            .add_plugins(ExtractResourcePlugin::<SplatCompositeShader>::default());
        #[cfg(feature = "dlss")]
        app.insert_resource(SplatMotionDebugShader(SPLAT_MOTION_DEBUG_SHADER_HANDLE))
            .add_plugins(ExtractResourcePlugin::<SplatMotionDebugShader>::default());
        app
            // NOT extracted. `DlssState` is PRODUCED in the render world, by
            // the node that owns the DLSS feature, and travels the other way:
            // extracting it would copy the main world's stale value over the
            // render world's real one every frame, which left the render size
            // permanently reporting "no DLSS" while DLSS was in fact running.
            // `write_back_dlss_state` carries it back instead.
            //
            // The capability and `DlssConfig` DO go main -> render, because
            // that is where they originate.
            .add_plugins(bevy::render::extract_component::ExtractComponentPlugin::<
                composite::ViewUpscalingCamera,
            >::default())
            .add_plugins(bevy::render::extract_component::ExtractComponentPlugin::<
                dlss5::Dlss5Camera,
            >::default())
            .add_plugins(ExtractResourcePlugin::<dlss::DlssCapability>::default())
            .add_plugins(ExtractResourcePlugin::<dlss::DlssConfig>::default())
            .add_plugins(ExtractResourcePlugin::<dlss5::Dlss5Capability>::default())
            .add_plugins(ExtractResourcePlugin::<dlss5::Dlss5Config>::default())
            .init_resource::<dlss::DlssConfig>()
            .init_resource::<dlss::DlssRuntimeError>()
            .init_resource::<dlss::DlssState>()
            .init_resource::<dlss5::Dlss5Config>()
            .init_resource::<dlss5::Dlss5RuntimeState>()
            .add_systems(
                Update,
                (
                    manage_splat_textures,
                    (
                        systems::sync_splat_points,
                        systems::receive_splat_loads,
                        systems::schedule_splat_loads,
                        systems::update_splat_placements,
                        swap_splat_history,
                    )
                        .chain()
                        .run_if(|active: Res<SplatActive>| active.0),
                )
                    .chain()
                    .in_set(SplatUpdateSet),
            );
    }

    fn finish(&self, app: &mut App) {
        // The device only exists once the render app has initialised, which is
        // why support and buffer limits are negotiated here rather than in
        // `build`. Naming the feature in `WgpuSettings` instead would
        // hard-panic on an adapter that lacks it, which is exactly the case
        // this needs to survive.
        let (supported, max_storage_binding, max_buffer_size) = app
            .get_sub_app(RenderApp)
            .and_then(|render_app| render_app.world().get_resource::<RenderDevice>())
            .map(|device| {
                let limits = device.limits();
                (
                    device_supports_splatting(device),
                    u64::from(limits.max_storage_buffer_binding_size),
                    limits.max_buffer_size,
                )
            })
            .unwrap_or((false, 0, 0));
        app.world_mut().insert_resource(SplatCapability {
            probed: true,
            supported,
            max_storage_buffer_binding_size: max_storage_binding,
            max_buffer_size,
        });
        if supported {
            // Negotiate CPU residency and GPU storage capacities up front so
            // `SplatResidency` can never admit spans or billboard counts that
            // exceed the device's storage binding or buffer limits.
            let mut negotiated = app.world().resource::<SplatSettings>().clone();
            let (gaussian_capacity, billboard_capacity, max_points) =
                pipeline::negotiate_capacities(&negotiated, max_storage_binding, max_buffer_size);
            if gaussian_capacity < negotiated.gaussian_capacity {
                let requested = negotiated.gaussian_buffer_bytes() / (1024 * 1024);
                let granted = u64::from(gaussian_capacity)
                    * u64::from(pipeline::BYTES_PER_GAUSSIAN)
                    / (1024 * 1024);
                eprintln!(
                    "Splat gaussian budget reduced from {requested} MiB to {granted} MiB: \
                     a single storage buffer binding cannot exceed {} MiB on this device",
                    max_storage_binding.min(max_buffer_size) / (1024 * 1024)
                );
            }
            negotiated.gaussian_capacity = gaussian_capacity;
            negotiated.billboard_capacity = billboard_capacity;
            negotiated.max_points = max_points;
            let residency = SplatResidency::new(&negotiated);
            app.world_mut().insert_resource(negotiated);
            app.world_mut().insert_resource(residency);
        } else {
            let requested = app
                .world()
                .get_resource::<SplatActive>()
                .is_some_and(|active| active.0);
            if requested {
                eprintln!(
                    "GPU does not support 64-bit atomics (SHADER_INT64 + \
                     SHADER_INT64_ATOMIC_MIN_MAX); the splat renderer needs them for its \
                     depth resolve. Falling back to the billboard renderer."
                );
            }
            app.world_mut().insert_resource(SplatActive(false));
        }

        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };

        // Whole-view DLSS works independently of 64-bit atomics (including on
        // the standard billboard renderer), so its render systems and graph
        // node are registered even when Gaussian splats are unsupported.
        render_app
            .init_resource::<dlss::DlssState>()
            .init_resource::<dlss::DlssRuntimeError>()
            .init_resource::<dlss5::Dlss5RenderState>()
            .add_systems(
                ExtractSchedule,
                (extract_splat_textures, dlss5::write_back_dlss5_state),
            )
            .add_systems(
                Render,
                (dlss5::prepare_dlss5_state, dlss5::prepare_dlss5_view_usages)
                    .chain()
                    .in_set(RenderSystems::ManageViews)
                    .before(bevy::render::view::prepare_view_targets),
            );
        #[cfg(feature = "dlss")]
        render_app
            .init_resource::<dlss::DlssRenderState>()
            .insert_resource(SplatMotionDebugShader(SPLAT_MOTION_DEBUG_SHADER_HANDLE))
            // Publish this frame's DLSS state BEFORE view preparation so the
            // resolution override, view targets, view uniforms (jitter), and
            // upscale node all consume the same frame's resolutions.
            .add_systems(
                Render,
                (
                    dlss::prepare_dlss_state,
                    composite::prepare_view_resolution_override,
                    composite::prepare_view_upscaling_textures,
                    composite::prepare_view_jitter,
                )
                    .chain()
                    .in_set(RenderSystems::ManageViews)
                    .before(bevy::render::view::prepare_view_targets),
            );
        #[cfg(not(feature = "dlss"))]
        render_app.add_systems(
            Render,
            (
                composite::prepare_view_resolution_override,
                composite::prepare_view_upscaling_textures,
                composite::prepare_view_jitter,
            )
                .chain()
                .in_set(RenderSystems::ManageViews)
                .before(bevy::render::view::prepare_view_targets),
        );
        // ExtractSchedule is the one schedule with access to both worlds, so
        // the render world's DLSS state is handed back to the main world here.
        #[cfg(feature = "dlss")]
        {
            use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
            use bevy::render::render_graph::{RenderGraphExt, ViewNodeRunner};
            render_app
                .add_systems(ExtractSchedule, dlss::write_back_dlss_state)
                // Whole-view DLSS runs in `Core3d` after `EndMainPass` (so both
                // meshes and the splat composite are merged into `ViewTarget`,
                // depth, and prepass motion) and before DLSS 5 and `Tonemapping`.
                .add_render_graph_node::<ViewNodeRunner<dlss::DlssViewUpscaleNode>>(
                    Core3d,
                    dlss::DlssUpscaleLabel,
                )
                .add_render_graph_node::<ViewNodeRunner<dlss5::Dlss5ViewNode>>(
                    Core3d,
                    dlss5::Dlss5Label,
                )
                .add_render_graph_edges(
                    Core3d,
                    (
                        Node3d::EndMainPass,
                        dlss::DlssUpscaleLabel,
                        dlss5::Dlss5Label,
                        Node3d::Tonemapping,
                    ),
                );
        }
        #[cfg(not(feature = "dlss"))]
        {
            use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
            use bevy::render::render_graph::{RenderGraphExt, ViewNodeRunner};
            render_app
                .add_render_graph_node::<ViewNodeRunner<dlss5::Dlss5ViewNode>>(
                    Core3d,
                    dlss5::Dlss5Label,
                )
                .add_render_graph_edges(
                    Core3d,
                    (Node3d::EndMainPass, dlss5::Dlss5Label, Node3d::Tonemapping),
                );
        }

        if !supported {
            return;
        }

        // Built in `finish` rather than `build`: the pipelines need the
        // negotiated RenderDevice, which does not exist until the render app
        // has initialised.
        let pipelines = {
            let world = render_app.world();
            SplatPipelines::new(
                world.resource::<RenderDevice>(),
                world.resource::<PipelineCache>(),
                SPLAT_SHADER_HANDLE,
            )
        };
        render_app
            .insert_resource(pipelines)
            .insert_resource(SplatCompositeShader(SPLAT_COMPOSITE_SHADER_HANDLE))
            .init_resource::<ExtractedSplats>()
            .init_resource::<composite::SplatCompositePipeline>()
            .add_systems(ExtractSchedule, systems::extract_splats)
            .add_systems(
                Render,
                (
                    prepare_splat_resources,
                    composite::prepare_composite_pipeline,
                    prepare_composite_bind_group,
                )
                    .chain()
                    .in_set(RenderSystems::PrepareBindGroups),
            );

        {
            let mut graph = render_app.world_mut().resource_mut::<RenderGraph>();
            graph.add_node(SplatPassLabel, SplatNode);
            // The splat compute passes (and layer-only DLSS when active) must
            // finish before any camera renders so `SplatCompositeNode` inside
            // `Core3d` always samples THIS frame's resolved/upscaled colour
            // paired with THIS frame's depth.
            #[cfg(feature = "dlss")]
            {
                graph.add_node(dlss::SplatLayerDlssLabel, dlss::SplatLayerDlssNode);
                graph.add_node_edge(SplatPassLabel, dlss::SplatLayerDlssLabel);
                graph.add_node_edge(
                    dlss::SplatLayerDlssLabel,
                    bevy::render::graph::CameraDriverLabel,
                );
            }
            #[cfg(not(feature = "dlss"))]
            graph.add_node_edge(SplatPassLabel, bevy::render::graph::CameraDriverLabel);
        }
        composite::add_composite_node(render_app);
        #[cfg(feature = "dlss")]
        {
            use bevy::core_pipeline::core_3d::graph::{Core3d, Node3d};
            use bevy::render::render_graph::RenderGraphExt;
            render_app
                .init_resource::<composite::MotionDebugPipeline>()
                .add_render_graph_node::<bevy::render::render_graph::ViewNodeRunner<composite::MotionDebugNode>>(
                    Core3d,
                    composite::MotionDebugLabel,
                )
                .add_render_graph_edges(
                    Core3d,
                    (
                        composite::SplatCompositeLabel,
                        composite::MotionDebugLabel,
                        Node3d::EndMainPass,
                    ),
                );
        }
    }
}

/// Builds the render-world resources once the device and shaders exist.
#[derive(bevy::ecs::system::SystemParam)]
struct SplatPrepareContext<'w> {
    active: Option<Res<'w, SplatActive>>,
    device: Res<'w, RenderDevice>,
    queue: Res<'w, RenderQueue>,
    settings: Res<'w, SplatSettings>,
    gpu_images: Res<'w, RenderAssets<GpuImage>>,
    extracted: ResMut<'w, ExtractedSplats>,
    textures: Option<Res<'w, SplatTextures>>,
    pipelines: Option<Res<'w, SplatPipelines>>,
    dlss_config: Option<Res<'w, dlss::DlssConfig>>,
    /// Sets the jitter phase count, and hence how many sub-pixel positions the
    /// sequence walks before repeating.
    dlss_state: Option<Res<'w, dlss::DlssState>>,
}

fn prepare_splat_resources(
    mut commands: Commands,
    context: SplatPrepareContext,
    mut resources: Option<ResMut<SplatRenderResources>>,
    mut last_oversized_viewport: Local<Option<UVec2>>,
) {
    let SplatPrepareContext {
        active,
        device,
        queue,
        settings,
        gpu_images,
        mut extracted,
        textures,
        pipelines,
        dlss_config,
        dlss_state,
    } = context;
    if !active.as_deref().is_some_and(|active| active.0) {
        if resources.is_some() {
            commands.remove_resource::<SplatRenderResources>();
        }
        *last_oversized_viewport = None;
        extracted.uploads.clear();
        return;
    }
    let (Some(textures), Some(pipelines)) = (textures, pipelines) else {
        if let Some(existing) = resources.as_deref_mut() {
            existing.bind_groups = None;
        }
        commands.remove_resource::<composite::SplatCompositeBindGroup>();
        return;
    };
    let (Some(color), Some(depth), Some(history_color), Some(history_depth), Some(motion)) = (
        gpu_images.get(&textures.color),
        gpu_images.get(&textures.depth),
        gpu_images.get(&textures.history_color),
        gpu_images.get(&textures.history_depth),
        gpu_images.get(&textures.motion),
    ) else {
        // The textures have not finished uploading (Bevy enforces a per-frame
        // texture upload budget); clear any stale bind groups so neither the
        // compute passes nor the composite reuse bindings from an old size.
        // Pending gaussian uploads stay buffered in `extracted.uploads`.
        if let Some(existing) = resources.as_deref_mut() {
            existing.bind_groups = None;
        }
        commands.remove_resource::<composite::SplatCompositeBindGroup>();
        return;
    };

    let buffer_size = textures.size * settings.supersampling_factor;
    let buffer_pixels = buffer_size.x.saturating_mul(buffer_size.y);

    let mut created_resources = None;
    let resources = match resources.as_deref_mut() {
        Some(existing) => existing,
        None => {
            let Some(buffers) = SplatBuffers::new(&device, &settings, buffer_pixels) else {
                if *last_oversized_viewport != Some(buffer_size) {
                    *last_oversized_viewport = Some(buffer_size);
                    warn!(
                        "Splat image buffer at {}x{} exceeds this device's storage buffer limit \
                         even at 1 pass; skipping splat render",
                        buffer_size.x, buffer_size.y
                    );
                }
                commands.remove_resource::<composite::SplatCompositeBindGroup>();
                // Keep pending gaussian uploads buffered so they land once DLSS
                // negotiates a smaller render resolution (or are discarded if
                // splats turn off).
                return;
            };
            created_resources.insert(SplatRenderResources {
                buffers,
                bind_groups: None,
                color_texture: textures.color.clone(),
                depth_texture: textures.depth.clone(),
                buffer_size,
                output_size: textures.size,
                dispatch_gaussians: 0,
                previous_view_projection: extracted.view_projection,
                previous_unjittered_view_projection: extracted.view_projection,
                history_color_texture: textures.history_color.clone(),
            })
        }
    };

    // The image buffer is the one resource sized from the WINDOW and quality
    // pass count rather than from fixed startup limits, so it has to follow a
    // resize or live quality change.
    let image_resized = match resources
        .buffers
        .resize_image(&device, &settings, buffer_pixels)
    {
        pipeline::ImageResizeOutcome::Unchanged => false,
        pipeline::ImageResizeOutcome::Resized => true,
        pipeline::ImageResizeOutcome::ExceedsDeviceLimit => {
            if *last_oversized_viewport != Some(buffer_size) {
                *last_oversized_viewport = Some(buffer_size);
                warn!(
                    "Splat image buffer at {}x{} exceeds this device's storage buffer limit \
                     even at 1 pass; skipping splat render",
                    buffer_size.x, buffer_size.y
                );
            }
            // Clear stale bind groups so neither the compute pass nor composite
            // run on this oversized frame, while keeping the resident gaussian
            // buffer and pending uploads intact if DLSS negotiates a smaller
            // render size on the next frame (if splats turn off instead, the
            // `!active` branch above tears everything down).
            resources.bind_groups = None;
            commands.remove_resource::<composite::SplatCompositeBindGroup>();
            return;
        }
    };
    *last_oversized_viewport = None;

    // Uploads first: an instance must never reference a span whose bytes have
    // not landed, or it would splat whatever the buffer held before.
    for (span_start, records) in extracted.uploads.drain(..) {
        resources
            .buffers
            .write_gaussians(&queue, span_start, &records);
    }

    let instance_count = extracted
        .instances
        .len()
        .min(resources.buffers.billboard_capacity as usize);
    let active_instances = &extracted.instances[..instance_count];
    queue.write_buffer(
        &resources.buffers.billboards,
        0,
        bytemuck::cast_slice(active_instances),
    );

    // The preprocess dispatch covers exactly the slots the instances span, so
    // an almost-empty scene does not pay for the whole capacity. Computed
    // before the uniform because the shader is told this bound explicitly --
    // it used to infer it from a per-gaussian buffer's `arrayLength`, which
    // reported the whole CAPACITY rather than the resident extent.
    resources.dispatch_gaussians = active_instances
        .iter()
        .map(|instance| instance.gaussian_offset + instance.gaussian_count)
        .max()
        .unwrap_or(0)
        .min(resources.buffers.gaussian_capacity);

    // Only adopt DLSS's jitter phase count and history stand-down on frames
    // where DLSS actually runs against these exact GPU-resident `SplatTextures`,
    // keeping splat jitter in lockstep with meshes and NGX across transitions.
    let upscaled_gpu_ready = textures
        .upscaled
        .as_ref()
        .is_some_and(|upscaled| gpu_images.get(upscaled).is_some());
    let effective_dlss = dlss::dlss_state_for_splat_frame(
        dlss_config.as_deref(),
        dlss_state.as_deref(),
        active.as_deref(),
        Some(textures.as_ref()),
        true,
        upscaled_gpu_ready,
    );
    let jitter = frame_jitter(&settings, &effective_dlss, extracted.frame);
    let jittered_projection = jittered_clip_from_view(extracted.projection, jitter, textures.size);
    let jittered_view_projection = jittered_projection * extracted.view;

    let uniforms = SplatUniforms {
        view: extracted.view.to_cols_array_2d(),
        view_projection: jittered_view_projection.to_cols_array_2d(),
        projection: jittered_projection.to_cols_array_2d(),
        buffer_size: [buffer_size.x, buffer_size.y],
        output_size: [textures.size.x, textures.size.y],
        near_plane: extracted.near_plane,
        far_plane: extracted.far_plane,
        frame: extracted.frame,
        billboard_count: instance_count as u32,
        supersampling_factor: settings.supersampling_factor,
        pass_count: resources.buffers.image_pass_count,
        max_points_per_gaussian: settings.max_points_per_gaussian,
        max_points: resources.buffers.max_points,
        // Every 1D pass is dispatched on this grid, so one width serves them
        // all; the shader's `flat_index` undoes it.
        dispatch_grid_width: pipeline::MAX_WORKGROUPS_PER_DIMENSION,
        unbiased_sampling: u32::from(settings.unbiased_sampling),
        point_density: settings.point_density,
        gaussian_extent: resources.dispatch_gaussians,
        previous_view_projection: resources.previous_view_projection.to_cols_array_2d(),
        // Inverted from the JITTERED matrix, because it unprojects a pixel
        // this frame actually rendered, and that pixel sits where the jitter
        // put it.
        inverse_view_projection: jittered_view_projection.inverse().to_cols_array_2d(),
        history_blend: settings.history_blend(&effective_dlss),
        fill_radius: settings.fill_radius,
        jitter_pixels: jitter.to_array(),
        unjittered_view_projection: extracted.view_projection.to_cols_array_2d(),
        previous_unjittered_view_projection: resources
            .previous_unjittered_view_projection
            .to_cols_array_2d(),
    };
    // Remembered for the NEXT frame's reprojection. Stored after the uniform is
    // built so this frame still sees the previous value. Both spaces are kept:
    // the jittered one for the history blend, whose texture was rendered with
    // that jitter, and the unjittered one for motion vectors.
    resources.previous_view_projection = jittered_view_projection;
    resources.previous_unjittered_view_projection = extracted.view_projection;
    queue.write_buffer(
        &resources.buffers.uniforms,
        0,
        bytemuck::bytes_of(&uniforms),
    );

    // The history pair swaps every frame, so the bind group must be rebuilt
    // every frame too. Comparing the handle rather than assuming a swap keeps
    // this correct if the swap is ever conditional.
    let textures_changed = image_resized
        || resources.color_texture != textures.color
        || resources.depth_texture != textures.depth
        || resources.history_color_texture != textures.history_color
        || resources.output_size != textures.size
        // A resize replaces the image buffer, so the bind group still points
        // at the freed one until it is rebuilt.
        || resources.buffer_size != buffer_size;
    if resources.bind_groups.is_none() || textures_changed {
        resources.color_texture = textures.color.clone();
        resources.depth_texture = textures.depth.clone();
        resources.history_color_texture = textures.history_color.clone();
        resources.output_size = textures.size;
        resources.buffer_size = buffer_size;
        resources.bind_groups = Some(SplatBindGroups {
            data: device.create_bind_group(
                Some("splat data"),
                &pipelines.data_layout,
                &[
                    BindGroupEntry {
                        binding: 0,
                        resource: resources.buffers.uniforms.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: resources.buffers.gaussians.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: resources.buffers.billboards.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: resources.buffers.work_list.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: resources.buffers.counters.as_entire_binding(),
                    },
                    BindGroupEntry {
                        binding: 5,
                        resource: resources.buffers.image.as_entire_binding(),
                    },
                ],
            ),
            output: device.create_bind_group(
                Some("splat output"),
                &pipelines.output_layout,
                &[
                    BindGroupEntry {
                        binding: 0,
                        resource: BindingResource::TextureView(&color.texture_view),
                    },
                    BindGroupEntry {
                        binding: 1,
                        resource: BindingResource::TextureView(&depth.texture_view),
                    },
                    BindGroupEntry {
                        binding: 2,
                        resource: BindingResource::TextureView(&history_color.texture_view),
                    },
                    BindGroupEntry {
                        binding: 3,
                        resource: BindingResource::TextureView(&history_depth.texture_view),
                    },
                    BindGroupEntry {
                        binding: 4,
                        resource: BindingResource::TextureView(&motion.texture_view),
                    },
                ],
            ),
        });
    }
    if let Some(created) = created_resources {
        commands.insert_resource(created);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn records(count: usize) -> Vec<u8> {
        vec![0u8; count * spatial_splat::BYTES_PER_GAUSSIAN]
    }

    fn residency(capacity: u32) -> SplatResidency {
        SplatResidency::new(&SplatSettings {
            gaussian_capacity: capacity,
            ..Default::default()
        })
    }

    #[test]
    fn admitting_an_image_reserves_exactly_its_gaussian_count() {
        let mut residency = residency(1_000);
        let resident = residency
            .insert(7, &records(250), Vec2::ONE, Mat4::IDENTITY)
            .expect("space for 250");

        assert_eq!(resident.span.len, 250);
        assert_eq!(residency.allocated_gaussians(), 250);
        assert!(residency.contains(7));
    }

    #[test]
    fn eviction_returns_the_space_for_reuse() {
        let mut residency = residency(300);
        residency
            .insert(1, &records(300), Vec2::ONE, Mat4::IDENTITY)
            .expect("fills the buffer");
        assert!(residency
            .insert(2, &records(1), Vec2::ONE, Mat4::IDENTITY)
            .is_none());

        assert!(residency.remove(1));
        assert_eq!(residency.allocated_gaussians(), 0);
        assert!(residency
            .insert(2, &records(300), Vec2::ONE, Mat4::IDENTITY)
            .is_some());
    }

    #[test]
    fn a_full_buffer_refuses_rather_than_overwriting() {
        let mut residency = residency(100);
        residency
            .insert(1, &records(100), Vec2::ONE, Mat4::IDENTITY)
            .expect("fills the buffer");

        // Must be None, not a span overlapping the resident image.
        assert!(residency
            .insert(2, &records(50), Vec2::ONE, Mat4::IDENTITY)
            .is_none());
        assert_eq!(residency.resident_count(), 1);
    }

    #[test]
    fn re_admitting_a_resident_image_does_not_leak_its_span() {
        let mut residency = residency(1_000);
        let first = residency
            .insert(3, &records(100), Vec2::ONE, Mat4::IDENTITY)
            .expect("first");
        let second = residency
            .insert(3, &records(100), Vec2::ONE, Mat4::IDENTITY)
            .expect("second");

        assert_eq!(first.span, second.span);
        assert_eq!(residency.allocated_gaussians(), 100);
    }

    #[test]
    fn evicting_cancels_an_upload_that_has_not_landed_yet() {
        // The upload queue holds raw bytes addressed by span. If an eviction
        // left one queued, it would write into whichever image is admitted at
        // that span next -- one image wearing another's pixels, a frame later.
        let mut residency = residency(1_000);
        residency
            .insert(1, &records(100), Vec2::ONE, Mat4::IDENTITY)
            .expect("insert");
        residency.remove(1);

        assert!(
            residency.take_pending_uploads().is_empty(),
            "an evicted image's upload must be cancelled"
        );
    }

    #[test]
    fn the_lod_prefix_can_never_run_past_the_span() {
        // A prefix longer than the span would splat the *next* image's
        // gaussians, which reads as one picture bleeding into another.
        let mut residency = residency(1_000);
        residency
            .insert(1, &records(100), Vec2::ONE, Mat4::IDENTITY)
            .expect("insert");

        residency.update_placement(1, Mat4::IDENTITY, 10_000);

        let resident = residency.get(1).expect("resident");
        assert_eq!(resident.active_count, 100);
    }

    #[test]
    fn an_empty_file_is_refused() {
        let mut residency = residency(1_000);
        assert!(residency
            .insert(1, &[], Vec2::ONE, Mat4::IDENTITY)
            .is_none());
        assert_eq!(residency.resident_count(), 0);
    }

    #[test]
    fn a_failed_insert_leaves_the_records_intact_for_a_retry() {
        // The admission loop evicts and retries on failure. An earlier
        // signature moved the records in and dropped them on failure, so the
        // retry uploaded an empty image -- a permanently blank billboard that
        // looked like a load that never finished.
        let mut residency = residency(100);
        let payload = records(80);
        residency
            .insert(1, &records(100), Vec2::ONE, Mat4::IDENTITY)
            .expect("fills the buffer");

        assert!(residency
            .insert(2, &payload, Vec2::ONE, Mat4::IDENTITY)
            .is_none());
        assert_eq!(payload.len(), 80 * spatial_splat::BYTES_PER_GAUSSIAN);

        residency.remove(1);
        let retried = residency
            .insert(2, &payload, Vec2::ONE, Mat4::IDENTITY)
            .expect("fits after eviction");
        assert_eq!(
            retried.span.len, 80,
            "the retry must upload the real records"
        );
    }

    #[test]
    fn removing_an_absent_image_is_not_an_error() {
        let mut residency = residency(100);
        assert!(!residency.remove(42));
    }

    #[test]
    fn a_budget_sizes_the_gaussian_buffer_to_match() {
        let settings = SplatSettings::default().with_budget_mib(1_024);
        let bytes = settings.gaussian_buffer_bytes();

        assert!(
            bytes <= 1_024 * 1024 * 1024,
            "buffer must fit the budget, got {bytes} bytes"
        );
        // And must not be trivially small -- a rounding slip here would look
        // like a working renderer that can hold almost nothing.
        assert!(
            bytes > 1_000 * 1024 * 1024,
            "budget mostly unused: {bytes} bytes"
        );
    }

    #[test]
    fn the_jitter_sequence_covers_the_pixel_without_leaving_it() {
        // Every offset must stay inside the pixel it belongs to, or a sample
        // is attributed to the wrong one.
        for frame in 0..64 {
            let jitter = halton_jitter(frame, 8);
            assert!(
                (-0.5..=0.5).contains(&jitter.x) && (-0.5..=0.5).contains(&jitter.y),
                "frame {frame} jittered outside its pixel: {jitter:?}"
            );
        }

        // And the sequence must actually SPREAD. A jitter that repeated one
        // offset would compile, run, and silently give a temporal upscaler
        // nothing to reconstruct from -- the failure this guards is invisible
        // at runtime.
        let offsets: Vec<Vec2> = (0..8).map(|frame| halton_jitter(frame, 8)).collect();
        for (index, first) in offsets.iter().enumerate() {
            for second in &offsets[index + 1..] {
                assert!(
                    first.distance(*second) > 1.0e-3,
                    "the 8-frame sequence repeats an offset: {first:?}"
                );
            }
        }

        // Both quadrants of each axis get used, so the reconstruction is not
        // biased to one side of the pixel.
        assert!(offsets.iter().any(|offset| offset.x < 0.0));
        assert!(offsets.iter().any(|offset| offset.x > 0.0));
        assert!(offsets.iter().any(|offset| offset.y < 0.0));
        assert!(offsets.iter().any(|offset| offset.y > 0.0));
    }

    #[test]
    fn jitter_shifts_the_projected_image_by_exactly_that_many_pixels() {
        // The whole point is a sub-pixel SHIFT of a known size. Getting the
        // matrix term or the pixels-to-clip scale wrong still produces a
        // plausible picture that merely samples the wrong places, so this
        // measures the shift rather than inspecting the matrix.
        let size = UVec2::new(1600, 1000);
        let projection =
            Mat4::perspective_infinite_reverse_rh(std::f32::consts::FRAC_PI_4, 1.6, 0.1);
        let jitter = Vec2::new(0.25, -0.375);
        let jittered = jittered_clip_from_view(projection, jitter, size);

        // A point in front of the camera, off-centre so both axes are
        // exercised.
        let point = Vec3::new(0.7, -0.4, -5.0);
        let to_pixels = |matrix: Mat4| {
            let clip = matrix * point.extend(1.0);
            let ndc = clip.truncate() / clip.w;
            Vec2::new(
                (ndc.x * 0.5 + 0.5) * size.x as f32,
                (0.5 - ndc.y * 0.5) * size.y as f32,
            )
        };

        let shift = to_pixels(jittered) - to_pixels(projection);
        assert!(
            (shift - jitter).length() < 1.0e-3,
            "expected a {jitter:?} pixel shift, measured {shift:?}"
        );
    }

    #[test]
    fn the_meshes_are_jittered_to_the_same_sub_pixel_place_as_the_splats() {
        // Under whole-view upscaling one DLSS `jitter_offset` describes the
        // WHOLE frame, so the two halves of that frame must be sampled at the
        // same sub-pixel position. The splats shear their own projection
        // (`jittered_clip_from_view`); the meshes go through Bevy's view
        // uniform, which shears by `TemporalJitter::jitter_projection` -- the
        // same shear in the opposite direction, which is why
        // `prepare_view_jitter` inserts the NEGATED offset.
        //
        // That negation is the kind of claim a comment cannot settle: both
        // signs render a perfectly plausible picture, and disagreeing by one
        // jitter offset reads as geometry lagging the camera rather than as
        // anything obviously broken. So this measures the resulting pixel
        // shift of a projected point, the same way
        // `jitter_shifts_the_projected_image_by_exactly_that_many_pixels`
        // does, and requires the two to land in the same place.
        let size = UVec2::new(800, 500);
        let projection =
            Mat4::perspective_infinite_reverse_rh(std::f32::consts::FRAC_PI_4, 1.6, 0.1);
        let point = Vec3::new(0.7, -0.4, -5.0);
        let to_pixels = |matrix: Mat4| {
            let clip = matrix * point.extend(1.0);
            let ndc = clip.truncate() / clip.w;
            Vec2::new(
                (ndc.x * 0.5 + 0.5) * size.x as f32,
                (0.5 - ndc.y * 0.5) * size.y as f32,
            )
        };

        // Every phase of the sequence, not one sample: a sign error on one
        // axis cancels at the phases where that axis happens to be near zero.
        for frame in 0..32 {
            let jitter = halton_jitter(frame, 32);

            let splats = jittered_clip_from_view(projection, jitter, size);

            let mut meshes = projection;
            bevy::render::camera::TemporalJitter { offset: -jitter }
                .jitter_projection(&mut meshes, size.as_vec2());

            let disagreement = (to_pixels(splats) - to_pixels(meshes)).length();
            assert!(
                disagreement < 1.0e-3,
                "frame {frame}: the splats and meshes are jittered to different \
                 sub-pixel positions ({jitter:?} vs the negated offset), which \
                 DLSS cannot reconcile from one jitter_offset -- measured \
                 {disagreement} pixels apart"
            );
        }
    }

    #[test]
    fn a_zero_jitter_leaves_the_projection_untouched() {
        // The disabled path must be bit-identical, so `--splat-jitter off` is
        // a true A/B baseline rather than a subtly different render.
        let projection =
            Mat4::perspective_infinite_reverse_rh(std::f32::consts::FRAC_PI_4, 1.6, 0.1);
        assert_eq!(
            jittered_clip_from_view(projection, Vec2::ZERO, UVec2::new(1600, 1000)),
            projection
        );
    }

    #[test]
    fn dlss_stands_our_temporal_accumulator_down() {
        // Two temporal filters stacked over one jitter sequence is the recipe
        // for wobbling edges: our blend partly resolves the sub-pixel offset,
        // then DLSS reconstructs from an `InJitterOffset` the frame no longer
        // honours. Under DLSS there must be exactly one accumulator, and it is
        // DLSS's -- so ours reports zero.
        let settings = SplatSettings::default();
        let active = dlss::DlssState::active_only(dlss::DlssResolutions {
            render: UVec2::new(800, 500),
            upscaled: UVec2::new(1600, 1000),
            feature: dlss::DlssFeature::SuperResolution,
        });
        assert_eq!(settings.history_blend(&active), 0.0);
        // Natively ours is the only accumulator, so it keeps its full weight.
        assert_eq!(
            settings.history_blend(&dlss::DlssState::OFF),
            DEFAULT_HISTORY_BLEND
        );
    }

    #[test]
    fn an_explicit_history_blend_outranks_the_dlss_rule() {
        // `--splat-history-blend` exists to A/B our accumulator against DLSS's.
        // If the DLSS rule overruled it, the interesting half of that
        // comparison -- both accumulators running -- would be unreachable and
        // the flag would silently do nothing under `--dlss`.
        let settings = SplatSettings {
            history_blend_override: Some(0.9),
            ..SplatSettings::default()
        };
        let active = dlss::DlssState::active_only(dlss::DlssResolutions {
            render: UVec2::new(800, 500),
            upscaled: UVec2::new(1600, 1000),
            feature: dlss::DlssFeature::SuperResolution,
        });
        assert_eq!(settings.history_blend(&active), 0.9);
        // And an explicit 0 natively is likewise honoured, rather than being
        // mistaken for "unset" the way a bare f32 default would.
        let disabled = SplatSettings {
            history_blend_override: Some(0.0),
            ..SplatSettings::default()
        };
        assert_eq!(disabled.history_blend(&dlss::DlssState::OFF), 0.0);
    }

    #[test]
    fn the_jitter_period_grows_with_the_upscale_ratio() {
        // NVIDIA's rule is 8 * ratio^2: an output pixel reconstructed from a
        // larger input area needs proportionally more distinct sub-pixel
        // positions. Getting this wrong does not fail -- DLSS just
        // reconstructs from fewer samples than it was designed around, which
        // reads as softness rather than as an error, so it is asserted.
        assert_eq!(jitter_phase_count(&dlss::DlssState::OFF), 8);

        let at = |render: u32, upscaled: u32| {
            jitter_phase_count(&dlss::DlssState::active_only(dlss::DlssResolutions {
                render: UVec2::new(render, render),
                upscaled: UVec2::new(upscaled, upscaled),
                feature: dlss::DlssFeature::SuperResolution,
            }))
        };

        // DLAA renders at native, so it stays at the native period.
        assert_eq!(at(1600, 1600), 8);
        // 2x in each axis is 4x the area, so 4x the phases.
        assert_eq!(at(800, 1600), 32);
        // And the cap holds at extreme ratios rather than letting convergence
        // after a camera cut become visibly slow.
        assert_eq!(at(200, 1600), 64);
    }

    #[test]
    fn ray_reconstruction_cycles_through_at_least_32_jitter_positions() {
        // The RR guide asks for at least 32 phases at every ratio, so the
        // ratio rule only takes over above it.
        let at = |render: u32, upscaled: u32| {
            jitter_phase_count(&dlss::DlssState::active_only(dlss::DlssResolutions {
                render: UVec2::new(render, render),
                upscaled: UVec2::new(upscaled, upscaled),
                feature: dlss::DlssFeature::RayReconstruction,
            }))
        };
        assert_eq!(at(1600, 1600), 32);
        assert_eq!(at(1067, 1600), 32);
        assert_eq!(at(200, 1600), 64);
    }

    #[test]
    fn the_render_size_ignores_a_stale_dlss_state() {
        // The textures are sized from `DlssState` one frame after the render
        // world publishes it, so on a resize there is a frame where the state
        // describes the OLD window. Rendering at that size into the new
        // textures would scale the image rather than fail, so the stale state
        // must be refused.
        let state = dlss::DlssState::active_only(dlss::DlssResolutions {
            render: UVec2::new(800, 500),
            upscaled: UVec2::new(1600, 1000),
            feature: dlss::DlssFeature::SuperResolution,
        });
        assert_eq!(
            state.render_size(UVec2::new(1600, 1000)),
            UVec2::new(800, 500)
        );
        // A different window: fall back to full resolution, which is always
        // safe, until the state catches up.
        assert_eq!(
            state.render_size(UVec2::new(2560, 1440)),
            UVec2::new(2560, 1440)
        );
    }

    #[test]
    fn residency_enforces_billboard_capacity_limit() {
        let mut residency = SplatResidency::new(&SplatSettings {
            gaussian_capacity: 1_000,
            billboard_capacity: 2,
            ..Default::default()
        });
        assert!(residency
            .insert(1, &records(10), Vec2::ONE, Mat4::IDENTITY)
            .is_some());
        assert!(residency
            .insert(2, &records(10), Vec2::ONE, Mat4::IDENTITY)
            .is_some());
        assert!(
            residency
                .insert(3, &records(10), Vec2::ONE, Mat4::IDENTITY)
                .is_none(),
            "residency must refuse admissions past the billboard instance buffer capacity"
        );
        assert!(residency.can_fit_after_removing(&[2], 10));
        assert!(!residency.can_fit_after_removing(&[], 10));
    }

    #[test]
    fn can_fit_after_removing_ignores_duplicate_victims_and_checks_spans() {
        let mut residency = SplatResidency::new(&SplatSettings {
            gaussian_capacity: 100,
            billboard_capacity: 4,
            ..Default::default()
        });
        residency
            .insert(1, &records(60), Vec2::ONE, Mat4::IDENTITY)
            .expect("first");
        residency
            .insert(2, &records(40), Vec2::ONE, Mat4::IDENTITY)
            .expect("second");

        assert!(!residency.can_fit_after_removing(&[2, 2], 50));
        assert!(residency.can_fit_after_removing(&[1], 50));
        assert!(residency.can_fit_after_removing(&[2, 1], 100));
        assert!(!residency.can_fit_after_removing(&[2, 1], 102));
    }

    #[test]
    fn odd_sized_sidecar_never_exposes_padding_slot() {
        let mut residency = residency(100);
        let resident = residency
            .insert(1, &records(3), Vec2::ONE, Mat4::IDENTITY)
            .expect("insert odd-sized sidecar");
        assert_eq!(resident.span.len, 4, "span is padded to 2-slot alignment");
        assert_eq!(
            resident.gaussian_count, 3,
            "true uploaded record count is preserved separately from span.len"
        );
        assert_eq!(
            resident.active_count, 3,
            "initial active count must never include the uninitialized padding slot"
        );

        residency.update_placement(1, Mat4::IDENTITY, 4);
        assert_eq!(
            residency.get(1).expect("resident").active_count,
            3,
            "LOD clamping must stop at gaussian_count rather than span.len"
        );
    }
}
