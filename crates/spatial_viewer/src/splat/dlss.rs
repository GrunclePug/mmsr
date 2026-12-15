//! DLSS Super Resolution for the splat renderer.
//!
//! # Why this is not Bevy's `Dlss` component
//!
//! Bevy 0.18 ships DLSS, but its node reads depth and motion vectors from
//! `ViewPrepassTextures` and its component is
//! `#[require(DepthPrepass, MotionVectorPrepass)]`. Those prepasses are filled
//! by RASTERIZING MESHES. The splat renderer draws no meshes -- it composites a
//! fullscreen triangle from compute output -- so those textures would be empty
//! and DLSS would upscale from nothing. `dlss_wgpu` is driven directly instead,
//! fed the depth and motion the resolve pass already writes.
//!
//! # Why device creation is involved
//!
//! DLSS needs Vulkan instance and device extensions registered BEFORE either
//! exists, so it cannot be bolted on afterwards: the whole device has to be
//! created through `dlss_wgpu`. That is why this module owns initialization and
//! hands Bevy a finished device via `RenderCreation::Manual`, rather than
//! letting `RenderPlugin` create one.
//!
//! # Ray Reconstruction
//!
//! `--dlss-feature rr` swaps Super Resolution for Ray Reconstruction, a
//! combined denoiser and upscaler trained on noisy input -- which is what
//! stochastic splatting produces. RR additionally requires diffuse albedo,
//! specular albedo, normals, roughness and a specular guide, G-buffer channels
//! this renderer does not have. They are not invented: `dlss_guides.rs`
//! derives each from what the scene actually is -- planar surfaces with no
//! lighting and nothing glossy -- so normals come from the merged depth and
//! the albedos declare a white, fully diffuse surface, which hands the whole
//! image to RR as radiance to denoise.
//!
//! It only runs on the whole-view path, where that merged depth exists, and
//! main.rs falls back to SR anywhere else. Measured against SR at the same
//! pose and the same render resolution it is steadier and closer to the
//! converged native image, moving or still, for about 0.3 ms. Its quality
//! modes render MORE pixels than SR's of the same name, so compare RR
//! performance with SR quality; DLSS.md has the numbers.

use bevy::prelude::*;
use bevy::render::extract_resource::ExtractResource;
use bevy::render::settings::{Backends, RenderCreation, WgpuSettings};
// Only the DLSS build writes the state back to the main world.
#[cfg(feature = "dlss")]
use bevy::render::MainWorld;

pub use spatial_viewer_ui::{DlssFeature, DlssQuality};

/// Identifies this application to NVIDIA's NGX runtime.
///
/// A fixed UUID per application, used for per-title DLSS profiles. Generated
/// once for this viewer; it is not a secret and must not change between runs,
/// or NGX treats each launch as a different application.
#[cfg(feature = "dlss")]
const PROJECT_ID: uuid::Uuid = uuid::Uuid::from_u128(0x6ca7_1d5e_3b42_4f80_9c17_2ad8_e4f1_0b93);

/// What DLSS can do on the build and render device that were actually created.
///
/// Recorded at startup and read by both the render systems and the
/// Experimental UI screen, so support is decided ONCE from the real device
/// rather than guessed per frame from a GPU name.
#[derive(Resource, Debug, Clone, ExtractResource)]
pub struct DlssCapability {
    /// True when this binary was compiled with `--features dlss`.
    pub compiled: bool,
    /// Super Resolution is usable on this device.
    pub super_resolution: bool,
    /// Ray Reconstruction is usable. Asking for Ray Reconstruction falls back
    /// to Super Resolution when it is not.
    pub ray_reconstruction: bool,
    /// Why DLSS cannot run on this build or device, when unavailable.
    pub unavailable_reason: Option<String>,
}

/// Per-frame DLSS settings extracted from the main world to the render world.
///
/// Carries the target size and frame counter directly so whole-view DLSS does
/// not depend on splat resources being allocated when running on billboards.
#[derive(Resource, Debug, Clone, Copy, Default, ExtractResource)]
pub struct DlssConfig {
    pub quality: DlssQuality,
    pub feature: DlssFeature,
    /// Physical size of the scene render target (DLSS output size).
    pub output_size: UVec2,
    /// True when upscaling the whole 3D view (`ViewTarget` + prepasses);
    /// false when upscaling only the splat compute layer.
    pub view_upscaling: bool,
    /// Whether sub-pixel Halton camera jitter is active.
    pub jitter: bool,
    /// Monotonic frame counter shared between splats, mesh jitter, and NGX.
    pub frame: u32,
}

/// Identifies the exact DLSS configuration an active state or runtime error
/// belongs to, so a failure at an earlier output size or mode never cancels
/// negotiation of a new configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DlssAttemptKey {
    pub quality: DlssQuality,
    pub feature: DlssFeature,
    pub output_size: UVec2,
    pub view_upscaling: bool,
}

/// Latest runtime error reported by the DLSS render node, paired with the
/// configuration that produced it.
#[derive(Resource, Debug, Clone, Default)]
pub struct DlssRuntimeError {
    pub message: Option<String>,
    pub failed_attempt: Option<DlssAttemptKey>,
}

impl DlssRuntimeError {
    pub fn failed_for(&self, attempt: DlssAttemptKey) -> bool {
        self.message.is_some() && self.failed_attempt == Some(attempt)
    }

    #[cfg(any(feature = "dlss", test))]
    pub fn clear(&mut self) {
        self.message = None;
        self.failed_attempt = None;
    }

    #[cfg(any(feature = "dlss", test))]
    pub fn set(&mut self, attempt: DlssAttemptKey, message: String) {
        self.message = Some(message);
        self.failed_attempt = Some(attempt);
    }
}

/// The device Bevy would have created on its own, and no DLSS.
fn without_dlss(
    backends: Backends,
    compiled: bool,
    reason: impl Into<String>,
) -> (RenderCreation, DlssCapability) {
    (
        WgpuSettings {
            backends: Some(backends),
            ..default()
        }
        .into(),
        DlssCapability {
            compiled,
            super_resolution: false,
            ray_reconstruction: false,
            unavailable_reason: Some(reason.into()),
        },
    )
}

/// Creates the render device, with DLSS extensions when they are available.
///
/// Reports through `println!` rather than `info!` deliberately: this runs
/// before `DefaultPlugins`, so `LogPlugin` does not exist yet and a tracing
/// macro would write to nothing. That silence is what initially looked like
/// DLSS working when it had in fact fallen back.
///
/// Returns the render creation Bevy should use and what DLSS turned out to
/// support. Every failure path falls back to letting Bevy create the device
/// itself: a machine without an RTX GPU, without the SDK, or on a non-Vulkan
/// backend still runs the viewer, just without DLSS. That is the same shape as
/// `detect_billboard_texture_format` and `SplatCapability`, and it is
/// deliberate -- refusing to start would be a far worse failure than rendering
/// without an upscaler.
#[cfg(not(feature = "dlss"))]
pub fn create_render_device(backends: Backends) -> (RenderCreation, DlssCapability) {
    // Nothing to try: the crate was built without the SDK.
    without_dlss(
        backends,
        false,
        "Built without the 'dlss' Cargo feature (requires NVIDIA DLSS SDK, Vulkan SDK, and clang).",
    )
}

#[cfg(feature = "dlss")]
pub fn create_render_device(backends: Backends) -> (RenderCreation, DlssCapability) {
    // DLSS is Vulkan-only. Asking for a DLSS device on a run that was told to
    // use DX12 would either fail or silently produce a Vulkan device the user
    // did not ask for, so the explicit choice wins.
    if !backends.contains(Backends::VULKAN) {
        let reason = "DLSS requires the Vulkan backend";
        println!("DLSS unavailable: {reason}");
        return without_dlss(backends, true, reason);
    }

    match try_create_dlss_device() {
        Ok(created) => created,
        Err(reason) => {
            println!("DLSS unavailable ({reason}); using the standard device");
            without_dlss(backends, true, reason)
        }
    }
}

/// Where the NGX runtime DLL lives, baked in at build time.
///
/// `DLSS_SDK` is needed at RUNTIME as well as at build time: NGX loads
/// `nvngx_dlss.dll` from `$DLSS_SDK/lib/<platform>/rel`, and with the variable
/// unset it searches the system instead and reports `FeatureNotSupported` --
/// which is indistinguishable from an unsupported GPU. That cost an hour of
/// chasing a "working then not working" DLSS, so the build-time value is
/// captured here and restored if the variable is missing at launch.
///
/// A launched binary therefore needs no environment at all, which is what
/// makes `--dlss quality` work from any shell.
#[cfg(feature = "dlss")]
const BUILD_TIME_DLSS_SDK: Option<&str> = option_env!("DLSS_SDK");

/// Restores `DLSS_SDK` when the process was launched without it.
///
/// Only fills a GAP -- an explicitly set variable always wins, so a different
/// SDK can still be pointed at without rebuilding.
#[cfg(feature = "dlss")]
fn ensure_sdk_path_is_set() {
    if std::env::var_os("DLSS_SDK").is_some() {
        return;
    }
    let Some(path) = BUILD_TIME_DLSS_SDK else {
        return;
    };
    // SAFETY: called once, before the render device exists and therefore
    // before any other thread could be reading the environment.
    unsafe { std::env::set_var("DLSS_SDK", path) };
}

#[cfg(feature = "dlss")]
fn try_create_dlss_device() -> Result<(RenderCreation, DlssCapability), String> {
    use bevy::render::renderer::{
        RenderAdapter, RenderAdapterInfo, RenderDevice, RenderInstance, RenderQueue, WgpuWrapper,
    };
    use std::sync::Arc;
    use wgpu::{DeviceDescriptor, InstanceDescriptor};

    ensure_sdk_path_is_set();

    let mut support = dlss_wgpu::FeatureSupport::default();

    // The instance must be created through dlss_wgpu so NGX's required Vulkan
    // INSTANCE extensions are registered before it exists.
    let instance = dlss_wgpu::create_instance(
        PROJECT_ID,
        &InstanceDescriptor {
            backends: wgpu::Backends::VULKAN,
            ..default()
        },
        &mut support,
    )
    .map_err(|error| format!("instance creation failed: {error:?}"))?;

    let adapter =
        futures_lite::future::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            ..default()
        }))
        .map_err(|error| format!("no Vulkan adapter: {error:?}"))?;

    // Bevy's own device request enables every feature the adapter reports, and
    // the splat renderer depends on that: int64 atomics arrive this way rather
    // than being named. Matching it here keeps the DLSS device identical to the
    // one the renderer would otherwise get, so taking this path cannot quietly
    // disable a feature.
    let descriptor = DeviceDescriptor {
        label: Some("dlss device"),
        required_features: adapter.features(),
        required_limits: adapter.limits(),
        ..default()
    };

    // Likewise the DEVICE extensions, before the device exists.
    let (device, queue) =
        dlss_wgpu::request_device(PROJECT_ID, &adapter, &descriptor, &mut support)
            .map_err(|error| format!("device creation failed: {error:?}"))?;

    if !support.super_resolution_supported {
        return Err("this device reports no Super Resolution support".to_owned());
    }

    let adapter_info = adapter.get_info();
    let capability = DlssCapability {
        compiled: true,
        super_resolution: support.super_resolution_supported,
        ray_reconstruction: support.ray_reconstruction_supported,
        unavailable_reason: None,
    };
    println!(
        "DLSS available on {}: super resolution {}, ray reconstruction {}",
        adapter_info.name, capability.super_resolution, capability.ray_reconstruction
    );

    Ok((
        // Same construction Bevy's own `initialize_renderer` uses, so the
        // resources are indistinguishable from the ones it would have made.
        RenderCreation::manual(
            RenderDevice::from(device),
            RenderQueue(Arc::new(WgpuWrapper::new(queue))),
            RenderAdapterInfo(WgpuWrapper::new(adapter_info)),
            RenderAdapter(Arc::new(WgpuWrapper::new(adapter))),
            RenderInstance(Arc::new(WgpuWrapper::new(instance))),
        ),
        capability,
    ))
}

#[cfg(feature = "dlss")]
fn as_perf_quality_mode(quality: DlssQuality) -> Option<dlss_wgpu::DlssPerfQualityMode> {
    use dlss_wgpu::DlssPerfQualityMode;
    Some(match quality {
        DlssQuality::Off => return None,
        DlssQuality::Dlaa => DlssPerfQualityMode::Dlaa,
        DlssQuality::Auto => DlssPerfQualityMode::Auto,
        DlssQuality::Quality => DlssPerfQualityMode::Quality,
        DlssQuality::Balanced => DlssPerfQualityMode::Balanced,
        DlssQuality::Performance => DlssPerfQualityMode::Performance,
        DlssQuality::UltraPerformance => DlssPerfQualityMode::UltraPerformance,
    })
}

/// Whether DLSS is actually driving this frame, and at what resolutions.
///
/// Lives in both worlds: the main world sizes the splat textures from it, and
/// the render world's DLSS node reads it to decide whether to run. A single
/// resource rather than two flags, so the render size and "is DLSS on" can
/// never disagree.
#[derive(Resource, Debug, Clone, Copy)]
pub struct DlssState {
    /// None when DLSS is off, for any reason.
    pub active: Option<DlssResolutions>,
    /// The exact configuration `active` was built for, so changing quality,
    /// feature, scope, or output size is distinguished from an already-settled
    /// negotiation even when `output_size` is unchanged.
    pub attempt: Option<DlssAttemptKey>,
}

/// The pair of resolutions DLSS is working between.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DlssResolutions {
    /// What the splat passes render at.
    pub render: UVec2,
    /// What the composite presents at, i.e. the window.
    pub upscaled: UVec2,
    /// The model actually running, which is not necessarily the one asked
    /// for. The jitter sequence depends on it, and must follow what NGX was
    /// built with.
    pub feature: DlssFeature,
}

impl DlssState {
    pub const OFF: Self = Self {
        active: None,
        attempt: None,
    };

    pub fn active_only(resolutions: DlssResolutions) -> Self {
        Self {
            active: Some(resolutions),
            attempt: None,
        }
    }

    #[cfg(any(feature = "dlss", test))]
    pub fn active_with(resolutions: DlssResolutions, attempt: DlssAttemptKey) -> Self {
        Self {
            active: Some(resolutions),
            attempt: Some(attempt),
        }
    }

    pub fn matches_attempt(&self, attempt: DlssAttemptKey) -> bool {
        self.active
            .is_some_and(|res| res.upscaled == attempt.output_size)
            && self.attempt == Some(attempt)
    }

    /// Render resolution for a given window size: smaller under DLSS, the
    /// window itself otherwise.
    pub fn render_size(&self, window_size: UVec2) -> UVec2 {
        match self.active {
            Some(resolutions) if resolutions.upscaled == window_size => resolutions.render,
            // A stale entry (the window just changed size) must not be used:
            // rendering at last frame's size into this frame's textures would
            // scale the image wrongly rather than fail. Full resolution is
            // always safe, and the next frame rebuilds the feature.
            _ => window_size,
        }
    }

    pub fn is_active(&self) -> bool {
        self.active.is_some()
    }
}

impl Default for DlssState {
    fn default() -> Self {
        Self::OFF
    }
}

/// Whether every splat texture required for this frame is already uploaded to
/// `RenderAssets<GpuImage>`.
///
/// Bevy enforces a per-frame GPU texture upload budget (4 MiB by default), so a
/// freshly resized `SplatTextures` set can take more than one frame to land on
/// the GPU. Gating DLSS activation on this prevents viewport overrides and mesh
/// jitter from switching ahead of the splat compute pass.
pub fn splat_textures_ready_on_gpu(
    textures: &super::SplatTextures,
    gpu_images: &bevy::render::render_asset::RenderAssets<bevy::render::texture::GpuImage>,
    require_upscaled: bool,
) -> bool {
    let base_ready = gpu_images.get(&textures.color).is_some()
        && gpu_images.get(&textures.depth).is_some()
        && gpu_images.get(&textures.history_color).is_some()
        && gpu_images.get(&textures.history_depth).is_some()
        && gpu_images.get(&textures.motion).is_some();
    if !base_ready {
        return false;
    }
    if require_upscaled {
        textures
            .upscaled
            .as_ref()
            .is_some_and(|upscaled| gpu_images.get(upscaled).is_some())
    } else {
        true
    }
}

/// Whether whole-view DLSS can execute on THIS frame without mismatching the
/// splat render targets.
///
/// When Gaussian splats are off, whole-view DLSS activates immediately once
/// `DlssState` is published. When splats are active, activation waits until
/// `MainWorld` has resized `SplatTextures` to `resolutions.render` AND all five
/// textures have finished uploading to the GPU so the splat compute pass, main
/// 3D viewport, mesh jitter, splat jitter, and NGX all share the exact same
/// render resolution when DLSS runs and seeds its temporal history.
pub fn view_upscale_ready_for_frame(
    dlss_config: Option<&DlssConfig>,
    dlss_state: Option<&DlssState>,
    splat_active: Option<&super::SplatActive>,
    splat_textures: Option<&super::SplatTextures>,
    splat_textures_gpu_ready: bool,
) -> Option<DlssResolutions> {
    let config = dlss_config?;
    if !config.view_upscaling {
        return None;
    }
    let resolutions = dlss_state?.active?;
    if splat_active.is_some_and(|active| active.0) {
        if !splat_textures_gpu_ready {
            return None;
        }
        let textures = splat_textures?;
        if textures.size != resolutions.render || textures.window_size != resolutions.upscaled {
            return None;
        }
    }
    Some(resolutions)
}

/// Whether layer-only DLSS can execute on THIS frame against `SplatTextures`.
pub fn layer_upscale_ready_for_frame(
    dlss_config: Option<&DlssConfig>,
    dlss_state: Option<&DlssState>,
    splat_active: Option<&super::SplatActive>,
    splat_textures: Option<&super::SplatTextures>,
    splat_textures_gpu_ready: bool,
) -> Option<DlssResolutions> {
    if !splat_active.is_some_and(|active| active.0) || !splat_textures_gpu_ready {
        return None;
    }
    let config = dlss_config?;
    if config.view_upscaling {
        return None;
    }
    let resolutions = dlss_state?.active?;
    let textures = splat_textures?;
    if textures.upscaled.is_none()
        || textures.size != resolutions.render
        || textures.window_size != resolutions.upscaled
    {
        return None;
    }
    Some(resolutions)
}

/// Effective `DlssState` for the splat compute pass on THIS frame.
///
/// Returns `DlssState::OFF` on transition frames where `SplatTextures` have not
/// yet been resized or uploaded to match `dlss_state`, keeping splat jitter and
/// temporal history in lockstep with whichever upscaler path actually runs on
/// this frame.
pub fn dlss_state_for_splat_frame(
    dlss_config: Option<&DlssConfig>,
    dlss_state: Option<&DlssState>,
    splat_active: Option<&super::SplatActive>,
    splat_textures: Option<&super::SplatTextures>,
    base_gpu_ready: bool,
    upscaled_gpu_ready: bool,
) -> DlssState {
    let active = view_upscale_ready_for_frame(
        dlss_config,
        dlss_state,
        splat_active,
        splat_textures,
        base_gpu_ready,
    )
    .or_else(|| {
        layer_upscale_ready_for_frame(
            dlss_config,
            dlss_state,
            splat_active,
            splat_textures,
            base_gpu_ready && upscaled_gpu_ready,
        )
    });
    DlssState {
        active,
        attempt: active.and_then(|_| dlss_state.and_then(|state| state.attempt)),
    }
}

/// A built NGX model: one of the two DLSS features.
#[cfg(feature = "dlss")]
enum NgxFeature {
    SuperResolution(dlss_wgpu::super_resolution::DlssSuperResolution),
    RayReconstruction(dlss_wgpu::ray_reconstruction::DlssRayReconstruction),
}

#[cfg(feature = "dlss")]
impl NgxFeature {
    fn resolutions(&self) -> DlssResolutions {
        match self {
            Self::SuperResolution(feature) => DlssResolutions {
                render: feature.render_resolution(),
                upscaled: feature.upscaled_resolution(),
                feature: DlssFeature::SuperResolution,
            },
            Self::RayReconstruction(feature) => DlssResolutions {
                render: feature.render_resolution(),
                upscaled: feature.upscaled_resolution(),
                feature: DlssFeature::RayReconstruction,
            },
        }
    }
}

/// Everything a feature is built for. Any change rebuilds it: NGX bakes all
/// of these in at creation.
#[cfg(feature = "dlss")]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FeatureConfig {
    pub output_size: UVec2,
    pub quality: DlssQuality,
    pub feature: DlssFeature,
    pub view_upscaling: bool,
    pub flags: dlss_wgpu::DlssFeatureFlags,
}

#[cfg(feature = "dlss")]
impl FeatureConfig {
    pub fn attempt_key(self) -> DlssAttemptKey {
        DlssAttemptKey {
            quality: self.quality,
            feature: self.feature,
            output_size: self.output_size,
            view_upscaling: self.view_upscaling,
        }
    }
}

/// Everything one DLSS evaluation reads and writes.
#[cfg(feature = "dlss")]
pub struct DlssInputs<'a> {
    pub color: &'a wgpu::TextureView,
    pub depth: &'a wgpu::TextureView,
    pub motion: &'a wgpu::TextureView,
    /// The window-sized texture DLSS writes.
    pub output: &'a wgpu::TextureView,
    pub jitter: Vec2,
    /// The subrect of every input that was rendered.
    pub render_size: UVec2,
    /// `None` when the motion is already in render-resolution pixels pointing
    /// backwards in time; see the call sites.
    pub motion_vector_scale: Option<Vec2>,
    /// Ray Reconstruction's guide buffers. Required by that model; Super
    /// Resolution has no use for them.
    pub guides: Option<super::dlss_guides::GuideViews<'a>>,
}

/// The live DLSS feature, in the render world.
///
/// Rebuilt when the output resolution, quality mode or model changes --
/// creating the feature is expensive, so it is cached rather than made per
/// frame.
#[cfg(feature = "dlss")]
#[derive(Resource)]
pub struct DlssContext {
    sdk: std::sync::Arc<std::sync::Mutex<dlss_wgpu::DlssSdk>>,
    /// Wrapped because encoding mutates the feature while `Node::run` holds
    /// `&self`, and the `Node` trait requires `Sync`. Uncontended in practice
    /// -- the render graph runs its nodes one at a time -- but the lock is
    /// what makes that safe rather than assumed.
    feature: std::sync::Mutex<NgxFeature>,
    /// What `feature` was built for, so a change can be detected.
    built_for: FeatureConfig,
    /// Set when the camera cut or the feature was rebuilt, so DLSS discards
    /// its history instead of blending across the discontinuity.
    ///
    /// Separate from the feature lock so `update` can set it without taking
    /// the heavier one.
    reset: std::sync::atomic::AtomicBool,
}

#[cfg(feature = "dlss")]
impl DlssContext {
    /// Creates the SDK and a feature for `config`.
    ///
    /// Returns `None` on any failure, which leaves DLSS off for the session
    /// rather than retrying every frame against a device that cannot do it.
    pub fn new(
        device: &bevy::render::renderer::RenderDevice,
        queue: &bevy::render::renderer::RenderQueue,
        config: FeatureConfig,
    ) -> Option<Self> {
        let sdk = match dlss_wgpu::DlssSdk::new(PROJECT_ID, device.wgpu_device().clone()) {
            Ok(sdk) => sdk,
            Err(error) => {
                // Loud, because the alternative is a silent fallback that
                // looks exactly like DLSS working -- same picture, just slower.
                // `FeatureNotSupported` here usually means NGX could not find
                // nvngx_dlss.dll rather than that the GPU cannot do DLSS.
                error!(
                    "DLSS SDK creation failed ({error:?}); rendering without \
                     upscaling. If this says FeatureNotSupported on an RTX GPU, \
                     the NGX runtime DLL was not found -- check DLSS_SDK."
                );
                return None;
            }
        };
        let feature = Self::create_feature(&sdk, device, queue, config)?;
        Some(Self {
            sdk,
            feature: std::sync::Mutex::new(feature),
            built_for: config,
            reset: std::sync::atomic::AtomicBool::new(true),
        })
    }

    fn create_feature(
        sdk: &std::sync::Arc<std::sync::Mutex<dlss_wgpu::DlssSdk>>,
        device: &bevy::render::renderer::RenderDevice,
        queue: &bevy::render::renderer::RenderQueue,
        config: FeatureConfig,
    ) -> Option<NgxFeature> {
        let perf_quality_mode = as_perf_quality_mode(config.quality)?;
        let created = match config.feature {
            DlssFeature::SuperResolution => dlss_wgpu::super_resolution::DlssSuperResolution::new(
                config.output_size,
                perf_quality_mode,
                config.flags,
                std::sync::Arc::clone(sdk),
                device.wgpu_device(),
                queue,
            )
            .map(NgxFeature::SuperResolution),
            DlssFeature::RayReconstruction => {
                dlss_wgpu::ray_reconstruction::DlssRayReconstruction::new(
                    config.output_size,
                    perf_quality_mode,
                    config.flags,
                    // Roughness rides in the normals' alpha; see dlss_guides.
                    dlss_wgpu::ray_reconstruction::DlssRayReconstructionRoughnessMode::Packed,
                    // The same reverse-Z device depth SR reads, not a linear
                    // view distance.
                    dlss_wgpu::ray_reconstruction::DlssRayReconstructionDepthMode::Hardware,
                    std::sync::Arc::clone(sdk),
                    device.wgpu_device(),
                    queue,
                )
                .map(NgxFeature::RayReconstruction)
            }
        };
        match created {
            Ok(feature) => Some(feature),
            Err(error) => {
                warn!(
                    "DLSS {} feature creation failed: {error:?}",
                    config.feature.label()
                );
                None
            }
        }
    }

    /// Rebuilds the feature if anything it was built for changed.
    ///
    /// Returns false when a rebuild was needed but failed, so the caller can
    /// fall back for this frame rather than render against a stale feature.
    pub fn ensure(
        &mut self,
        device: &bevy::render::renderer::RenderDevice,
        queue: &bevy::render::renderer::RenderQueue,
        config: FeatureConfig,
    ) -> bool {
        if self.built_for == config {
            return true;
        }
        let Some(feature) = Self::create_feature(&self.sdk, device, queue, config) else {
            return false;
        };
        *self
            .feature
            .lock()
            .expect("the DLSS feature lock is never poisoned") = feature;
        self.built_for = config;
        // The feature was rebuilt, so there is no comparable history.
        self.reset.store(true, std::sync::atomic::Ordering::Relaxed);
        true
    }

    pub fn built_for(&self) -> FeatureConfig {
        self.built_for
    }

    pub fn resolutions(&self) -> DlssResolutions {
        self.feature
            .lock()
            .expect("the DLSS feature lock is never poisoned")
            .resolutions()
    }

    /// Encodes the upscale.
    pub fn encode(
        &self,
        command_encoder: &mut wgpu::CommandEncoder,
        adapter: &bevy::render::renderer::RenderAdapter,
        inputs: DlssInputs<'_>,
    ) -> Result<(), String> {
        let reset = self.reset.swap(false, std::sync::atomic::Ordering::Relaxed)
            || std::env::var("DLSS_FORCE_RESET").is_ok();
        let mut feature = self
            .feature
            .lock()
            .expect("the DLSS feature lock is never poisoned");
        match &mut *feature {
            NgxFeature::SuperResolution(super_resolution) => {
                use dlss_wgpu::super_resolution::{
                    DlssSuperResolutionExposure, DlssSuperResolutionRenderParameters,
                };
                let parameters = DlssSuperResolutionRenderParameters {
                    color: inputs.color,
                    depth: inputs.depth,
                    motion_vectors: inputs.motion,
                    // The splat colours are already in display space with no
                    // exposure applied, so there is no exposure texture to hand
                    // over and nothing for DLSS to compensate for.
                    exposure: DlssSuperResolutionExposure::Automatic,
                    bias: None,
                    dlss_output: inputs.output,
                    reset,
                    jitter_offset: inputs.jitter,
                    // The subrect DLSS should actually read, which is the size
                    // we RENDERED at -- `render_resolution()`, i.e. the
                    // feature's MINIMUM. Leaving this None makes dlss_wgpu
                    // default it to the feature's MAXIMUM render resolution
                    // instead, so DLSS reads a region larger than the one the
                    // splat passes wrote and upscales uninitialised texels. The
                    // call still returns Ok, which is why this looked like a
                    // working upscale that produced an empty image.
                    partial_texture_size: Some(inputs.render_size),
                    motion_vector_scale: inputs.motion_vector_scale,
                };
                super_resolution
                    .render(parameters, command_encoder, adapter)
                    .map_err(|error| format!("{error:?}"))
            }
            NgxFeature::RayReconstruction(ray_reconstruction) => {
                use dlss_wgpu::ray_reconstruction::{
                    DlssRayReconstructionRenderParameters, DlssRayReconstructionSpecularGuide,
                };
                let Some(guides) = inputs.guides else {
                    return Err("Ray Reconstruction was given no guide buffers".to_owned());
                };
                let parameters = DlssRayReconstructionRenderParameters {
                    diffuse_albedo: guides.diffuse_albedo,
                    specular_albedo: guides.specular_albedo,
                    normals: guides.normal_roughness,
                    roughness: None,
                    color: inputs.color,
                    depth: inputs.depth,
                    motion_vectors: inputs.motion,
                    // The motion of whatever a surface REFLECTS. Nothing here
                    // reflects anything -- the specular albedo is black -- so
                    // there is no virtual image moving differently from the
                    // surface, and the reflected field is the surface's own.
                    // Whether NGX applies `motion_vector_scale` to this field
                    // as well is undocumented; with no specular signal to
                    // steer, RR has nothing to apply it to either way.
                    specular_guide: DlssRayReconstructionSpecularGuide::SpecularMotionVectors(
                        inputs.motion,
                    ),
                    screen_space_subsurface_scattering_guide: None,
                    bias: None,
                    dlss_output: inputs.output,
                    reset,
                    jitter_offset: inputs.jitter,
                    // Same trap as SR: `None` reads the MAXIMUM render size.
                    partial_texture_size: Some(inputs.render_size),
                    motion_vector_scale: inputs.motion_vector_scale,
                };
                ray_reconstruction
                    .render(parameters, command_encoder, adapter)
                    .map_err(|error| format!("{error:?}"))
            }
        }
    }
}

/// Flags describing how our inputs are laid out.
///
/// Every one of these is a statement about this renderer, not a preference:
/// getting one wrong makes DLSS misinterpret a buffer rather than reject it.
#[cfg(feature = "dlss")]
fn feature_flags(view_upscaling: bool, feature: DlssFeature) -> dlss_wgpu::DlssFeatureFlags {
    use dlss_wgpu::DlssFeatureFlags;

    // Motion vectors are written at RENDER resolution, on both paths.
    let common = DlssFeatureFlags::LowResolutionMotionVectors
        // Bevy's projections are reverse-Z: the near plane is 1.0 and the
        // depth test is GreaterEqual. Without this DLSS reads every depth
        // relationship backwards.
        | DlssFeatureFlags::InvertedDepth;

    if view_upscaling {
        // The whole view. The buffer is `Rgba16Float` holding LINEAR values
        // that can exceed 1.0, which is what `HighDynamicRange` declares --
        // without it DLSS treats them as display-referred and the
        // reconstruction is wrong. `AutoExposure` goes with it because
        // nothing here supplies an exposure texture. Both match what
        // `bevy_anti_alias`'s own DLSS node asks for.
        //
        // `AlphaUpscaling` is deliberately NOT set: the view target's alpha is
        // ordinary scene alpha rather than the coverage signal the splat layer
        // carries, so there is nothing meaningful to reconstruct.
        //
        // Ray Reconstruction takes no exposure at all -- "Exposure,
        // Auto-Exposure, Sharpness ... are not supported by DLSS Ray
        // Reconstruction" (DLSS-RR Integration Guide, section 3.7) -- so it
        // is not told to compute one.
        let hdr = common | DlssFeatureFlags::HighDynamicRange;
        match feature {
            DlssFeature::SuperResolution => hdr | DlssFeatureFlags::AutoExposure,
            DlssFeature::RayReconstruction => hdr,
        }
    } else {
        // The splat layer alone, in `Rgba8Unorm` display space with no
        // exposure applied -- so no HDR flag. Here alpha IS coverage, and it
        // is what lets the composite blend the layer with the rest of the
        // scene, so it must be upscaled rather than discarded.
        common | DlssFeatureFlags::AlphaUpscaling
    }
}

/// Render-world DLSS context, staging textures, and encode-error latch shared
/// between [`prepare_dlss_state`], [`SplatLayerDlssNode`], and
/// [`DlssViewUpscaleNode`].
///
/// Managed in [`prepare_dlss_state`] during `RenderSystems::ManageViews` (before
/// `prepare_view_targets`, `prepare_view_resolution_override`,
/// `prepare_view_jitter`, and `prepare_view_uniforms`), so the viewport
/// override, view uniforms, jitter, splat targets, and upscale node all consume
/// the same frame's `DlssState`.
#[cfg(feature = "dlss")]
#[derive(Resource, Default)]
pub struct DlssRenderState {
    context: Option<DlssContext>,
    /// Latches the last config that failed to build or encode so a broken
    /// combination is not retried every frame, while letting the user switch to
    /// another mode or model live without toggling Off first.
    failed_config: Option<FeatureConfig>,
    /// Records an encode failure produced inside a render-graph node (which
    /// only receives `&World`) so `prepare_dlss_state` can publish
    /// `DlssRuntimeError`, latch `failed_config`, and drop to `DlssState::OFF`
    /// on the following frame.
    encode_error: std::sync::Arc<std::sync::Mutex<Option<(FeatureConfig, String)>>>,
    /// The colour NGX actually reads, copied out of the view target.
    ///
    /// See [`Self::stage_input`] for why the copy is necessary. Cached across
    /// frames and rebuilt only when the render resolution changes, so the
    /// steady state is one blit of the rendered subrect per frame.
    staged_color: std::sync::Mutex<Option<StagedInput>>,
    /// The motion vectors NGX actually reads, copied out of the prepass
    /// texture for the same reason.
    staged_motion: std::sync::Mutex<Option<StagedInput>>,
    /// The depth NGX actually reads, copied out of the view depth texture for
    /// the same reason.
    staged_depth: std::sync::Mutex<Option<StagedInput>>,
    /// Builds Ray Reconstruction's guide buffers. Created with the first RR
    /// frame, so a Super Resolution session never compiles its shader.
    guide_pass: std::sync::Mutex<Option<super::dlss_guides::GuidePass>>,
    /// Lazy bilinear fallback blit used only if an NGX encode call returns an
    /// error, so the current frame maps the rendered subrect over the full
    /// destination before the next frame drops to native resolution.
    fallback_blit: std::sync::Mutex<Option<FallbackBlitPass>>,
}

/// Full-frame bilinear compute blit used as a same-frame fallback when a DLSS
/// encode call fails, mapping the rendered input (`resolutions.render`) across
/// the full destination (`resolutions.upscaled`).
#[cfg(feature = "dlss")]
struct FallbackBlitPass {
    sampler: wgpu::Sampler,
    rgba8_layout: wgpu::BindGroupLayout,
    rgba8_pipeline: wgpu::ComputePipeline,
    rgba16f_layout: wgpu::BindGroupLayout,
    rgba16f_pipeline: wgpu::ComputePipeline,
}

#[cfg(feature = "dlss")]
impl FallbackBlitPass {
    fn new(device: &wgpu::Device) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("dlss fallback blit sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let base_wgsl = include_str!("shaders/dlss_fallback_blit.wgsl");
        let (rgba8_layout, rgba8_pipeline) =
            Self::build_pipeline(device, wgpu::TextureFormat::Rgba8Unorm, base_wgsl);
        let rgba16f_wgsl = base_wgsl.replace("rgba8unorm", "rgba16float");
        let (rgba16f_layout, rgba16f_pipeline) =
            Self::build_pipeline(device, wgpu::TextureFormat::Rgba16Float, &rgba16f_wgsl);
        Self {
            sampler,
            rgba8_layout,
            rgba8_pipeline,
            rgba16f_layout,
            rgba16f_pipeline,
        }
    }

    fn build_pipeline(
        device: &wgpu::Device,
        format: wgpu::TextureFormat,
        source: &str,
    ) -> (wgpu::BindGroupLayout, wgpu::ComputePipeline) {
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("dlss fallback blit"),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("dlss fallback blit layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::COMPUTE,
                    ty: wgpu::BindingType::StorageTexture {
                        access: wgpu::StorageTextureAccess::WriteOnly,
                        format,
                        view_dimension: wgpu::TextureViewDimension::D2,
                    },
                    count: None,
                },
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("dlss fallback blit pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
            label: Some("dlss fallback blit"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("blit"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            cache: None,
        });
        (layout, pipeline)
    }

    fn encode(
        &self,
        device: &wgpu::Device,
        encoder: &mut wgpu::CommandEncoder,
        src: &wgpu::TextureView,
        dst: &wgpu::TextureView,
        dst_size: UVec2,
        hdr: bool,
    ) {
        let (layout, pipeline) = if hdr {
            (&self.rgba16f_layout, &self.rgba16f_pipeline)
        } else {
            (&self.rgba8_layout, &self.rgba8_pipeline)
        };
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("dlss fallback blit bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(src),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(dst),
                },
            ],
        });
        let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor {
            label: Some("dlss fallback blit"),
            timestamp_writes: None,
        });
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, &bind_group, &[]);
        pass.dispatch_workgroups(dst_size.x.div_ceil(8), dst_size.y.div_ceil(8), 1);
    }
}

/// The camera the view's depth was rendered from, as the guide pass needs it.
///
/// Jittered exactly as Bevy's `prepare_view_uniforms` jitters the main pass --
/// by the resolution override's size when there is one, the viewport's
/// otherwise -- so each pixel centre unprojects to the point that actually
/// wrote its depth.
#[cfg(feature = "dlss")]
fn guide_camera(
    view: &bevy::render::view::ExtractedView,
    temporal_jitter: Option<&bevy::render::camera::TemporalJitter>,
    resolution_override: Option<&bevy::camera::MainPassResolutionOverride>,
) -> super::dlss_guides::GuideCamera {
    let main_pass_size = resolution_override
        .map(|resolution_override| resolution_override.0)
        .unwrap_or(view.viewport.zw());
    let mut clip_from_view = view.clip_from_view;
    if let Some(temporal_jitter) = temporal_jitter {
        temporal_jitter.jitter_projection(&mut clip_from_view, main_pass_size.as_vec2());
    }
    super::dlss_guides::GuideCamera {
        world_from_clip: view.world_from_view.to_matrix() * clip_from_view.inverse(),
        position: view.world_from_view.translation(),
    }
}

/// A render-resolution copy of an attachment, for NGX to read.
#[cfg(feature = "dlss")]
struct StagedInput {
    texture: wgpu::Texture,
    view: wgpu::TextureView,
    size: UVec2,
}

#[cfg(feature = "dlss")]
impl DlssRenderState {
    fn clear_gpu_caches(&mut self) {
        *self
            .staged_color
            .get_mut()
            .expect("the staged colour lock is never poisoned") = None;
        *self
            .staged_motion
            .get_mut()
            .expect("the staged motion lock is never poisoned") = None;
        *self
            .staged_depth
            .get_mut()
            .expect("the staged depth lock is never poisoned") = None;
        *self
            .guide_pass
            .get_mut()
            .expect("the guide pass lock is never poisoned") = None;
        *self
            .fallback_blit
            .get_mut()
            .expect("the DLSS fallback blit lock is never poisoned") = None;
    }

    fn record_encode_error(&self, config: FeatureConfig, message: String) {
        *self
            .encode_error
            .lock()
            .expect("the DLSS encode error lock is never poisoned") = Some((config, message));
    }

    /// Copies the rendered subrect out of the view target for NGX to read.
    ///
    /// NGX will not read Bevy's view target in place. Handed
    /// `post_process_write().source` directly, the upscale returns `Ok` and
    /// writes a uniformly dark frame whose contents do not depend on the input
    /// at all -- a synthetic composite painting solid red, per-pixel noise or a
    /// grid over the whole viewport produces three identical near-black
    /// results. Copying those same pixels into a texture this state owns and
    /// passing that instead produces the correct image, with everything else
    /// about the encode unchanged.
    ///
    /// What distinguishes the copy is not the format, the size, the usage
    /// flags, or the texture view: a staged `Rgba16Float` works at render
    /// resolution and at output resolution, with and without
    /// `RENDER_ATTACHMENT`, while a fresh view over the view target's own
    /// texture still fails. What is left is that the view target was written
    /// as a render attachment by the main pass and the composite earlier in
    /// this same command encoder, and NGX reads it through raw Vulkan
    /// (`as_hal_mut`) rather than through wgpu -- so wgpu never inserts the
    /// barrier that read needs, and `transition_resources` from outside
    /// `dlss_wgpu` cannot supply it either, because `dlss_wgpu` immediately
    /// transitions the same textures again for its own barrier list.
    ///
    /// A `copy_texture_to_texture` is a wgpu-tracked operation, so wgpu does
    /// emit the barriers around it, and the staged texture is untouched by any
    /// render pass. The cost is one blit of the rendered subrect -- 800x500 at
    /// quality -- against an upscale that reads it many times.
    ///
    /// The layer-only path never needed this because it hands NGX a texture
    /// this crate created and only ever wrote from a compute pass.
    fn stage_input<'a>(
        staged: &'a mut Option<StagedInput>,
        render_context: &mut bevy::render::renderer::RenderContext,
        source: &wgpu::Texture,
        format: wgpu::TextureFormat,
        size: UVec2,
        label: &'static str,
    ) -> &'a wgpu::TextureView {
        if staged.as_ref().is_none_or(|current| current.size != size) {
            let texture = render_context.render_device().wgpu_device().create_texture(
                &wgpu::TextureDescriptor {
                    label: Some(label),
                    size: wgpu::Extent3d {
                        width: size.x,
                        height: size.y,
                        depth_or_array_layers: 1,
                    },
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: wgpu::TextureDimension::D2,
                    format,
                    // `STORAGE_BINDING` is what makes `dlss_wgpu` describe a
                    // colour resource to NGX as read-write, matching the view
                    // target it stands in for. Depth formats cannot be
                    // storage-bound at all, and NGX only samples depth, so it
                    // is asked for only where it is legal.
                    usage: wgpu::TextureUsages::COPY_DST
                        | wgpu::TextureUsages::TEXTURE_BINDING
                        | if format.is_depth_stencil_format() {
                            wgpu::TextureUsages::RENDER_ATTACHMENT
                        } else {
                            wgpu::TextureUsages::STORAGE_BINDING
                        },
                    view_formats: &[],
                },
            );
            let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
            *staged = Some(StagedInput {
                texture,
                view,
                size,
            });
        }
        let staged = staged
            .as_ref()
            .expect("the staged input was just created if it was missing");
        // Only the rendered subrect: the rest of the view target holds whatever
        // was there before the resolution override shrank the main pass, and
        // `partial_texture_size` already tells NGX to read exactly this much.
        render_context.command_encoder().copy_texture_to_texture(
            source.as_image_copy(),
            staged.texture.as_image_copy(),
            wgpu::Extent3d {
                width: size.x,
                height: size.y,
                depth_or_array_layers: 1,
            },
        );
        &staged.view
    }

    /// The jitter this frame was rendered with.
    ///
    /// Recomputed from the same inputs the uniform used rather than passed
    /// along, so the offset reported to NGX cannot drift from the one the
    /// frame was rendered with.
    fn frame_jitter(world: &World) -> Vec2 {
        let state = world
            .get_resource::<DlssState>()
            .copied()
            .unwrap_or(DlssState::OFF);
        world
            .get_resource::<DlssConfig>()
            .map(|config| super::frame_jitter_for(config.jitter, &state, config.frame))
            .unwrap_or(Vec2::ZERO)
    }
}

/// Builds or resizes the DLSS feature and publishes this frame's [`DlssState`]
/// before view preparation (`prepare_view_resolution_override`,
/// `prepare_view_upscaling_textures`, `prepare_view_jitter`, and
/// `prepare_view_targets`) runs.
#[cfg(feature = "dlss")]
#[allow(clippy::too_many_arguments)]
pub fn prepare_dlss_state(
    capability: Option<Res<DlssCapability>>,
    dlss_config: Option<Res<DlssConfig>>,
    splat_active: Option<Res<super::SplatActive>>,
    device: Res<bevy::render::renderer::RenderDevice>,
    queue: Res<bevy::render::renderer::RenderQueue>,
    mut render_state: ResMut<DlssRenderState>,
    mut state: ResMut<DlssState>,
    mut runtime_error: ResMut<DlssRuntimeError>,
) {
    let render_state = &mut *render_state;
    let pending_error = render_state
        .encode_error
        .lock()
        .expect("the DLSS encode error lock is never poisoned")
        .take();
    if let Some((failed_config, message)) = pending_error {
        render_state.failed_config = Some(failed_config);
        render_state.context = None;
        render_state.clear_gpu_caches();
        runtime_error.set(failed_config.attempt_key(), message);
    }

    let enabled = capability.is_some_and(|capability| capability.super_resolution);
    let dlss_config = dlss_config.as_deref().copied().unwrap_or_default();

    if dlss_config.quality == DlssQuality::Off {
        render_state.failed_config = None;
        render_state.context = None;
        render_state.clear_gpu_caches();
        *state = DlssState::OFF;
        runtime_error.clear();
        return;
    }

    let layer_only_without_splats =
        !dlss_config.view_upscaling && !splat_active.is_some_and(|active| active.0);
    if !enabled
        || layer_only_without_splats
        || dlss_config.output_size.x == 0
        || dlss_config.output_size.y == 0
    {
        if layer_only_without_splats {
            render_state.context = None;
            render_state.clear_gpu_caches();
        }
        *state = DlssState::OFF;
        return;
    }

    // Which path this frame is on decides the feature flags, and they are
    // baked in when the feature is CREATED -- so `built_for` carries them and a
    // switch rebuilds rather than reusing a feature configured for the other
    // path.
    let view_upscaling = dlss_config.view_upscaling;
    let feature = dlss_config.feature;
    let quality = dlss_config.quality;
    let config = FeatureConfig {
        output_size: dlss_config.output_size,
        quality,
        feature,
        view_upscaling,
        flags: feature_flags(view_upscaling, feature),
    };
    let attempt = config.attempt_key();
    if render_state.failed_config == Some(config) {
        *state = DlssState::OFF;
        return;
    }

    let existing_result = render_state.context.as_mut().map(|context| {
        context
            .ensure(&device, &queue, config)
            .then(|| context.resolutions())
    });
    let next_state = match existing_result {
        Some(Some(resolutions)) => {
            render_state.failed_config = None;
            runtime_error.clear();
            DlssState::active_with(resolutions, attempt)
        }
        Some(None) => {
            render_state.failed_config = Some(config);
            render_state.context = None;
            render_state.clear_gpu_caches();
            runtime_error.set(
                attempt,
                format!(
                    "Failed to configure DLSS {} ({})",
                    feature.label(),
                    quality.label()
                ),
            );
            DlssState::OFF
        }
        None => match DlssContext::new(&device, &queue, config) {
            Some(context) => {
                let resolutions = context.resolutions();
                println!(
                    "DLSS {} {}: rendering {}x{} -> {}x{}",
                    feature.label(),
                    quality.label(),
                    resolutions.render.x,
                    resolutions.render.y,
                    resolutions.upscaled.x,
                    resolutions.upscaled.y,
                );
                render_state.context = Some(context);
                render_state.failed_config = None;
                runtime_error.clear();
                DlssState::active_with(resolutions, attempt)
            }
            None => {
                render_state.failed_config = Some(config);
                render_state.clear_gpu_caches();
                runtime_error.set(
                    attempt,
                    format!(
                        "DLSS {} initialization failed; check DLSS_SDK / NGX runtime",
                        feature.label()
                    ),
                );
                DlssState::OFF
            }
        },
    };
    *state = next_state;
}

/// Runs layer-only DLSS in the root render graph right after the splat compute
/// passes and BEFORE `CameraDriverLabel`, so `SplatCompositeNode` samples THIS
/// frame's upscaled splat colour paired with THIS frame's depth.
#[cfg(feature = "dlss")]
#[derive(Default)]
pub struct SplatLayerDlssNode;

#[cfg(feature = "dlss")]
impl bevy::render::render_graph::Node for SplatLayerDlssNode {
    fn run(
        &self,
        _graph: &mut bevy::render::render_graph::RenderGraphContext,
        render_context: &mut bevy::render::renderer::RenderContext,
        world: &World,
    ) -> Result<(), bevy::render::render_graph::NodeRunError> {
        use bevy::render::render_asset::RenderAssets;
        use bevy::render::texture::GpuImage;

        let gpu_images = world.resource::<RenderAssets<GpuImage>>();
        let splat_textures = world.get_resource::<super::SplatTextures>();
        let gpu_ready = splat_textures
            .is_some_and(|textures| splat_textures_ready_on_gpu(textures, gpu_images, true));
        let Some(resolutions) = layer_upscale_ready_for_frame(
            world.get_resource::<DlssConfig>(),
            world.get_resource::<DlssState>(),
            world.get_resource::<super::SplatActive>(),
            splat_textures,
            gpu_ready,
        ) else {
            return Ok(());
        };
        let Some(render_state) = world.get_resource::<DlssRenderState>() else {
            return Ok(());
        };
        let Some(context) = render_state.context.as_ref() else {
            return Ok(());
        };
        let Some(textures) = splat_textures else {
            return Ok(());
        };
        let Some(upscaled_handle) = textures.upscaled.as_ref() else {
            return Ok(());
        };

        let (Some(color), Some(depth), Some(motion), Some(output)) = (
            gpu_images.get(&textures.color),
            gpu_images.get(&textures.depth),
            gpu_images.get(&textures.motion),
            gpu_images.get(upscaled_handle),
        ) else {
            return Ok(());
        };

        let jitter = DlssRenderState::frame_jitter(world);
        let adapter = world.resource::<bevy::render::renderer::RenderAdapter>();

        if let Err(error) = context.encode(
            render_context.command_encoder(),
            adapter,
            DlssInputs {
                color: &color.texture_view,
                depth: &depth.texture_view,
                motion: &motion.texture_view,
                output: &output.texture_view,
                jitter,
                render_size: resolutions.render,
                // The resolve pass's motion is already in pixels at render
                // resolution pointing backwards in time, which is exactly what
                // `LowResolutionMotionVectors` declares.
                motion_vector_scale: None,
                // Layer-only path never uses Ray Reconstruction: its guides
                // are built from the merged view depth of the whole-view path.
                guides: None,
            },
        ) {
            warn!("DLSS layer upscale failed: {error}");
            // Bilinearly map the full rendered splat colour across the entire
            // upscaled output so this frame's composite stays properly framed
            // before the next frame drops back to native resolution.
            let device = render_context.render_device().wgpu_device().clone();
            let mut blit = render_state
                .fallback_blit
                .lock()
                .expect("the DLSS fallback blit lock is never poisoned");
            let pass = blit.get_or_insert_with(|| FallbackBlitPass::new(&device));
            pass.encode(
                &device,
                render_context.command_encoder(),
                &color.texture_view,
                &output.texture_view,
                resolutions.upscaled,
                false,
            );
            render_state.record_encode_error(
                context.built_for(),
                format!("DLSS layer upscale failed: {error}"),
            );
        }
        Ok(())
    }
}

/// Upscales the whole 3D view (`ViewTarget` + merged depth + merged motion) in
/// `Core3d` between `EndMainPass` and `Tonemapping`.
///
/// Uses `ViewNode` filtered by `ViewUpscalingCamera` so gizmo overlay cameras
/// are never touched or swapped.
#[cfg(feature = "dlss")]
#[derive(Default)]
pub struct DlssViewUpscaleNode;

#[cfg(feature = "dlss")]
impl bevy::render::render_graph::ViewNode for DlssViewUpscaleNode {
    type ViewQuery = (
        &'static bevy::render::view::ViewTarget,
        &'static bevy::core_pipeline::prepass::ViewPrepassTextures,
        &'static bevy::render::view::ViewDepthTexture,
        &'static bevy::render::view::ExtractedView,
        &'static super::composite::ViewUpscalingCamera,
        Option<&'static bevy::render::camera::TemporalJitter>,
        Option<&'static bevy::camera::MainPassResolutionOverride>,
    );

    fn run(
        &self,
        _graph: &mut bevy::render::render_graph::RenderGraphContext,
        render_context: &mut bevy::render::renderer::RenderContext,
        (
            view_target,
            prepass_textures,
            view_depth,
            view,
            _,
            temporal_jitter,
            resolution_override,
        ): bevy::ecs::query::QueryItem<Self::ViewQuery>,
        world: &World,
    ) -> Result<(), bevy::render::render_graph::NodeRunError> {
        let splat_textures = world.get_resource::<super::SplatTextures>();
        let gpu_images = world
            .resource::<bevy::render::render_asset::RenderAssets<bevy::render::texture::GpuImage>>(
            );
        let gpu_ready = splat_textures
            .is_some_and(|textures| splat_textures_ready_on_gpu(textures, gpu_images, false));
        let Some(resolutions) = view_upscale_ready_for_frame(
            world.get_resource::<DlssConfig>(),
            world.get_resource::<DlssState>(),
            world.get_resource::<super::SplatActive>(),
            splat_textures,
            gpu_ready,
        ) else {
            return Ok(());
        };
        let Some(render_state) = world.get_resource::<DlssRenderState>() else {
            return Ok(());
        };
        let Some(context) = render_state.context.as_ref() else {
            return Ok(());
        };
        let Some(motion) = prepass_textures.motion_vectors.as_ref() else {
            return Ok(());
        };
        let target_extent = view_target.main_texture().size();
        if UVec2::new(target_extent.width, target_extent.height) != resolutions.upscaled
            || resolution_override.is_none_or(|ov| ov.0 != resolutions.render)
        {
            return Ok(());
        }

        let jitter = DlssRenderState::frame_jitter(world);
        let adapter = world.resource::<bevy::render::renderer::RenderAdapter>();
        // Source and destination are the view target's two halves: DLSS reads
        // the small rendered region of one and writes the full-size other,
        // after which the target's "current" side is the upscaled one.
        let post_process = view_target.post_process_write();

        let mut staged = render_state
            .staged_color
            .lock()
            .expect("the staged colour lock is never poisoned");
        let color = DlssRenderState::stage_input(
            &mut staged,
            render_context,
            post_process.source_texture,
            super::composite::VIEW_UPSCALING_FORMAT,
            resolutions.render,
            "dlss staged colour",
        );

        let mut staged_motion = render_state
            .staged_motion
            .lock()
            .expect("the staged motion lock is never poisoned");
        let motion_view = DlssRenderState::stage_input(
            &mut staged_motion,
            render_context,
            &motion.texture.texture,
            bevy::core_pipeline::prepass::MOTION_VECTOR_PREPASS_FORMAT,
            resolutions.render,
            "dlss staged motion",
        );

        let mut staged_depth = render_state
            .staged_depth
            .lock()
            .expect("the staged depth lock is never poisoned");
        // Full size rather than the rendered subrect: wgpu refuses partial
        // copies of depth formats, and `partial_texture_size` tells NGX to read
        // only the rendered subrect.
        let depth_view = DlssRenderState::stage_input(
            &mut staged_depth,
            render_context,
            &view_depth.texture,
            super::composite::VIEW_DEPTH_FORMAT,
            resolutions.upscaled,
            "dlss staged depth",
        );

        let mut guide_pass = render_state
            .guide_pass
            .lock()
            .expect("the guide pass lock is never poisoned");
        let guides = match resolutions.feature {
            DlssFeature::SuperResolution => None,
            DlssFeature::RayReconstruction => {
                let device = render_context.render_device().wgpu_device().clone();
                let queue = world.resource::<bevy::render::renderer::RenderQueue>();
                let pass =
                    guide_pass.get_or_insert_with(|| super::dlss_guides::GuidePass::new(&device));
                Some(pass.encode(
                    &device,
                    queue,
                    render_context.command_encoder(),
                    super::dlss_guides::GuideSurfaces {
                        depth: depth_view,
                        deferred: prepass_textures.deferred_view().map(|v| &**v),
                    },
                    resolutions.render,
                    &guide_camera(view, temporal_jitter, resolution_override),
                ))
            }
        };

        if let Err(error) = context.encode(
            render_context.command_encoder(),
            adapter,
            DlssInputs {
                color,
                depth: depth_view,
                motion: motion_view,
                output: post_process.destination,
                jitter,
                render_size: resolutions.render,
                // The merged motion is in the PREPASS convention -- UV units
                // of the render viewport, forward in time, y down -- because
                // that is what the mesh half was already written in and one
                // texture cannot hold two conventions. This is the same scale
                // Bevy's own DLSS node applies: multiply by the render size to
                // reach pixels, and negate to point backwards in time.
                motion_vector_scale: Some(-resolutions.render.as_vec2()),
                guides,
            },
        ) {
            warn!("DLSS view upscale failed: {error}");
            // `post_process_write()` already flipped `ViewTarget` to
            // `destination`. Bilinearly map the rendered `staged_color` subrect
            // (`resolutions.render`) across the full `destination`
            // (`resolutions.upscaled`) so tonemapping receives a full-screen
            // image on this frame, then latch the error for next frame.
            let device = render_context.render_device().wgpu_device().clone();
            let mut blit = render_state
                .fallback_blit
                .lock()
                .expect("the DLSS fallback blit lock is never poisoned");
            let pass = blit.get_or_insert_with(|| FallbackBlitPass::new(&device));
            pass.encode(
                &device,
                render_context.command_encoder(),
                color,
                post_process.destination,
                resolutions.upscaled,
                true,
            );
            render_state.record_encode_error(
                context.built_for(),
                format!("DLSS view upscale failed: {error}"),
            );
        }
        Ok(())
    }
}

/// Render-graph label for the layer-only splat DLSS pass in the root graph.
#[cfg(feature = "dlss")]
#[derive(Debug, Hash, PartialEq, Eq, Clone, bevy::render::render_graph::RenderLabel)]
pub struct SplatLayerDlssLabel;

/// Render-graph label for the whole-view DLSS pass in `Core3d`.
#[cfg(feature = "dlss")]
#[derive(Debug, Hash, PartialEq, Eq, Clone, bevy::render::render_graph::RenderLabel)]
pub struct DlssUpscaleLabel;

/// Copies the render world's `DlssState` (and any runtime error) back into the
/// main world.
#[cfg(feature = "dlss")]
pub fn write_back_dlss_state(
    state: Option<Res<DlssState>>,
    runtime_error: Option<Res<DlssRuntimeError>>,
    mut main_world: ResMut<MainWorld>,
) {
    if let Some(state) = state {
        main_world.insert_resource(*state);
    }
    if let Some(runtime_error) = runtime_error {
        main_world.insert_resource(runtime_error.clone());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The subrect handed to DLSS must be the size actually RENDERED.
    ///
    /// `dlss_wgpu` defaults `partial_texture_size` to the feature's MAXIMUM
    /// render resolution, while `render_resolution()` reports its MINIMUM --
    /// and the splat passes render at the latter. Leaving the default in place
    /// told DLSS to read a region larger than the one that was drawn, so it
    /// upscaled uninitialised texels and produced an entirely black frame.
    ///
    /// Nothing failed loudly: `render()` returned Ok, the feature reported the
    /// right resolutions, and the benchmark still showed the full 2.2x speedup,
    /// because the splat passes really were rendering a quarter of the pixels.
    /// Only the picture was missing. This pins the two together.
    #[test]
    fn the_dlss_subrect_is_the_resolution_the_splats_rendered_at() {
        let state = DlssState::active_only(DlssResolutions {
            render: UVec2::new(800, 500),
            upscaled: UVec2::new(1600, 1000),
            feature: DlssFeature::SuperResolution,
        });
        let window = UVec2::new(1600, 1000);
        assert_eq!(state.render_size(window), UVec2::new(800, 500));
        assert_eq!(
            state.active.expect("active").render,
            state.render_size(window),
            "the subrect passed to DLSS as partial_texture_size is \
             DlssResolutions::render, which must equal what the splat \
             passes were told to render"
        );
    }

    /// Every usage NGX silently depends on when the whole view is upscaled.
    ///
    /// None of these makes `render()` fail when it is missing, which is why
    /// they are pinned here:
    ///
    /// * `STORAGE_BINDING` -- DLSS writes its output as a storage image, and
    ///   it is also what makes `dlss_wgpu` describe the resource to NGX as
    ///   read-write.
    /// * `COPY_DST` -- NGX clears the output with `vkCmdClearColorImage`
    ///   first, which Vulkan only permits on an image created with
    ///   `TRANSFER_DST`. Without it the clear is rejected
    ///   (`VUID-vkCmdClearColorImage-image-00002`) and the upscale writes
    ///   nothing at all.
    /// * `COPY_SRC` -- NGX will not read Bevy's view target in place, so the
    ///   rendered subrect is copied into a texture the renderer owns and that
    ///   copy is what NGX reads. See `DlssRenderState::stage_input`.
    ///
    /// The staged copy must also match the view target's format, or the blit
    /// is invalid.
    #[test]
    fn the_view_target_allows_everything_the_upscale_needs_of_it() {
        use bevy::render::render_resource::TextureUsages;

        let usages = super::super::composite::VIEW_TARGET_UPSCALING_USAGES;
        for (usage, why) in [
            (
                TextureUsages::STORAGE_BINDING,
                "DLSS writes a storage image",
            ),
            (TextureUsages::COPY_DST, "NGX clears the output first"),
            (TextureUsages::COPY_SRC, "the colour input has to be staged"),
        ] {
            assert!(
                usages.contains(usage),
                "the upscaled view target must allow {usage:?}: {why}"
            );
        }
        assert!(
            super::super::composite::DEPTH_UPSCALING_USAGES
                .contains(TextureUsages::TEXTURE_BINDING),
            "DLSS samples the depth texture"
        );
        assert_eq!(
            super::super::composite::VIEW_UPSCALING_FORMAT,
            bevy::render::view::ViewTarget::TEXTURE_FORMAT_HDR,
            "the staged colour is blitted out of an HDR view target, so it \
             must share that format"
        );
    }

    /// A window resize leaves the feature reporting last frame's size. Rendering
    /// at that stale size into this frame's textures would scale the image
    /// rather than fail, so full resolution is the safe answer for one frame.
    #[test]
    fn a_stale_resolution_falls_back_to_the_window() {
        let state = DlssState::active_only(DlssResolutions {
            render: UVec2::new(800, 500),
            upscaled: UVec2::new(1600, 1000),
            feature: DlssFeature::SuperResolution,
        });
        assert_eq!(
            state.render_size(UVec2::new(2560, 1440)),
            UVec2::new(2560, 1440)
        );
    }

    /// Without DLSS the render size is the window size, unconditionally.
    #[test]
    fn no_dlss_renders_at_the_window_size() {
        assert_eq!(
            DlssState::OFF.render_size(UVec2::new(1600, 1000)),
            UVec2::new(1600, 1000)
        );
        assert!(!DlssState::OFF.is_active());
    }

    #[test]
    fn whole_view_activation_waits_for_matching_splat_textures_when_splats_are_active() {
        let resolutions = DlssResolutions {
            render: UVec2::new(800, 500),
            upscaled: UVec2::new(1600, 1000),
            feature: DlssFeature::SuperResolution,
        };
        let state = DlssState::active_only(resolutions);
        let config = DlssConfig {
            quality: DlssQuality::Performance,
            feature: DlssFeature::SuperResolution,
            output_size: UVec2::new(1600, 1000),
            view_upscaling: true,
            jitter: true,
            frame: 1,
        };

        // Billboard-only mode activates immediately without SplatTextures.
        assert_eq!(
            view_upscale_ready_for_frame(
                Some(&config),
                Some(&state),
                Some(&super::super::SplatActive(false)),
                None,
                false,
            ),
            Some(resolutions)
        );

        let dummy_textures = |size: UVec2, window_size: UVec2| super::super::SplatTextures {
            color: Handle::default(),
            depth: Handle::default(),
            history_color: Handle::default(),
            history_depth: Handle::default(),
            motion: Handle::default(),
            upscaled: None,
            size,
            window_size,
        };

        // Transition frame while MainWorld still has full-res textures:
        // whole-view DLSS must wait so meshes, splats, and NGX share one jitter grid.
        let stale = dummy_textures(UVec2::new(1600, 1000), UVec2::new(1600, 1000));
        assert_eq!(
            view_upscale_ready_for_frame(
                Some(&config),
                Some(&state),
                Some(&super::super::SplatActive(true)),
                Some(&stale),
                true,
            ),
            None
        );
        assert!(!dlss_state_for_splat_frame(
            Some(&config),
            Some(&state),
            Some(&super::super::SplatActive(true)),
            Some(&stale),
            true,
            false,
        )
        .is_active());

        // Matching dimensions whose GPU upload is still pending under Bevy's
        // per-frame upload budget must also keep DLSS gated off.
        let matched = dummy_textures(UVec2::new(800, 500), UVec2::new(1600, 1000));
        assert_eq!(
            view_upscale_ready_for_frame(
                Some(&config),
                Some(&state),
                Some(&super::super::SplatActive(true)),
                Some(&matched),
                false,
            ),
            None
        );
        assert!(!dlss_state_for_splat_frame(
            Some(&config),
            Some(&state),
            Some(&super::super::SplatActive(true)),
            Some(&matched),
            false,
            false,
        )
        .is_active());

        // Once SplatTextures match `resolutions.render` AND are resident on the
        // GPU, everything activates together.
        assert_eq!(
            view_upscale_ready_for_frame(
                Some(&config),
                Some(&state),
                Some(&super::super::SplatActive(true)),
                Some(&matched),
                true,
            ),
            Some(resolutions)
        );
        assert_eq!(
            dlss_state_for_splat_frame(
                Some(&config),
                Some(&state),
                Some(&super::super::SplatActive(true)),
                Some(&matched),
                true,
                false,
            )
            .active,
            Some(resolutions)
        );
    }
}
