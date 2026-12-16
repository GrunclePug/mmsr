//! DLSS 5 Neural Rendering integration via the local OpenDLSS-NR Vulkan bridge.
//!
//! Dynamically loads `libdlss5_nr.so` / `dlss5_nr.dll` installed by
//! `scripts/setup_sdks.sh` (or `setup_sdks.ps1`), keeping startup fast and idle
//! VRAM at zero until the user opts in from **Pause -> Experimental** or passes
//! `--dlss5`. Supports multi-application (`1..=8` chained neural passes in one
//! Vulkan submission, with independent per-pass temporal history surfaces).

use std::ffi::{c_char, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::Mutex;

use bevy::camera::{CameraMainTextureUsages, MainPassResolutionOverride};
use bevy::core_pipeline::prepass::ViewPrepassTextures;
use bevy::prelude::*;
use bevy::render::extract_component::ExtractComponent;
use bevy::render::extract_resource::ExtractResource;
use bevy::render::render_graph::{NodeRunError, RenderGraphContext, RenderLabel, ViewNode};
use bevy::render::render_resource::{
    BindGroupEntries, BindGroupLayout, BindGroupLayoutEntry, BindingType, Buffer,
    BufferBindingType, BufferDescriptor, BufferUsages, ComputePassDescriptor, ComputePipeline,
    Extent3d, MapMode, PipelineLayoutDescriptor, PollType, RawComputePipelineDescriptor,
    ShaderModuleDescriptor, ShaderSource, ShaderStages, StorageTextureAccess, TexelCopyBufferInfo,
    TexelCopyBufferLayout, Texture, TextureDescriptor, TextureDimension, TextureFormat,
    TextureSampleType, TextureUsages, TextureView, TextureViewDescriptor, TextureViewDimension,
};

const COPY_BYTES_PER_ROW_ALIGNMENT: u32 = 256;
use bevy::render::renderer::{RenderContext, RenderDevice, RenderQueue};
use bevy::render::view::{ExtractedView, ViewTarget};
use bevy::render::MainWorld;

pub use spatial_viewer_ui::{
    Dlss5Style, DEFAULT_DLSS5_INTENSITY, DEFAULT_DLSS5_PASSES, MAX_DLSS5_PASSES, MIN_DLSS5_PASSES,
};

const BUILD_TIME_DLSS5_DIR: Option<&str> = option_env!("SPATIAL_DLSS5_DEFAULT_DIR");

#[cfg(target_os = "windows")]
const DLSS5_LIB_NAME: &str = "dlss5_nr.dll";
#[cfg(not(target_os = "windows"))]
const DLSS5_LIB_NAME: &str = "libdlss5_nr.so";

/// Marks the main scene camera that DLSS 5 Neural Rendering should process.
#[derive(Component, Clone, Copy, Default, ExtractComponent)]
pub struct Dlss5Camera;

/// Render-graph label for the DLSS 5 Neural Rendering post-pass in `Core3d`.
#[derive(Debug, Hash, PartialEq, Eq, Clone, RenderLabel)]
pub struct Dlss5Label;

/// Discovered on-disk paths for the DLSS 5 model and compute bridge runtime.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Dlss5Paths {
    pub root: PathBuf,
    pub library: PathBuf,
    pub model_dir: PathBuf,
    pub shaders_dir: PathBuf,
    pub viewer_shaders_dir: PathBuf,
}

impl Dlss5Paths {
    fn from_root(root: PathBuf) -> Option<Self> {
        let model_dir = root.join("model");
        let runtime_dir = root.join("runtime");
        let library = runtime_dir.join(DLSS5_LIB_NAME);
        let shaders_dir = runtime_dir.join("shaders");
        let viewer_shaders_dir = runtime_dir.join("viewer_shaders");
        if library.is_file()
            && model_dir.join("manifest.json").is_file()
            && model_dir.join("model").join("weights.bin").is_file()
            && shaders_dir.is_dir()
            && viewer_shaders_dir
                .join("nr_viewer_composite.comp.spv")
                .is_file()
            && viewer_shaders_dir.join("nr_preprocess.comp.spv").is_file()
        {
            Some(Self {
                root,
                library,
                model_dir,
                shaders_dir,
                viewer_shaders_dir,
            })
        } else {
            None
        }
    }
}

/// Startup discovery result for DLSS 5 Neural Rendering.
#[derive(Resource, Debug, Clone, Default, ExtractResource)]
pub struct Dlss5Capability {
    pub available: bool,
    pub paths: Option<Dlss5Paths>,
    pub unavailable_reason: Option<String>,
}

/// Per-frame DLSS 5 configuration extracted from the main world to the render world.
#[derive(Resource, Debug, Clone, Copy, PartialEq, ExtractResource)]
pub struct Dlss5Config {
    pub enabled: bool,
    pub passes: u32,
    pub style: Dlss5Style,
    pub intensity: f32,
    pub temporal: bool,
    pub reset_generation: u64,
}

impl Default for Dlss5Config {
    fn default() -> Self {
        Self {
            enabled: false,
            passes: DEFAULT_DLSS5_PASSES,
            style: Dlss5Style::Natural,
            intensity: DEFAULT_DLSS5_INTENSITY,
            temporal: true,
            reset_generation: 0,
        }
    }
}

/// Live DLSS 5 runtime status written by the render world and read back by the
/// main world for Pause -> Experimental.
#[derive(Resource, Debug, Clone, Default, PartialEq, Eq)]
pub struct Dlss5RuntimeState {
    pub active_passes: u32,
    pub last_ms_tenths: u32,
    pub device_name: Option<String>,
    pub runtime_error: Option<String>,
}

/// Probes local paths (and verifies the shared library loads) without
/// allocating GPU memory until DLSS 5 is turned on.
/// Probes local disk paths for the DLSS 5 runtime library, compiled shaders,
/// and extracted model weights without `dlopen`-ing the shared library at
/// startup (zero static initializers or VRAM until the user enables DLSS 5).
pub fn probe_dlss5_capability() -> Dlss5Capability {
    let candidates = candidate_dlss5_roots();
    let Some(paths) = candidates.into_iter().find_map(Dlss5Paths::from_root) else {
        return Dlss5Capability {
            available: false,
            paths: None,
            unavailable_reason: Some(
                "DLSS 5 runtime/model not installed. Run scripts/setup_sdks.sh (or setup_sdks.ps1)."
                    .to_owned(),
            ),
        };
    };

    Dlss5Capability {
        available: true,
        paths: Some(paths),
        unavailable_reason: None,
    }
}

fn candidate_dlss5_roots() -> Vec<PathBuf> {
    let mut roots = Vec::new();
    for var in ["SPATIAL_DLSS5_DIR", "DLSS5_DIR"] {
        if let Some(val) = std::env::var_os(var) {
            if !val.is_empty() {
                roots.push(PathBuf::from(val));
            }
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            roots.push(dir.join("dlss5"));
            roots.push(dir.join(".sdks").join("dlss5"));
            if let Some(parent) = dir.parent() {
                roots.push(parent.join(".sdks").join("dlss5"));
                if let Some(grand) = parent.parent() {
                    roots.push(grand.join(".sdks").join("dlss5"));
                }
            }
        }
    }
    if let Ok(cwd) = std::env::current_dir() {
        roots.push(cwd.join(".sdks").join("dlss5"));
        roots.push(cwd.join("viewer").join(".sdks").join("dlss5"));
    }
    if let Some(baked) = BUILD_TIME_DLSS5_DIR {
        if !baked.is_empty() {
            roots.push(PathBuf::from(baked));
        }
    }
    roots
}

#[repr(C)]
struct Dlss5RunParams {
    width: u32,
    height: u32,
    passes: u32,
    style: u32,
    intensity: f32,
    local_tone: f32,
    local_structure: f32,
    skin_structure: f32,
    paper_white: f32,
    color_strength: f32,
    auto_mask: u32,
    temporal: u32,
    reset_history: u32,
    has_motion: u32,
}

type FnLastError = unsafe extern "C" fn() -> *const c_char;
type FnCreate = unsafe extern "C" fn(*const c_char, *const c_char, *const c_char) -> *mut c_void;
type FnDestroy = unsafe extern "C" fn(*mut c_void);
type FnDeviceName = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FnResetHistory = unsafe extern "C" fn(*mut c_void);
type FnLastMs = unsafe extern "C" fn(*mut c_void) -> f64;
type FnRun = unsafe extern "C" fn(*mut c_void, *mut u8, *const u8, *const Dlss5RunParams) -> i32;

struct Dlss5Bridge {
    _library: libloading::Library,
    handle: *mut c_void,
    fn_last_error: FnLastError,
    fn_destroy: FnDestroy,
    fn_reset_history: FnResetHistory,
    fn_last_ms: FnLastMs,
    fn_run: FnRun,
    device_name: String,
}

// The underlying Vulkan engine is synchronized behind a `Mutex`.
unsafe impl Send for Dlss5Bridge {}

impl Drop for Dlss5Bridge {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.fn_destroy)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

impl Dlss5Bridge {
    fn open(paths: &Dlss5Paths) -> Result<Self, String> {
        let library = unsafe { libloading::Library::new(&paths.library) }
            .map_err(|e| format!("dlopen {} failed: {e}", paths.library.display()))?;
        let fn_last_error: FnLastError = *unsafe { library.get(b"dlss5_last_error\0") }
            .map_err(|e| format!("missing dlss5_last_error: {e}"))?;
        let fn_create: FnCreate = *unsafe { library.get(b"dlss5_create\0") }
            .map_err(|e| format!("missing dlss5_create: {e}"))?;
        let fn_destroy: FnDestroy = *unsafe { library.get(b"dlss5_destroy\0") }
            .map_err(|e| format!("missing dlss5_destroy: {e}"))?;
        let fn_device_name: FnDeviceName = *unsafe { library.get(b"dlss5_device_name\0") }
            .map_err(|e| format!("missing dlss5_device_name: {e}"))?;
        let fn_reset_history: FnResetHistory = *unsafe { library.get(b"dlss5_reset_history\0") }
            .map_err(|e| format!("missing dlss5_reset_history: {e}"))?;
        let fn_last_ms: FnLastMs = *unsafe { library.get(b"dlss5_last_ms\0") }
            .map_err(|e| format!("missing dlss5_last_ms: {e}"))?;
        let fn_run: FnRun = *unsafe { library.get(b"dlss5_run\0") }
            .map_err(|e| format!("missing dlss5_run: {e}"))?;

        let c_model = path_to_cstring(&paths.model_dir)?;
        let c_shaders = path_to_cstring(&paths.shaders_dir)?;
        let c_viewer = path_to_cstring(&paths.viewer_shaders_dir)?;
        let handle = unsafe { fn_create(c_model.as_ptr(), c_shaders.as_ptr(), c_viewer.as_ptr()) };
        if handle.is_null() {
            let err = unsafe { cstr_to_string(fn_last_error()) };
            return Err(if err.is_empty() {
                "dlss5_create returned null".to_owned()
            } else {
                err
            });
        }
        let device_name = unsafe { cstr_to_string(fn_device_name(handle)) };
        Ok(Self {
            _library: library,
            handle,
            fn_last_error,
            fn_destroy,
            fn_reset_history,
            fn_last_ms,
            fn_run,
            device_name,
        })
    }

    fn reset_history(&self) {
        unsafe { (self.fn_reset_history)(self.handle) };
    }

    fn run(
        &mut self,
        rgba16f_color: &mut [u8],
        rgba16f_motion: Option<&[u8]>,
        params: &Dlss5RunParams,
    ) -> Result<f64, String> {
        let motion_ptr = rgba16f_motion.map_or(std::ptr::null(), |m| m.as_ptr());
        let rc =
            unsafe { (self.fn_run)(self.handle, rgba16f_color.as_mut_ptr(), motion_ptr, params) };
        if rc != 0 {
            let err = unsafe { cstr_to_string((self.fn_last_error)()) };
            return Err(if err.is_empty() {
                format!("dlss5_run failed with status {rc}")
            } else {
                err
            });
        }
        Ok(unsafe { (self.fn_last_ms)(self.handle) })
    }
}

fn path_to_cstring(path: &Path) -> Result<CString, String> {
    CString::new(path.to_string_lossy().as_bytes())
        .map_err(|_| format!("DLSS 5 path contains NUL byte: {}", path.display()))
}

unsafe fn cstr_to_string(ptr: *const c_char) -> String {
    if ptr.is_null() {
        return String::new();
    }
    unsafe { CStr::from_ptr(ptr) }
        .to_string_lossy()
        .into_owned()
}

const MOTION_PACK_WGSL: &str = r#"
struct PackParams {
    dst_w: u32,
    dst_h: u32,
    src_w: u32,
    src_h: u32,
}

@group(0) @binding(0) var src_motion: texture_2d<f32>;
@group(0) @binding(1) var dst_motion: texture_storage_2d<rgba16float, write>;
@group(0) @binding(2) var<uniform> params: PackParams;

@compute @workgroup_size(8, 8, 1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
    if gid.x >= params.dst_w || gid.y >= params.dst_h {
        return;
    }
    let sx = min((gid.x * params.src_w) / max(params.dst_w, 1u), params.src_w - 1u);
    let sy = min((gid.y * params.src_h) / max(params.dst_h, 1u), params.src_h - 1u);
    let fwd = textureLoad(src_motion, vec2<i32>(i32(sx), i32(sy)), 0).xy;
    let back = -fwd;
    let curr_u = (f32(gid.x) + 0.5) / f32(max(params.dst_w, 1u));
    let curr_v = (f32(gid.y) + 0.5) / f32(max(params.dst_h, 1u));
    let prev_u = curr_u + back.x;
    let prev_v = curr_v + back.y;
    let valid = select(
        0.0,
        1.0,
        prev_u >= 0.0 && prev_u <= 1.0 && prev_v >= 0.0 && prev_v <= 1.0
    );
    textureStore(dst_motion, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(back.x, back.y, valid, 0.0));
}
"#;

struct StagingSlot {
    buffer: Buffer,
    bytes_per_row: u32,
    size: UVec2,
}

struct MotionPackPipeline {
    layout: BindGroupLayout,
    pipeline: ComputePipeline,
    params_buffer: Buffer,
}

struct MotionPackTarget {
    texture: Texture,
    view: TextureView,
    size: UVec2,
}

#[derive(Default)]
struct Dlss5Inner {
    bridge: Option<Dlss5Bridge>,
    color_staging: Option<StagingSlot>,
    motion_staging: Option<StagingSlot>,
    motion_packer: Option<MotionPackPipeline>,
    motion_target: Option<MotionPackTarget>,
    color_tight: Vec<u8>,
    motion_tight: Vec<u8>,
    last_reset_generation: u64,
    failed_init: bool,
}

/// Render-world resource owning the lazily initialized DLSS 5 Vulkan engine and
/// reusable staging buffers.
#[derive(Resource, Default)]
pub struct Dlss5RenderState {
    inner: Mutex<Dlss5Inner>,
    status: Mutex<Dlss5RuntimeState>,
}

impl Dlss5RenderState {
    fn snapshot_status(&self) -> Dlss5RuntimeState {
        self.status
            .lock()
            .expect("DLSS 5 status lock is never poisoned")
            .clone()
    }

    fn set_status(&self, next: Dlss5RuntimeState) {
        *self
            .status
            .lock()
            .expect("DLSS 5 status lock is never poisoned") = next;
    }
}

/// Adds `COPY_SRC | COPY_DST` to `CameraMainTextureUsages` for any view carrying
/// [`Dlss5Camera`], before Bevy allocates view targets.
pub fn prepare_dlss5_view_usages(
    mut views: Query<&mut CameraMainTextureUsages, With<Dlss5Camera>>,
) {
    for mut usages in &mut views {
        *usages = usages.with(TextureUsages::COPY_SRC | TextureUsages::COPY_DST);
    }
}

/// Drops the DLSS 5 engine when disabled so turning it off releases model VRAM.
pub fn prepare_dlss5_state(
    config: Option<Res<Dlss5Config>>,
    render_state: Option<Res<Dlss5RenderState>>,
) {
    let Some(render_state) = render_state else {
        return;
    };
    let enabled = config.is_some_and(|cfg| cfg.enabled);
    if !enabled {
        let mut inner = render_state
            .inner
            .lock()
            .expect("DLSS 5 inner lock is never poisoned");
        let device_name = inner.bridge.as_ref().map(|b| b.device_name.clone());
        if inner.bridge.is_some()
            || inner.color_staging.is_some()
            || inner.motion_target.is_some()
            || inner.failed_init
        {
            inner.bridge = None;
            inner.color_staging = None;
            inner.motion_staging = None;
            inner.motion_target = None;
            inner.color_tight.clear();
            inner.motion_tight.clear();
            inner.failed_init = false;
        }
        let mut status = render_state.snapshot_status();
        if status.active_passes != 0
            || status.runtime_error.is_some()
            || (device_name.is_some() && status.device_name.is_none())
        {
            status.active_passes = 0;
            status.last_ms_tenths = 0;
            status.runtime_error = None;
            if device_name.is_some() {
                status.device_name = device_name;
            }
            render_state.set_status(status);
        }
    }
}

/// Copies the render world's [`Dlss5RuntimeState`] back into `MainWorld`.
pub fn write_back_dlss5_state(
    render_state: Option<Res<Dlss5RenderState>>,
    mut main_world: ResMut<MainWorld>,
) {
    let Some(render_state) = render_state else {
        return;
    };
    let next = render_state.snapshot_status();
    let changed = main_world
        .get_resource::<Dlss5RuntimeState>()
        .is_none_or(|current| *current != next);
    if changed {
        main_world.insert_resource(next);
    }
}

/// `Core3d` render-graph node executing `1..=8` DLSS 5 Neural Rendering passes
/// on the linear HDR `ViewTarget` immediately before Bevy `Tonemapping`.
#[derive(Default)]
pub struct Dlss5ViewNode;

impl ViewNode for Dlss5ViewNode {
    type ViewQuery = (
        &'static ViewTarget,
        Option<&'static ViewPrepassTextures>,
        Option<&'static MainPassResolutionOverride>,
        &'static ExtractedView,
        &'static Dlss5Camera,
    );

    fn run(
        &self,
        _graph: &mut RenderGraphContext,
        render_context: &mut RenderContext,
        (view_target, prepass_textures, resolution_override, _view, _): bevy::ecs::query::QueryItem<
            Self::ViewQuery,
        >,
        world: &World,
    ) -> Result<(), NodeRunError> {
        let Some(config) = world.get_resource::<Dlss5Config>() else {
            return Ok(());
        };
        if !config.enabled {
            return Ok(());
        }
        let Some(capability) = world.get_resource::<Dlss5Capability>() else {
            return Ok(());
        };
        let Some(paths) = capability.paths.as_ref() else {
            return Ok(());
        };
        let Some(render_state) = world.get_resource::<Dlss5RenderState>() else {
            return Ok(());
        };
        if view_target.main_texture_format() != ViewTarget::TEXTURE_FORMAT_HDR {
            return Ok(());
        }
        let main_tex = view_target.main_texture();
        let required_usages = TextureUsages::COPY_SRC | TextureUsages::COPY_DST;
        if !main_tex.usage().contains(required_usages) {
            return Ok(());
        }
        let extent = main_tex.size();
        let width = extent.width;
        let height = extent.height;
        if width < 33 || height < 33 {
            return Ok(());
        }

        let mut inner = render_state
            .inner
            .lock()
            .expect("DLSS 5 inner lock is never poisoned");
        if inner.failed_init {
            return Ok(());
        }
        if inner.bridge.is_none() {
            match Dlss5Bridge::open(paths) {
                Ok(bridge) => {
                    info!(
                        "DLSS 5 Neural Rendering initialized on {}",
                        bridge.device_name
                    );
                    inner.bridge = Some(bridge);
                }
                Err(error) => {
                    warn!("DLSS 5 initialization failed: {error}");
                    inner.failed_init = true;
                    render_state.set_status(Dlss5RuntimeState {
                        active_passes: 0,
                        last_ms_tenths: 0,
                        device_name: None,
                        runtime_error: Some(error),
                    });
                    return Ok(());
                }
            }
        }

        let target_size = UVec2::new(width, height);
        let render_device = render_context.render_device().clone();
        ensure_staging(
            &render_device,
            &mut inner.color_staging,
            target_size,
            8,
            "dlss5 color readback",
        );

        let motion_tex = if config.temporal {
            prepass_textures
                .and_then(|p| p.motion_vectors.as_ref())
                .filter(|mv| mv.texture.texture.format() == TextureFormat::Rg16Float)
        } else {
            None
        };
        let motion_valid_size = motion_tex.and_then(|mv| {
            let s = mv.texture.texture.size();
            let valid = resolution_override
                .map(|ov| UVec2::new(ov.0.x.min(s.width), ov.0.y.min(s.height)))
                .unwrap_or(UVec2::new(s.width, s.height));
            (valid.x > 0 && valid.y > 0).then_some(valid)
        });
        if motion_valid_size.is_some() {
            ensure_staging(
                &render_device,
                &mut inner.motion_staging,
                target_size,
                8,
                "dlss5 motion readback",
            );
            ensure_motion_packer(&render_device, &mut inner.motion_packer);
            ensure_motion_target(&render_device, &mut inner.motion_target, target_size);
        }

        let queue = world.resource::<RenderQueue>();
        if let (Some(valid), Some(packer)) = (motion_valid_size, inner.motion_packer.as_ref()) {
            let uniform_words: [u32; 4] = [width, height, valid.x, valid.y];
            queue.write_buffer(
                &packer.params_buffer,
                0,
                bytemuck::cast_slice(&uniform_words),
            );
        }

        // Encode GPU -> CPU readback copies into the current encoder, packing
        // Bevy's prepass motion texture (which only has TEXTURE_BINDING) into
        // our own RGBA16F STORAGE_BINDING | COPY_SRC target on the GPU first.
        {
            let encoder = render_context.command_encoder();
            let color_slot = inner.color_staging.as_ref().expect("color staging");
            encoder.copy_texture_to_buffer(
                main_tex.as_image_copy(),
                TexelCopyBufferInfo {
                    buffer: &color_slot.buffer,
                    layout: TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(color_slot.bytes_per_row),
                        rows_per_image: Some(height),
                    },
                },
                Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                },
            );
            if let (Some(mv), Some(_), Some(packer), Some(target), Some(motion_slot)) = (
                motion_tex,
                motion_valid_size,
                inner.motion_packer.as_ref(),
                inner.motion_target.as_ref(),
                inner.motion_staging.as_ref(),
            ) {
                let bind_group = render_device.create_bind_group(
                    Some("dlss5 motion pack bind group"),
                    &packer.layout,
                    &BindGroupEntries::sequential((
                        &mv.texture.default_view,
                        &target.view,
                        packer.params_buffer.as_entire_binding(),
                    )),
                );
                {
                    let mut pass = encoder.begin_compute_pass(&ComputePassDescriptor {
                        label: Some("dlss5 motion pack"),
                        timestamp_writes: None,
                    });
                    pass.set_pipeline(&packer.pipeline);
                    pass.set_bind_group(0, &bind_group, &[]);
                    pass.dispatch_workgroups(width.div_ceil(8), height.div_ceil(8), 1);
                }
                encoder.copy_texture_to_buffer(
                    target.texture.as_image_copy(),
                    TexelCopyBufferInfo {
                        buffer: &motion_slot.buffer,
                        layout: TexelCopyBufferLayout {
                            offset: 0,
                            bytes_per_row: Some(motion_slot.bytes_per_row),
                            rows_per_image: Some(height),
                        },
                    },
                    Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }

        let prev = std::mem::replace(
            render_context,
            RenderContext::new(render_device.clone(), None),
        );
        let (cbs, dev, diag) = prev.finish();
        *render_context = RenderContext::new(dev, diag);
        queue.submit(cbs);

        // Map and unpack color (RGBA16F).
        let tight_bytes = width as usize * height as usize * 8;
        inner.color_tight.resize(tight_bytes, 0);
        {
            let Dlss5Inner {
                color_staging,
                color_tight,
                ..
            } = &mut *inner;
            let color_slot = color_staging.as_ref().expect("color staging");
            let slice = color_slot.buffer.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = render_device.poll(PollType::wait_indefinitely());
            if rx.recv().ok().and_then(Result::ok).is_none() {
                return Ok(());
            }
            let mapped = slice.get_mapped_range();
            unpack_rows(
                &mapped,
                color_slot.bytes_per_row as usize,
                width as usize * 8,
                height as usize,
                color_tight,
            );
            drop(mapped);
            color_slot.buffer.unmap();
        }

        // Map and unpack GPU-packed OpenDLSS-NR motion (RGBA16F backward UV + valid).
        let mut has_motion = false;
        if motion_valid_size.is_some() {
            inner.motion_tight.resize(tight_bytes, 0);
            let Dlss5Inner {
                motion_staging,
                motion_tight,
                ..
            } = &mut *inner;
            let motion_slot = motion_staging.as_ref().expect("motion staging");
            let slice = motion_slot.buffer.slice(..);
            let (tx, rx) = std::sync::mpsc::channel();
            slice.map_async(MapMode::Read, move |res| {
                let _ = tx.send(res);
            });
            let _ = render_device.poll(PollType::wait_indefinitely());
            if rx.recv().ok().and_then(Result::ok).is_some() {
                let mapped = slice.get_mapped_range();
                unpack_rows(
                    &mapped,
                    motion_slot.bytes_per_row as usize,
                    width as usize * 8,
                    height as usize,
                    motion_tight,
                );
                drop(mapped);
                motion_slot.buffer.unmap();
                has_motion = true;
            }
        }

        let reset_history = inner.last_reset_generation != config.reset_generation;
        inner.last_reset_generation = config.reset_generation;

        let passes = config.passes.clamp(MIN_DLSS5_PASSES, MAX_DLSS5_PASSES);
        let params = Dlss5RunParams {
            width,
            height,
            passes,
            style: config.style.raw_id(),
            intensity: config.intensity.clamp(0.0, 1.0),
            local_tone: 0.5,
            local_structure: 0.5,
            skin_structure: 0.0,
            paper_white: 1.0,
            color_strength: 1.0,
            auto_mask: 1,
            temporal: u32::from(config.temporal && has_motion),
            reset_history: u32::from(reset_history),
            has_motion: u32::from(has_motion),
        };

        let Dlss5Inner {
            bridge,
            color_tight,
            motion_tight,
            ..
        } = &mut *inner;
        let bridge = bridge.as_mut().expect("bridge initialized above");
        if reset_history {
            bridge.reset_history();
        }
        let motion_slice = has_motion.then_some(motion_tight.as_slice());
        match bridge.run(color_tight, motion_slice, &params) {
            Ok(ms) => {
                queue.write_texture(
                    main_tex.as_image_copy(),
                    color_tight,
                    TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(width * 8),
                        rows_per_image: Some(height),
                    },
                    Extent3d {
                        width,
                        height,
                        depth_or_array_layers: 1,
                    },
                );
                render_state.set_status(Dlss5RuntimeState {
                    active_passes: passes,
                    last_ms_tenths: (ms.max(0.0) * 10.0).round() as u32,
                    device_name: Some(bridge.device_name.clone()),
                    runtime_error: None,
                });
            }
            Err(error) => {
                warn!("DLSS 5 execution failed: {error}");
                render_state.set_status(Dlss5RuntimeState {
                    active_passes: 0,
                    last_ms_tenths: 0,
                    device_name: Some(bridge.device_name.clone()),
                    runtime_error: Some(error),
                });
            }
        }

        Ok(())
    }
}

fn ensure_motion_packer(device: &RenderDevice, slot: &mut Option<MotionPackPipeline>) {
    if slot.is_some() {
        return;
    }
    let layout = device.create_bind_group_layout(
        Some("dlss5 motion pack layout"),
        &[
            BindGroupLayoutEntry {
                binding: 0,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Texture {
                    sample_type: TextureSampleType::Float { filterable: false },
                    view_dimension: TextureViewDimension::D2,
                    multisampled: false,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 1,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::StorageTexture {
                    access: StorageTextureAccess::WriteOnly,
                    format: TextureFormat::Rgba16Float,
                    view_dimension: TextureViewDimension::D2,
                },
                count: None,
            },
            BindGroupLayoutEntry {
                binding: 2,
                visibility: ShaderStages::COMPUTE,
                ty: BindingType::Buffer {
                    ty: BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            },
        ],
    );
    let module = device
        .wgpu_device()
        .create_shader_module(ShaderModuleDescriptor {
            label: Some("dlss5 motion pack shader"),
            source: ShaderSource::Wgsl(MOTION_PACK_WGSL.into()),
        });
    let pipeline_layout = device
        .wgpu_device()
        .create_pipeline_layout(&PipelineLayoutDescriptor {
            label: Some("dlss5 motion pack pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
    let pipeline = ComputePipeline::from(device.wgpu_device().create_compute_pipeline(
        &RawComputePipelineDescriptor {
            label: Some("dlss5 motion pack pipeline"),
            layout: Some(&pipeline_layout),
            module: &module,
            entry_point: Some("main"),
            compilation_options: Default::default(),
            cache: None,
        },
    ));
    let params_buffer = device.create_buffer(&BufferDescriptor {
        label: Some("dlss5 motion pack params"),
        size: 16,
        usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
        mapped_at_creation: false,
    });
    *slot = Some(MotionPackPipeline {
        layout,
        pipeline,
        params_buffer,
    });
}

fn ensure_motion_target(device: &RenderDevice, slot: &mut Option<MotionPackTarget>, size: UVec2) {
    if slot.as_ref().is_some_and(|t| t.size == size) {
        return;
    }
    let texture = device.create_texture(&TextureDescriptor {
        label: Some("dlss5 packed motion"),
        size: Extent3d {
            width: size.x,
            height: size.y,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format: TextureFormat::Rgba16Float,
        usage: TextureUsages::STORAGE_BINDING | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = texture.create_view(&TextureViewDescriptor::default());
    *slot = Some(MotionPackTarget {
        texture,
        view,
        size,
    });
}

fn aligned_bytes_per_row(width: u32, bytes_per_pixel: u32) -> u32 {
    let unaligned = width.saturating_mul(bytes_per_pixel);
    let align = COPY_BYTES_PER_ROW_ALIGNMENT;
    unaligned.div_ceil(align) * align
}

fn ensure_staging(
    device: &RenderDevice,
    slot: &mut Option<StagingSlot>,
    size: UVec2,
    bytes_per_pixel: u32,
    label: &'static str,
) {
    if slot.as_ref().is_some_and(|s| s.size == size) {
        return;
    }
    let bytes_per_row = aligned_bytes_per_row(size.x, bytes_per_pixel);
    let total_bytes = u64::from(bytes_per_row) * u64::from(size.y);
    let buffer = device.create_buffer(&BufferDescriptor {
        label: Some(label),
        size: total_bytes.max(256),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    *slot = Some(StagingSlot {
        buffer,
        bytes_per_row,
        size,
    });
}

fn unpack_rows(src: &[u8], src_stride: usize, dst_row_bytes: usize, height: usize, dst: &mut [u8]) {
    if src_stride == dst_row_bytes {
        dst[..dst_row_bytes * height].copy_from_slice(&src[..dst_row_bytes * height]);
        return;
    }
    for y in 0..height {
        let s0 = y * src_stride;
        let d0 = y * dst_row_bytes;
        dst[d0..d0 + dst_row_bytes].copy_from_slice(&src[s0..s0 + dst_row_bytes]);
    }
}

/// Reference CPU converter matching `MOTION_PACK_WGSL` (retained for unit tests).
#[cfg(test)]
fn convert_bevy_motion_to_nr_rgba16f(
    src_rg16f: &[u8],
    src_stride: usize,
    src_size: UVec2,
    dst_size: UVec2,
    dst_rgba16f: &mut [u8],
) {
    const F16_ONE: u16 = 0x3C00;
    const F16_ZERO: u16 = 0x0000;
    let dst_w = dst_size.x as usize;
    let dst_h = dst_size.y as usize;
    let src_w = src_size.x as usize;
    let src_h = src_size.y as usize;
    let inv_w = 1.0 / dst_w.max(1) as f32;
    let inv_h = 1.0 / dst_h.max(1) as f32;

    for y in 0..dst_h {
        let sy = (y * src_h / dst_h).min(src_h.saturating_sub(1));
        let src_row = &src_rg16f[sy * src_stride..];
        let v = (y as f32 + 0.5) * inv_h;
        for x in 0..dst_w {
            let sx = (x * src_w / dst_w).min(src_w.saturating_sub(1));
            let s_off = sx * 4;
            let hx = u16::from_le_bytes([src_row[s_off], src_row[s_off + 1]]);
            let hy = u16::from_le_bytes([src_row[s_off + 2], src_row[s_off + 3]]);
            let fx = f16_bits_to_f32(hx);
            let fy = f16_bits_to_f32(hy);
            let u = (x as f32 + 0.5) * inv_w;
            let prev_u = u - fx;
            let prev_v = v - fy;
            let valid = fx.is_finite()
                && fy.is_finite()
                && (0.0..=1.0).contains(&prev_u)
                && (0.0..=1.0).contains(&prev_v);
            let (out_x, out_y, out_z) = if valid {
                (negate_f16_bits(hx), negate_f16_bits(hy), F16_ONE)
            } else {
                (F16_ZERO, F16_ZERO, F16_ZERO)
            };
            let d_off = (y * dst_w + x) * 8;
            dst_rgba16f[d_off..d_off + 2].copy_from_slice(&out_x.to_le_bytes());
            dst_rgba16f[d_off + 2..d_off + 4].copy_from_slice(&out_y.to_le_bytes());
            dst_rgba16f[d_off + 4..d_off + 6].copy_from_slice(&out_z.to_le_bytes());
            dst_rgba16f[d_off + 6..d_off + 8].copy_from_slice(&F16_ZERO.to_le_bytes());
        }
    }
}

#[cfg(test)]
fn negate_f16_bits(bits: u16) -> u16 {
    if (bits & 0x7FFF) == 0 {
        0
    } else {
        bits ^ 0x8000
    }
}

#[cfg(test)]
fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = u32::from((bits >> 15) & 1) << 31;
    let exp = u32::from((bits >> 10) & 0x1F);
    let mant = u32::from(bits & 0x03FF);
    let f32_bits = if exp == 0 {
        if mant == 0 {
            sign
        } else {
            let mut m = mant;
            let mut e = 127 - 14;
            while (m & 0x0400) == 0 {
                m <<= 1;
                e -= 1;
            }
            m &= 0x03FF;
            sign | (e << 23) | (m << 13)
        }
    } else if exp == 0x1F {
        sign | (0xFF << 23) | (mant << 13)
    } else {
        sign | ((exp + (127 - 15)) << 23) | (mant << 13)
    };
    f32::from_bits(f32_bits)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_decode_and_negation_match_ieee754() {
        assert_eq!(f16_bits_to_f32(0x0000), 0.0);
        assert_eq!(f16_bits_to_f32(0x3C00), 1.0);
        assert_eq!(f16_bits_to_f32(0xBC00), -1.0);
        assert!((f16_bits_to_f32(0x3800) - 0.5).abs() < 1e-6);
        assert!(f16_bits_to_f32(0x7E00).is_nan());
        assert_eq!(negate_f16_bits(0x3C00), 0xBC00);
        assert_eq!(negate_f16_bits(0x0000), 0x0000);
        assert_eq!(negate_f16_bits(0x8000), 0x0000);
    }

    #[test]
    fn motion_conversion_flips_sign_and_marks_offscreen_invalid() {
        // 2x1 Bevy Rg16Float motion:
        // pixel 0 (u=0.25): forward dx = +0.125 (0x3000) -> prev_u = 0.125 (valid), out_x = -0.125 (0xB000)
        // pixel 1 (u=0.75): forward dx = -0.5   (0xB800) -> prev_u = 1.25  (invalid), out = 0
        let mut src = Vec::new();
        src.extend_from_slice(&0x3000u16.to_le_bytes());
        src.extend_from_slice(&0x0000u16.to_le_bytes());
        src.extend_from_slice(&0xB800u16.to_le_bytes());
        src.extend_from_slice(&0x0000u16.to_le_bytes());

        let mut dst = vec![0u8; 2 * 8];
        convert_bevy_motion_to_nr_rgba16f(&src, 8, UVec2::new(2, 1), UVec2::new(2, 1), &mut dst);

        let p0 = [
            u16::from_le_bytes([dst[0], dst[1]]),
            u16::from_le_bytes([dst[2], dst[3]]),
            u16::from_le_bytes([dst[4], dst[5]]),
            u16::from_le_bytes([dst[6], dst[7]]),
        ];
        assert_eq!(p0, [0xB000, 0x0000, 0x3C00, 0x0000]);

        let p1 = [
            u16::from_le_bytes([dst[8], dst[9]]),
            u16::from_le_bytes([dst[10], dst[11]]),
            u16::from_le_bytes([dst[12], dst[13]]),
            u16::from_le_bytes([dst[14], dst[15]]),
        ];
        assert_eq!(p1, [0, 0, 0, 0]);
    }

    #[test]
    fn row_unpack_strips_alignment_padding() {
        let src = [
            1u8, 2, 3, 4, 99, 99, // row 0 (stride 6, width bytes 4)
            5, 6, 7, 8, 88, 88, // row 1
        ];
        let mut dst = vec![0u8; 8];
        unpack_rows(&src, 6, 4, 2, &mut dst);
        assert_eq!(dst, [1, 2, 3, 4, 5, 6, 7, 8]);
    }

    #[test]
    #[ignore = "requires local DLSS 5 SDK/model (run scripts/setup_sdks.sh) and Vulkan FP8 GPU"]
    fn dlss5_runs_single_and_multi_pass_on_gpu() {
        let cap = probe_dlss5_capability();
        assert!(
            cap.available,
            "DLSS 5 not installed: {:?}",
            cap.unavailable_reason
        );
        let mut bridge = Dlss5Bridge::open(cap.paths.as_ref().unwrap()).expect("open bridge");
        let w = 256u32;
        let h = 160u32;
        let mut input = vec![0u8; (w * h * 8) as usize];
        // Fill with linear HDR gradient using exact f16 bits (0.25 = 0x3400, 0.5 = 0x3800).
        for y in 0..h {
            for x in 0..w {
                let off = ((y * w + x) * 8) as usize;
                let r = if (x + y) % 2 == 0 {
                    0x3400u16
                } else {
                    0x3800u16
                };
                let g = 0x3200u16;
                let b = 0x3600u16;
                let a = 0x3C00u16;
                input[off..off + 2].copy_from_slice(&r.to_le_bytes());
                input[off + 2..off + 4].copy_from_slice(&g.to_le_bytes());
                input[off + 4..off + 6].copy_from_slice(&b.to_le_bytes());
                input[off + 6..off + 8].copy_from_slice(&a.to_le_bytes());
            }
        }
        let mut out1 = input.clone();
        let p1 = Dlss5RunParams {
            width: w,
            height: h,
            passes: 1,
            style: Dlss5Style::Natural.raw_id(),
            intensity: 1.0,
            local_tone: 0.5,
            local_structure: 0.5,
            skin_structure: 0.0,
            paper_white: 1.0,
            color_strength: 1.0,
            auto_mask: 1,
            temporal: 0,
            reset_history: 1,
            has_motion: 0,
        };
        let ms1 = bridge.run(&mut out1, None, &p1).expect("1-pass run");
        assert!(ms1 > 0.0);
        assert_ne!(out1, input);

        let mut out2 = input.clone();
        let p2 = Dlss5RunParams { passes: 2, ..p1 };
        let ms2 = bridge.run(&mut out2, None, &p2).expect("2-pass run");
        assert!(ms2 > 0.0);
        assert_ne!(
            out2, out1,
            "2-pass multi-application must differ from 1-pass"
        );
    }
}
