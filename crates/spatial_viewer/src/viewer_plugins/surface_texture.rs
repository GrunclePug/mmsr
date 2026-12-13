//! Offscreen RGBA8 GPU texture streaming for sandboxed plugin 2D pixel buffers.
//!
//! Mirrors the reserved-handle render-world pattern from [`crate::video_texture`],
//! extended to arbitrary `W×H` (`1..=1024`) surfaces with:
//! - a hard 64 MiB global Surface B VRAM budget across all active modules,
//! - 4 MiB/frame fair round-robin CPU-to-GPU dirty-rect upload pacing,
//! - fresh reserved [`Handle<Image>`] rotation on every resize (dropping any
//!   queued dirty regions that targeted the previous size),
//! - explicit eviction of resized or destroyed [`AssetId<Image>`] entries from
//!   both `RenderAssets<GpuImage>` and Bevy UI's [`ImageNodeBindGroups`],
//! - cached clamp-to-edge `Nearest` and `Linear` samplers,
//! - render-world bounds checks on every `write_texture` call, and
//! - a CPU shadow RGBA8 buffer so headless builds and unit tests can drive and
//!   inspect surfaces without a GPU render device.

// Wired into the main viewer app once the viewer plugin runtime bridge attaches
// Surface B pixel buffers to `PluginSurfaceTexturePlugin`.
#![allow(dead_code)]

use std::{collections::BTreeMap, fmt};

use bevy::{
    prelude::*,
    render::{
        erased_render_asset::prepare_erased_assets,
        render_asset::{prepare_assets, RenderAssets},
        render_resource::{
            AddressMode, Extent3d, FilterMode, Origin3d, Sampler, SamplerDescriptor,
            TexelCopyBufferLayout, TexelCopyTextureInfo, TextureAspect, TextureDescriptor,
            TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor,
        },
        renderer::{RenderDevice, RenderQueue},
        texture::GpuImage,
        MainWorld, Render, RenderApp, RenderSystems,
    },
    ui_render::{prepare_uinodes, ImageNodeBindGroups},
};

/// Pixel format used for all plugin 2D surfaces (sRGB RGBA8, 4 bytes/pixel).
pub const PLUGIN_SURFACE_FORMAT: TextureFormat = TextureFormat::Rgba8UnormSrgb;
/// Minimum allowed width or height of a plugin 2D surface in pixels.
pub const MIN_SURFACE_SIDE: u32 = 1;
/// Maximum allowed width or height of a plugin 2D surface in pixels.
pub const MAX_SURFACE_SIDE: u32 = 1_024;
/// Global VRAM ceiling across all active plugin 2D surfaces (64 MiB).
pub const MAX_GLOBAL_SURFACE_VRAM_BYTES: usize = 64 * 1024 * 1024;
/// Maximum dirty-rect pixel bytes uploaded from CPU to GPU per frame (4 MiB).
pub const SURFACE_UPLOAD_BYTES_PER_FRAME: usize = 4 * 1024 * 1024;

/// Stable host-side identifier for one plugin module's 2D pixel surface.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct PluginSurfaceKey {
    pub module_key: String,
    pub surface_id: u32,
}

#[allow(dead_code)]
impl PluginSurfaceKey {
    pub fn new(module_key: impl Into<String>, surface_id: u32) -> Self {
        Self {
            module_key: module_key.into(),
            surface_id,
        }
    }
}

/// Texture sampling mode requested when presenting a plugin 2D surface.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
#[allow(dead_code)]
pub enum PluginSurfaceFilter {
    #[default]
    Linear,
    Nearest,
}

/// Axis-aligned pixel rectangle within a plugin 2D surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SurfacePixelRect {
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
}

#[allow(dead_code)]
impl SurfacePixelRect {
    pub const fn new(x: u32, y: u32, width: u32, height: u32) -> Self {
        Self {
            x,
            y,
            width,
            height,
        }
    }

    pub const fn full(width: u32, height: u32) -> Self {
        Self {
            x: 0,
            y: 0,
            width,
            height,
        }
    }

    pub const fn is_empty(self) -> bool {
        self.width == 0 || self.height == 0
    }

    pub fn byte_len(self) -> Option<usize> {
        usize::try_from(self.width)
            .ok()?
            .checked_mul(usize::try_from(self.height).ok()?)?
            .checked_mul(4)
    }

    pub fn fits_within(self, surface_width: u32, surface_height: u32) -> bool {
        self.x
            .checked_add(self.width)
            .is_some_and(|right| right <= surface_width)
            && self
                .y
                .checked_add(self.height)
                .is_some_and(|bottom| bottom <= surface_height)
    }

    pub fn union(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        let min_x = self.x.min(other.x);
        let min_y = self.y.min(other.y);
        let max_x = self
            .x
            .saturating_add(self.width)
            .max(other.x.saturating_add(other.width));
        let max_y = self
            .y
            .saturating_add(self.height)
            .max(other.y.saturating_add(other.height));
        Self {
            x: min_x,
            y: min_y,
            width: max_x.saturating_sub(min_x),
            height: max_y.saturating_sub(min_y),
        }
    }
}

/// Failure returned when creating, resizing, or updating a plugin 2D surface.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SurfaceTextureError {
    InvalidDimensions {
        width: u32,
        height: u32,
    },
    VramBudgetExceeded {
        requested_bytes: usize,
        used_bytes: usize,
        cap_bytes: usize,
    },
    UnknownSurface(PluginSurfaceKey),
    RectOutOfBounds {
        rect: SurfacePixelRect,
        surface_width: u32,
        surface_height: u32,
    },
    ByteLengthMismatch {
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for SurfaceTextureError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidDimensions { width, height } => write!(
                f,
                "invalid plugin surface dimensions {width}x{height} (expected {MIN_SURFACE_SIDE}..={MAX_SURFACE_SIDE})"
            ),
            Self::VramBudgetExceeded {
                requested_bytes,
                used_bytes,
                cap_bytes,
            } => write!(
                f,
                "plugin surface VRAM cap exceeded: requested {requested_bytes} bytes with {used_bytes} used (cap {cap_bytes})"
            ),
            Self::UnknownSurface(key) => write!(
                f,
                "unknown plugin surface {}#{}",
                key.module_key, key.surface_id
            ),
            Self::RectOutOfBounds {
                rect,
                surface_width,
                surface_height,
            } => write!(
                f,
                "dirty rect ({}, {}, {}x{}) out of bounds for {}x{} plugin surface",
                rect.x, rect.y, rect.width, rect.height, surface_width, surface_height
            ),
            Self::ByteLengthMismatch { expected, actual } => write!(
                f,
                "plugin surface RGBA payload length mismatch: expected {expected} bytes, got {actual}"
            ),
        }
    }
}

impl std::error::Error for SurfaceTextureError {}

struct LivePluginSurface {
    handle: Handle<Image>,
    width: u32,
    height: u32,
    filter: PluginSurfaceFilter,
    shadow_rgba: Vec<u8>,
    needs_gpu_create: bool,
    dirty_bbox: Option<SurfacePixelRect>,
}

impl LivePluginSurface {
    fn vram_bytes(&self) -> usize {
        self.shadow_rgba.len()
    }
}

/// Main-world registry of active plugin 2D pixel surfaces, CPU shadow buffers,
/// dirty-rect coalescing, VRAM cap enforcement, and handle eviction queue.
#[derive(Resource, Default)]
pub struct PluginSurfaceTextures {
    surfaces: BTreeMap<PluginSurfaceKey, LivePluginSurface>,
    total_vram_bytes: usize,
    pending_evictions: Vec<AssetId<Image>>,
    round_robin_cursor: usize,
}

#[allow(dead_code)]
impl PluginSurfaceTextures {
    /// Creates (or replaces) a zero-initialized `width × height` RGBA8 surface
    /// under a fresh reserved [`Handle<Image>`].
    pub fn create_surface(
        &mut self,
        images: &Assets<Image>,
        key: PluginSurfaceKey,
        width: u32,
        height: u32,
        filter: PluginSurfaceFilter,
    ) -> Result<Handle<Image>, SurfaceTextureError> {
        let new_bytes = validated_surface_bytes(width, height)?;
        let existing_bytes = self
            .surfaces
            .get(&key)
            .map_or(0, LivePluginSurface::vram_bytes);
        let projected_bytes = self
            .total_vram_bytes
            .saturating_sub(existing_bytes)
            .saturating_add(new_bytes);
        if projected_bytes > MAX_GLOBAL_SURFACE_VRAM_BYTES {
            return Err(SurfaceTextureError::VramBudgetExceeded {
                requested_bytes: new_bytes,
                used_bytes: self.total_vram_bytes.saturating_sub(existing_bytes),
                cap_bytes: MAX_GLOBAL_SURFACE_VRAM_BYTES,
            });
        }

        let handle = images.reserve_handle();
        if let Some(previous) = self.surfaces.insert(
            key,
            LivePluginSurface {
                handle: handle.clone(),
                width,
                height,
                filter,
                shadow_rgba: vec![0u8; new_bytes],
                needs_gpu_create: true,
                dirty_bbox: None,
            },
        ) {
            self.pending_evictions.push(previous.handle.id());
        }
        self.total_vram_bytes = projected_bytes;
        Ok(handle)
    }

    /// Resizes an existing surface, allocating a zeroed texture under a **fresh
    /// reserved [`Handle<Image>`]**, dropping any queued dirty regions that
    /// targeted the previous handle, and scheduling the old GPU image and UI
    /// bind group for eviction.
    pub fn resize_surface(
        &mut self,
        images: &Assets<Image>,
        key: &PluginSurfaceKey,
        width: u32,
        height: u32,
    ) -> Result<Handle<Image>, SurfaceTextureError> {
        let new_bytes = validated_surface_bytes(width, height)?;
        let Some(existing) = self.surfaces.get(key) else {
            return Err(SurfaceTextureError::UnknownSurface(key.clone()));
        };
        let old_bytes = existing.vram_bytes();
        let projected_bytes = self
            .total_vram_bytes
            .saturating_sub(old_bytes)
            .saturating_add(new_bytes);
        if projected_bytes > MAX_GLOBAL_SURFACE_VRAM_BYTES {
            return Err(SurfaceTextureError::VramBudgetExceeded {
                requested_bytes: new_bytes,
                used_bytes: self.total_vram_bytes.saturating_sub(old_bytes),
                cap_bytes: MAX_GLOBAL_SURFACE_VRAM_BYTES,
            });
        }

        let new_handle = images.reserve_handle();
        let surface = self.surfaces.get_mut(key).expect("surface verified above");
        self.pending_evictions.push(surface.handle.id());
        surface.handle = new_handle.clone();
        surface.width = width;
        surface.height = height;
        surface.shadow_rgba = vec![0u8; new_bytes];
        surface.needs_gpu_create = true;
        surface.dirty_bbox = None;
        self.total_vram_bytes = projected_bytes;
        Ok(new_handle)
    }

    /// Copies a tight row-major RGBA8 sub-rectangle into the surface's CPU
    /// shadow buffer and coalesces `rect` into its pending GPU dirty box.
    pub fn update_surface(
        &mut self,
        key: &PluginSurfaceKey,
        rect: SurfacePixelRect,
        rgba: &[u8],
    ) -> Result<(), SurfaceTextureError> {
        let Some(surface) = self.surfaces.get_mut(key) else {
            return Err(SurfaceTextureError::UnknownSurface(key.clone()));
        };
        if !rect.fits_within(surface.width, surface.height) {
            return Err(SurfaceTextureError::RectOutOfBounds {
                rect,
                surface_width: surface.width,
                surface_height: surface.height,
            });
        }
        let expected = rect
            .byte_len()
            .ok_or(SurfaceTextureError::RectOutOfBounds {
                rect,
                surface_width: surface.width,
                surface_height: surface.height,
            })?;
        if rgba.len() != expected {
            return Err(SurfaceTextureError::ByteLengthMismatch {
                expected,
                actual: rgba.len(),
            });
        }
        if rect.is_empty() {
            return Ok(());
        }

        let dst_stride = surface.width as usize * 4;
        let src_stride = rect.width as usize * 4;
        let x_byte_offset = rect.x as usize * 4;
        for row in 0..rect.height as usize {
            let dst_start = (rect.y as usize + row) * dst_stride + x_byte_offset;
            let src_start = row * src_stride;
            surface.shadow_rgba[dst_start..dst_start + src_stride]
                .copy_from_slice(&rgba[src_start..src_start + src_stride]);
        }
        surface.dirty_bbox = Some(match surface.dirty_bbox {
            Some(existing) => existing.union(rect),
            None => rect,
        });
        Ok(())
    }

    /// Destroys one surface, refunding its VRAM quota and scheduling GPU/UI
    /// eviction for its handle.
    pub fn destroy_surface(&mut self, key: &PluginSurfaceKey) -> bool {
        let Some(removed) = self.surfaces.remove(key) else {
            return false;
        };
        self.total_vram_bytes = self.total_vram_bytes.saturating_sub(removed.vram_bytes());
        self.pending_evictions.push(removed.handle.id());
        true
    }

    /// Destroys all surfaces owned by `module_key` (e.g., on unload or
    /// quarantine), refunding their VRAM quota and scheduling evictions.
    pub fn destroy_module_surfaces(&mut self, module_key: &str) -> usize {
        let keys: Vec<PluginSurfaceKey> = self
            .surfaces
            .keys()
            .filter(|key| key.module_key == module_key)
            .cloned()
            .collect();
        let mut removed = 0usize;
        for key in keys {
            if self.destroy_surface(&key) {
                removed += 1;
            }
        }
        removed
    }

    /// Returns the current reserved [`Handle<Image>`] for `key`, if live.
    pub fn handle(&self, key: &PluginSurfaceKey) -> Option<Handle<Image>> {
        self.surfaces.get(key).map(|surface| surface.handle.clone())
    }

    /// Returns `(width, height)` for `key`, if live.
    pub fn dimensions(&self, key: &PluginSurfaceKey) -> Option<(u32, u32)> {
        self.surfaces
            .get(key)
            .map(|surface| (surface.width, surface.height))
    }

    /// Returns the headless CPU-shadow RGBA8 pixels for `key`, if live.
    pub fn shadow_pixels(&self, key: &PluginSurfaceKey) -> Option<&[u8]> {
        self.surfaces
            .get(key)
            .map(|surface| surface.shadow_rgba.as_slice())
    }

    /// Current total VRAM bytes accounted to all live plugin 2D surfaces.
    pub fn total_vram_bytes(&self) -> usize {
        self.total_vram_bytes
    }

    /// Number of currently live plugin 2D surfaces.
    pub fn surface_count(&self) -> usize {
        self.surfaces.len()
    }

    /// Whether any surface still has pending creation, eviction, or dirty-rect
    /// upload work queued for the render world.
    pub fn has_pending_work(&self) -> bool {
        !self.pending_evictions.is_empty()
            || self
                .surfaces
                .values()
                .any(|surface| surface.needs_gpu_create || surface.dirty_bbox.is_some())
    }

    /// Drains evictions, texture creations, and up to
    /// [`SURFACE_UPLOAD_BYTES_PER_FRAME`] of dirty-rect pixel uploads for the
    /// current frame.
    pub fn drain_frame_uploads(&mut self) -> ExtractedPluginSurfaces {
        self.drain_frame_uploads_with_budget(SURFACE_UPLOAD_BYTES_PER_FRAME)
    }

    fn drain_frame_uploads_with_budget(&mut self, byte_budget: usize) -> ExtractedPluginSurfaces {
        let mut out = ExtractedPluginSurfaces {
            evictions: std::mem::take(&mut self.pending_evictions),
            ops: Vec::new(),
            uploaded_bytes: 0,
        };

        // Always create zeroed textures on the frame they are allocated/resized
        // so `GpuImage` exists before UI/material preparation.
        for surface in self.surfaces.values_mut() {
            if surface.needs_gpu_create {
                surface.needs_gpu_create = false;
                out.ops.push(PluginSurfaceGpuOp::CreateZeroed {
                    handle: surface.handle.clone(),
                    width: surface.width,
                    height: surface.height,
                    filter: surface.filter,
                });
            }
        }

        let keys: Vec<PluginSurfaceKey> = self.surfaces.keys().cloned().collect();
        let count = keys.len();
        if count == 0 || byte_budget == 0 {
            self.round_robin_cursor = 0;
            return out;
        }
        let start = self.round_robin_cursor % count;
        let mut remaining = byte_budget;
        let mut next_cursor = start;

        for offset in 0..count {
            let idx = (start + offset) % count;
            let key = &keys[idx];
            let Some(surface) = self.surfaces.get_mut(key) else {
                continue;
            };
            let Some(dirty) = surface.dirty_bbox else {
                continue;
            };
            if dirty.is_empty() {
                surface.dirty_bbox = None;
                continue;
            }
            let row_bytes = dirty.width as usize * 4;
            if row_bytes == 0 || remaining < row_bytes {
                // Stop here so this surface goes first next frame.
                next_cursor = idx;
                break;
            }
            let max_rows = (remaining / row_bytes).min(dirty.height as usize);
            let take_rows = u32::try_from(max_rows).unwrap_or(dirty.height);
            let upload_rect = SurfacePixelRect {
                x: dirty.x,
                y: dirty.y,
                width: dirty.width,
                height: take_rows,
            };
            let rgba = copy_rect_rgba(surface, upload_rect);
            let bytes = rgba.len();
            out.ops.push(PluginSurfaceGpuOp::WriteRect {
                handle: surface.handle.clone(),
                rect: upload_rect,
                rgba,
            });
            out.uploaded_bytes = out.uploaded_bytes.saturating_add(bytes);
            remaining = remaining.saturating_sub(bytes);

            if take_rows >= dirty.height {
                surface.dirty_bbox = None;
            } else {
                surface.dirty_bbox = Some(SurfacePixelRect {
                    x: dirty.x,
                    y: dirty.y.saturating_add(take_rows),
                    width: dirty.width,
                    height: dirty.height.saturating_sub(take_rows),
                });
            }
            next_cursor = (idx + 1) % count;
            if remaining == 0 {
                break;
            }
        }
        self.round_robin_cursor = next_cursor;
        out
    }
}

fn validated_surface_bytes(width: u32, height: u32) -> Result<usize, SurfaceTextureError> {
    if !(MIN_SURFACE_SIDE..=MAX_SURFACE_SIDE).contains(&width)
        || !(MIN_SURFACE_SIDE..=MAX_SURFACE_SIDE).contains(&height)
    {
        return Err(SurfaceTextureError::InvalidDimensions { width, height });
    }
    usize::try_from(width)
        .ok()
        .and_then(|w| w.checked_mul(usize::try_from(height).ok()?))
        .and_then(|px| px.checked_mul(4))
        .ok_or(SurfaceTextureError::InvalidDimensions { width, height })
}

fn copy_rect_rgba(surface: &LivePluginSurface, rect: SurfacePixelRect) -> Vec<u8> {
    let row_bytes = rect.width as usize * 4;
    let stride = surface.width as usize * 4;
    let x_offset = rect.x as usize * 4;
    let mut out = Vec::with_capacity(row_bytes * rect.height as usize);
    for row in 0..rect.height as usize {
        let start = (rect.y as usize + row) * stride + x_offset;
        out.extend_from_slice(&surface.shadow_rgba[start..start + row_bytes]);
    }
    out
}

fn rect_fits_extent(rect: SurfacePixelRect, size: Extent3d) -> bool {
    !rect.is_empty() && rect.fits_within(size.width, size.height)
}

/// GPU upload/creation command extracted from [`PluginSurfaceTextures`] each frame.
#[derive(Debug)]
pub enum PluginSurfaceGpuOp {
    CreateZeroed {
        handle: Handle<Image>,
        width: u32,
        height: u32,
        filter: PluginSurfaceFilter,
    },
    WriteRect {
        handle: Handle<Image>,
        rect: SurfacePixelRect,
        rgba: Vec<u8>,
    },
}

/// Per-frame extracted Surface B work handed to the render world.
#[derive(Resource, Default, Debug)]
pub struct ExtractedPluginSurfaces {
    pub evictions: Vec<AssetId<Image>>,
    pub ops: Vec<PluginSurfaceGpuOp>,
    pub uploaded_bytes: usize,
}

#[derive(Resource, Default)]
struct PendingPluginSurfaceBindGroupEvictions {
    ids: Vec<AssetId<Image>>,
}

#[derive(Resource, Default)]
struct PluginSurfaceSamplers {
    linear: Option<Sampler>,
    nearest: Option<Sampler>,
}

impl PluginSurfaceSamplers {
    fn get(&mut self, filter: PluginSurfaceFilter, render_device: &RenderDevice) -> Sampler {
        match filter {
            PluginSurfaceFilter::Linear => self
                .linear
                .get_or_insert_with(|| {
                    render_device.create_sampler(&SamplerDescriptor {
                        label: Some("plugin_surface_linear"),
                        address_mode_u: AddressMode::ClampToEdge,
                        address_mode_v: AddressMode::ClampToEdge,
                        address_mode_w: AddressMode::ClampToEdge,
                        mag_filter: FilterMode::Linear,
                        min_filter: FilterMode::Linear,
                        mipmap_filter: FilterMode::Linear,
                        ..Default::default()
                    })
                })
                .clone(),
            PluginSurfaceFilter::Nearest => self
                .nearest
                .get_or_insert_with(|| {
                    render_device.create_sampler(&SamplerDescriptor {
                        label: Some("plugin_surface_nearest"),
                        address_mode_u: AddressMode::ClampToEdge,
                        address_mode_v: AddressMode::ClampToEdge,
                        address_mode_w: AddressMode::ClampToEdge,
                        mag_filter: FilterMode::Nearest,
                        min_filter: FilterMode::Nearest,
                        mipmap_filter: FilterMode::Nearest,
                        ..Default::default()
                    })
                })
                .clone(),
        }
    }
}

/// Registers [`PluginSurfaceTextures`] in the main world and wires render-world
/// texture creation, bounded dirty-rect streaming, and UI bind-group eviction.
#[allow(dead_code)]
pub struct PluginSurfaceTexturePlugin;

impl Plugin for PluginSurfaceTexturePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<PluginSurfaceTextures>();
        let Some(render_app) = app.get_sub_app_mut(RenderApp) else {
            return;
        };
        render_app
            .init_resource::<ExtractedPluginSurfaces>()
            .init_resource::<PendingPluginSurfaceBindGroupEvictions>()
            .init_resource::<PluginSurfaceSamplers>()
            .add_systems(ExtractSchedule, extract_plugin_surfaces)
            .add_systems(
                Render,
                prepare_plugin_surfaces
                    .in_set(RenderSystems::PrepareAssets)
                    .after(prepare_assets::<GpuImage>)
                    .before(prepare_erased_assets::<MeshMaterial3d<StandardMaterial>>),
            )
            .add_systems(
                Render,
                evict_plugin_surface_bind_groups
                    .in_set(RenderSystems::PrepareBindGroups)
                    .before(prepare_uinodes),
            );
    }
}

fn extract_plugin_surfaces(
    mut main_world: ResMut<MainWorld>,
    mut extracted: ResMut<ExtractedPluginSurfaces>,
) {
    let mut textures = main_world.resource_mut::<PluginSurfaceTextures>();
    let drained = textures.drain_frame_uploads();
    extracted.evictions.extend(drained.evictions);
    extracted.ops.extend(drained.ops);
    extracted.uploaded_bytes = drained.uploaded_bytes;
}

fn prepare_plugin_surfaces(
    mut extracted: ResMut<ExtractedPluginSurfaces>,
    mut bind_group_evictions: ResMut<PendingPluginSurfaceBindGroupEvictions>,
    mut gpu_images: ResMut<RenderAssets<GpuImage>>,
    mut samplers: ResMut<PluginSurfaceSamplers>,
    render_device: Res<RenderDevice>,
    render_queue: Res<RenderQueue>,
) {
    for evicted_id in extracted.evictions.drain(..) {
        gpu_images.remove(evicted_id);
        bind_group_evictions.ids.push(evicted_id);
    }

    for op in extracted.ops.drain(..) {
        match op {
            PluginSurfaceGpuOp::CreateZeroed {
                handle,
                width,
                height,
                filter,
            } => {
                if validated_surface_bytes(width, height).is_err() {
                    warn!(
                        width,
                        height, "skipping plugin surface GPU create with invalid dimensions"
                    );
                    continue;
                }
                let id = handle.id();
                gpu_images.remove(id);
                bind_group_evictions.ids.push(id);

                let extent = Extent3d {
                    width,
                    height,
                    depth_or_array_layers: 1,
                };
                let texture = render_device.create_texture(&TextureDescriptor {
                    label: Some("plugin_surface_b"),
                    size: extent,
                    mip_level_count: 1,
                    sample_count: 1,
                    dimension: TextureDimension::D2,
                    format: PLUGIN_SURFACE_FORMAT,
                    usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
                    view_formats: &[],
                });
                let texture_view = texture.create_view(&TextureViewDescriptor::default());
                let sampler = samplers.get(filter, &render_device);
                gpu_images.insert(
                    id,
                    GpuImage {
                        texture,
                        texture_view,
                        texture_format: PLUGIN_SURFACE_FORMAT,
                        texture_view_format: None,
                        sampler,
                        size: extent,
                        mip_level_count: 1,
                        had_data: true,
                    },
                );
            }
            PluginSurfaceGpuOp::WriteRect { handle, rect, rgba } => {
                let id = handle.id();
                let Some(gpu_image) = gpu_images.get(id) else {
                    warn!(
                        ?id,
                        "dropping plugin surface dirty-rect upload for missing or evicted GPU image"
                    );
                    continue;
                };
                if !rect_fits_extent(rect, gpu_image.size) {
                    warn!(
                        ?id,
                        ?rect,
                        size = ?gpu_image.size,
                        "dropping out-of-bounds plugin surface dirty-rect upload"
                    );
                    continue;
                }
                let Some(expected_len) = rect.byte_len() else {
                    continue;
                };
                if rgba.len() != expected_len {
                    warn!(
                        ?id,
                        expected_len,
                        actual_len = rgba.len(),
                        "dropping plugin surface dirty-rect upload with mismatched byte length"
                    );
                    continue;
                }
                render_queue.write_texture(
                    TexelCopyTextureInfo {
                        texture: &gpu_image.texture,
                        mip_level: 0,
                        origin: Origin3d {
                            x: rect.x,
                            y: rect.y,
                            z: 0,
                        },
                        aspect: TextureAspect::All,
                    },
                    &rgba,
                    TexelCopyBufferLayout {
                        offset: 0,
                        bytes_per_row: Some(rect.width * 4),
                        rows_per_image: Some(rect.height),
                    },
                    Extent3d {
                        width: rect.width,
                        height: rect.height,
                        depth_or_array_layers: 1,
                    },
                );
            }
        }
    }
}

fn drain_bind_group_evictions<V>(
    evictions: &mut Vec<AssetId<Image>>,
    values: &mut bevy::platform::collections::HashMap<AssetId<Image>, V>,
) {
    for id in evictions.drain(..) {
        values.remove(&id);
    }
}

fn evict_plugin_surface_bind_groups(
    mut evictions: ResMut<PendingPluginSurfaceBindGroupEvictions>,
    mut bind_groups: Option<ResMut<ImageNodeBindGroups>>,
) {
    let Some(bind_groups) = bind_groups.as_deref_mut() else {
        evictions.ids.clear();
        return;
    };
    drain_bind_group_evictions(&mut evictions.ids, &mut bind_groups.values);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(module: &str, id: u32) -> PluginSurfaceKey {
        PluginSurfaceKey::new(module, id)
    }

    #[test]
    fn create_allocates_zeroed_shadow_and_partial_dirty_rect_updates_exact_pixels() {
        let images = Assets::<Image>::default();
        let mut textures = PluginSurfaceTextures::default();
        let k = key("demo/canvas", 1);

        let handle = textures
            .create_surface(&images, k.clone(), 4, 3, PluginSurfaceFilter::Nearest)
            .unwrap();
        assert_eq!(textures.dimensions(&k), Some((4, 3)));
        assert_eq!(textures.total_vram_bytes(), 4 * 3 * 4);
        assert!(textures.shadow_pixels(&k).unwrap().iter().all(|&b| b == 0));

        // Write a 2x2 patch at (1, 1) with distinct pixel markers.
        let patch = vec![
            10, 20, 30, 255, 40, 50, 60, 255, // row y=1: x=1, x=2
            70, 80, 90, 255, 100, 110, 120, 255, // row y=2: x=1, x=2
        ];
        textures
            .update_surface(&k, SurfacePixelRect::new(1, 1, 2, 2), &patch)
            .unwrap();

        let shadow = textures.shadow_pixels(&k).unwrap();
        // (0, 0) remains zeroed; (1, 1) and (2, 2) hold the written RGBA values.
        assert_eq!(&shadow[0..4], &[0, 0, 0, 0]);
        let idx = |x: usize, y: usize| (y * 4 + x) * 4;
        assert_eq!(&shadow[idx(1, 1)..idx(1, 1) + 4], &[10, 20, 30, 255]);
        assert_eq!(&shadow[idx(2, 1)..idx(2, 1) + 4], &[40, 50, 60, 255]);
        assert_eq!(&shadow[idx(1, 2)..idx(1, 2) + 4], &[70, 80, 90, 255]);
        assert_eq!(&shadow[idx(2, 2)..idx(2, 2) + 4], &[100, 110, 120, 255]);

        let extracted = textures.drain_frame_uploads();
        assert!(extracted.evictions.is_empty());
        assert_eq!(extracted.ops.len(), 2);
        match &extracted.ops[0] {
            PluginSurfaceGpuOp::CreateZeroed {
                handle: op_handle,
                width,
                height,
                filter,
            } => {
                assert_eq!(op_handle.id(), handle.id());
                assert_eq!((*width, *height), (4, 3));
                assert_eq!(*filter, PluginSurfaceFilter::Nearest);
            }
            other => panic!("expected CreateZeroed first, got {other:?}"),
        }
        match &extracted.ops[1] {
            PluginSurfaceGpuOp::WriteRect {
                handle: op_handle,
                rect,
                rgba,
            } => {
                assert_eq!(op_handle.id(), handle.id());
                assert_eq!(*rect, SurfacePixelRect::new(1, 1, 2, 2));
                assert_eq!(rgba, &patch);
            }
            other => panic!("expected WriteRect second, got {other:?}"),
        }
        assert_eq!(extracted.uploaded_bytes, patch.len());
        assert!(!textures.has_pending_work());
    }

    #[test]
    fn resize_rotates_handle_drops_stale_dirty_rects_and_queues_eviction() {
        let images = Assets::<Image>::default();
        let mut textures = PluginSurfaceTextures::default();
        let k = key("demo/canvas", 7);

        let old_handle = textures
            .create_surface(&images, k.clone(), 16, 16, PluginSurfaceFilter::Linear)
            .unwrap();
        let _ = textures.drain_frame_uploads();

        // Queue a dirty rect targeting the old 16x16 handle, then resize before extract.
        textures
            .update_surface(&k, SurfacePixelRect::new(2, 2, 4, 4), &[200u8; 4 * 4 * 4])
            .unwrap();
        let new_handle = textures.resize_surface(&images, &k, 32, 24).unwrap();
        assert_ne!(
            old_handle.id(),
            new_handle.id(),
            "resize must reserve a fresh Handle<Image>"
        );
        assert_eq!(textures.handle(&k).unwrap().id(), new_handle.id());
        assert_eq!(textures.dimensions(&k), Some((32, 24)));
        assert_eq!(textures.total_vram_bytes(), 32 * 24 * 4);
        assert!(textures.shadow_pixels(&k).unwrap().iter().all(|&b| b == 0));

        let extracted = textures.drain_frame_uploads();
        assert_eq!(extracted.evictions, vec![old_handle.id()]);
        assert_eq!(
            extracted.ops.len(),
            1,
            "stale dirty rect for old handle must be dropped on resize"
        );
        assert!(matches!(
            &extracted.ops[0],
            PluginSurfaceGpuOp::CreateZeroed {
                handle,
                width: 32,
                height: 24,
                ..
            } if handle.id() == new_handle.id()
        ));
    }

    #[test]
    fn global_64_mib_vram_cap_is_enforced_and_refunded_on_destroy() {
        let images = Assets::<Image>::default();
        let mut textures = PluginSurfaceTextures::default();

        // Each 1024x1024 RGBA8 surface is exactly 4 MiB -> 16 surfaces fill the 64 MiB cap.
        for i in 0..16 {
            textures
                .create_surface(
                    &images,
                    key("m", i),
                    1024,
                    1024,
                    PluginSurfaceFilter::Linear,
                )
                .unwrap();
        }
        assert_eq!(textures.total_vram_bytes(), MAX_GLOBAL_SURFACE_VRAM_BYTES);

        // One more 1x1 surface must fail without mutating state.
        let err = textures
            .create_surface(&images, key("m", 16), 1, 1, PluginSurfaceFilter::Linear)
            .expect_err("cap must reject allocation past 64 MiB");
        assert!(matches!(
            err,
            SurfaceTextureError::VramBudgetExceeded { .. }
        ));
        assert_eq!(textures.surface_count(), 16);

        // Destroying one surface refunds 4 MiB and schedules its handle eviction.
        let victim_handle = textures.handle(&key("m", 0)).unwrap();
        assert!(textures.destroy_surface(&key("m", 0)));
        assert_eq!(
            textures.total_vram_bytes(),
            MAX_GLOBAL_SURFACE_VRAM_BYTES - 4 * 1024 * 1024
        );
        let drained = textures.drain_frame_uploads();
        assert!(drained.evictions.contains(&victim_handle.id()));

        // Now another 1024x1024 allocation succeeds, and destroy_module_surfaces clears all.
        textures
            .create_surface(
                &images,
                key("m", 17),
                1024,
                1024,
                PluginSurfaceFilter::Linear,
            )
            .unwrap();
        assert_eq!(textures.destroy_module_surfaces("m"), 16);
        assert_eq!(textures.total_vram_bytes(), 0);
        assert_eq!(textures.surface_count(), 0);
    }

    #[test]
    fn upload_pacing_slices_dirty_rects_within_4_mib_per_frame_budget() {
        let images = Assets::<Image>::default();
        let mut textures = PluginSurfaceTextures::default();
        let k1 = key("mod_a", 1);
        let k2 = key("mod_b", 1);

        // Two 1024x768 surfaces -> 3 MiB each = 6 MiB total dirty (> 4 MiB frame cap).
        textures
            .create_surface(&images, k1.clone(), 1024, 768, PluginSurfaceFilter::Linear)
            .unwrap();
        textures
            .create_surface(&images, k2.clone(), 1024, 768, PluginSurfaceFilter::Linear)
            .unwrap();
        let _ = textures.drain_frame_uploads();

        let full_rgba = vec![42u8; 1024 * 768 * 4];
        textures
            .update_surface(&k1, SurfacePixelRect::full(1024, 768), &full_rgba)
            .unwrap();
        textures
            .update_surface(&k2, SurfacePixelRect::full(1024, 768), &full_rgba)
            .unwrap();

        let frame1 = textures.drain_frame_uploads();
        assert_eq!(frame1.uploaded_bytes, SURFACE_UPLOAD_BYTES_PER_FRAME);
        assert!(textures.has_pending_work());

        let frame2 = textures.drain_frame_uploads();
        assert_eq!(frame2.uploaded_bytes, 2 * 1024 * 1024);
        assert!(!textures.has_pending_work());
    }

    #[test]
    fn invalid_dimensions_oob_rects_and_bad_lengths_are_rejected() {
        let images = Assets::<Image>::default();
        let mut textures = PluginSurfaceTextures::default();
        let k = key("demo", 1);

        assert!(matches!(
            textures.create_surface(&images, k.clone(), 0, 16, PluginSurfaceFilter::Linear),
            Err(SurfaceTextureError::InvalidDimensions { .. })
        ));
        assert!(matches!(
            textures.create_surface(&images, k.clone(), 1025, 16, PluginSurfaceFilter::Linear),
            Err(SurfaceTextureError::InvalidDimensions { .. })
        ));
        textures
            .create_surface(&images, k.clone(), 8, 8, PluginSurfaceFilter::Linear)
            .unwrap();

        assert!(matches!(
            textures.update_surface(&k, SurfacePixelRect::new(6, 0, 4, 2), &[0u8; 32]),
            Err(SurfaceTextureError::RectOutOfBounds { .. })
        ));
        assert!(matches!(
            textures.update_surface(&k, SurfacePixelRect::new(0, 0, 2, 2), &[0u8; 12]),
            Err(SurfaceTextureError::ByteLengthMismatch {
                expected: 16,
                actual: 12
            })
        ));
        assert!(!rect_fits_extent(
            SurfacePixelRect::new(u32::MAX, 0, 2, 2),
            Extent3d {
                width: 8,
                height: 8,
                depth_or_array_layers: 1,
            }
        ));
    }

    #[test]
    fn plugin_builds_cleanly_in_headless_app_without_render_device() {
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            PluginSurfaceTexturePlugin,
        ));
        app.init_asset::<Image>();
        app.update();

        let k = key("headless", 1);
        app.world_mut()
            .resource_scope(|world, mut textures: Mut<PluginSurfaceTextures>| {
                let images = world.resource::<Assets<Image>>();
                let _handle = textures
                    .create_surface(images, k.clone(), 4, 4, PluginSurfaceFilter::Nearest)
                    .unwrap();
                textures
                    .update_surface(&k, SurfacePixelRect::new(0, 0, 1, 1), &[1, 2, 3, 255])
                    .unwrap();
                assert_eq!(&textures.shadow_pixels(&k).unwrap()[0..4], &[1, 2, 3, 255]);
            });
    }

    #[test]
    fn resize_rejecting_over_64_mib_growth_leaves_existing_surface_intact() {
        let images = Assets::<Image>::default();
        let mut textures = PluginSurfaceTextures::default();

        // Fill 15 x 4 MiB = 60 MiB, plus one 512x512 (1 MiB) surface = 61 MiB used.
        for i in 0..15 {
            textures
                .create_surface(
                    &images,
                    key("fill", i),
                    1024,
                    1024,
                    PluginSurfaceFilter::Linear,
                )
                .unwrap();
        }
        let target = key("grow", 1);
        let original_handle = textures
            .create_surface(
                &images,
                target.clone(),
                512,
                512,
                PluginSurfaceFilter::Nearest,
            )
            .unwrap();
        textures
            .update_surface(&target, SurfacePixelRect::new(0, 0, 1, 1), &[9, 8, 7, 255])
            .unwrap();
        let _ = textures.drain_frame_uploads();
        let used_before = textures.total_vram_bytes();
        assert_eq!(used_before, 61 * 1024 * 1024);

        // Resizing target from 1 MiB to 1024x1024 (4 MiB) would reach 64 MiB -> fits;
        // first add one 512x512 (1 MiB) surface so used = 62 MiB, then 1 MiB -> 4 MiB = 65 MiB -> rejected!
        textures
            .create_surface(
                &images,
                key("pad", 1),
                512,
                512,
                PluginSurfaceFilter::Linear,
            )
            .unwrap();
        let _ = textures.drain_frame_uploads();
        assert_eq!(textures.total_vram_bytes(), 62 * 1024 * 1024);

        let err = textures
            .resize_surface(&images, &target, 1024, 1024)
            .expect_err("resize exceeding 64 MiB global cap must fail");
        assert!(matches!(
            err,
            SurfaceTextureError::VramBudgetExceeded {
                requested_bytes,
                used_bytes,
                cap_bytes
            } if requested_bytes == 4 * 1024 * 1024
                && used_bytes == 61 * 1024 * 1024
                && cap_bytes == MAX_GLOBAL_SURFACE_VRAM_BYTES
        ));

        // Existing handle, dimensions, shadow pixels, VRAM accounting, and eviction queue are untouched.
        assert_eq!(textures.handle(&target).unwrap().id(), original_handle.id());
        assert_eq!(textures.dimensions(&target), Some((512, 512)));
        assert_eq!(textures.total_vram_bytes(), 62 * 1024 * 1024);
        assert_eq!(
            &textures.shadow_pixels(&target).unwrap()[0..4],
            &[9, 8, 7, 255]
        );
        let drained = textures.drain_frame_uploads();
        assert!(drained.evictions.is_empty());
        assert!(drained.ops.is_empty());
    }

    #[test]
    fn evict_plugin_surface_bind_groups_drains_evictions_and_removes_stale_ids() {
        let images = Assets::<Image>::default();
        let evicted_handle = images.reserve_handle();
        let kept_handle = images.reserve_handle();

        // 1. Verify the eviction helper removes only evicted AssetIds from the map.
        let mut map = bevy::platform::collections::HashMap::default();
        map.insert(evicted_handle.id(), "stale-bind-group");
        map.insert(kept_handle.id(), "live-bind-group");
        let mut ids = vec![evicted_handle.id()];
        drain_bind_group_evictions(&mut ids, &mut map);
        assert!(ids.is_empty());
        assert!(!map.contains_key(&evicted_handle.id()));
        assert_eq!(map.get(&kept_handle.id()), Some(&"live-bind-group"));

        // 2. Verify the Bevy render system executes cleanly against `ImageNodeBindGroups`
        //    (and when `ImageNodeBindGroups` is absent) and drains pending IDs.
        let mut app = App::new();
        app.insert_resource(PendingPluginSurfaceBindGroupEvictions {
            ids: vec![evicted_handle.id()],
        })
        .init_resource::<ImageNodeBindGroups>()
        .add_systems(Update, evict_plugin_surface_bind_groups);
        app.update();
        assert!(app
            .world()
            .resource::<PendingPluginSurfaceBindGroupEvictions>()
            .ids
            .is_empty());

        app.world_mut().remove_resource::<ImageNodeBindGroups>();
        app.world_mut()
            .resource_mut::<PendingPluginSurfaceBindGroupEvictions>()
            .ids
            .push(kept_handle.id());
        app.update();
        assert!(app
            .world()
            .resource::<PendingPluginSurfaceBindGroupEvictions>()
            .ids
            .is_empty());
    }
}
