use std::{
    ffi::{OsStr, OsString},
    fs::{File, OpenOptions},
    io::{Cursor, Read},
    path::{Path, PathBuf},
    process::Command,
    sync::{Arc, LazyLock},
    time::{Duration, Instant},
};

use anyhow::{bail, Context, Result};
use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageFilterMode, ImageSampler, ImageSamplerDescriptor},
    math::URect,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
#[cfg(test)]
use image::Rgba;
use image::{DynamicImage, ImageFormat, ImageReader, RgbImage, RgbaImage};
use intel_tex_2::{bc1, bc7, RgbaSurface};
use spatial_api::MediaInput;

use crate::ffmpeg_pipe::{run_command_bounded, CommandTimedOut};

/// Default ceiling on the rate a video plays at; a source slower than this
/// plays at its native rate.
pub const DEFAULT_MAX_VIDEO_FPS: f32 = 60.0;

/// Total wall-clock budget for decoding one video still frame (covering both
/// the sought decode and, when that fails without timing out, the fallback to
/// the first frame).
pub const VIDEO_STILL_TIMEOUT: Duration = Duration::from_secs(30);

#[cfg(all(test, unix))]
struct VideoStillTestOverride {
    program: OsString,
    timeout: Duration,
}

#[cfg(all(test, unix))]
static VIDEO_STILL_OVERRIDE_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());
#[cfg(all(test, unix))]
static VIDEO_STILL_OVERRIDE: std::sync::RwLock<Option<VideoStillTestOverride>> =
    std::sync::RwLock::new(None);

/// Scoped test-only override for the ffmpeg program and timeout used by
/// [`decode_video_still`]. Serializes caller tests that install an override so
/// background worker threads (image loader, tile loaders, Image Morph) observe
/// the stand-in without mutating process-global `PATH`. Direct unit tests in
/// `media_decode` call `decode_video_still_with` instead so they run in
/// parallel without consulting this override.
#[cfg(all(test, unix))]
pub(crate) struct VideoStillFfmpegGuard {
    _lock: std::sync::MutexGuard<'static, ()>,
}

#[cfg(all(test, unix))]
impl VideoStillFfmpegGuard {
    pub(crate) fn new(program: impl Into<OsString>, timeout: Duration) -> Self {
        let lock = VIDEO_STILL_OVERRIDE_LOCK
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let mut slot = VIDEO_STILL_OVERRIDE
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *slot = Some(VideoStillTestOverride {
            program: program.into(),
            timeout,
        });
        Self { _lock: lock }
    }
}

#[cfg(all(test, unix))]
impl Drop for VideoStillFfmpegGuard {
    fn drop(&mut self) {
        let mut slot = VIDEO_STILL_OVERRIDE
            .write()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *slot = None;
    }
}

/// Stands in for an ffmpeg that fails once `cancel` was given up part way.
#[cfg(all(test, unix))]
pub(crate) fn ffmpeg_cancelled_part_way(
    folder: &Path,
    cancel: &crate::background_work::CancelToken,
) -> VideoStillFfmpegGuard {
    let (script, started, go) = (
        folder.join("ffmpeg.sh"),
        folder.join("started"),
        folder.join("go"),
    );
    let run = format!(
        "#!/bin/sh\n: > '{}'\nwhile [ ! -e '{}' ]; do sleep 0.01; done\nexit 1\n",
        started.display(),
        go.display()
    );
    crate::ffmpeg_pipe::test_support::write_script(&script, &run);
    let cancel = cancel.clone();
    std::thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(10);
        while !started.exists() && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(5));
        }
        cancel.cancel();
        std::fs::write(go, b"").unwrap();
    });
    VideoStillFfmpegGuard::new(script, Duration::from_secs(20))
}

#[derive(Debug, Clone)]
pub struct DecodedImage {
    pub side: u32,
    pub rgba: Vec<u8>,
    /// Where the image itself sits on the square canvas.
    ///
    /// `fit_rgba_to_square` centres a non-square source on a transparent
    /// square, so everything outside this rectangle is padding *this code*
    /// added — not content. Encoding covers only this rectangle, which is
    /// what keeps the surface free of transparency.
    ///
    /// Block-aligned on all four edges, so it is directly encodable.
    pub content: URect,
    /// Optional unpadded content bounds inside a full-square letterboxed video
    /// still (`decode_video_still`), used as a fallback when `source_size` is
    /// unknown. When `video_letterboxed` is true and `source_size` is known,
    /// Base/Mid derive the exact crop mathematically from the FFmpeg scale/pad
    /// geometry so source alpha transparency is never mistaken for padding.
    pub atlas_content: Option<URect>,
    /// True when this full-square RGBA image came from FFmpeg's
    /// [`letterbox_filter`].
    pub video_letterboxed: bool,
}

impl DecodedImage {
    /// A decode that fills its whole square, with no padding around it.
    pub fn full(side: u32, rgba: Vec<u8>) -> Self {
        Self {
            side,
            rgba,
            content: URect::new(0, 0, side, side),
            atlas_content: None,
            video_letterboxed: false,
        }
    }

    /// A full-square video still whose FFmpeg `letterbox_filter` padded
    /// non-square content with transparent black (`alpha == 0`). Keeps
    /// `content` full-square so Hero playback frames share the exact surface
    /// quad, while recording `video_letterboxed = true` (and fallback opaque
    /// bounds in `atlas_content` for unprobed videos) so Base and Mid tiles
    /// never double-letterbox and never crop source alpha transparency.
    pub fn video_letterboxed(side: u32, rgba: Vec<u8>) -> Self {
        let atlas_content = detect_opaque_letterbox_rect(&rgba, side);
        Self {
            side,
            rgba,
            content: URect::new(0, 0, side, side),
            atlas_content,
            video_letterboxed: true,
        }
    }

    /// Picture size of a playback frame from a stream without an alpha channel.
    /// All that is transparent is padding then, so the lines through the middle
    /// tell exactly where the picture is, cheaply enough for every frame.
    pub fn opaque_stream_picture_size(&self, source_size: Option<UVec2>) -> Option<UVec2> {
        let side = self.side as usize;
        let middle = side / 2;
        let visible = |x: usize, y: usize| self.rgba[(y * side + x) * 4 + 3] > 0;
        let across = |x: &usize| visible(*x, middle);
        let down = |y: &usize| visible(middle, *y);
        let width = (0..side).rfind(across)? + 1 - (0..side).find(across)?;
        let height = (0..side).rfind(down)? + 1 - (0..side).find(down)?;
        let picture = UVec2::new(width as u32, height as u32);
        // The dimensions of the file are more exact than those of the scaled
        // picture, as long as this is the picture they are of.
        source_size
            .into_iter()
            .flat_map(|size| [size, size.yx()])
            .find(|size| scales_to(*size, self.side, picture))
            .or(Some(picture))
    }

    /// Picture size of a padded still, or of a playback frame that may have
    /// transparency of its own.
    pub fn video_picture_size(&self, source_size: Option<UVec2>) -> Option<UVec2> {
        let visible = if self.video_letterboxed {
            self.atlas_content
        } else {
            detect_opaque_letterbox_rect(&self.rgba, self.side)
        };
        video_picture(self, source_size, visible).map(|(_, size)| size)
    }
}

/// Computes the exact unpadded content rectangle produced by FFmpeg's
/// `scale=side:side:force_original_aspect_ratio=decrease,pad=side:side:(ow-iw)/2:(oh-ih)/2`
/// from `source_size`. Returns `None` for square sources (`sw == sh`) so square
/// videos with real alpha transparency are NEVER cropped!
fn letterbox_content_rect(source_size: UVec2, side: u32) -> Option<URect> {
    let sw = source_size.x;
    let sh = source_size.y;
    if sw == 0 || sh == 0 || side == 0 || sw == sh {
        return None;
    }
    let (iw, ih) = if sw > sh {
        let h = ((u64::from(sh) * u64::from(side) + u64::from(sw) / 2) / u64::from(sw))
            .clamp(1, u64::from(side)) as u32;
        (side, h)
    } else {
        let w = ((u64::from(sw) * u64::from(side) + u64::from(sh) / 2) / u64::from(sh))
            .clamp(1, u64::from(side)) as u32;
        (w, side)
    };
    if iw >= side && ih >= side {
        return None;
    }
    let x = (side - iw) / 2;
    let y = (side - ih) / 2;
    Some(URect::new(x, y, x + iw, y + ih))
}

/// Whether a source of `source_size` is scaled to a picture of this size in
/// the square, give or take the rounding.
fn scales_to(source_size: UVec2, side: u32, picture: UVec2) -> bool {
    let expected = letterbox_content_rect(source_size, side)
        .map_or(UVec2::splat(side), |content| content.size());
    let off = expected.as_ivec2() - picture.as_ivec2();
    source_size.min_element() > 0 && off.abs().max_element() <= 1
}

#[inline]
fn rect_contains(outer: URect, inner: URect) -> bool {
    outer.min.x <= inner.min.x
        && outer.min.y <= inner.min.y
        && outer.max.x >= inner.max.x
        && outer.max.y >= inner.max.y
}

/// Pick the scale-and-pad rectangle that contains the picture. A stale
/// catalog may still supply coded dimensions for a quarter-turn video.
fn video_letterbox_geometry(
    decoded: &DecodedImage,
    size: UVec2,
    visible: Option<URect>,
) -> Option<(URect, UVec2)> {
    [size, UVec2::new(size.y, size.x)]
        .into_iter()
        .find_map(|size| {
            let crop = letterbox_content_rect(size, decoded.side).unwrap_or(decoded.content);
            visible
                .is_none_or(|visible| rect_contains(crop, visible))
                .then_some((crop, size))
        })
}

/// Where the picture is in a letterboxed video frame and the dimensions it is
/// drawn at: the file's where they agree with what is visible, else those of
/// what is. Loaded pictures and their Base/Mid tiles both go by this.
fn video_picture(
    decoded: &DecodedImage,
    source_size: Option<UVec2>,
    visible: Option<URect>,
) -> Option<(URect, UVec2)> {
    source_size
        .filter(|s| s.x > 0 && s.y > 0)
        .and_then(|size| video_letterbox_geometry(decoded, size, visible))
        .or_else(|| visible.map(|rect| (rect, rect.size())))
}

/// The crop and the dimensions used to draw that same crop in Base/Mid.
pub(crate) fn atlas_content_geometry(
    decoded: &DecodedImage,
    source_size: Option<UVec2>,
) -> (URect, UVec2) {
    if decoded.video_letterboxed {
        return video_picture(decoded, source_size, decoded.atlas_content)
            .unwrap_or((decoded.content, decoded.content.size()));
    }
    let crop = decoded.atlas_content.unwrap_or(decoded.content);
    let size = source_size.filter(|s| s.x > 0 && s.y > 0);
    (crop, size.unwrap_or(crop.size()))
}

/// Fallback full-frame scan of an FFmpeg `letterbox_filter` RGBA square for the
/// exact bounding box of non-transparent pixels (`alpha > 0`), used only when
/// `source_size` is unavailable. Scans all rows within `[min_y, max_y)` so an
/// irregular alpha silhouette never clips visible pixels.
fn detect_opaque_letterbox_rect(rgba: &[u8], side: u32) -> Option<URect> {
    let s = side as usize;
    if s == 0 || rgba.len() < s * s * 4 {
        return None;
    }
    let stride = s * 4;
    let mut min_y = s;
    let mut max_y = 0usize;
    let mut min_x = s;
    let mut max_x = 0usize;
    for y in 0..s {
        let row = &rgba[y * stride..(y + 1) * stride];
        let pixels = row.as_chunks::<4>().0;
        if let Some(lx) = pixels.iter().position(|px| px[3] > 0) {
            min_y = min_y.min(y);
            max_y = y + 1;
            min_x = min_x.min(lx);
            if let Some(rx) = pixels.iter().rposition(|px| px[3] > 0) {
                max_x = max_x.max(rx + 1);
            }
        }
    }
    if min_x >= max_x || min_y >= max_y {
        return None;
    }
    if min_x == 0 && min_y == 0 && max_x == s && max_y == s {
        return None;
    }
    Some(URect::new(
        min_x as u32,
        min_y as u32,
        max_x as u32,
        max_y as u32,
    ))
}

/// Texel side of a block-compressed format's block. BC7 encodes 4x4 texels
/// into 16 bytes, so every compressed surface's dimensions must be a
/// multiple of this.
pub const TEXTURE_BLOCK_SIDE: u32 = 4;

/// Edge length of one Tier-0 base atlas tile, in texels.
pub const BASE_TILE_SIDE: u32 = 128;

/// Number of mip levels per Tier-0 tile: 128 -> 64 -> 32 -> 16 -> 8 -> 4.
/// Stopping at 4x4 lands on an exact 1x1 BC1 block boundary, preventing any
/// cross-tile bleed inside a packed Texture2DArray layer.
pub const BASE_TILE_MIP_LEVELS: u32 = 6;

/// Contiguous byte size of all 6 BC1 mip levels for one 128x128 tile
/// (`8192 + 2048 + 512 + 128 + 32 + 8`).
pub const BASE_TILE_BC1_BYTES: usize = 10_920;

/// Contiguous byte size of all 6 RGBA8 fallback mip levels for one 128x128 tile.
pub const BASE_TILE_RGBA8_BYTES: usize = 87_360;

/// Edge length of one Tier-1 mid atlas tile, in texels.
pub const MID_TILE_SIDE: u32 = 512;

/// Number of mip levels per Tier-1 mid tile: 512 -> 256 -> 128 -> 64 -> 32 ->
/// 16 -> 8 -> 4. Stopping at 4x4 lands on an exact 1x1 BC7 block boundary,
/// preventing cross-tile bleed inside a packed Texture2DArray layer.
pub const MID_TILE_MIP_LEVELS: u32 = 8;

/// Contiguous byte size of all 8 BC7 mip levels for one 512x512 tile
/// (`262144 + 65536 + 16384 + 4096 + 1024 + 256 + 64 + 16`).
pub const MID_TILE_BC7_BYTES: usize = 349_520;

/// Contiguous byte size of all 8 RGBA8 fallback mip levels for one 512x512 tile.
pub const MID_TILE_RGBA8_BYTES: usize = 1_398_080;

/// Alpha threshold matching `AlphaMode::Mask(0.05)` (`0.05 * 255 = 12.75`).
pub const BASE_TILE_ALPHA_CUTOFF: u8 = 13;

/// Effective Hero max texture side combining the user cap (`controls_max_side`,
/// where `0` = uncapped source resolution) with the negotiated device ceiling
/// (`device_max_side`, where `0` = unspecified).
#[inline]
pub const fn effective_hero_side_cap(controls_max_side: u32, device_max_side: u32) -> u32 {
    match (controls_max_side, device_max_side) {
        (0, device) => device,
        (controls, 0) => controls,
        (controls, device) => {
            if controls < device {
                controls
            } else {
                device
            }
        }
    }
}

/// One encoded Tier-1 mid atlas tile with all 8 linear-light mip levels
/// (`512 -> 4`) packed contiguously for direct `RenderQueue::write_texture` /
/// staging-ring subrect upload. Strictly VRAM-resident (never written to disk).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EncodedMidTile {
    /// Source content dimensions before stretching into the 512x512 tile, used
    /// to size the instanced billboard quad with its true aspect ratio.
    pub source_size: UVec2,
    /// Mean color of the coarsest 4x4 mip.
    pub avg_rgba: [u8; 4],
    /// Whether the tile carries transparent cutout pixels (`alpha < 13`).
    pub has_alpha: bool,
    /// `true` for BC7 (`Bc7RgbaUnormSrgb`, 349_520 B); `false` for uncompressed
    /// RGBA8 fallback (`1_398_080 B`) on devices without `TEXTURE_COMPRESSION_BC`.
    pub bc7: bool,
    /// Contiguous mip payloads ordered mip 0 (`512x512`) .. mip 7 (`4x4`).
    pub mips: Vec<u8>,
}

impl EncodedMidTile {
    pub const fn expected_byte_len(bc7: bool) -> usize {
        if bc7 {
            MID_TILE_BC7_BYTES
        } else {
            MID_TILE_RGBA8_BYTES
        }
    }
}

/// Texel width/height of `mip` (`0..MID_TILE_MIP_LEVELS`) for one mid tile.
#[inline]
pub const fn mid_tile_mip_side(mip: u32) -> u32 {
    MID_TILE_SIDE >> mip
}

/// `(byte_offset, byte_len)` of `mip` (`0..MID_TILE_MIP_LEVELS`) inside an
/// [`EncodedMidTile::mips`] buffer.
pub const fn mid_tile_mip_byte_range(mip: u32, bc7: bool) -> (usize, usize) {
    let mut offset = 0usize;
    let mut level = 0u32;
    while level < mip {
        let side = mid_tile_mip_side(level) as usize;
        offset += if bc7 {
            (side / 4) * (side / 4) * 16
        } else {
            side * side * 4
        };
        level += 1;
    }
    let side = mid_tile_mip_side(mip) as usize;
    let len = if bc7 {
        (side / 4) * (side / 4) * 16
    } else {
        side * side * 4
    };
    (offset, len)
}

/// One encoded Tier-0 base atlas tile with all 6 mip levels (`128 -> 4`)
/// packed contiguously for direct `RenderQueue::write_texture` subrect upload
/// or zstd compression into the single-file disk cache.
#[derive(Debug, Clone)]
pub struct EncodedBaseTile {
    /// Source content dimensions before stretching into the 128x128 tile, used
    /// to size the instanced billboard quad with its true aspect ratio.
    pub source_size: UVec2,
    /// Mean color of the coarsest 4x4 mip, packed into the GPU instance buffer
    /// as an instant color fallback.
    pub avg_rgba: [u8; 4],
    /// Whether the tile carries transparent cutout pixels (`alpha < 13`).
    pub has_alpha: bool,
    /// `true` for BC1 (`Bc1RgbaUnormSrgb`, 10_920 B); `false` for uncompressed
    /// RGBA8 fallback (`87_360 B`) on devices without `TEXTURE_COMPRESSION_BC`.
    pub bc1: bool,
    /// Contiguous mip payloads ordered mip 0 (`128x128`) .. mip 5 (`4x4`).
    pub mips: Vec<u8>,
}

impl EncodedBaseTile {
    pub fn expected_byte_len(bc1: bool) -> usize {
        if bc1 {
            BASE_TILE_BC1_BYTES
        } else {
            BASE_TILE_RGBA8_BYTES
        }
    }
}

/// Texel width/height of `mip` (`0..BASE_TILE_MIP_LEVELS`) for one base tile.
#[inline]
pub const fn base_tile_mip_side(mip: u32) -> u32 {
    BASE_TILE_SIDE >> mip
}

/// `(byte_offset, byte_len)` of `mip` (`0..BASE_TILE_MIP_LEVELS`) inside an
/// [`EncodedBaseTile::mips`] buffer.
pub const fn base_tile_mip_byte_range(mip: u32, bc1: bool) -> (usize, usize) {
    let mut offset = 0usize;
    let mut level = 0u32;
    while level < mip {
        let side = base_tile_mip_side(level) as usize;
        offset += if bc1 {
            (side / 4) * (side / 4) * 8
        } else {
            side * side * 4
        };
        level += 1;
    }
    let side = base_tile_mip_side(mip) as usize;
    let len = if bc1 {
        (side / 4) * (side / 4) * 8
    } else {
        side * side * 4
    };
    (offset, len)
}

/// Rounds a square side up to something a block-compressed format can encode.
pub fn block_aligned_side(side: u32) -> u32 {
    side.div_ceil(TEXTURE_BLOCK_SIDE) * TEXTURE_BLOCK_SIDE
}

/// Rounds a coordinate *down* to a block boundary.
///
/// Paired with [`block_aligned_side`] this grows the content rectangle
/// outward from the image on both axes, so block alignment can only ever
/// pull in padding and never crop an image pixel.
fn block_aligned_down(coordinate: u32) -> u32 {
    coordinate / TEXTURE_BLOCK_SIDE * TEXTURE_BLOCK_SIDE
}

/// Pixel format a billboard surface is uploaded in.
///
/// BC7 is what the GPU samples natively at 1 byte per texel instead of 4;
/// `Rgba8` is the fallback for an adapter without `TEXTURE_COMPRESSION_BC`,
/// and the format video frames always use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BillboardTextureFormat {
    #[default]
    Rgba8,
    Bc7,
}

/// What the negotiated render device will accept for billboard textures,
/// decided once at startup.
#[derive(Resource, Debug, Clone, Copy)]
pub struct BillboardTextureEncoding {
    pub format: BillboardTextureFormat,
    /// The device's `max_texture_dimension_2d`.
    ///
    /// A billboard's texture is one contiguous surface, so an image is
    /// decoded at source resolution up to this and scaled down past it.
    /// Exceeding it is not a soft failure — wgpu rejects the texture — and
    /// the catalog's largest side is 11656 px against a typical desktop
    /// limit of 16384, so the clamp is a guard rather than a routine path.
    pub max_texture_side: u32,
}

/// The lowest `max_texture_dimension_2d` any wgpu backend guarantees.
///
/// Used only when no render device is available (headless tests), where
/// assuming a desktop-class limit would let a test pass against a texture
/// no real adapter had agreed to.
const FALLBACK_MAX_TEXTURE_SIDE: u32 = 2048;

impl Default for BillboardTextureEncoding {
    fn default() -> Self {
        Self {
            format: BillboardTextureFormat::default(),
            max_texture_side: FALLBACK_MAX_TEXTURE_SIDE,
        }
    }
}

/// Number of mip levels in a full mip chain for a `width` x `height` texture
/// (from mip 0 down to 1x1, matching `wgpu::Extent3d::max_mips`).
#[inline]
pub const fn hero_mip_level_count(width: u32, height: u32) -> u32 {
    let max_side = if width > height { width } else { height };
    if max_side <= 1 {
        1
    } else {
        u32::BITS - max_side.leading_zeros()
    }
}

impl BillboardTextureFormat {
    pub fn wgpu_format(self) -> TextureFormat {
        match self {
            // Both are the sRGB variants: billboard pixels are sRGB-encoded,
            // and a linear format here would show as washed-out images.
            Self::Rgba8 => TextureFormat::Rgba8UnormSrgb,
            Self::Bc7 => TextureFormat::Bc7RgbaUnormSrgb,
        }
    }

    /// Bytes a single `width` x `height` mip level occupies in this format
    /// (block-padded to 4x4 texels for BC7, matching wgpu subresource upload
    /// layout).
    #[inline]
    pub const fn mip_level_bytes(self, width: u32, height: u32) -> usize {
        match self {
            Self::Rgba8 => width as usize * height as usize * 4,
            // 16 bytes per 4x4 block (sub-block tail mips like 2x2 and 1x1
            // occupy one full 16-byte block).
            Self::Bc7 => {
                let blocks_x = width.div_ceil(TEXTURE_BLOCK_SIDE) as usize;
                let blocks_y = height.div_ceil(TEXTURE_BLOCK_SIDE) as usize;
                blocks_x * blocks_y * 16
            }
        }
    }

    /// Total bytes a `width` x `height` full mip-chained surface occupies in
    /// this format (mip 0 down to 1x1).
    pub const fn surface_bytes(self, width: u32, height: u32) -> usize {
        if width == 0 || height == 0 {
            return 0;
        }
        let levels = hero_mip_level_count(width, height);
        let mut total = 0usize;
        let mut mip = 0u32;
        while mip < levels {
            let shifted_w = width >> mip;
            let shifted_h = height >> mip;
            let mw = if shifted_w == 0 { 1 } else { shifted_w };
            let mh = if shifted_h == 0 { 1 } else { shifted_h };
            total += self.mip_level_bytes(mw, mh);
            mip += 1;
        }
        total
    }
}

/// One billboard's whole texture: the image rectangle, encoded, in a single
/// contiguous buffer.
///
/// This used to be a grid of independently uploaded tiles. Each tile was its
/// own mesh with its own model matrix, and a rasterizer only guarantees
/// watertight adjacency between triangles whose transformed vertices are
/// bit-identical along the shared edge. Two neighbouring tiles reach that
/// edge through different matrices, so they differ by an ULP or two once the
/// billboard's rotation and world position are applied — and with MSAA off a
/// pixel on the boundary is then claimed by both quads or by neither.
/// Neither shows the clear colour: a one-pixel dark seam, appearing only at
/// the distances and orientations where the error crosses a pixel centre.
///
/// A single surface has no interior edge, so the seam cannot exist.
#[derive(Debug)]
pub struct BillboardSurface {
    /// Placement on the square, in its texel coordinates.
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    /// Number of mip levels packed contiguously in `pixels` (mip 0..N).
    pub mip_level_count: u32,
    /// Encoded texels in `format` — not necessarily RGBA bytes.
    pub pixels: Vec<u8>,
    pub format: BillboardTextureFormat,
}

/// Whether a surface's alpha channel has to survive its encoding.
///
/// The surface is cropped to the image rectangle, so the padding
/// `fit_rgba_to_square` adds is never part of it. What remains is decided
/// entirely by the source image: only one that carries its own transparency
/// reaches [`SurfaceAlpha::Mixed`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SurfaceAlpha {
    /// Every texel is fully opaque.
    Opaque,
    /// Some texel is not, so alpha has to survive the encoding.
    Mixed,
}

/// Classifies a surface by a single pass over its alpha bytes.
///
/// Measured at ~0.3% of the surface's encode cost, and it decides which BC7
/// preset applies. Assuming opaque because the crop excludes the padding
/// would be cheaper still, but would silently erase the transparency of any
/// source image that carries its own — 6.8% of this catalog's PNGs.
fn classify_surface_alpha(rgba: &[u8]) -> SurfaceAlpha {
    if rgba.as_chunks::<4>().0.iter().all(|pixel| pixel[3] == 255) {
        SurfaceAlpha::Opaque
    } else {
        SurfaceAlpha::Mixed
    }
}

#[derive(Debug)]
pub struct DecodedBillboardImage {
    /// Side of the square the image was fitted to. The surface's placement
    /// is expressed in this square's texel coordinates, so the quad can be
    /// sized against the billboard mesh without knowing the source aspect.
    pub side: u32,
    /// `None` only for a degenerate decode with no image pixels at all.
    pub surface: Option<BillboardSurface>,
    pub encode_tally: SurfaceEncodeTally,
    /// Displayed size of the video still or poster on this surface.
    pub video_source_size: Option<UVec2>,
}

/// Per-image record of how alpha classification decided to encode a surface.
///
/// The point of the classification is that an opaque surface encodes ~5x
/// faster. That does not show up in a throughput number when some later
/// stage is the binding constraint, so the split is measured directly here
/// and carried into the benchmark report.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SurfaceEncodeTally {
    /// Surfaces with no transparency at all: the fast opaque preset.
    pub opaque_surfaces: usize,
    /// Surfaces carrying the source image's own transparency: the
    /// alpha-aware preset.
    pub mixed_surfaces: usize,
    pub opaque_texels: u64,
    pub mixed_texels: u64,
    pub opaque_encode_nanos: u64,
    pub mixed_encode_nanos: u64,
}

impl SurfaceEncodeTally {
    pub fn add(&mut self, other: &Self) {
        self.opaque_surfaces += other.opaque_surfaces;
        self.mixed_surfaces += other.mixed_surfaces;
        self.opaque_texels += other.opaque_texels;
        self.mixed_texels += other.mixed_texels;
        self.opaque_encode_nanos += other.opaque_encode_nanos;
        self.mixed_encode_nanos += other.mixed_encode_nanos;
    }
}

/// The constant rate a video's frames are resampled to for playback. Frame
/// indices count frames at `fps`, not the source's own frames, so a
/// variable-rate source still maps every playback time to one stable index.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VideoTiming {
    fps: f32,
    /// The file's own rate, when known; capped playback shows the source
    /// frame nearest each playback frame.
    source_fps: Option<f32>,
}

impl VideoTiming {
    /// Plays at the native rate, capped at `max_fps`. An unknown native rate
    /// plays at the cap: ffmpeg resamples to whatever rate it is given, so
    /// the timing stays correct and only duplicate frames are wasted.
    pub fn new(native_fps: Option<f32>, max_fps: f32) -> Self {
        Self {
            fps: native_fps.map_or(max_fps, |native| native.min(max_fps)),
            source_fps: native_fps,
        }
    }

    pub fn fps(&self) -> f32 {
        self.fps
    }

    pub fn frame_index(&self, time_seconds: f32) -> u64 {
        (time_seconds.max(0.0) * self.fps).floor() as u64
    }

    pub fn frame_seconds(&self, frame_index: u64) -> f32 {
        frame_index as f32 / self.fps
    }

    /// A time an accurate seek lands on the source frame shown as
    /// `frame_index` from: half a source frame before it, since the seek
    /// keeps the first frame at or after the time, and the source frame
    /// shown can sit up to half a source frame before the playback frame.
    pub fn frame_seek_seconds(&self, frame_index: u64) -> f32 {
        let source_fps = self.source_fps.unwrap_or(self.fps);
        (self.frame_seconds(frame_index) - 0.5 / source_fps).max(0.0)
    }
}

/// Maximum encoded image file size accepted by [`open_image_file`] (256 MiB).
pub const MAX_IMAGE_FILE_BYTES: u64 = 256 * 1024 * 1024;

#[cfg(unix)]
const fn unix_open_flags() -> i32 {
    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "m68k",
            target_arch = "powerpc",
            target_arch = "powerpc64",
        )
    ))]
    const FLAGS: i32 = 0o100_000 | 0o4_000; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "mips", target_arch = "mips64")
    ))]
    const FLAGS: i32 = 0o400_000 | 0o200; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        any(target_arch = "sparc", target_arch = "sparc64")
    ))]
    const FLAGS: i32 = 0x20000 | 0x4000; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(all(
        any(target_os = "linux", target_os = "android"),
        not(any(
            target_arch = "aarch64",
            target_arch = "arm",
            target_arch = "m68k",
            target_arch = "powerpc",
            target_arch = "powerpc64",
            target_arch = "mips",
            target_arch = "mips64",
            target_arch = "sparc",
            target_arch = "sparc64",
        ))
    ))]
    const FLAGS: i32 = 0o400_000 | 0o4_000; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(any(
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
    ))]
    const FLAGS: i32 = 0x0100 | 0x0004; // O_NOFOLLOW | O_NONBLOCK

    #[cfg(not(any(
        target_os = "linux",
        target_os = "android",
        target_vendor = "apple",
        target_os = "freebsd",
        target_os = "netbsd",
        target_os = "openbsd",
        target_os = "dragonfly",
    )))]
    compile_error!(
        "unsupported Unix target for unix_open_flags; add explicit O_NOFOLLOW | O_NONBLOCK constants"
    );

    FLAGS
}

#[cfg(unix)]
pub(crate) fn open_regular_image_file(path: &Path) -> Result<(File, std::fs::Metadata)> {
    use std::os::unix::fs::OpenOptionsExt;

    let file = OpenOptions::new()
        .read(true)
        .custom_flags(unix_open_flags())
        .open(path)
        .with_context(|| format!("failed to open image {}", path.display()))?;
    let metadata = file
        .metadata()
        .with_context(|| format!("failed to inspect opened image {}", path.display()))?;
    if !metadata.is_file() {
        bail!("refusing to open non-regular image file {}", path.display());
    }
    Ok((file, metadata))
}

#[cfg(any(windows, test))]
fn is_windows_device_path_str(raw: &str) -> bool {
    let norm = raw.replace('/', "\\").to_ascii_lowercase();
    if norm.starts_with(r"\\.\")
        || norm.starts_with(r"\\?\pipe\")
        || norm.starts_with(r"\\?\global\")
        || norm.starts_with(r"\\?\globalroot\")
    {
        return true;
    }
    for segment in norm.split('\\') {
        if segment.is_empty()
            || segment == "?"
            || (segment.len() == 2
                && segment.as_bytes()[0].is_ascii_alphabetic()
                && segment.as_bytes()[1] == b':')
        {
            continue;
        }
        let stem = segment.split(':').next().unwrap_or(segment);
        let stem = stem.split('.').next().unwrap_or(stem);
        let stem = stem.trim_end_matches([' ', '.']);
        if matches!(
            stem,
            "con"
                | "prn"
                | "aux"
                | "nul"
                | "conin$"
                | "conout$"
                | "com1"
                | "com2"
                | "com3"
                | "com4"
                | "com5"
                | "com6"
                | "com7"
                | "com8"
                | "com9"
                | "lpt1"
                | "lpt2"
                | "lpt3"
                | "lpt4"
                | "lpt5"
                | "lpt6"
                | "lpt7"
                | "lpt8"
                | "lpt9"
        ) {
            return true;
        }
    }
    false
}

#[cfg(windows)]
fn is_windows_device_path(path: &Path) -> bool {
    is_windows_device_path_str(&path.to_string_lossy())
}

#[cfg(windows)]
pub(crate) fn open_regular_image_file(path: &Path) -> Result<(File, std::fs::Metadata)> {
    use std::os::windows::fs::{MetadataExt, OpenOptionsExt};
    const FILE_FLAG_OPEN_REPARSE_POINT: u32 = 0x0020_0000;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0400;

    if is_windows_device_path(path) {
        bail!("refusing to open device path {}", path.display());
    }
    let pre_meta = std::fs::symlink_metadata(path)
        .with_context(|| format!("failed to inspect image {}", path.display()))?;
    if pre_meta.file_type().is_symlink()
        || (pre_meta.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
        || !pre_meta.is_file()
    {
        bail!("refusing to open non-regular image file {}", path.display());
    }
    let file = OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)
        .with_context(|| format!("failed to open image {}", path.display()))?;
    let metadata = file
        .metadata()
        .with_context(|| format!("failed to inspect opened image {}", path.display()))?;
    if metadata.file_type().is_symlink()
        || (metadata.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT) != 0
        || !metadata.is_file()
    {
        bail!("refusing to open non-regular image file {}", path.display());
    }
    Ok((file, metadata))
}

#[cfg(not(any(unix, windows)))]
pub(crate) fn open_regular_image_file(path: &Path) -> Result<(File, std::fs::Metadata)> {
    let pre_meta = std::fs::symlink_metadata(path)
        .with_context(|| format!("failed to inspect image {}", path.display()))?;
    if pre_meta.file_type().is_symlink() || !pre_meta.is_file() {
        bail!("refusing to open non-regular image file {}", path.display());
    }
    let file =
        File::open(path).with_context(|| format!("failed to open image {}", path.display()))?;
    let metadata = file
        .metadata()
        .with_context(|| format!("failed to inspect opened image {}", path.display()))?;
    if !metadata.is_file() {
        bail!("refusing to open non-regular image file {}", path.display());
    }
    Ok((file, metadata))
}

/// Decodes an image file preserving its native pixel layout (`Rgb8` for JPEGs
/// and opaque PNGs, `Rgba8` for images with alpha) so callers can avoid an
/// unnecessary 48-168 MiB `to_rgba8()` allocation and `munmap` TLB shootdown.
///
/// Opens the path without following symlinks or blocking on special files
/// (`O_NOFOLLOW | O_NONBLOCK` on Unix, reparse-point/device guards on Windows)
/// and enforces [`MAX_IMAGE_FILE_BYTES`] before and during the read.
pub fn open_image_dynamic(path: &Path) -> Result<DynamicImage> {
    let (file, metadata) = open_regular_image_file(path)?;
    let declared_len = metadata.len();
    if declared_len == 0 {
        bail!("image file {} is empty", path.display());
    }
    if declared_len > MAX_IMAGE_FILE_BYTES {
        bail!(
            "image file {} exceeds {} byte limit ({declared_len} bytes)",
            path.display(),
            MAX_IMAGE_FILE_BYTES
        );
    }
    let mut bytes = Vec::with_capacity(declared_len.min(16 * 1024 * 1024) as usize);
    file.take(MAX_IMAGE_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read image {}", path.display()))?;
    if bytes.is_empty() {
        bail!("image file {} is empty", path.display());
    }
    if bytes.len() as u64 > MAX_IMAGE_FILE_BYTES {
        bail!(
            "image file {} exceeded {} byte limit while reading",
            path.display(),
            MAX_IMAGE_FILE_BYTES
        );
    }
    let mut reader = ImageReader::new(Cursor::new(bytes))
        .with_guessed_format()
        .with_context(|| format!("failed to detect image format for {}", path.display()))?;
    if reader.format().is_none() {
        if let Ok(format) = ImageFormat::from_path(path) {
            reader.set_format(format);
        }
    }
    reader
        .decode()
        .with_context(|| format!("failed to decode image {}", path.display()))
}

/// Splits a decode into its two expensive halves so a caller can check for
/// cancellation between them. Reading and parsing the file dominates for
/// large sources; the resize dominates for large targets.
pub fn open_image_file(path: &Path) -> Result<RgbaImage> {
    Ok(open_image_dynamic(path)?.into_rgba8())
}

#[cfg(test)]
pub fn fit_image_to_square(source: RgbaImage, max_texture_side: u32) -> Result<DecodedImage> {
    fit_rgba_to_square(source, max_texture_side)
}

/// The still frame a video billboard shows while it has no playing frame:
/// the first frame at or after `time_seconds`, which an accurate input seek
/// lands on. Needs no frame rate. A time with no frame after it (at or past
/// the end) falls back to the video's first frame, so the billboard still
/// gets a picture.
pub fn decode_video_still(
    path: &Path,
    time_seconds: f32,
    max_texture_side: u32,
) -> Result<DecodedImage> {
    #[cfg(all(test, unix))]
    if let Some((program, timeout)) = VIDEO_STILL_OVERRIDE
        .read()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .as_ref()
        .map(|entry| (entry.program.clone(), entry.timeout))
    {
        return decode_video_still_with(&program, timeout, path, time_seconds, max_texture_side);
    }
    decode_video_still_with(
        OsStr::new("ffmpeg"),
        VIDEO_STILL_TIMEOUT,
        path,
        time_seconds,
        max_texture_side,
    )
}

fn decode_video_still_with(
    program: &OsStr,
    timeout: Duration,
    path: &Path,
    time_seconds: f32,
    max_texture_side: u32,
) -> Result<DecodedImage> {
    let side = video_decode_side(max_texture_side);
    let deadline = Instant::now() + timeout;
    let filter = letterbox_filter(side);
    let timeout_context = || {
        format!(
            "ffmpeg timed out after {:.1}s decoding {}",
            timeout.as_secs_f64(),
            path.display()
        )
    };

    if time_seconds > 0.0 {
        match decode_rgba_video_frame(
            program,
            path,
            side,
            Some(time_seconds),
            &filter,
            deadline,
            &[],
        ) {
            Ok(frame) => return Ok(DecodedImage::video_letterboxed(side, frame)),
            Err(error) if error.downcast_ref::<CommandTimedOut>().is_some() => {
                return Err(error.context(timeout_context()));
            }
            Err(error) => eprintln!(
                "No still at {time_seconds:.3}s in {}, showing the first frame: {error:#}",
                path.display()
            ),
        }
    }

    let frame = match decode_rgba_video_frame(program, path, side, None, &filter, deadline, &[]) {
        Ok(frame) => frame,
        Err(error) if error.downcast_ref::<CommandTimedOut>().is_some() => {
            return Err(error.context(timeout_context()));
        }
        Err(error) => return Err(error.context("failed to decode the first video frame")),
    };
    Ok(DecodedImage::video_letterboxed(side, frame))
}

/// ffmpeg arguments that stream a video's frames from `start_frame_index` on
/// as raw RGBA squares of `side`, one frame per playback frame at `timing`'s
/// rate. The seek is an input seek, so ffmpeg jumps to the preceding keyframe
/// and decodes forward only from there; the first frame out is the start
/// frame.
///
/// Measured on 1080p 10-bit HEVC, a hardware decoder with two decode threads
/// and a single-threaded filter graph spends about 0.1 CPU-seconds per
/// second of video, against about 0.16 for the best software setting and 0.35
/// for ffmpeg's default thread counts, whose threading overhead dominates
/// once many videos play at once. `auto` picks whatever decoder the machine
/// has and falls back to software for codecs it cannot handle.
///
/// Subtitles are drawn by libass at the source resolution, before the frame
/// is scaled down, so they look as they do in a player (see
/// [`subtitle_filters`]).
pub fn video_stream_arguments(
    source: &VideoSource,
    timing: VideoTiming,
    start_frame_index: u64,
    side: u32,
) -> Vec<OsString> {
    let start_seconds = timing.frame_seconds(start_frame_index);
    let mut arguments: Vec<OsString> = [
        "-hwaccel".to_owned(),
        "auto".to_owned(),
        "-threads".to_owned(),
        "2".to_owned(),
        "-ss".to_owned(),
        format!("{start_seconds:.6}"),
    ]
    .map(OsString::from)
    .into();
    arguments.extend(source.location.input_arguments());
    let video_map = source
        .video_stream_index
        .map_or_else(|| "0:V:0".to_owned(), |index| format!("0:{index}"));
    arguments.extend(["-map".into(), video_map.into()]);
    // Resampling to the playback rate before anything else means frames the
    // playback rate drops are never drawn on or scaled.
    let mut filters = vec![format!("fps={}", timing.fps())];
    filters.extend(subtitle_filters(source, start_seconds));
    filters.push(letterbox_filter(side));
    arguments.extend(
        [
            "-an".to_owned(),
            "-sn".to_owned(),
            "-dn".to_owned(),
            "-filter_threads".to_owned(),
            "1".to_owned(),
            "-vf".to_owned(),
            filters.join(","),
            "-f".to_owned(),
            "rawvideo".to_owned(),
            "-pix_fmt".to_owned(),
            "rgba".to_owned(),
            "pipe:1".to_owned(),
        ]
        .map(OsString::from),
    );
    arguments
}

/// ffmpeg arguments that write the frame at `time_seconds` to `output` as
/// an image at the source resolution, with the subtitles playback draws.
pub fn still_frame_arguments(
    source: &VideoSource,
    time_seconds: f32,
    output: &Path,
) -> Vec<OsString> {
    let mut arguments: Vec<OsString> =
        vec!["-ss".into(), format!("{:.6}", time_seconds.max(0.0)).into()];
    arguments.extend(source.location.input_arguments());
    if let Some(stream_index) = source.video_stream_index {
        arguments.extend(["-map".into(), format!("0:{stream_index}").into()]);
    }
    let filters = subtitle_filters(source, time_seconds.max(0.0));
    if !filters.is_empty() {
        arguments.extend(["-vf".into(), filters.join(",").into()]);
    }
    arguments.extend(["-frames:v", "1", "-y"].map(OsString::from));
    arguments.push(output.as_os_str().to_owned());
    arguments
}

/// Filters drawing `source`'s subtitles onto frames whose timestamps start
/// at zero for playback time `start_seconds`, as an input seek leaves them:
/// the subtitles filter times its events by the file's own clock, which
/// starts at the file's first timestamp, so timestamps are shifted to that
/// clock (less the subtitle delay) around it.
fn subtitle_filters(source: &VideoSource, start_seconds: f32) -> Vec<String> {
    // The subtitles filter reads its track from a file; streams have none
    // to draw.
    let (Some(subtitles), MediaLocation::File(path)) = (source.subtitles, &source.location) else {
        return Vec::new();
    };
    let file_offset = start_seconds + subtitles.file_start_seconds - subtitles.delay_seconds;
    vec![
        format!("setpts=PTS{}/TB", signed_seconds(file_offset)),
        format!(
            "subtitles=filename={}:si={}",
            filter_graph_path(path),
            subtitles.track_kind_index
        ),
        format!("setpts=PTS{}/TB", signed_seconds(-file_offset)),
    ]
}

/// File and picture timestamps from the same probe, in microseconds.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct VideoStart {
    pub origin_us: i64,
    pub picture_us: i64,
}

impl VideoStart {
    pub fn origin(self) -> f64 {
        self.origin_us as f64 / 1_000_000.0
    }
}

/// What a decode reads: a file on disk, or a stream on the web with the
/// HTTP headers its server expects.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum MediaLocation {
    File(PathBuf),
    /// A user-picked local video, never a playlist or a network input.
    SingleVideo(PathBuf, VideoStart),
    Web(Arc<MediaInput>),
}

impl MediaLocation {
    /// `input` as a location: a local path the server answered with is a
    /// file, anything else a web address.
    pub fn of_input(input: &MediaInput) -> Self {
        let is_web = ["http://", "https://"].iter().any(|scheme| {
            input
                .url
                .get(..scheme.len())
                .is_some_and(|start| start.eq_ignore_ascii_case(scheme))
        });
        if is_web {
            Self::Web(Arc::new(input.clone()))
        } else {
            Self::File(PathBuf::from(&input.url))
        }
    }

    /// ffmpeg's and ffprobe's arguments for reading this: a web stream's
    /// options, then `-i` and the input.
    pub fn input_arguments(&self) -> Vec<OsString> {
        match self {
            Self::File(path) => vec!["-i".into(), path.as_os_str().to_owned()],
            Self::SingleVideo(path, _) => SINGLE_VIDEO_OPTIONS
                .iter()
                .map(OsString::from)
                .chain([OsString::from("-i"), path.as_os_str().to_owned()])
                .collect(),
            Self::Web(input) => {
                let mut arguments: Vec<OsString> = input
                    .ffmpeg_options()
                    .into_iter()
                    .chain(WEB_RECONNECT_OPTIONS.map(str::to_owned))
                    .map(OsString::from)
                    .collect();
                arguments.extend(["-i".into(), OsString::from(&input.url)]);
                arguments
            }
        }
    }
}

/// Which input, picture stream and subtitles a video decode reads.
#[derive(Clone, Debug, PartialEq)]
pub struct VideoSource {
    pub location: MediaLocation,
    /// The picture stream to decode, as ffmpeg's `-map 0:<index>` takes;
    /// `None` leaves the choice to ffmpeg.
    pub video_stream_index: Option<usize>,
    pub subtitles: Option<SubtitleBurn>,
}

/// Subtitles drawn into a video's frames as it decodes.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SubtitleBurn {
    /// Position of the track among the file's subtitle tracks.
    pub track_kind_index: usize,
    /// Seconds the subtitles show later than the file times them.
    pub delay_seconds: f32,
    /// The file's first timestamp (see `MediaInfo::start_seconds`).
    pub file_start_seconds: f32,
}

/// `+1.500000` or `-1.500000`: an expression term that stays valid whatever
/// the sign.
fn signed_seconds(seconds: f32) -> String {
    let sign = if seconds < 0.0 { '-' } else { '+' };
    format!("{sign}{:.6}", seconds.abs())
}

/// `path` as a filter option value inside a filter graph. The option parser
/// and the graph parser each unescape once: the option level needs `\`, `'`
/// and `:` escaped, and the graph level takes the result single-quoted, where
/// only a quote itself has to step outside the quotes.
fn filter_graph_path(path: &Path) -> String {
    let mut option_escaped = String::new();
    for character in path.to_string_lossy().chars() {
        if matches!(character, '\\' | '\'' | ':') {
            option_escaped.push('\\');
        }
        option_escaped.push(character);
    }
    format!("'{}'", option_escaped.replace('\'', r"'\''"))
}

pub(crate) fn letterbox_filter(side: u32) -> String {
    format!(
        "scale={side}:{side}:force_original_aspect_ratio=decrease,pad={side}:{side}:(ow-iw)/2:(oh-ih)/2:color=black@0,format=rgba"
    )
}

/// Has ffmpeg ask for the rest when a web host breaks off or goes silent.
/// It pauses for longer each time and gives up at a pause of over 5 seconds.
const WEB_RECONNECT_OPTIONS: [&str; 4] = ["-reconnect", "1", "-reconnect_delay_max", "5"];

// Autodetection must not interpret a chosen movie as a manifest that
// names other files. Use the same input restrictions on every open.
const SINGLE_VIDEO_OPTIONS: [&str; 4] = [
    "-protocol_whitelist",
    "file",
    "-format_whitelist",
    "mov,mp4,m4a,3gp,3g2,mj2,matroska,webm,avi,ogg,mpegts,mpeg,flv,asf",
];

pub(crate) fn single_video_preview(path: &Path, side: u32) -> Result<DecodedImage> {
    let side = video_decode_side(side);
    let frame = decode_rgba_video_frame(
        OsStr::new("ffmpeg"),
        path,
        side,
        None,
        &letterbox_filter(side),
        Instant::now() + VIDEO_STILL_TIMEOUT,
        &SINGLE_VIDEO_OPTIONS,
    )?;
    Ok(DecodedImage::video_letterboxed(side, frame))
}

/// Runs `program` (normally `ffmpeg`) over `path` and returns one square raw
/// RGBA frame of `side` within `deadline`. The seek is placed before `-i`,
/// making it an input seek that jumps to the preceding keyframe instead of
/// decoding from the start of the file.
fn decode_rgba_video_frame(
    program: &OsStr,
    path: &Path,
    side: u32,
    input_seek_seconds: Option<f32>,
    filter: &str,
    deadline: Instant,
    input_options: &[&str],
) -> Result<Vec<u8>> {
    let frame_size = (side as usize)
        .checked_mul(side as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .filter(|&bytes| bytes > 0)
        .ok_or_else(|| anyhow::anyhow!("invalid video decode side {side}"))?;

    let mut command = Command::new(program);
    command.args(["-hide_banner", "-loglevel", "error", "-nostdin"]);
    if let Some(seconds) = input_seek_seconds {
        command.args(["-ss".to_owned(), format!("{seconds:.6}")]);
    }
    command
        .args(input_options)
        .arg("-i")
        .arg(path)
        .args(["-map", "0:V:0", "-frames:v", "1", "-vf", filter])
        .args(["-an", "-f", "rawvideo", "-pix_fmt", "rgba", "pipe:1"]);

    let output = run_command_bounded(command, frame_size, deadline).map_err(|error| {
        if error.downcast_ref::<CommandTimedOut>().is_some() {
            error
        } else {
            error.context(format!(
                "failed to run {} for {}",
                program.to_string_lossy(),
                path.display()
            ))
        }
    })?;
    if !output.status.success() {
        bail!("ffmpeg failed for {}: {}", path.display(), output.stderr);
    }
    if output.stdout.len() < frame_size {
        bail!("ffmpeg returned no frame for {}", path.display());
    }
    Ok(output.stdout)
}

pub fn billboard_surface_to_bevy_image(surface: BillboardSurface) -> Image {
    billboard_surface_image(
        surface.width,
        surface.height,
        surface.mip_level_count,
        surface.pixels,
        surface.format,
    )
}

/// Builds a Bevy [`Image`] for one billboard surface.
///
/// Deliberately does *not* go through [`Image::new`]: that constructor
/// asserts `size.volume() * format.pixel_size() == data.len()`, and
/// `pixel_size()` panics outright for block-compressed formats ("Using
/// pixel_size for compressed textures is invalid"). Since the assert is a
/// `debug_assert`, routing BC7 through it would panic in every debug build
/// while release builds happened to work — the worst possible failure mode.
/// Trilinear clamped sampler with 4x anisotropic filtering shared by billboard
/// and interactive world-UI surfaces so oblique views stay sharp without shimmer.
pub(crate) fn billboard_trilinear_sampler() -> ImageSampler {
    ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::ClampToEdge,
        address_mode_v: ImageAddressMode::ClampToEdge,
        address_mode_w: ImageAddressMode::ClampToEdge,
        mag_filter: ImageFilterMode::Linear,
        min_filter: ImageFilterMode::Linear,
        mipmap_filter: ImageFilterMode::Linear,
        anisotropy_clamp: 4,
        ..Default::default()
    })
}

fn billboard_surface_image(
    width: u32,
    height: u32,
    mip_level_count: u32,
    data: Vec<u8>,
    format: BillboardTextureFormat,
) -> Image {
    let mip_level_count = mip_level_count.clamp(1, hero_mip_level_count(width, height));
    let mut image = Image {
        data: Some(data),
        ..Default::default()
    };
    image.texture_descriptor.dimension = TextureDimension::D2;
    image.texture_descriptor.size = Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    image.texture_descriptor.mip_level_count = mip_level_count;
    image.texture_descriptor.format = format.wgpu_format();
    image.sampler = billboard_trilinear_sampler();
    image.asset_usage = RenderAssetUsages::RENDER_WORLD;
    image
}

/// Bytes a `source` image will occupy once fitted to a block-aligned square
/// and encoded, covering only the image rectangle.
///
/// The VRAM budget is charged before a decode starts, so this has to model
/// the same cropping [`encode_billboard_surface`] performs. Charging the
/// whole square would over-charge every non-square image by the padding it
/// never allocates.
pub fn billboard_surface_bytes(source: UVec2, format: BillboardTextureFormat) -> usize {
    let side = block_aligned_side(source.x.max(source.y));
    let width = source.x.min(side);
    let height = source.y.min(side);
    if width == 0 || height == 0 {
        return 0;
    }
    // The image is centred and block-snapped, matching `fit_rgba_to_square`.
    let offset_x = block_aligned_down((side - width) / 2);
    let offset_y = block_aligned_down((side - height) / 2);
    let surface_width = block_aligned_side(offset_x + width).min(side) - offset_x;
    let surface_height = block_aligned_side(offset_y + height).min(side) - offset_y;
    format.surface_bytes(surface_width, surface_height)
}

/// Encodes a decoded square's image rectangle into one contiguous surface.
///
/// This runs on the decode worker, keeping the large pixel copies and the
/// BC7 encode off the render thread.
///
/// The surface covers the *content* rectangle, not the square. Everything
/// outside it is padding `fit_rgba_to_square` added to make a non-square
/// source square; including any of it would put transparency in the surface
/// and force the alpha-aware BC7 preset, which measures 5.2x slower, to
/// shade fragments the alpha mask then throws away. Only 1.1% of a sampled
/// catalog is square, so the crop is what keeps nearly every encode on the
/// fast path.
pub fn encode_billboard_surface(
    decoded: &DecodedImage,
    format: BillboardTextureFormat,
) -> DecodedBillboardImage {
    let mut side = decoded.side;
    let content = decoded.content;
    let mut encode_tally = SurfaceEncodeTally::default();
    if content.is_empty() {
        return DecodedBillboardImage {
            side,
            surface: None,
            encode_tally,
            video_source_size: None,
        };
    }

    let mut x = content.min.x;
    let mut y = content.min.y;
    let mut width = content.width();
    let mut height = content.height();

    let source_stride = side as usize * 4;
    let mut rgba = Vec::with_capacity((width * height * 4) as usize);
    for row in y..(y + height) {
        let start = row as usize * source_stride + x as usize * 4;
        rgba.extend_from_slice(&decoded.rgba[start..(start + width as usize * 4)]);
    }

    // BC7 textures must have 4x4-aligned mip-0 dimensions for wgpu/Vulkan. Still
    // image decodes already block-snap in `fit_rgba_to_square`, but callers
    // such as video posters with arbitrary caps can pass non-multiple-of-4
    // squares; normalize them in linear light before BC7 encoding.
    if format == BillboardTextureFormat::Bc7
        && (!width.is_multiple_of(TEXTURE_BLOCK_SIDE) || !height.is_multiple_of(TEXTURE_BLOCK_SIDE))
    {
        let aligned_w = block_aligned_side(width);
        let aligned_h = block_aligned_side(height);
        rgba = resize_rgba_linear(&rgba, width, height, aligned_w, aligned_h);
        if x == 0 && y == 0 && width == side && height == side {
            side = aligned_w.max(aligned_h);
        } else {
            x = block_aligned_down(x);
            y = block_aligned_down(y);
            side = block_aligned_side(side)
                .max(x + aligned_w)
                .max(y + aligned_h);
        }
        width = aligned_w;
        height = aligned_h;
    }
    if format == BillboardTextureFormat::Bc7 {
        debug_assert_eq!(
            (x % TEXTURE_BLOCK_SIDE, y % TEXTURE_BLOCK_SIDE),
            (0, 0),
            "BC7 content origin must be block-aligned"
        );
        debug_assert_eq!(
            (width % TEXTURE_BLOCK_SIDE, height % TEXTURE_BLOCK_SIDE),
            (0, 0),
            "BC7 content extent must be block-aligned"
        );
    }

    let alpha = classify_surface_alpha(&rgba);
    let texels = u64::from(width) * u64::from(height);
    let encode_start = Instant::now();
    let (pixels, mip_level_count) = encode_rgba_mip_chain(rgba, width, height, format, alpha);
    let encode_nanos = encode_start.elapsed().as_nanos() as u64;
    match alpha {
        SurfaceAlpha::Opaque => {
            encode_tally.opaque_surfaces += 1;
            encode_tally.opaque_texels += texels;
            encode_tally.opaque_encode_nanos += encode_nanos;
        }
        SurfaceAlpha::Mixed => {
            encode_tally.mixed_surfaces += 1;
            encode_tally.mixed_texels += texels;
            encode_tally.mixed_encode_nanos += encode_nanos;
        }
    }

    DecodedBillboardImage {
        side,
        surface: Some(BillboardSurface {
            x,
            y,
            width,
            height,
            mip_level_count,
            pixels,
            format,
        }),
        encode_tally,
        video_source_size: None,
    }
}

/// Compresses one RGBA mip level to BC7 and appends it into `out`.
///
/// When `width` or `height` is not a multiple of 4 (lower mip levels such as
/// 66x98, 33x49, 2x2, 1x1), right and bottom edges are replicated into
/// `pad_scratch` up to the next 4x4 block boundary as required by wgpu/Vulkan.
///
/// The `ultra_fast` presets measured ~48 dB PSNR (mean error under 1/255) on
/// a sample of this catalog — below what the eye resolves — while the slower
/// presets cost 3x to 12x more for error that is already invisible.
///
/// An opaque surface encodes **5.15x faster** at very slightly *better*
/// quality, since the opaque modes spend their whole bit budget on colour
/// instead of reserving some for a channel that never varies.
fn compress_rgba_mip_to_bc7_into(
    rgba: &[u8],
    width: u32,
    height: u32,
    alpha: SurfaceAlpha,
    pad_scratch: &mut Vec<u8>,
    out: &mut Vec<u8>,
) {
    let settings = match alpha {
        SurfaceAlpha::Opaque => bc7::opaque_ultra_fast_settings(),
        SurfaceAlpha::Mixed => bc7::alpha_ultra_fast_settings(),
    };
    let mip_bytes = BillboardTextureFormat::Bc7.mip_level_bytes(width, height);
    let out_start = out.len();
    out.resize(out_start + mip_bytes, 0);

    if width.is_multiple_of(TEXTURE_BLOCK_SIDE) && height.is_multiple_of(TEXTURE_BLOCK_SIDE) {
        let surface = RgbaSurface {
            width,
            height,
            stride: width * 4,
            data: rgba,
        };
        bc7::compress_blocks_into(
            &settings,
            &surface,
            &mut out[out_start..out_start + mip_bytes],
        );
        return;
    }

    let aligned_w = block_aligned_side(width);
    let aligned_h = block_aligned_side(height);
    let src_row_bytes = width as usize * 4;
    let dst_row_bytes = aligned_w as usize * 4;
    let padded_len = dst_row_bytes * aligned_h as usize;
    pad_scratch.resize(padded_len, 0);
    for y in 0..height as usize {
        let src_start = y * src_row_bytes;
        let dst_start = y * dst_row_bytes;
        pad_scratch[dst_start..dst_start + src_row_bytes]
            .copy_from_slice(&rgba[src_start..src_start + src_row_bytes]);
        if aligned_w > width {
            let last_px = [
                rgba[src_start + src_row_bytes - 4],
                rgba[src_start + src_row_bytes - 3],
                rgba[src_start + src_row_bytes - 2],
                rgba[src_start + src_row_bytes - 1],
            ];
            for x in width as usize..aligned_w as usize {
                let p = dst_start + x * 4;
                pad_scratch[p..p + 4].copy_from_slice(&last_px);
            }
        }
    }
    if aligned_h > height {
        let last_row_start = (height as usize - 1) * dst_row_bytes;
        for y in height as usize..aligned_h as usize {
            let dst_start = y * dst_row_bytes;
            pad_scratch.copy_within(last_row_start..last_row_start + dst_row_bytes, dst_start);
        }
    }

    let surface = RgbaSurface {
        width: aligned_w,
        height: aligned_h,
        stride: aligned_w * 4,
        data: &pad_scratch[..padded_len],
    };
    bc7::compress_blocks_into(
        &settings,
        &surface,
        &mut out[out_start..out_start + mip_bytes],
    );
}

/// Encodes a full linear-light mip chain (mip 0 down to 1x1) from an RGBA8
/// mip-0 buffer into contiguous `LayerMajor` bytes for `format`.
/// Unpadded opaque intermediate mip captured during Hero mip-chain generation
/// for fast post-Hero Tier-1 Mid encoding without retaining the full-resolution
/// `DynamicImage` in RAM across Hero/Mid encoding.
pub enum CapturedHeroMip {
    Rgb8 {
        pixels: Vec<u8>,
        width: u32,
        height: u32,
        source_size: UVec2,
    },
    Rgba8 {
        pixels: Vec<u8>,
        width: u32,
        height: u32,
        source_size: UVec2,
    },
}

/// Optional coarsest-unpadded mip capture requests evaluated during Hero
/// mip-chain generation (always decided against unpadded content dimensions).
struct HeroMipCaptureSpec {
    mid_min_w: u32,
    mid_min_h: u32,
    want_mid: bool,
    base_min_w: u32,
    base_min_h: u32,
    want_base: bool,
}

#[derive(Default)]
struct HeroMipCaptures {
    mid: Option<(Vec<u8>, u32, u32)>,
    base: Option<(Vec<u8>, u32, u32)>,
}

fn encode_rgba_mip_chain(
    current: Vec<u8>,
    width: u32,
    height: u32,
    format: BillboardTextureFormat,
    alpha: SurfaceAlpha,
) -> (Vec<u8>, u32) {
    let (out, levels, _) =
        encode_rgba_mip_chain_capturing(current, width, height, format, alpha, None);
    (out, levels)
}

fn encode_rgba_mip_chain_capturing(
    mut current: Vec<u8>,
    width: u32,
    height: u32,
    format: BillboardTextureFormat,
    alpha: SurfaceAlpha,
    capture_spec: Option<&HeroMipCaptureSpec>,
) -> (Vec<u8>, u32, HeroMipCaptures) {
    let levels = hero_mip_level_count(width, height);
    let total_bytes = format.surface_bytes(width, height);
    if format == BillboardTextureFormat::Rgba8 {
        // Take ownership of mip 0 directly and generate subsequent mips into
        // the same contiguous buffer so mip 0 is never duplicated in memory.
        let mut out = current;
        let mut prev_start = 0usize;
        let mut prev_end = (width as usize) * (height as usize) * 4;
        debug_assert_eq!(out.len(), prev_end);
        out.resize(total_bytes, 0);
        let mut mw = width;
        let mut mh = height;
        let mut captures = HeroMipCaptures::default();
        for mip in 1..levels {
            let next_w = (mw >> 1).max(1);
            let next_h = (mh >> 1).max(1);
            let next_bytes = (next_w as usize) * (next_h as usize) * 4;
            let (written, rest) = out.split_at_mut(prev_end);
            let dst = &mut rest[..next_bytes];
            downsample_mip_rgba_into(&written[prev_start..prev_end], mw, mh, dst, next_w, next_h);
            if let Some(spec) = capture_spec {
                let has_next = mip + 1 < levels;
                if spec.want_mid
                    && captures.mid.is_none()
                    && next_w >= spec.mid_min_w
                    && next_h >= spec.mid_min_h
                    && (!has_next
                        || (next_w >> 1).max(1) < spec.mid_min_w
                        || (next_h >> 1).max(1) < spec.mid_min_h)
                {
                    captures.mid = Some((dst.to_vec(), next_w, next_h));
                }
                if spec.want_base
                    && captures.base.is_none()
                    && next_w >= spec.base_min_w
                    && next_h >= spec.base_min_h
                    && (!has_next
                        || (next_w >> 1).max(1) < spec.base_min_w
                        || (next_h >> 1).max(1) < spec.base_min_h)
                {
                    captures.base = Some((dst.to_vec(), next_w, next_h));
                }
            }
            prev_start = prev_end;
            prev_end += next_bytes;
            mw = next_w;
            mh = next_h;
        }
        debug_assert_eq!(prev_end, total_bytes);
        return (out, levels, captures);
    }
    let mut out = Vec::with_capacity(total_bytes);
    let mut pad_scratch = Vec::new();
    let mut mw = width;
    let mut mh = height;
    let mut captures = HeroMipCaptures::default();

    for mip in 0..levels {
        if let Some(spec) = capture_spec {
            if mip >= 1 {
                let next_w = (mw >> 1).max(1);
                let next_h = (mh >> 1).max(1);
                let has_next = mip + 1 < levels;
                if spec.want_mid
                    && captures.mid.is_none()
                    && mw >= spec.mid_min_w
                    && mh >= spec.mid_min_h
                    && (!has_next || next_w < spec.mid_min_w || next_h < spec.mid_min_h)
                {
                    captures.mid = Some((current.clone(), mw, mh));
                }
                if spec.want_base
                    && captures.base.is_none()
                    && mw >= spec.base_min_w
                    && mh >= spec.base_min_h
                    && (!has_next || next_w < spec.base_min_w || next_h < spec.base_min_h)
                {
                    captures.base = Some((current.clone(), mw, mh));
                }
            }
        }
        debug_assert_eq!(format, BillboardTextureFormat::Bc7);
        compress_rgba_mip_to_bc7_into(&current, mw, mh, alpha, &mut pad_scratch, &mut out);
        if mip + 1 < levels {
            let next_w = (mw >> 1).max(1);
            let next_h = (mh >> 1).max(1);
            current = downsample_mip_rgba(&current, mw, mh, next_w, next_h);
            mw = next_w;
            mh = next_h;
        }
    }
    debug_assert_eq!(out.len(), total_bytes);
    (out, levels, captures)
}

/// Compresses a block-aligned opaque RGB8 buffer straight into BC7 in
/// L2-cache-friendly 64-row horizontal strips without allocating a full-frame
/// RGBA8 copy (eliminating 48-168 MiB `mmap`/`munmap` churn on high-res JPEGs).
fn compress_rgb_surface_to_bc7_striped_into(
    src_rgb: &[u8],
    src_width: u32,
    src_height: u32,
    aligned_width: u32,
    aligned_height: u32,
    strip_rgba: &mut Vec<u8>,
    out: &mut [u8],
) {
    const STRIP_ROWS: u32 = 64;
    let total_blocks = ((aligned_width / 4) as usize) * ((aligned_height / 4) as usize);
    debug_assert_eq!(out.len(), total_blocks * 16);
    let settings = bc7::opaque_ultra_fast_settings();
    let row_rgba_bytes = aligned_width as usize * 4;
    let needed_strip = row_rgba_bytes * (STRIP_ROWS.min(aligned_height) as usize);
    if strip_rgba.len() < needed_strip {
        strip_rgba.resize(needed_strip, 0);
    }
    let src_w = src_width as usize;
    let src_h = src_height as usize;
    let aligned_w = aligned_width as usize;
    let src_stride = src_w * 3;
    let blocks_per_row = (aligned_width / 4) as usize;

    let mut y = 0u32;
    while y < aligned_height {
        let rows = STRIP_ROWS.min(aligned_height - y);
        let strip_len = rows as usize * row_rgba_bytes;
        let strip_slice = &mut strip_rgba[..strip_len];
        for r in 0..rows as usize {
            let sy = ((y as usize) + r).min(src_h.saturating_sub(1));
            let src_row = &src_rgb[sy * src_stride..(sy + 1) * src_stride];
            let dst_row = &mut strip_slice[r * row_rgba_bytes..(r + 1) * row_rgba_bytes];
            for x in 0..src_w {
                let s = x * 3;
                let d = x * 4;
                dst_row[d] = src_row[s];
                dst_row[d + 1] = src_row[s + 1];
                dst_row[d + 2] = src_row[s + 2];
                dst_row[d + 3] = 255;
            }
            if aligned_w > src_w {
                let last_s = (src_w - 1) * 3;
                let last_px = [
                    src_row[last_s],
                    src_row[last_s + 1],
                    src_row[last_s + 2],
                    255,
                ];
                for x in src_w..aligned_w {
                    let d = x * 4;
                    dst_row[d..d + 4].copy_from_slice(&last_px);
                }
            }
        }
        let surface = RgbaSurface {
            width: aligned_width,
            height: rows,
            stride: aligned_width * 4,
            data: strip_slice,
        };
        let block_row_start = (y / 4) as usize * blocks_per_row * 16;
        let block_bytes = (rows / 4) as usize * blocks_per_row * 16;
        bc7::compress_blocks_into(
            &settings,
            &surface,
            &mut out[block_row_start..block_row_start + block_bytes],
        );
        y += rows;
    }
}

/// Encodes a full linear-light BC7 mip chain directly from an opaque RGB8
/// source (`src_width` x `src_height` edge-replicated to block-aligned
/// `aligned_width` x `aligned_height`), staying bit-identical to
/// [`encode_rgba_mip_chain`] while avoiding a full-frame RGBA8 copy.
fn encode_rgb_bc7_mip_chain_capturing(
    src_rgb: &[u8],
    src_width: u32,
    src_height: u32,
    aligned_width: u32,
    aligned_height: u32,
    capture_spec: Option<&HeroMipCaptureSpec>,
) -> (Vec<u8>, u32, HeroMipCaptures) {
    let levels = hero_mip_level_count(aligned_width, aligned_height);
    let total_bytes = BillboardTextureFormat::Bc7.surface_bytes(aligned_width, aligned_height);
    let mut out = vec![0u8; total_bytes];
    let mut strip_rgba = Vec::new();
    let mut captures = HeroMipCaptures::default();
    let mip0_bytes = BillboardTextureFormat::Bc7.mip_level_bytes(aligned_width, aligned_height);
    compress_rgb_surface_to_bc7_striped_into(
        src_rgb,
        src_width,
        src_height,
        aligned_width,
        aligned_height,
        &mut strip_rgba,
        &mut out[..mip0_bytes],
    );
    let mut offset = mip0_bytes;
    if levels > 1 {
        let mut mw = (aligned_width >> 1).max(1);
        let mut mh = (aligned_height >> 1).max(1);
        let mut current_rgb = downsample_mip_rgb_from_clamped(
            src_rgb,
            src_width,
            src_height,
            aligned_width,
            aligned_height,
            mw,
            mh,
        );
        for mip in 1..levels {
            if let Some(spec) = capture_spec {
                let next_w = (mw >> 1).max(1);
                let next_h = (mh >> 1).max(1);
                let has_next = mip + 1 < levels;
                if spec.want_mid
                    && captures.mid.is_none()
                    && mw >= spec.mid_min_w
                    && mh >= spec.mid_min_h
                    && (!has_next || next_w < spec.mid_min_w || next_h < spec.mid_min_h)
                {
                    captures.mid = Some((current_rgb.clone(), mw, mh));
                }
                if spec.want_base
                    && captures.base.is_none()
                    && mw >= spec.base_min_w
                    && mh >= spec.base_min_h
                    && (!has_next || next_w < spec.base_min_w || next_h < spec.base_min_h)
                {
                    captures.base = Some((current_rgb.clone(), mw, mh));
                }
            }
            let mip_bytes = BillboardTextureFormat::Bc7.mip_level_bytes(mw, mh);
            let pad_w = block_aligned_side(mw);
            let pad_h = block_aligned_side(mh);
            compress_rgb_surface_to_bc7_striped_into(
                &current_rgb,
                mw,
                mh,
                pad_w,
                pad_h,
                &mut strip_rgba,
                &mut out[offset..offset + mip_bytes],
            );
            offset += mip_bytes;
            if mip + 1 < levels {
                let next_w = (mw >> 1).max(1);
                let next_h = (mh >> 1).max(1);
                current_rgb = downsample_mip_rgb(&current_rgb, mw, mh, next_w, next_h);
                mw = next_w;
                mh = next_h;
            }
        }
    }
    debug_assert_eq!(offset, total_bytes);
    (out, levels, captures)
}

/// Owned entry point that encodes a still Hero surface plus optional Base
/// piggyback and optional unpadded Hero-mip capture for post-Hero Mid encoding.
///
/// Eligibility for Hero-mip shortcuts is decided strictly against unpadded
/// content dimensions (`width == target_width && height == target_height`) and
/// opaque alpha BEFORE dropping the full-resolution `DynamicImage`, so padded
/// BC7 borders or mixed-alpha cutouts always fall back cleanly to the original
/// source. When a clean unpadded Hero mip is captured (or Mid is not wanted),
/// the 36–64 MiB `DynamicImage` is dropped immediately (`returned_source = None`).
pub type EncodedStillHeroWithPiggybacks = (
    DecodedBillboardImage,
    Option<EncodedBaseTile>,
    Option<CapturedHeroMip>,
    Option<DynamicImage>,
);

pub fn encode_still_billboard_surface_with_piggybacks(
    source: DynamicImage,
    max_texture_side: u32,
    format: BillboardTextureFormat,
    base_tile_bc1: Option<bool>,
    want_mid: bool,
) -> Result<EncodedStillHeroWithPiggybacks> {
    match source {
        DynamicImage::ImageRgb8(rgb) if format == BillboardTextureFormat::Bc7 => {
            let (decoded, base, captured_mid) = encode_still_rgb_to_bc7_with_piggybacks(
                &rgb,
                max_texture_side,
                base_tile_bc1,
                want_mid,
            )?;
            let fallback_source = if want_mid && captured_mid.is_none() {
                Some(DynamicImage::ImageRgb8(rgb))
            } else {
                None
            };
            Ok((decoded, base, captured_mid, fallback_source))
        }
        DynamicImage::ImageRgba8(rgba) => {
            if want_mid {
                let (decoded, base, captured_mid) = encode_still_rgba_with_piggybacks(
                    RgbaSource::Borrowed(&rgba),
                    max_texture_side,
                    format,
                    base_tile_bc1,
                    true,
                )?;
                let fallback_source = if captured_mid.is_none() {
                    Some(DynamicImage::ImageRgba8(rgba))
                } else {
                    None
                };
                Ok((decoded, base, captured_mid, fallback_source))
            } else {
                let (decoded, base, _) = encode_still_rgba_with_piggybacks(
                    RgbaSource::Owned(rgba),
                    max_texture_side,
                    format,
                    base_tile_bc1,
                    false,
                )?;
                Ok((decoded, base, None, None))
            }
        }
        other => {
            let rgba = other.into_rgba8();
            if want_mid {
                let (decoded, base, captured_mid) = encode_still_rgba_with_piggybacks(
                    RgbaSource::Borrowed(&rgba),
                    max_texture_side,
                    format,
                    base_tile_bc1,
                    true,
                )?;
                let fallback_source = if captured_mid.is_none() {
                    Some(DynamicImage::ImageRgba8(rgba))
                } else {
                    None
                };
                Ok((decoded, base, captured_mid, fallback_source))
            } else {
                let (decoded, base, _) = encode_still_rgba_with_piggybacks(
                    RgbaSource::Owned(rgba),
                    max_texture_side,
                    format,
                    base_tile_bc1,
                    false,
                )?;
                Ok((decoded, base, None, None))
            }
        }
    }
}

/// Fast path for [`encode_still_billboard_surface`] accepting an owned
/// [`DynamicImage`] directly so opaque `Rgb8` JPEGs/PNGs bypass RGBA8
/// expansion and owned `Rgba8` images move without cloning when unresized.
#[cfg(test)]
pub fn encode_still_billboard_surface_dynamic(
    source: DynamicImage,
    max_texture_side: u32,
    format: BillboardTextureFormat,
    base_tile_bc1: Option<bool>,
) -> Result<(DecodedBillboardImage, Option<EncodedBaseTile>)> {
    let (decoded, base, _, _) = encode_still_billboard_surface_with_piggybacks(
        source,
        max_texture_side,
        format,
        base_tile_bc1,
        false,
    )?;
    Ok((decoded, base))
}

enum RgbaSource<'a> {
    Owned(RgbaImage),
    Borrowed(&'a RgbaImage),
}

impl RgbaSource<'_> {
    fn as_ref(&self) -> &RgbaImage {
        match self {
            Self::Owned(img) => img,
            Self::Borrowed(img) => img,
        }
    }

    fn into_vec(self) -> Vec<u8> {
        match self {
            Self::Owned(img) => img.into_raw(),
            Self::Borrowed(img) => img.as_raw().to_vec(),
        }
    }
}

fn encode_still_rgb_to_bc7_with_piggybacks(
    source: &RgbImage,
    max_texture_side: u32,
    base_tile_bc1: Option<bool>,
    want_mid: bool,
) -> Result<(
    DecodedBillboardImage,
    Option<EncodedBaseTile>,
    Option<CapturedHeroMip>,
)> {
    let (source_width, source_height) = source.dimensions();
    if source_width == 0 || source_height == 0 {
        bail!("image has zero width or height");
    }
    let source_side = source_width.max(source_height);
    let target_side_limit = if max_texture_side == 0 {
        source_side
    } else {
        max_texture_side.max(1)
    };
    let side = block_aligned_side(source_side.min(target_side_limit));
    let unaligned_side = source_side.min(target_side_limit);
    let scale = unaligned_side as f32 / source_side as f32;
    let target_width = ((source_width as f32 * scale).round() as u32).clamp(1, side);
    let target_height = ((source_height as f32 * scale).round() as u32).clamp(1, side);

    let offset_x = block_aligned_down((side - target_width) / 2);
    let offset_y = block_aligned_down((side - target_height) / 2);
    let content_end_x = block_aligned_side(offset_x + target_width).min(side);
    let content_end_y = block_aligned_side(offset_y + target_height).min(side);
    let width = content_end_x - offset_x;
    let height = content_end_y - offset_y;

    // Hero mips are strictly unpadded ONLY when block alignment added zero border
    // replication (`width == target_width && height == target_height`). Require
    // `mip >= 1` to meet the unpadded axis floor so we never upsample a smaller mip.
    let unpadded = width == target_width && height == target_height;
    let mid_min_w = source_width.min(MID_TILE_SIDE);
    let mid_min_h = source_height.min(MID_TILE_SIDE);
    let can_capture_mid_mip = want_mid
        && unpadded
        && (target_width >> 1) >= mid_min_w
        && (target_height >> 1) >= mid_min_h;
    let can_capture_base_mip = base_tile_bc1.is_some()
        && unpadded
        && source_width >= BASE_TILE_SIDE
        && source_height >= BASE_TILE_SIDE
        && (target_width >> 1) >= BASE_TILE_SIDE
        && (target_height >> 1) >= BASE_TILE_SIDE;

    let capture_spec =
        (can_capture_mid_mip || can_capture_base_mip).then_some(HeroMipCaptureSpec {
            mid_min_w,
            mid_min_h,
            want_mid: can_capture_mid_mip,
            base_min_w: BASE_TILE_SIDE,
            base_min_h: BASE_TILE_SIDE,
            want_base: can_capture_base_mip,
        });

    let owned_fitted;
    let fitted_raw: &[u8] = if target_width == source_width && target_height == source_height {
        source.as_raw()
    } else if target_width * 2 <= source_width && target_height * 2 <= source_height {
        owned_fitted = box_downsample_rgb(
            source.as_raw(),
            source_width,
            source_height,
            target_width,
            target_height,
        );
        &owned_fitted
    } else {
        owned_fitted = resize_rgb_linear(
            source.as_raw(),
            source_width,
            source_height,
            target_width,
            target_height,
        );
        &owned_fitted
    };

    let texels = u64::from(width) * u64::from(height);
    let encode_start = Instant::now();
    let (pixels, mip_level_count, captures) = encode_rgb_bc7_mip_chain_capturing(
        fitted_raw,
        target_width,
        target_height,
        width,
        height,
        capture_spec.as_ref(),
    );
    let encode_nanos = encode_start.elapsed().as_nanos() as u64;
    let encode_tally = SurfaceEncodeTally {
        opaque_surfaces: 1,
        mixed_surfaces: 0,
        opaque_texels: texels,
        mixed_texels: 0,
        opaque_encode_nanos: encode_nanos,
        mixed_encode_nanos: 0,
    };

    let source_size = UVec2::new(source_width, source_height);
    let base_tile = base_tile_bc1.map(|use_bc1| {
        if let Some((mip_rgb, mw, mh)) = captures.base {
            encode_base_tile_from_rgb(&mip_rgb, mw, mh, source_size, use_bc1)
        } else {
            encode_base_tile_from_rgb(
                source.as_raw(),
                source_width,
                source_height,
                source_size,
                use_bc1,
            )
        }
    });

    let captured_mid = captures.mid.map(|(mip_rgb, mw, mh)| CapturedHeroMip::Rgb8 {
        pixels: mip_rgb,
        width: mw,
        height: mh,
        source_size,
    });

    Ok((
        DecodedBillboardImage {
            side,
            surface: Some(BillboardSurface {
                x: offset_x,
                y: offset_y,
                width,
                height,
                mip_level_count,
                pixels,
                format: BillboardTextureFormat::Bc7,
            }),
            encode_tally,
            video_source_size: None,
        },
        base_tile,
        captured_mid,
    ))
}

/// Encodes a decoded still image straight into its cropped block-aligned
/// surface without allocating a full transparent square canvas and copying the
/// content rectangle back out. Optionally piggybacks a Tier-0 base atlas tile
/// from the already-decoded pixels in the same worker pass.
#[cfg(test)]
pub fn encode_still_billboard_surface(
    source: RgbaImage,
    max_texture_side: u32,
    format: BillboardTextureFormat,
    base_tile_bc1: Option<bool>,
) -> Result<(DecodedBillboardImage, Option<EncodedBaseTile>)> {
    let (decoded, base, _) = encode_still_rgba_with_piggybacks(
        RgbaSource::Owned(source),
        max_texture_side,
        format,
        base_tile_bc1,
        false,
    )?;
    Ok((decoded, base))
}

/// Chooses the single-pass area-box downsampler whenever the downscale ratio is
/// `>= 2×` on both axes OR when `resize_rgba_linear`'s horizontal float buffer
/// (`dst_w * src_h * 16`) plus source and destination would exceed 256 MiB.
fn should_use_box_downsample_rgba(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> bool {
    if dst_w * 2 <= src_w && dst_h * 2 <= src_h {
        return true;
    }
    if dst_w <= src_w && dst_h <= src_h {
        let src_bytes = u64::from(src_w) * u64::from(src_h) * 4;
        let horiz_bytes = u64::from(dst_w) * u64::from(src_h) * 16;
        let dst_bytes = u64::from(dst_w) * u64::from(dst_h) * 4;
        return src_bytes
            .saturating_add(horiz_bytes)
            .saturating_add(dst_bytes)
            > 256 * 1024 * 1024;
    }
    false
}

fn encode_still_rgba_with_piggybacks(
    source: RgbaSource<'_>,
    max_texture_side: u32,
    format: BillboardTextureFormat,
    base_tile_bc1: Option<bool>,
    want_mid: bool,
) -> Result<(
    DecodedBillboardImage,
    Option<EncodedBaseTile>,
    Option<CapturedHeroMip>,
)> {
    let source_ref = source.as_ref();
    let (source_width, source_height) = source_ref.dimensions();
    if source_width == 0 || source_height == 0 {
        bail!("image has zero width or height");
    }

    let source_side = source_width.max(source_height);
    let target_side_limit = if max_texture_side == 0 {
        source_side
    } else {
        max_texture_side.max(1)
    };
    let side = block_aligned_side(source_side.min(target_side_limit));
    let unaligned_side = source_side.min(target_side_limit);
    let scale = unaligned_side as f32 / source_side as f32;
    let target_width = ((source_width as f32 * scale).round() as u32).clamp(1, side);
    let target_height = ((source_height as f32 * scale).round() as u32).clamp(1, side);

    let offset_x = block_aligned_down((side - target_width) / 2);
    let offset_y = block_aligned_down((side - target_height) / 2);
    let content_end_x = block_aligned_side(offset_x + target_width).min(side);
    let content_end_y = block_aligned_side(offset_y + target_height).min(side);
    let width = content_end_x - offset_x;
    let height = content_end_y - offset_y;

    let unpadded = width == target_width && height == target_height;
    let source_size = UVec2::new(source_width, source_height);
    let mid_min_w = source_width.min(MID_TILE_SIDE);
    let mid_min_h = source_height.min(MID_TILE_SIDE);
    let mid_dims_eligible = want_mid
        && unpadded
        && (target_width >> 1) >= mid_min_w
        && (target_height >> 1) >= mid_min_h;
    let base_dims_eligible = base_tile_bc1.is_some()
        && unpadded
        && source_width >= BASE_TILE_SIDE
        && source_height >= BASE_TILE_SIDE
        && (target_width >> 1) >= BASE_TILE_SIDE
        && (target_height >> 1) >= BASE_TILE_SIDE;
    // Only scan the full-resolution source alpha buffer when at least one
    // piggyback mip shortcut actually passed unpadded + dimension eligibility.
    let source_alpha = (mid_dims_eligible || base_dims_eligible)
        .then(|| classify_surface_alpha(source_ref.as_raw()));
    let source_opaque = source_alpha == Some(SurfaceAlpha::Opaque);
    let can_capture_mid_mip = mid_dims_eligible && source_opaque;
    let can_capture_base_mip = base_dims_eligible && source_opaque;

    // When Base cannot use a clean opaque unpadded Hero mip >= 1, compute Base
    // directly from the unpadded original source BEFORE consuming `source`.
    let fallback_base_tile = if !can_capture_base_mip {
        base_tile_bc1.map(|use_bc1| {
            encode_base_tile_from_rgba(
                source_ref.as_raw(),
                source_width,
                source_height,
                source_size,
                use_bc1,
            )
        })
    } else {
        None
    };

    let rgba = if target_width == source_width && target_height == source_height {
        if width == target_width && height == target_height {
            source.into_vec()
        } else {
            let packed = pack_edge_replicated_rgba(
                source_ref.as_raw(),
                target_width,
                target_height,
                width,
                height,
            );
            drop(source);
            packed
        }
    } else {
        let fitted = if should_use_box_downsample_rgba(
            source_width,
            source_height,
            target_width,
            target_height,
        ) {
            box_downsample_rgba(
                source_ref.as_raw(),
                source_width,
                source_height,
                target_width,
                target_height,
            )
        } else {
            resize_rgba_linear(
                source_ref.as_raw(),
                source_width,
                source_height,
                target_width,
                target_height,
            )
        };
        drop(source);
        if width == target_width && height == target_height {
            fitted
        } else {
            pack_edge_replicated_rgba(&fitted, target_width, target_height, width, height)
        }
    };

    let alpha = match source_alpha {
        Some(SurfaceAlpha::Opaque) => SurfaceAlpha::Opaque,
        Some(SurfaceAlpha::Mixed)
            if target_width == source_width
                && target_height == source_height
                && width == target_width
                && height == target_height =>
        {
            SurfaceAlpha::Mixed
        }
        _ => classify_surface_alpha(&rgba),
    };
    let capture_spec =
        (can_capture_mid_mip || can_capture_base_mip).then_some(HeroMipCaptureSpec {
            mid_min_w,
            mid_min_h,
            want_mid: can_capture_mid_mip,
            base_min_w: BASE_TILE_SIDE,
            base_min_h: BASE_TILE_SIDE,
            want_base: can_capture_base_mip,
        });

    let texels = u64::from(width) * u64::from(height);
    let encode_start = Instant::now();
    let (pixels, mip_level_count, captures) =
        encode_rgba_mip_chain_capturing(rgba, width, height, format, alpha, capture_spec.as_ref());
    let encode_nanos = encode_start.elapsed().as_nanos() as u64;
    let mut encode_tally = SurfaceEncodeTally::default();
    match alpha {
        SurfaceAlpha::Opaque => {
            encode_tally.opaque_surfaces += 1;
            encode_tally.opaque_texels += texels;
            encode_tally.opaque_encode_nanos += encode_nanos;
        }
        SurfaceAlpha::Mixed => {
            encode_tally.mixed_surfaces += 1;
            encode_tally.mixed_texels += texels;
            encode_tally.mixed_encode_nanos += encode_nanos;
        }
    }

    let base_tile = match (fallback_base_tile, base_tile_bc1) {
        (Some(tile), _) => Some(tile),
        (None, Some(use_bc1)) => {
            debug_assert!(
                captures.base.is_some(),
                "expected guaranteed Hero base mip capture"
            );
            captures.base.map(|(mip_rgba, mw, mh)| {
                encode_base_tile_from_rgba(&mip_rgba, mw, mh, source_size, use_bc1)
            })
        }
        (None, None) => None,
    };

    let captured_mid = captures
        .mid
        .map(|(mip_rgba, mw, mh)| CapturedHeroMip::Rgba8 {
            pixels: mip_rgba,
            width: mw,
            height: mh,
            source_size,
        });

    Ok((
        DecodedBillboardImage {
            side,
            surface: Some(BillboardSurface {
                x: offset_x,
                y: offset_y,
                width,
                height,
                mip_level_count,
                pixels,
                format,
            }),
            encode_tally,
            video_source_size: None,
        },
        base_tile,
        captured_mid,
    ))
}

/// Builds an [`EncodedBaseTile`] directly from an already-decoded [`DynamicImage`],
/// avoiding full-image RGBA8 expansion on `Rgb8` JPEGs/PNGs.
pub fn encode_base_tile_from_dynamic(
    source: &DynamicImage,
    use_bc1: bool,
) -> Option<EncodedBaseTile> {
    let (w, h) = (source.width(), source.height());
    if w == 0 || h == 0 {
        return None;
    }
    match source {
        DynamicImage::ImageRgb8(rgb) => Some(encode_base_tile_from_rgb(
            rgb.as_raw(),
            w,
            h,
            UVec2::new(w, h),
            use_bc1,
        )),
        DynamicImage::ImageRgba8(rgba) => Some(encode_base_tile_from_rgba(
            rgba.as_raw(),
            w,
            h,
            UVec2::new(w, h),
            use_bc1,
        )),
        other => {
            let rgba = other.to_rgba8();
            Some(encode_base_tile_from_rgba(
                rgba.as_raw(),
                w,
                h,
                UVec2::new(w, h),
                use_bc1,
            ))
        }
    }
}

/// Builds an opaque [`EncodedBaseTile`] straight from a 3-channel RGB8 buffer
/// without allocating a full-resolution RGBA8 copy.
pub fn encode_base_tile_from_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    source_size: UVec2,
    use_bc1: bool,
) -> EncodedBaseTile {
    debug_assert_eq!(rgb.len(), width as usize * height as usize * 3);
    let mip0 = resample_rgb_to_base_tile_rgba(rgb, width, height);
    encode_base_tile_mip_chain(mip0, false, source_size, use_bc1)
}

/// Builds an [`EncodedBaseTile`] directly from an already-decoded RGBA buffer
/// (stretching the image to fill the 128x128 tile so no letterbox padding is
/// encoded, while retaining `source_size` for aspect-accurate GPU quads).
pub fn encode_base_tile_from_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    source_size: UVec2,
    use_bc1: bool,
) -> EncodedBaseTile {
    debug_assert_eq!(rgba.len(), width as usize * height as usize * 4);
    let mip0 = resample_to_base_tile_rgba(rgba, width, height);
    let has_alpha = mip0
        .as_chunks::<4>()
        .0
        .iter()
        .any(|pixel| pixel[3] < BASE_TILE_ALPHA_CUTOFF);
    encode_base_tile_mip_chain(mip0, has_alpha, source_size, use_bc1)
}

fn encode_base_tile_mip_chain(
    mut mip0: Vec<u8>,
    has_alpha: bool,
    source_size: UVec2,
    use_bc1: bool,
) -> EncodedBaseTile {
    let mut mips = vec![0u8; EncodedBaseTile::expected_byte_len(use_bc1)];
    let mut mip_scratch = Vec::with_capacity((BASE_TILE_SIDE as usize / 2).pow(2) * 4);
    let mut current_side = BASE_TILE_SIDE;

    for mip in 0..BASE_TILE_MIP_LEVELS {
        let (offset, len) = base_tile_mip_byte_range(mip, use_bc1);
        let current_rgba: &[u8] = if mip == 0 { &mip0 } else { &mip_scratch };
        if use_bc1 {
            let surface = RgbaSurface {
                width: current_side,
                height: current_side,
                stride: current_side * 4,
                data: current_rgba,
            };
            let dst = &mut mips[offset..offset + len];
            bc1::compress_blocks_into(&surface, dst);
            if has_alpha {
                patch_bc1_punchthrough_alpha(current_rgba, current_side, dst);
            }
        } else {
            mips[offset..offset + len].copy_from_slice(current_rgba);
        }

        if mip + 1 < BASE_TILE_MIP_LEVELS {
            let next_side = current_side / 2;
            if mip == 0 {
                downsample_halve_rgba(&mip0, current_side, &mut mip_scratch);
            } else {
                downsample_halve_rgba(&mip_scratch, current_side, &mut mip0);
                std::mem::swap(&mut mip0, &mut mip_scratch);
            }
            current_side = next_side;
        }
    }

    // Coarsest mip (4x4 = 16 pixels) sits in `mip_scratch`; average it for the
    // instance buffer's packed color fallback.
    let avg_rgba = average_rgba_pixels(&mip_scratch);

    EncodedBaseTile {
        source_size: UVec2::new(source_size.x.max(1), source_size.y.max(1)),
        avg_rgba,
        has_alpha,
        bc1: use_bc1,
        mips,
    }
}

/// Encodes a [`DecodedImage`] (such as a video still or generated status tile)
/// into an [`EncodedBaseTile`], cropping out any transparent letterbox margin.
pub fn encode_base_tile_from_decoded(
    decoded: &DecodedImage,
    source_size: Option<UVec2>,
    use_bc1: bool,
) -> Option<EncodedBaseTile> {
    let (content, true_size) = atlas_content_geometry(decoded, source_size);
    if content.is_empty() {
        return None;
    }
    let width = content.width();
    let height = content.height();
    if content.min == UVec2::ZERO && width == decoded.side && height == decoded.side {
        return Some(encode_base_tile_from_rgba(
            &decoded.rgba,
            width,
            height,
            true_size,
            use_bc1,
        ));
    }
    let stride = decoded.side as usize * 4;
    let row_bytes = width as usize * 4;
    let mut cropped = Vec::with_capacity(row_bytes * height as usize);
    for row in content.min.y..content.max.y {
        let start = row as usize * stride + content.min.x as usize * 4;
        cropped.extend_from_slice(&decoded.rgba[start..start + row_bytes]);
    }
    Some(encode_base_tile_from_rgba(
        &cropped, width, height, true_size, use_bc1,
    ))
}

/// Encodes an [`EncodedMidTile`] directly from an unpadded opaque intermediate
/// mip captured during Hero mip-chain generation.
pub fn encode_mid_tile_from_captured_mip(mip: &CapturedHeroMip, use_bc7: bool) -> EncodedMidTile {
    match mip {
        CapturedHeroMip::Rgb8 {
            pixels,
            width,
            height,
            source_size,
        } => encode_mid_tile_from_rgb(pixels, *width, *height, *source_size, use_bc7),
        CapturedHeroMip::Rgba8 {
            pixels,
            width,
            height,
            source_size,
        } => encode_mid_tile_from_rgba(pixels, *width, *height, *source_size, use_bc7),
    }
}

/// Builds an [`EncodedMidTile`] and an optional piggybacked [`EncodedBaseTile`]
/// from an already-decoded [`DynamicImage`].
///
/// Reuses Mid's linear-light `128x128` `mip 2` for Base ONLY when both source
/// axes are `>= 512` AND the original source content is strictly opaque (zero
/// mixed alpha, preserving exact `BASE_TILE_ALPHA_CUTOFF` cutouts); otherwise
/// falls back to direct area resampling for Base.
pub fn encode_mid_and_optional_base_tile_from_dynamic(
    source: &DynamicImage,
    use_bc7: bool,
    piggyback_base_bc1: Option<bool>,
) -> (Option<EncodedMidTile>, Option<EncodedBaseTile>) {
    encode_mid_and_optional_base_tile_from_dynamic_cancellable(
        source,
        use_bc7,
        piggyback_base_bc1,
        || false,
    )
}

/// Like [`encode_mid_and_optional_base_tile_from_dynamic`], checking
/// `is_cancelled` before Mid BC7 compression and between Mid and Base encoding
/// so cancelled tasks abort promptly without wasting Base encode work.
pub fn encode_mid_and_optional_base_tile_from_dynamic_cancellable(
    source: &DynamicImage,
    use_bc7: bool,
    piggyback_base_bc1: Option<bool>,
    is_cancelled: impl Fn() -> bool,
) -> (Option<EncodedMidTile>, Option<EncodedBaseTile>) {
    let (w, h) = (source.width(), source.height());
    if w == 0 || h == 0 || is_cancelled() {
        return (None, None);
    }
    let source_size = UVec2::new(w, h);
    let allow_mip2_shortcut = w >= MID_TILE_SIDE && h >= MID_TILE_SIDE;
    match source {
        DynamicImage::ImageRgb8(rgb) => {
            let mip0 = resample_rgb_to_tile_rgba(rgb.as_raw(), w, h, MID_TILE_SIDE);
            let (mid, shortcut_base) = encode_mid_tile_mip_chain_with_base(
                mip0,
                false,
                SurfaceAlpha::Opaque,
                source_size,
                use_bc7,
                if allow_mip2_shortcut {
                    piggyback_base_bc1
                } else {
                    None
                },
                &is_cancelled,
            );
            let base = if is_cancelled() {
                None
            } else {
                shortcut_base.or_else(|| {
                    piggyback_base_bc1
                        .map(|bc1| encode_base_tile_from_rgb(rgb.as_raw(), w, h, source_size, bc1))
                })
            };
            (mid, base)
        }
        DynamicImage::ImageRgba8(rgba) => encode_mid_and_optional_base_from_rgba_slice(
            rgba.as_raw(),
            w,
            h,
            source_size,
            use_bc7,
            piggyback_base_bc1,
            true,
            &is_cancelled,
        ),
        other => {
            let rgba = other.to_rgba8();
            encode_mid_and_optional_base_from_rgba_slice(
                rgba.as_raw(),
                w,
                h,
                source_size,
                use_bc7,
                piggyback_base_bc1,
                true,
                &is_cancelled,
            )
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn encode_mid_and_optional_base_from_rgba_slice(
    rgba: &[u8],
    w: u32,
    h: u32,
    source_size: UVec2,
    use_bc7: bool,
    piggyback_base_bc1: Option<bool>,
    original_unresized_source: bool,
    is_cancelled: &dyn Fn() -> bool,
) -> (Option<EncodedMidTile>, Option<EncodedBaseTile>) {
    if is_cancelled() {
        return (None, None);
    }
    // Check opacity on the ORIGINAL unresampled source content BEFORE
    // resampling to 512^2 so a 1024x1024 source with an alpha=254 texel cannot
    // round to 255 at 512^2 and falsely take the opaque-only Mid mip 2 shortcut.
    // Pre-scaled inputs (such as FFmpeg 512px video stills) pass
    // `original_unresized_source = false` so they always take the direct Base path.
    let source_opaque = original_unresized_source
        && piggyback_base_bc1.is_some()
        && w >= MID_TILE_SIDE
        && h >= MID_TILE_SIDE
        && classify_surface_alpha(rgba) == SurfaceAlpha::Opaque;
    let mip0 = resample_to_tile_rgba(rgba, w, h, MID_TILE_SIDE);
    let surface_alpha = if source_opaque {
        SurfaceAlpha::Opaque
    } else {
        classify_surface_alpha(&mip0)
    };
    let has_alpha = surface_alpha != SurfaceAlpha::Opaque
        && mip0
            .as_chunks::<4>()
            .0
            .iter()
            .any(|pixel| pixel[3] < BASE_TILE_ALPHA_CUTOFF);
    // Strict quality guard: only reuse Mid mip 2 for Base when BOTH content
    // axes are `>= 512` AND the original source is strictly opaque (no mixed alpha).
    let allow_mip2_shortcut = source_opaque && surface_alpha == SurfaceAlpha::Opaque;
    let (mid, shortcut_base) = encode_mid_tile_mip_chain_with_base(
        mip0,
        has_alpha,
        surface_alpha,
        source_size,
        use_bc7,
        if allow_mip2_shortcut {
            piggyback_base_bc1
        } else {
            None
        },
        is_cancelled,
    );
    let base = if is_cancelled() {
        None
    } else {
        shortcut_base.or_else(|| {
            piggyback_base_bc1.map(|bc1| encode_base_tile_from_rgba(rgba, w, h, source_size, bc1))
        })
    };
    (mid, base)
}

/// Builds an [`EncodedMidTile`] (512x512 BC7 or RGBA8 with 8 linear-light mips)
/// directly from an already-decoded [`DynamicImage`], avoiding full-image RGBA8
/// expansion on `Rgb8` JPEGs/PNGs.
pub fn encode_mid_tile_from_dynamic(
    source: &DynamicImage,
    use_bc7: bool,
) -> Option<EncodedMidTile> {
    encode_mid_and_optional_base_tile_from_dynamic(source, use_bc7, None).0
}

/// Builds an opaque [`EncodedMidTile`] straight from a 3-channel RGB8 buffer
/// without allocating a full-resolution RGBA8 copy.
pub fn encode_mid_tile_from_rgb(
    rgb: &[u8],
    width: u32,
    height: u32,
    source_size: UVec2,
    use_bc7: bool,
) -> EncodedMidTile {
    debug_assert_eq!(rgb.len(), width as usize * height as usize * 3);
    let mip0 = resample_rgb_to_tile_rgba(rgb, width, height, MID_TILE_SIDE);
    encode_mid_tile_mip_chain_with_base(
        mip0,
        false,
        SurfaceAlpha::Opaque,
        source_size,
        use_bc7,
        None,
        &|| false,
    )
    .0
    .expect("uncancelled encode produces mid tile")
}

/// Builds an [`EncodedMidTile`] directly from an already-decoded RGBA buffer
/// (stretching the image to fill the 512x512 tile so no letterbox padding is
/// encoded, while retaining `source_size` for aspect-accurate GPU quads).
pub fn encode_mid_tile_from_rgba(
    rgba: &[u8],
    width: u32,
    height: u32,
    source_size: UVec2,
    use_bc7: bool,
) -> EncodedMidTile {
    debug_assert_eq!(rgba.len(), width as usize * height as usize * 4);
    let mip0 = resample_to_tile_rgba(rgba, width, height, MID_TILE_SIDE);
    let surface_alpha = classify_surface_alpha(&mip0);
    let has_alpha = surface_alpha != SurfaceAlpha::Opaque
        && mip0
            .as_chunks::<4>()
            .0
            .iter()
            .any(|pixel| pixel[3] < BASE_TILE_ALPHA_CUTOFF);
    encode_mid_tile_mip_chain_with_base(
        mip0,
        has_alpha,
        surface_alpha,
        source_size,
        use_bc7,
        None,
        &|| false,
    )
    .0
    .expect("uncancelled encode produces mid tile")
}

fn encode_mid_tile_mip_chain_with_base(
    mip0: Vec<u8>,
    has_alpha: bool,
    surface_alpha: SurfaceAlpha,
    source_size: UVec2,
    use_bc7: bool,
    shortcut_base_bc1: Option<bool>,
    is_cancelled: &dyn Fn() -> bool,
) -> (Option<EncodedMidTile>, Option<EncodedBaseTile>) {
    // Build the 8-level linear-light RGBA mip pyramid first (512 -> 4, ~1.33 MiB
    // total) so an eligible opaque Base piggyback encodes from `mip 2` (128x128)
    // without re-scanning the full source.
    let mut rgba_mips: Vec<Vec<u8>> = Vec::with_capacity(MID_TILE_MIP_LEVELS as usize);
    rgba_mips.push(mip0);
    let mut side = MID_TILE_SIDE;
    for _ in 1..MID_TILE_MIP_LEVELS {
        let mut next = Vec::with_capacity((side as usize / 2).pow(2) * 4);
        downsample_halve_rgba(rgba_mips.last().unwrap(), side, &mut next);
        rgba_mips.push(next);
        side /= 2;
    }

    if is_cancelled() {
        return (None, None);
    }

    let mut mips = vec![0u8; EncodedMidTile::expected_byte_len(use_bc7)];
    let bc7_settings = match surface_alpha {
        SurfaceAlpha::Opaque => bc7::opaque_ultra_fast_settings(),
        SurfaceAlpha::Mixed => bc7::alpha_ultra_fast_settings(),
    };
    for mip in 0..MID_TILE_MIP_LEVELS {
        if is_cancelled() {
            return (None, None);
        }
        let current_side = mid_tile_mip_side(mip);
        let (offset, len) = mid_tile_mip_byte_range(mip, use_bc7);
        let current_rgba = &rgba_mips[mip as usize];
        if use_bc7 {
            let surface = RgbaSurface {
                width: current_side,
                height: current_side,
                stride: current_side * 4,
                data: current_rgba,
            };
            let dst = &mut mips[offset..offset + len];
            bc7::compress_blocks_into(&bc7_settings, &surface, dst);
        } else {
            mips[offset..offset + len].copy_from_slice(current_rgba);
        }
    }

    let avg_rgba = average_rgba_pixels(rgba_mips.last().unwrap());
    let mid_tile = EncodedMidTile {
        source_size: UVec2::new(source_size.x.max(1), source_size.y.max(1)),
        avg_rgba,
        has_alpha,
        bc7: use_bc7,
        mips,
    };

    if is_cancelled() {
        return (Some(mid_tile), None);
    }

    let base_tile = shortcut_base_bc1.map(|use_bc1| {
        debug_assert_eq!(surface_alpha, SurfaceAlpha::Opaque);
        debug_assert_eq!(
            rgba_mips[2].len(),
            BASE_TILE_SIDE as usize * BASE_TILE_SIDE as usize * 4
        );
        // Recompute Base's own 6-mip chain and `avg_rgba` directly from Mid `mip 2`.
        encode_base_tile_mip_chain(rgba_mips[2].clone(), false, source_size, use_bc1)
    });

    (Some(mid_tile), base_tile)
}

/// Encodes a [`DecodedImage`] (such as a video still) into an [`EncodedMidTile`]
/// and an optional piggybacked [`EncodedBaseTile`], always cropping any
/// transparent letterbox margin at mip 0 with the exact same aspect/crop
/// contract as [`encode_base_tile_from_decoded`].
pub fn encode_mid_and_optional_base_tile_from_decoded(
    decoded: &DecodedImage,
    source_size: Option<UVec2>,
    use_bc7: bool,
    piggyback_base_bc1: Option<bool>,
) -> (Option<EncodedMidTile>, Option<EncodedBaseTile>) {
    encode_mid_and_optional_base_tile_from_decoded_cancellable(
        decoded,
        source_size,
        use_bc7,
        piggyback_base_bc1,
        || false,
    )
}

/// Like [`encode_mid_and_optional_base_tile_from_decoded`], checking
/// `is_cancelled` before Mid BC7 compression and between Mid and Base encoding.
pub fn encode_mid_and_optional_base_tile_from_decoded_cancellable(
    decoded: &DecodedImage,
    source_size: Option<UVec2>,
    use_bc7: bool,
    piggyback_base_bc1: Option<bool>,
    is_cancelled: impl Fn() -> bool,
) -> (Option<EncodedMidTile>, Option<EncodedBaseTile>) {
    if is_cancelled() {
        return (None, None);
    }
    let (content, true_size) = atlas_content_geometry(decoded, source_size);
    if content.is_empty() {
        return (None, None);
    }
    let width = content.width();
    let height = content.height();
    if content.min == UVec2::ZERO && width == decoded.side && height == decoded.side {
        // Decoded video frames may already have been pre-scaled (up or down) by
        // FFmpeg before reaching us, so original source opacity and pre-scale
        // dimensions are unknown — always use the direct Base path.
        return encode_mid_and_optional_base_from_rgba_slice(
            &decoded.rgba,
            width,
            height,
            true_size,
            use_bc7,
            piggyback_base_bc1,
            false,
            &is_cancelled,
        );
    }
    let stride = decoded.side as usize * 4;
    let row_bytes = width as usize * 4;
    let mut cropped = Vec::with_capacity(row_bytes * height as usize);
    for row in content.min.y..content.max.y {
        let start = row as usize * stride + content.min.x as usize * 4;
        cropped.extend_from_slice(&decoded.rgba[start..start + row_bytes]);
    }
    encode_mid_and_optional_base_from_rgba_slice(
        &cropped,
        width,
        height,
        true_size,
        use_bc7,
        piggyback_base_bc1,
        false,
        &is_cancelled,
    )
}

/// Encodes a [`DecodedImage`] (such as a video still) into an
/// [`EncodedMidTile`], cropping out any transparent letterbox margin with the
/// exact same aspect/crop contract as [`encode_base_tile_from_decoded`].
pub fn encode_mid_tile_from_decoded(
    decoded: &DecodedImage,
    source_size: Option<UVec2>,
    use_bc7: bool,
) -> Option<EncodedMidTile> {
    encode_mid_and_optional_base_tile_from_decoded(decoded, source_size, use_bc7, None).0
}

/// Exact IEC 61966-2-1 sRGB `u8` -> linear `u16` (`0..=65535`) lookup table.
///
/// Using linear light for all image downsampling and mip generation preserves
/// physical luminance across high-contrast detail (e.g., averaging black and
/// white yields sRGB 188 instead of 128), preventing brightness jumps between
/// Tier-0 base tiles and Hero billboards.
static SRGB_TO_LINEAR_U16: LazyLock<[u16; 256]> = LazyLock::new(|| {
    let mut lut = [0u16; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let s = i as f64 / 255.0;
        let lin = if s <= 0.04045 {
            s / 12.92
        } else {
            ((s + 0.055) / 1.055).powf(2.4)
        };
        *slot = (lin * 65_535.0).round().clamp(0.0, 65_535.0) as u16;
    }
    lut
});

/// Exact IEC 61966-2-1 linear `u14` (`0..=16384`, 16 KiB L1-resident) -> sRGB
/// `u8` lookup table. Round-trips every `0..=255` value from
/// [`SRGB_TO_LINEAR_U16`] bit-exactly.
static LINEAR_U14_TO_SRGB: LazyLock<[u8; 16_385]> = LazyLock::new(|| {
    let mut lut = [0u8; 16_385];
    for (i, slot) in lut.iter_mut().enumerate() {
        let lin = i as f64 / 16_384.0;
        let s = if lin <= 0.003_130_8 {
            lin * 12.92
        } else {
            1.055 * lin.powf(1.0 / 2.4) - 0.055
        };
        *slot = (s * 255.0).round().clamp(0.0, 255.0) as u8;
    }
    lut
});

#[inline]
fn linear_u16_to_srgb(lin_u16: u64, lin_to_srgb: &[u8; 16_385]) -> u8 {
    let idx = ((lin_u16.min(65_535) + 2) >> 2) as usize;
    lin_to_srgb[idx]
}

#[derive(Clone, Copy)]
struct AreaAxisSpan {
    s0: usize,
    s1: usize,
    w_first: u64,
    w_mid: u64,
    w_last: u64,
}

fn gcd_usize(mut a: usize, mut b: usize) -> usize {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a.max(1)
}

/// Builds exact integer area-coverage spans for `src_len >= dst_len > 0`.
/// Each destination pixel `d` covers `[d * src_r, (d + 1) * src_r)` while
/// source pixel `s` covers `[s * dst_r, (s + 1) * dst_r)` (reduced by `gcd`),
/// so odd ratios such as `5 -> 2` receive exact fractional overlap weights
/// (`[2, 2, 1]` and `[1, 2, 2]`) rather than biased integer bins.
fn build_area_axis_spans(src_len: usize, dst_len: usize) -> Vec<AreaAxisSpan> {
    let g = gcd_usize(src_len, dst_len);
    let src_r = src_len / g;
    let dst_r = dst_len / g;
    let mut spans = Vec::with_capacity(dst_len);
    for d in 0..dst_len {
        let out_start = d * src_r;
        let out_end = (d + 1) * src_r;
        let s0 = out_start / dst_r;
        let s1 = out_end.div_ceil(dst_r).min(src_len).max(s0 + 1);
        let w_first = (out_end.min((s0 + 1) * dst_r) - out_start.max(s0 * dst_r)) as u64;
        let last = s1 - 1;
        let w_last = (out_end.min((last + 1) * dst_r) - out_start.max(last * dst_r)) as u64;
        spans.push(AreaAxisSpan {
            s0,
            s1,
            w_first,
            w_mid: dst_r as u64,
            w_last,
        });
    }
    spans
}

#[inline]
fn axis_span_weight(span: AreaAxisSpan, s: usize) -> u64 {
    if s == span.s0 {
        span.w_first
    } else if s + 1 == span.s1 {
        span.w_last
    } else {
        span.w_mid
    }
}

/// Branchless `u64` interior X-span accumulation for 3-channel RGB8 inputs.
/// Splits `[s0, s1)` into `first * w_first` + unweighted `u64` interior sum
/// multiplied once by `w_mid` + `last * w_last`, staying bit-exact and
/// overflow-free for all dimensions.
#[inline(always)]
fn accumulate_area_span_rgb(
    row: &[u8],
    xs: AreaAxisSpan,
    srgb_to_lin: &[u16; 256],
) -> (u64, u64, u64, u64) {
    let b0 = xs.s0 * 3;
    let mut r = u64::from(srgb_to_lin[row[b0] as usize]) * xs.w_first;
    let mut g = u64::from(srgb_to_lin[row[b0 + 1] as usize]) * xs.w_first;
    let mut b = u64::from(srgb_to_lin[row[b0 + 2] as usize]) * xs.w_first;
    let mut wx_sum = xs.w_first;
    if xs.s0 + 1 < xs.s1 {
        let last = xs.s1 - 1;
        let mid_start = xs.s0 + 1;
        if mid_start < last {
            let mut ir = 0u64;
            let mut ig = 0u64;
            let mut ib = 0u64;
            for sx in mid_start..last {
                let p = sx * 3;
                ir += u64::from(srgb_to_lin[row[p] as usize]);
                ig += u64::from(srgb_to_lin[row[p + 1] as usize]);
                ib += u64::from(srgb_to_lin[row[p + 2] as usize]);
            }
            r += ir * xs.w_mid;
            g += ig * xs.w_mid;
            b += ib * xs.w_mid;
            wx_sum += ((last - mid_start) as u64) * xs.w_mid;
        }
        let bl = last * 3;
        r += u64::from(srgb_to_lin[row[bl] as usize]) * xs.w_last;
        g += u64::from(srgb_to_lin[row[bl + 1] as usize]) * xs.w_last;
        b += u64::from(srgb_to_lin[row[bl + 2] as usize]) * xs.w_last;
        wx_sum += xs.w_last;
    }
    (r, g, b, wx_sum)
}

/// Branchless `u64` interior X-span accumulation for RGBA8 opaque fast path.
#[inline(always)]
fn accumulate_area_span_rgba_opaque(
    row: &[u8],
    xs: AreaAxisSpan,
    srgb_to_lin: &[u16; 256],
) -> (u64, u64, u64, u64, u8) {
    let b0 = xs.s0 * 4;
    let mut r = u64::from(srgb_to_lin[row[b0] as usize]) * xs.w_first;
    let mut g = u64::from(srgb_to_lin[row[b0 + 1] as usize]) * xs.w_first;
    let mut b = u64::from(srgb_to_lin[row[b0 + 2] as usize]) * xs.w_first;
    let mut alpha_and = row[b0 + 3];
    let mut wx_sum = xs.w_first;
    if xs.s0 + 1 < xs.s1 {
        let last = xs.s1 - 1;
        let mid_start = xs.s0 + 1;
        if mid_start < last {
            let mut ir = 0u64;
            let mut ig = 0u64;
            let mut ib = 0u64;
            for sx in mid_start..last {
                let p = sx * 4;
                ir += u64::from(srgb_to_lin[row[p] as usize]);
                ig += u64::from(srgb_to_lin[row[p + 1] as usize]);
                ib += u64::from(srgb_to_lin[row[p + 2] as usize]);
                alpha_and &= row[p + 3];
            }
            r += ir * xs.w_mid;
            g += ig * xs.w_mid;
            b += ib * xs.w_mid;
            wx_sum += ((last - mid_start) as u64) * xs.w_mid;
        }
        let bl = last * 4;
        r += u64::from(srgb_to_lin[row[bl] as usize]) * xs.w_last;
        g += u64::from(srgb_to_lin[row[bl + 1] as usize]) * xs.w_last;
        b += u64::from(srgb_to_lin[row[bl + 2] as usize]) * xs.w_last;
        alpha_and &= row[bl + 3];
        wx_sum += xs.w_last;
    }
    (r, g, b, wx_sum, alpha_and)
}

/// Branchless `u64` interior X-span accumulation for alpha-weighted RGBA8 strips.
#[inline(always)]
fn accumulate_area_span_rgba_alpha(
    row: &[u8],
    xs: AreaAxisSpan,
    srgb_to_lin: &[u16; 256],
) -> (u64, u64, u64, u64, u64) {
    let b0 = xs.s0 * 4;
    let aw0 = u64::from(row[b0 + 3]) * xs.w_first;
    let mut r = u64::from(srgb_to_lin[row[b0] as usize]) * aw0;
    let mut g = u64::from(srgb_to_lin[row[b0 + 1] as usize]) * aw0;
    let mut b = u64::from(srgb_to_lin[row[b0 + 2] as usize]) * aw0;
    let mut a_sum = aw0;
    let mut wx_sum = xs.w_first;
    if xs.s0 + 1 < xs.s1 {
        let last = xs.s1 - 1;
        let mid_start = xs.s0 + 1;
        if mid_start < last {
            let mut ir = 0u64;
            let mut ig = 0u64;
            let mut ib = 0u64;
            let mut ia = 0u64;
            for sx in mid_start..last {
                let p = sx * 4;
                let a = u64::from(row[p + 3]);
                ir += u64::from(srgb_to_lin[row[p] as usize]) * a;
                ig += u64::from(srgb_to_lin[row[p + 1] as usize]) * a;
                ib += u64::from(srgb_to_lin[row[p + 2] as usize]) * a;
                ia += a;
            }
            r += ir * xs.w_mid;
            g += ig * xs.w_mid;
            b += ib * xs.w_mid;
            a_sum += ia * xs.w_mid;
            wx_sum += ((last - mid_start) as u64) * xs.w_mid;
        }
        let bl = last * 4;
        let awl = u64::from(row[bl + 3]) * xs.w_last;
        r += u64::from(srgb_to_lin[row[bl] as usize]) * awl;
        g += u64::from(srgb_to_lin[row[bl + 1] as usize]) * awl;
        b += u64::from(srgb_to_lin[row[bl + 2] as usize]) * awl;
        a_sum += awl;
        wx_sum += xs.w_last;
    }
    (r, g, b, a_sum, wx_sum)
}

/// Streaming L1-cache-friendly linear-light area-box downsampler for
/// `src_w >= dst_w` and `src_h >= dst_h`. Uses exact rational fractional-area
/// coverage weights and overflow-free `u64` linear accumulators on opaque
/// strips, falling back per-strip to alpha-weighted linear RGB averaging
/// whenever any pixel has `alpha < 255` so cutout edges never pick up dark
/// fringes.
fn box_downsample_rgba(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let srgb_to_lin = &*SRGB_TO_LINEAR_U16;
    let lin_to_srgb = &*LINEAR_U14_TO_SRGB;
    let src_w = src_w as usize;
    let src_h = src_h as usize;
    let dst_w = dst_w as usize;
    let dst_h = dst_h as usize;
    let x_spans = build_area_axis_spans(src_w, dst_w);
    let y_spans = build_area_axis_spans(src_h, dst_h);
    let mut fast_accum = vec![[0u64; 4]; dst_w];
    let mut alpha_accum = Vec::new();
    let mut dst = vec![0u8; dst_w * dst_h * 4];
    let src_stride = src_w * 4;

    for (dy, &ys) in y_spans.iter().enumerate() {
        let dst_row = &mut dst[dy * dst_w * 4..(dy + 1) * dst_w * 4];

        fast_accum.fill([0; 4]);
        let mut alpha_and = 255u8;
        for sy in ys.s0..ys.s1 {
            let wy = axis_span_weight(ys, sy);
            let row = &src[sy * src_stride..(sy + 1) * src_stride];
            for (dx, &xs) in x_spans.iter().enumerate() {
                let (r, g, b, wx_sum, span_alpha_and) =
                    accumulate_area_span_rgba_opaque(row, xs, srgb_to_lin);
                alpha_and &= span_alpha_and;
                let acc = &mut fast_accum[dx];
                acc[0] += r * wy;
                acc[1] += g * wy;
                acc[2] += b * wy;
                acc[3] += wx_sum * wy;
            }
        }
        if alpha_and == 255 {
            for (dx, acc) in fast_accum.iter().enumerate() {
                let total_w = acc[3].max(1);
                let half = total_w / 2;
                let base = dx * 4;
                dst_row[base] = linear_u16_to_srgb((acc[0] + half) / total_w, lin_to_srgb);
                dst_row[base + 1] = linear_u16_to_srgb((acc[1] + half) / total_w, lin_to_srgb);
                dst_row[base + 2] = linear_u16_to_srgb((acc[2] + half) / total_w, lin_to_srgb);
                dst_row[base + 3] = 255;
            }
            continue;
        }

        if alpha_accum.len() != dst_w {
            alpha_accum.resize(dst_w, [0u64; 5]);
        }
        alpha_accum.fill([0; 5]);
        for sy in ys.s0..ys.s1 {
            let wy = axis_span_weight(ys, sy);
            let row = &src[sy * src_stride..(sy + 1) * src_stride];
            for (dx, &xs) in x_spans.iter().enumerate() {
                let (r, g, b, a_sum, wx_sum) =
                    accumulate_area_span_rgba_alpha(row, xs, srgb_to_lin);
                let acc = &mut alpha_accum[dx];
                acc[0] += r * wy;
                acc[1] += g * wy;
                acc[2] += b * wy;
                acc[3] += a_sum * wy;
                acc[4] += wx_sum * wy;
            }
        }
        for (dx, acc) in alpha_accum.iter().enumerate() {
            let total_w = acc[4].max(1);
            let alpha_sum = acc[3];
            let alpha = ((alpha_sum + total_w / 2) / total_w).min(255) as u8;
            let (r, g, b) = if alpha_sum > 0 {
                let half = alpha_sum / 2;
                (
                    linear_u16_to_srgb((acc[0] + half) / alpha_sum, lin_to_srgb),
                    linear_u16_to_srgb((acc[1] + half) / alpha_sum, lin_to_srgb),
                    linear_u16_to_srgb((acc[2] + half) / alpha_sum, lin_to_srgb),
                )
            } else {
                (0, 0, 0)
            };
            let base = dx * 4;
            dst_row[base] = r;
            dst_row[base + 1] = g;
            dst_row[base + 2] = b;
            dst_row[base + 3] = alpha;
        }
    }
    dst
}

/// Linear-light area-box downsampler for opaque 3-channel RGB8 inputs -> RGB8
/// output using exact rational fractional-area weights (bit-identical to
/// [`box_downsample_rgba`] on opaque inputs).
fn box_downsample_rgb(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let srgb_to_lin = &*SRGB_TO_LINEAR_U16;
    let lin_to_srgb = &*LINEAR_U14_TO_SRGB;
    let src_w = src_w as usize;
    let src_h = src_h as usize;
    let dst_w = dst_w as usize;
    let dst_h = dst_h as usize;
    let x_spans = build_area_axis_spans(src_w, dst_w);
    let y_spans = build_area_axis_spans(src_h, dst_h);
    let mut accum = vec![[0u64; 4]; dst_w];
    let mut dst = vec![0u8; dst_w * dst_h * 3];
    let src_stride = src_w * 3;
    for (dy, &ys) in y_spans.iter().enumerate() {
        accum.fill([0; 4]);
        for sy in ys.s0..ys.s1 {
            let wy = axis_span_weight(ys, sy);
            let row = &src[sy * src_stride..(sy + 1) * src_stride];
            for (dx, &xs) in x_spans.iter().enumerate() {
                let (r, g, b, wx_sum) = accumulate_area_span_rgb(row, xs, srgb_to_lin);
                let acc = &mut accum[dx];
                acc[0] += r * wy;
                acc[1] += g * wy;
                acc[2] += b * wy;
                acc[3] += wx_sum * wy;
            }
        }
        let dst_row = &mut dst[dy * dst_w * 3..(dy + 1) * dst_w * 3];
        for (dx, acc) in accum.iter().enumerate() {
            let total_w = acc[3].max(1);
            let half = total_w / 2;
            let base = dx * 3;
            dst_row[base] = linear_u16_to_srgb((acc[0] + half) / total_w, lin_to_srgb);
            dst_row[base + 1] = linear_u16_to_srgb((acc[1] + half) / total_w, lin_to_srgb);
            dst_row[base + 2] = linear_u16_to_srgb((acc[2] + half) / total_w, lin_to_srgb);
        }
    }
    dst
}

/// Linear-light mip step for arbitrary RGBA8 dimensions writing directly into
/// `dst` (uses the fast 2x2 halving loop when exact 2x, else linear area-box
/// downsampling so odd mip dimensions never drop their trailing row or column).
fn downsample_mip_rgba_into(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst: &mut [u8],
    dst_w: u32,
    dst_h: u32,
) {
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    debug_assert_eq!(dst.len(), dw * dh * 4);
    if src_w == dst_w * 2 && src_h == dst_h * 2 {
        let srgb_to_lin = &*SRGB_TO_LINEAR_U16;
        let lin_to_srgb = &*LINEAR_U14_TO_SRGB;
        let sw = src_w as usize;
        let src_stride = sw * 4;
        for y in 0..dh {
            let row0 = &src[(y * 2) * src_stride..(y * 2 + 1) * src_stride];
            let row1 = &src[(y * 2 + 1) * src_stride..(y * 2 + 2) * src_stride];
            let dst_row = &mut dst[y * dw * 4..(y + 1) * dw * 4];
            for x in 0..dw {
                let i0 = x * 8;
                let i1 = i0 + 4;
                let a00 = row0[i0 + 3];
                let a10 = row0[i1 + 3];
                let a01 = row1[i0 + 3];
                let a11 = row1[i1 + 3];
                let out = x * 4;
                if (a00 & a10 & a01 & a11) == 255 {
                    for c in 0..3 {
                        let sum = u64::from(srgb_to_lin[row0[i0 + c] as usize])
                            + u64::from(srgb_to_lin[row0[i1 + c] as usize])
                            + u64::from(srgb_to_lin[row1[i0 + c] as usize])
                            + u64::from(srgb_to_lin[row1[i1 + c] as usize]);
                        dst_row[out + c] = linear_u16_to_srgb((sum + 2) / 4, lin_to_srgb);
                    }
                    dst_row[out + 3] = 255;
                } else {
                    let a00 = u64::from(a00);
                    let a10 = u64::from(a10);
                    let a01 = u64::from(a01);
                    let a11 = u64::from(a11);
                    let a_sum = a00 + a10 + a01 + a11;
                    let alpha = ((a_sum + 2) / 4) as u8;
                    if a_sum > 0 {
                        let half = a_sum / 2;
                        for c in 0..3 {
                            let sum = u64::from(srgb_to_lin[row0[i0 + c] as usize]) * a00
                                + u64::from(srgb_to_lin[row0[i1 + c] as usize]) * a10
                                + u64::from(srgb_to_lin[row1[i0 + c] as usize]) * a01
                                + u64::from(srgb_to_lin[row1[i1 + c] as usize]) * a11;
                            dst_row[out + c] =
                                linear_u16_to_srgb((sum + half) / a_sum, lin_to_srgb);
                        }
                    } else {
                        dst_row[out..out + 3].fill(0);
                    }
                    dst_row[out + 3] = alpha;
                }
            }
        }
        return;
    }
    let fallback = box_downsample_rgba(src, src_w, src_h, dst_w, dst_h);
    dst.copy_from_slice(&fallback);
}

fn downsample_mip_rgba(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let mut dst = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
    downsample_mip_rgba_into(src, src_w, src_h, &mut dst, dst_w, dst_h);
    dst
}

/// Linear-light mip step for arbitrary opaque RGB8 dimensions (bit-identical to
/// [`downsample_mip_rgba`] on opaque inputs).
fn downsample_mip_rgb(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    if src_w == dst_w * 2 && src_h == dst_h * 2 {
        let srgb_to_lin = &*SRGB_TO_LINEAR_U16;
        let lin_to_srgb = &*LINEAR_U14_TO_SRGB;
        let sw = src_w as usize;
        let dw = dst_w as usize;
        let dh = dst_h as usize;
        let src_stride = sw * 3;
        let mut dst = vec![0u8; dw * dh * 3];
        for y in 0..dh {
            let row0 = &src[(y * 2) * src_stride..(y * 2 + 1) * src_stride];
            let row1 = &src[(y * 2 + 1) * src_stride..(y * 2 + 2) * src_stride];
            let dst_row = &mut dst[y * dw * 3..(y + 1) * dw * 3];
            for x in 0..dw {
                let i0 = x * 6;
                let i1 = i0 + 3;
                let out = x * 3;
                for c in 0..3 {
                    let sum = u64::from(srgb_to_lin[row0[i0 + c] as usize])
                        + u64::from(srgb_to_lin[row0[i1 + c] as usize])
                        + u64::from(srgb_to_lin[row1[i0 + c] as usize])
                        + u64::from(srgb_to_lin[row1[i1 + c] as usize]);
                    dst_row[out + c] = linear_u16_to_srgb((sum + 2) / 4, lin_to_srgb);
                }
            }
        }
        return dst;
    }
    box_downsample_rgb(src, src_w, src_h, dst_w, dst_h)
}

/// Linear-light mip-0 -> mip-1 step reading an RGB8 buffer whose logical extent
/// (`aligned_w` x `aligned_h`, both multiples of 4) edge-replicates past
/// `src_w` x `src_h`. Bit-identical to edge-replicating to RGBA8 then calling
/// [`downsample_mip_rgba`].
fn downsample_mip_rgb_from_clamped(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    aligned_w: u32,
    aligned_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    if aligned_w == src_w && aligned_h == src_h {
        return downsample_mip_rgb(src, src_w, src_h, dst_w, dst_h);
    }
    debug_assert_eq!(aligned_w, dst_w * 2);
    debug_assert_eq!(aligned_h, dst_h * 2);
    let srgb_to_lin = &*SRGB_TO_LINEAR_U16;
    let lin_to_srgb = &*LINEAR_U14_TO_SRGB;
    let max_x = (src_w as usize).saturating_sub(1);
    let max_y = (src_h as usize).saturating_sub(1);
    let src_stride = src_w as usize * 3;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let mut dst = vec![0u8; dw * dh * 3];
    for y in 0..dh {
        let sy0 = (y * 2).min(max_y);
        let sy1 = (y * 2 + 1).min(max_y);
        let row0 = &src[sy0 * src_stride..(sy0 + 1) * src_stride];
        let row1 = &src[sy1 * src_stride..(sy1 + 1) * src_stride];
        let dst_row = &mut dst[y * dw * 3..(y + 1) * dw * 3];
        for x in 0..dw {
            let sx0 = (x * 2).min(max_x) * 3;
            let sx1 = (x * 2 + 1).min(max_x) * 3;
            let out = x * 3;
            for c in 0..3 {
                let sum = u64::from(srgb_to_lin[row0[sx0 + c] as usize])
                    + u64::from(srgb_to_lin[row0[sx1 + c] as usize])
                    + u64::from(srgb_to_lin[row1[sx0 + c] as usize])
                    + u64::from(srgb_to_lin[row1[sx1 + c] as usize]);
                dst_row[out + c] = linear_u16_to_srgb((sum + 2) / 4, lin_to_srgb);
            }
        }
    }
    dst
}

struct TriangleAxisWeights {
    starts: Vec<usize>,
    lens: Vec<usize>,
    weights: Vec<f32>,
}

fn build_triangle_axis_weights(src_len: usize, dst_len: usize) -> TriangleAxisWeights {
    let ratio = src_len as f32 / dst_len as f32;
    let filter_scale = ratio.max(1.0);
    let support = filter_scale;
    let max_idx = src_len.saturating_sub(1);
    let mut starts = Vec::with_capacity(dst_len);
    let mut lens = Vec::with_capacity(dst_len);
    let mut weights = Vec::with_capacity(dst_len * (support.ceil() as usize * 2 + 2));

    for d in 0..dst_len {
        let center = (d as f32 + 0.5) * ratio - 0.5;
        let left = (center - support).ceil().max(0.0) as usize;
        let right = (center + support).floor().min(max_idx as f32) as usize;
        let w_start = weights.len();
        if left > right {
            let nearest = center.round().clamp(0.0, max_idx as f32) as usize;
            starts.push(nearest);
            lens.push(1);
            weights.push(1.0);
            continue;
        }
        let mut sum = 0.0f32;
        for s in left..=right {
            let t = ((s as f32 - center) / filter_scale).abs();
            let w = (1.0 - t).max(0.0);
            weights.push(w);
            sum += w;
        }
        if sum > 0.0 {
            let inv = 1.0 / sum;
            for w in &mut weights[w_start..] {
                *w *= inv;
            }
        } else {
            weights.truncate(w_start);
            let nearest = center.round().clamp(0.0, max_idx as f32) as usize;
            starts.push(nearest);
            lens.push(1);
            weights.push(1.0);
            continue;
        }
        starts.push(left);
        lens.push(right - left + 1);
    }

    TriangleAxisWeights {
        starts,
        lens,
        weights,
    }
}

/// Separable linear-light triangle resizer for opaque RGB8 images (used for
/// capped Hero downscaling when the shrink factor is below 2x).
fn resize_rgb_linear(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let srgb_to_lin = &*SRGB_TO_LINEAR_U16;
    let lin_to_srgb = &*LINEAR_U14_TO_SRGB;
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let xw = build_triangle_axis_weights(sw, dw);
    let yw = build_triangle_axis_weights(sh, dh);

    let mut horiz = vec![[0.0f32; 3]; dw * sh];
    let src_stride = sw * 3;
    for y in 0..sh {
        let src_row = &src[y * src_stride..(y + 1) * src_stride];
        let dst_row = &mut horiz[y * dw..(y + 1) * dw];
        let mut w_off = 0usize;
        for (dx, dst_px) in dst_row.iter_mut().enumerate() {
            let start = xw.starts[dx];
            let len = xw.lens[dx];
            let ws = &xw.weights[w_off..w_off + len];
            w_off += len;
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for (k, &w) in ws.iter().enumerate() {
                let p = (start + k) * 3;
                r += f32::from(srgb_to_lin[src_row[p] as usize]) * w;
                g += f32::from(srgb_to_lin[src_row[p + 1] as usize]) * w;
                b += f32::from(srgb_to_lin[src_row[p + 2] as usize]) * w;
            }
            *dst_px = [r, g, b];
        }
    }

    let mut dst = vec![0u8; dw * dh * 3];
    let mut w_off = 0usize;
    for dy in 0..dh {
        let start = yw.starts[dy];
        let len = yw.lens[dy];
        let ws = &yw.weights[w_off..w_off + len];
        w_off += len;
        let dst_row = &mut dst[dy * dw * 3..(dy + 1) * dw * 3];
        for dx in 0..dw {
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for (k, &w) in ws.iter().enumerate() {
                let px = horiz[(start + k) * dw + dx];
                r += px[0] * w;
                g += px[1] * w;
                b += px[2] * w;
            }
            let out = dx * 3;
            dst_row[out] = linear_u16_to_srgb(r.round().clamp(0.0, 65_535.0) as u64, lin_to_srgb);
            dst_row[out + 1] =
                linear_u16_to_srgb(g.round().clamp(0.0, 65_535.0) as u64, lin_to_srgb);
            dst_row[out + 2] =
                linear_u16_to_srgb(b.round().clamp(0.0, 65_535.0) as u64, lin_to_srgb);
        }
    }
    dst
}

/// Separable linear-light triangle resizer for RGBA8 images (alpha-weighted in
/// linear light; bit-identical to [`resize_rgb_linear`] on opaque images).
fn resize_rgba_linear(src: &[u8], src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> Vec<u8> {
    let srgb_to_lin = &*SRGB_TO_LINEAR_U16;
    let lin_to_srgb = &*LINEAR_U14_TO_SRGB;
    let sw = src_w as usize;
    let sh = src_h as usize;
    let dw = dst_w as usize;
    let dh = dst_h as usize;
    let xw = build_triangle_axis_weights(sw, dw);
    let yw = build_triangle_axis_weights(sh, dh);
    let is_opaque = classify_surface_alpha(src) == SurfaceAlpha::Opaque;

    if is_opaque {
        let mut horiz = vec![[0.0f32; 3]; dw * sh];
        let src_stride = sw * 4;
        for y in 0..sh {
            let src_row = &src[y * src_stride..(y + 1) * src_stride];
            let dst_row = &mut horiz[y * dw..(y + 1) * dw];
            let mut w_off = 0usize;
            for (dx, dst_px) in dst_row.iter_mut().enumerate() {
                let start = xw.starts[dx];
                let len = xw.lens[dx];
                let ws = &xw.weights[w_off..w_off + len];
                w_off += len;
                let mut r = 0.0f32;
                let mut g = 0.0f32;
                let mut b = 0.0f32;
                for (k, &w) in ws.iter().enumerate() {
                    let p = (start + k) * 4;
                    r += f32::from(srgb_to_lin[src_row[p] as usize]) * w;
                    g += f32::from(srgb_to_lin[src_row[p + 1] as usize]) * w;
                    b += f32::from(srgb_to_lin[src_row[p + 2] as usize]) * w;
                }
                *dst_px = [r, g, b];
            }
        }
        let mut dst = vec![0u8; dw * dh * 4];
        let mut w_off = 0usize;
        for dy in 0..dh {
            let start = yw.starts[dy];
            let len = yw.lens[dy];
            let ws = &yw.weights[w_off..w_off + len];
            w_off += len;
            let dst_row = &mut dst[dy * dw * 4..(dy + 1) * dw * 4];
            for dx in 0..dw {
                let mut r = 0.0f32;
                let mut g = 0.0f32;
                let mut b = 0.0f32;
                for (k, &w) in ws.iter().enumerate() {
                    let px = horiz[(start + k) * dw + dx];
                    r += px[0] * w;
                    g += px[1] * w;
                    b += px[2] * w;
                }
                let out = dx * 4;
                dst_row[out] =
                    linear_u16_to_srgb(r.round().clamp(0.0, 65_535.0) as u64, lin_to_srgb);
                dst_row[out + 1] =
                    linear_u16_to_srgb(g.round().clamp(0.0, 65_535.0) as u64, lin_to_srgb);
                dst_row[out + 2] =
                    linear_u16_to_srgb(b.round().clamp(0.0, 65_535.0) as u64, lin_to_srgb);
                dst_row[out + 3] = 255;
            }
        }
        return dst;
    }

    let mut horiz = vec![[0.0f32; 4]; dw * sh];
    let src_stride = sw * 4;
    for y in 0..sh {
        let src_row = &src[y * src_stride..(y + 1) * src_stride];
        let dst_row = &mut horiz[y * dw..(y + 1) * dw];
        let mut w_off = 0usize;
        for (dx, dst_px) in dst_row.iter_mut().enumerate() {
            let start = xw.starts[dx];
            let len = xw.lens[dx];
            let ws = &xw.weights[w_off..w_off + len];
            w_off += len;
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            let mut a = 0.0f32;
            for (k, &w) in ws.iter().enumerate() {
                let p = (start + k) * 4;
                let aw = f32::from(src_row[p + 3]) * w;
                r += f32::from(srgb_to_lin[src_row[p] as usize]) * aw;
                g += f32::from(srgb_to_lin[src_row[p + 1] as usize]) * aw;
                b += f32::from(srgb_to_lin[src_row[p + 2] as usize]) * aw;
                a += aw;
            }
            *dst_px = [r, g, b, a];
        }
    }

    let mut dst = vec![0u8; dw * dh * 4];
    let mut w_off = 0usize;
    for dy in 0..dh {
        let start = yw.starts[dy];
        let len = yw.lens[dy];
        let ws = &yw.weights[w_off..w_off + len];
        w_off += len;
        let dst_row = &mut dst[dy * dw * 4..(dy + 1) * dw * 4];
        for dx in 0..dw {
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            let mut a = 0.0f32;
            for (k, &w) in ws.iter().enumerate() {
                let px = horiz[(start + k) * dw + dx];
                r += px[0] * w;
                g += px[1] * w;
                b += px[2] * w;
                a += px[3] * w;
            }
            let out = dx * 4;
            let alpha = a.round().clamp(0.0, 255.0) as u8;
            if a > 0.0 {
                let inv_a = 1.0 / a;
                dst_row[out] = linear_u16_to_srgb(
                    (r * inv_a).round().clamp(0.0, 65_535.0) as u64,
                    lin_to_srgb,
                );
                dst_row[out + 1] = linear_u16_to_srgb(
                    (g * inv_a).round().clamp(0.0, 65_535.0) as u64,
                    lin_to_srgb,
                );
                dst_row[out + 2] = linear_u16_to_srgb(
                    (b * inv_a).round().clamp(0.0, 65_535.0) as u64,
                    lin_to_srgb,
                );
            } else {
                dst_row[out..out + 3].fill(0);
            }
            dst_row[out + 3] = alpha;
        }
    }
    dst
}

/// Builds per-axis linear-light resample weights: exact rational area-box
/// integration whenever `src_len >= dst_len` (eliminating aliasing/luminance
/// shift on skinny stills such as 1536x256 -> 512x512), and 2-tap linear
/// interpolation whenever `src_len < dst_len`.
fn build_axis_area_or_linear_weights(src_len: usize, dst_len: usize) -> TriangleAxisWeights {
    let mut starts = Vec::with_capacity(dst_len);
    let mut lens = Vec::with_capacity(dst_len);
    if src_len >= dst_len {
        let spans = build_area_axis_spans(src_len, dst_len);
        let mut weights = Vec::with_capacity(src_len + dst_len * 2);
        for span in spans {
            starts.push(span.s0);
            lens.push(span.s1 - span.s0);
            let mut sum = 0u64;
            for s in span.s0..span.s1 {
                sum += axis_span_weight(span, s);
            }
            let inv = 1.0 / sum.max(1) as f32;
            for s in span.s0..span.s1 {
                weights.push(axis_span_weight(span, s) as f32 * inv);
            }
        }
        return TriangleAxisWeights {
            starts,
            lens,
            weights,
        };
    }
    let max_idx = src_len.saturating_sub(1);
    let scale = src_len as f32 / dst_len as f32;
    let mut weights = Vec::with_capacity(dst_len * 2);
    for d in 0..dst_len {
        let f = (d as f32 + 0.5) * scale - 0.5;
        let i0 = (f.floor().max(0.0) as usize).min(max_idx);
        let i1 = (i0 + 1).min(max_idx);
        let t = (f - i0 as f32).clamp(0.0, 1.0);
        if i0 == i1 {
            starts.push(i0);
            lens.push(1);
            weights.push(1.0);
        } else {
            starts.push(i0);
            lens.push(2);
            weights.push(1.0 - t);
            weights.push(t);
        }
    }
    TriangleAxisWeights {
        starts,
        lens,
        weights,
    }
}

fn pack_edge_replicated_rgba(
    src: &[u8],
    target_width: u32,
    target_height: u32,
    width: u32,
    height: u32,
) -> Vec<u8> {
    let src_row_bytes = target_width as usize * 4;
    let dst_row_bytes = width as usize * 4;
    let mut rgba = vec![0u8; dst_row_bytes * height as usize];
    for y in 0..target_height as usize {
        let src_start = y * src_row_bytes;
        let dst_start = y * dst_row_bytes;
        rgba[dst_start..dst_start + src_row_bytes]
            .copy_from_slice(&src[src_start..src_start + src_row_bytes]);
        let last_pixel = [
            src[src_start + src_row_bytes - 4],
            src[src_start + src_row_bytes - 3],
            src[src_start + src_row_bytes - 2],
            src[src_start + src_row_bytes - 1],
        ];
        for x in target_width as usize..width as usize {
            let p = dst_start + x * 4;
            rgba[p..p + 4].copy_from_slice(&last_pixel);
        }
    }
    let last_row_start = (target_height as usize - 1) * dst_row_bytes;
    for y in target_height as usize..height as usize {
        let dst_start = y * dst_row_bytes;
        rgba.copy_within(last_row_start..last_row_start + dst_row_bytes, dst_start);
    }
    rgba
}

/// Linear-light area-box downsampler for opaque 3-channel RGB8 inputs ->
/// `dst_side x dst_side` RGBA8 atlas tile.
fn resample_rgb_to_base_tile_rgba(src: &[u8], src_w: u32, src_h: u32) -> Vec<u8> {
    resample_rgb_to_tile_rgba(src, src_w, src_h, BASE_TILE_SIDE)
}

fn resample_rgb_to_tile_rgba(src: &[u8], src_w: u32, src_h: u32, target_side: u32) -> Vec<u8> {
    let srgb_to_lin = &*SRGB_TO_LINEAR_U16;
    let lin_to_srgb = &*LINEAR_U14_TO_SRGB;
    let dst_side = target_side as usize;
    let sw = src_w as usize;
    let sh = src_h as usize;
    if src_w == target_side && src_h == target_side {
        let mut dst = Vec::with_capacity(dst_side * dst_side * 4);
        for px in src.as_chunks::<3>().0 {
            dst.extend_from_slice(&[px[0], px[1], px[2], 255]);
        }
        return dst;
    }
    if src_w >= target_side && src_h >= target_side {
        let x_spans = build_area_axis_spans(sw, dst_side);
        let y_spans = build_area_axis_spans(sh, dst_side);
        let mut accum = vec![[0u64; 4]; dst_side];
        let mut dst = vec![0u8; dst_side * dst_side * 4];
        let src_stride = sw * 3;
        for (dy, &ys) in y_spans.iter().enumerate() {
            accum.fill([0; 4]);
            for sy in ys.s0..ys.s1 {
                let wy = axis_span_weight(ys, sy);
                let row = &src[sy * src_stride..(sy + 1) * src_stride];
                for (dx, &xs) in x_spans.iter().enumerate() {
                    let (r, g, b, wx_sum) = accumulate_area_span_rgb(row, xs, srgb_to_lin);
                    let acc = &mut accum[dx];
                    acc[0] += r * wy;
                    acc[1] += g * wy;
                    acc[2] += b * wy;
                    acc[3] += wx_sum * wy;
                }
            }
            let dst_row = &mut dst[dy * dst_side * 4..(dy + 1) * dst_side * 4];
            for (dx, acc) in accum.iter().enumerate() {
                let total_w = acc[3].max(1);
                let half = total_w / 2;
                let base = dx * 4;
                dst_row[base] = linear_u16_to_srgb((acc[0] + half) / total_w, lin_to_srgb);
                dst_row[base + 1] = linear_u16_to_srgb((acc[1] + half) / total_w, lin_to_srgb);
                dst_row[base + 2] = linear_u16_to_srgb((acc[2] + half) / total_w, lin_to_srgb);
                dst_row[base + 3] = 255;
            }
        }
        return dst;
    }
    // Separable per-axis linear-light resample: area-box integrates any axis
    // with `src >= dst` and bilinearly upsamples only axes with `src < dst`.
    let xw = build_axis_area_or_linear_weights(sw, dst_side);
    let yw = build_axis_area_or_linear_weights(sh, dst_side);
    let mut horiz = vec![[0.0f32; 3]; dst_side * sh];
    let src_stride = sw * 3;
    for y in 0..sh {
        let src_row = &src[y * src_stride..(y + 1) * src_stride];
        let dst_row = &mut horiz[y * dst_side..(y + 1) * dst_side];
        let mut w_off = 0usize;
        for (dx, dst_px) in dst_row.iter_mut().enumerate() {
            let start = xw.starts[dx];
            let len = xw.lens[dx];
            let ws = &xw.weights[w_off..w_off + len];
            w_off += len;
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for (k, &w) in ws.iter().enumerate() {
                let p = (start + k) * 3;
                r += f32::from(srgb_to_lin[src_row[p] as usize]) * w;
                g += f32::from(srgb_to_lin[src_row[p + 1] as usize]) * w;
                b += f32::from(srgb_to_lin[src_row[p + 2] as usize]) * w;
            }
            *dst_px = [r, g, b];
        }
    }
    let mut dst = vec![0u8; dst_side * dst_side * 4];
    let mut w_off = 0usize;
    for dy in 0..dst_side {
        let start = yw.starts[dy];
        let len = yw.lens[dy];
        let ws = &yw.weights[w_off..w_off + len];
        w_off += len;
        let dst_row = &mut dst[dy * dst_side * 4..(dy + 1) * dst_side * 4];
        for dx in 0..dst_side {
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            for (k, &w) in ws.iter().enumerate() {
                let px = horiz[(start + k) * dst_side + dx];
                r += px[0] * w;
                g += px[1] * w;
                b += px[2] * w;
            }
            let out = dx * 4;
            dst_row[out] = linear_u16_to_srgb(r.round().clamp(0.0, 65_535.0) as u64, lin_to_srgb);
            dst_row[out + 1] =
                linear_u16_to_srgb(g.round().clamp(0.0, 65_535.0) as u64, lin_to_srgb);
            dst_row[out + 2] =
                linear_u16_to_srgb(b.round().clamp(0.0, 65_535.0) as u64, lin_to_srgb);
            dst_row[out + 3] = 255;
        }
    }
    dst
}

fn resample_to_base_tile_rgba(src: &[u8], src_w: u32, src_h: u32) -> Vec<u8> {
    resample_to_tile_rgba(src, src_w, src_h, BASE_TILE_SIDE)
}

fn resample_to_tile_rgba(src: &[u8], src_w: u32, src_h: u32, target_side: u32) -> Vec<u8> {
    if src_w == target_side && src_h == target_side {
        return src.to_vec();
    }
    if src_w >= target_side && src_h >= target_side {
        return box_downsample_rgba(src, src_w, src_h, target_side, target_side);
    }
    // Separable per-axis linear-light alpha-weighted resample: area-box on any
    // downsampled axis (`src >= dst`) and bilinear on any upsampled axis (`src < dst`).
    let srgb_to_lin = &*SRGB_TO_LINEAR_U16;
    let lin_to_srgb = &*LINEAR_U14_TO_SRGB;
    let dst_side = target_side as usize;
    let sw = src_w as usize;
    let sh = src_h as usize;
    let xw = build_axis_area_or_linear_weights(sw, dst_side);
    let yw = build_axis_area_or_linear_weights(sh, dst_side);
    let mut horiz = vec![[0.0f32; 4]; dst_side * sh];
    let src_stride = sw * 4;
    for y in 0..sh {
        let src_row = &src[y * src_stride..(y + 1) * src_stride];
        let dst_row = &mut horiz[y * dst_side..(y + 1) * dst_side];
        let mut w_off = 0usize;
        for (dx, dst_px) in dst_row.iter_mut().enumerate() {
            let start = xw.starts[dx];
            let len = xw.lens[dx];
            let ws = &xw.weights[w_off..w_off + len];
            w_off += len;
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            let mut a = 0.0f32;
            for (k, &w) in ws.iter().enumerate() {
                let p = (start + k) * 4;
                let aw = f32::from(src_row[p + 3]) * w;
                r += f32::from(srgb_to_lin[src_row[p] as usize]) * aw;
                g += f32::from(srgb_to_lin[src_row[p + 1] as usize]) * aw;
                b += f32::from(srgb_to_lin[src_row[p + 2] as usize]) * aw;
                a += aw;
            }
            *dst_px = [r, g, b, a];
        }
    }
    let mut dst = vec![0u8; dst_side * dst_side * 4];
    let mut w_off = 0usize;
    for dy in 0..dst_side {
        let start = yw.starts[dy];
        let len = yw.lens[dy];
        let ws = &yw.weights[w_off..w_off + len];
        w_off += len;
        let dst_row = &mut dst[dy * dst_side * 4..(dy + 1) * dst_side * 4];
        for dx in 0..dst_side {
            let mut r = 0.0f32;
            let mut g = 0.0f32;
            let mut b = 0.0f32;
            let mut a = 0.0f32;
            for (k, &w) in ws.iter().enumerate() {
                let px = horiz[(start + k) * dst_side + dx];
                r += px[0] * w;
                g += px[1] * w;
                b += px[2] * w;
                a += px[3] * w;
            }
            let out = dx * 4;
            let alpha = a.round().clamp(0.0, 255.0) as u8;
            if a > 0.0 {
                let inv_a = 1.0 / a;
                dst_row[out] = linear_u16_to_srgb(
                    (r * inv_a).round().clamp(0.0, 65_535.0) as u64,
                    lin_to_srgb,
                );
                dst_row[out + 1] = linear_u16_to_srgb(
                    (g * inv_a).round().clamp(0.0, 65_535.0) as u64,
                    lin_to_srgb,
                );
                dst_row[out + 2] = linear_u16_to_srgb(
                    (b * inv_a).round().clamp(0.0, 65_535.0) as u64,
                    lin_to_srgb,
                );
            } else {
                dst_row[out..out + 3].fill(0);
            }
            dst_row[out + 3] = alpha;
        }
    }
    dst
}

/// 2x2 linear-light box-filter mip halving (power-of-two square RGBA buffer)
/// with alpha-weighted color averaging.
fn downsample_halve_rgba(src: &[u8], src_side: u32, dst: &mut Vec<u8>) {
    let srgb_to_lin = &*SRGB_TO_LINEAR_U16;
    let lin_to_srgb = &*LINEAR_U14_TO_SRGB;
    let s = src_side as usize;
    let d = s / 2;
    dst.resize(d * d * 4, 0);
    let src_stride = s * 4;
    for y in 0..d {
        let row0 = &src[(y * 2) * src_stride..(y * 2 + 1) * src_stride];
        let row1 = &src[(y * 2 + 1) * src_stride..(y * 2 + 2) * src_stride];
        let dst_row = &mut dst[y * d * 4..(y + 1) * d * 4];
        for x in 0..d {
            let i0 = x * 8;
            let i1 = i0 + 4;
            let a00 = row0[i0 + 3];
            let a10 = row0[i1 + 3];
            let a01 = row1[i0 + 3];
            let a11 = row1[i1 + 3];
            let out = x * 4;
            if (a00 & a10 & a01 & a11) == 255 {
                for c in 0..3 {
                    let sum = u64::from(srgb_to_lin[row0[i0 + c] as usize])
                        + u64::from(srgb_to_lin[row0[i1 + c] as usize])
                        + u64::from(srgb_to_lin[row1[i0 + c] as usize])
                        + u64::from(srgb_to_lin[row1[i1 + c] as usize]);
                    dst_row[out + c] = linear_u16_to_srgb((sum + 2) / 4, lin_to_srgb);
                }
                dst_row[out + 3] = 255;
            } else {
                let a00 = u64::from(a00);
                let a10 = u64::from(a10);
                let a01 = u64::from(a01);
                let a11 = u64::from(a11);
                let a_sum = a00 + a10 + a01 + a11;
                let alpha = ((a_sum + 2) / 4) as u8;
                if a_sum > 0 {
                    let half = a_sum / 2;
                    for c in 0..3 {
                        let sum = u64::from(srgb_to_lin[row0[i0 + c] as usize]) * a00
                            + u64::from(srgb_to_lin[row0[i1 + c] as usize]) * a10
                            + u64::from(srgb_to_lin[row1[i0 + c] as usize]) * a01
                            + u64::from(srgb_to_lin[row1[i1 + c] as usize]) * a11;
                        dst_row[out + c] = linear_u16_to_srgb((sum + half) / a_sum, lin_to_srgb);
                    }
                } else {
                    dst_row[out..out + 3].fill(0);
                }
                dst_row[out + 3] = alpha;
            }
        }
    }
}

fn average_rgba_pixels(rgba: &[u8]) -> [u8; 4] {
    let pixels = rgba.as_chunks::<4>().0;
    if pixels.is_empty() {
        return [0, 0, 0, 255];
    }
    let srgb_to_lin = &*SRGB_TO_LINEAR_U16;
    let lin_to_srgb = &*LINEAR_U14_TO_SRGB;
    let mut r = 0u64;
    let mut g = 0u64;
    let mut b = 0u64;
    let mut a_sum = 0u64;
    let count = pixels.len() as u64;
    for p in pixels {
        let a = u64::from(p[3]);
        r += u64::from(srgb_to_lin[p[0] as usize]) * a;
        g += u64::from(srgb_to_lin[p[1] as usize]) * a;
        b += u64::from(srgb_to_lin[p[2] as usize]) * a;
        a_sum += a;
    }
    let avg_a = ((a_sum + count / 2) / count).min(255) as u8;
    if a_sum == 0 {
        return [0, 0, 0, 0];
    }
    let half = a_sum / 2;
    [
        linear_u16_to_srgb((r + half) / a_sum, lin_to_srgb),
        linear_u16_to_srgb((g + half) / a_sum, lin_to_srgb),
        linear_u16_to_srgb((b + half) / a_sum, lin_to_srgb),
        avg_a,
    ]
}

#[inline]
fn pack_rgb565(r: u8, g: u8, b: u8) -> u16 {
    let r5 = ((u16::from(r) * 31 + 127) / 255) & 0x1F;
    let g6 = ((u16::from(g) * 63 + 127) / 255) & 0x3F;
    let b5 = ((u16::from(b) * 31 + 127) / 255) & 0x1F;
    (r5 << 11) | (g6 << 5) | b5
}

#[inline]
fn unpack_rgb565(c: u16) -> [i32; 3] {
    let r5 = ((c >> 11) & 0x1F) as i32;
    let g6 = ((c >> 5) & 0x3F) as i32;
    let b5 = (c & 0x1F) as i32;
    [
        (r5 << 3) | (r5 >> 2),
        (g6 << 2) | (g6 >> 4),
        (b5 << 3) | (b5 >> 2),
    ]
}

/// Re-encodes only the 4x4 BC1 blocks that contain transparent texels
/// (`alpha < BASE_TILE_ALPHA_CUTOFF`) into BC1 3-color + 1-bit punch-through
/// alpha mode (`c0 <= c1`, index `3` = transparent). Fully opaque blocks retain
/// the ISPC 4-color encoding untouched.
fn patch_bc1_punchthrough_alpha(rgba: &[u8], side: u32, blocks: &mut [u8]) {
    let blocks_per_row = (side / 4) as usize;
    let stride = side as usize * 4;
    for by in 0..blocks_per_row {
        for bx in 0..blocks_per_row {
            let mut has_transparent = false;
            let mut opaque_count = 0u32;
            let mut min_rgb = [255u8; 3];
            let mut max_rgb = [0u8; 3];
            let mut texels = [[0u8; 4]; 16];

            for py in 0..4usize {
                let row = (by * 4 + py) * stride + bx * 16;
                for px in 0..4usize {
                    let p = [
                        rgba[row + px * 4],
                        rgba[row + px * 4 + 1],
                        rgba[row + px * 4 + 2],
                        rgba[row + px * 4 + 3],
                    ];
                    texels[py * 4 + px] = p;
                    if p[3] < BASE_TILE_ALPHA_CUTOFF {
                        has_transparent = true;
                    } else {
                        opaque_count += 1;
                        for c in 0..3 {
                            min_rgb[c] = min_rgb[c].min(p[c]);
                            max_rgb[c] = max_rgb[c].max(p[c]);
                        }
                    }
                }
            }
            if !has_transparent {
                continue;
            }
            let block_offset = (by * blocks_per_row + bx) * 8;
            if opaque_count == 0 {
                blocks[block_offset..block_offset + 4].copy_from_slice(&[0, 0, 0, 0]);
                blocks[block_offset + 4..block_offset + 8]
                    .copy_from_slice(&0xFFFF_FFFFu32.to_le_bytes());
                continue;
            }
            let mut c0 = pack_rgb565(min_rgb[0], min_rgb[1], min_rgb[2]);
            let mut c1 = pack_rgb565(max_rgb[0], max_rgb[1], max_rgb[2]);
            if c0 > c1 {
                std::mem::swap(&mut c0, &mut c1);
            }
            let p0 = unpack_rgb565(c0);
            let p1 = unpack_rgb565(c1);
            let p2 = [
                (p0[0] + p1[0]) / 2,
                (p0[1] + p1[1]) / 2,
                (p0[2] + p1[2]) / 2,
            ];
            let palette = [p0, p1, p2];
            let mut indices = 0u32;
            for (i, texel) in texels.iter().enumerate() {
                let idx = if texel[3] < BASE_TILE_ALPHA_CUTOFF {
                    3u32
                } else {
                    let mut best = 0u32;
                    let mut best_err = i32::MAX;
                    for (cand_idx, cand) in palette.iter().enumerate() {
                        let dr = i32::from(texel[0]) - cand[0];
                        let dg = i32::from(texel[1]) - cand[1];
                        let db = i32::from(texel[2]) - cand[2];
                        let err = dr * dr + dg * dg + db * db;
                        if err < best_err {
                            best_err = err;
                            best = cand_idx as u32;
                        }
                    }
                    best
                };
                indices |= idx << (i * 2);
            }
            blocks[block_offset..block_offset + 2].copy_from_slice(&c0.to_le_bytes());
            blocks[block_offset + 2..block_offset + 4].copy_from_slice(&c1.to_le_bytes());
            blocks[block_offset + 4..block_offset + 8].copy_from_slice(&indices.to_le_bytes());
        }
    }
}

#[cfg(test)]
fn fit_rgba_to_square(source: RgbaImage, max_texture_side: u32) -> Result<DecodedImage> {
    let (source_width, source_height) = source.dimensions();
    if source_width == 0 || source_height == 0 {
        bail!("image has zero width or height");
    }

    let source_side = source_width.max(source_height);
    let target_side_limit = if max_texture_side == 0 {
        source_side
    } else {
        max_texture_side.max(1)
    };
    // Block compression encodes 4x4 texel blocks, so a square whose side is
    // not a multiple of 4 has no valid encoding for its last row/column. 21%
    // of a sampled catalog is in that state. Rounding *up* is free here: the
    // image is centred on a transparent canvas below, so the at-most-3px of
    // extra padding is invisible, and quad geometry is derived from the side
    // rather than assuming it.
    let side = block_aligned_side(source_side.min(target_side_limit));
    // Scale to the *unaligned* side so alignment padding never enlarges the
    // image itself — it only widens the transparent margin around it.
    let unaligned_side = source_side.min(target_side_limit);
    let scale = unaligned_side as f32 / source_side as f32;
    let target_width = ((source_width as f32 * scale).round() as u32).clamp(1, side);
    let target_height = ((source_height as f32 * scale).round() as u32).clamp(1, side);

    let fitted = if target_width == source_width && target_height == source_height {
        source
    } else {
        let down = resize_rgba_linear(
            source.as_raw(),
            source_width,
            source_height,
            target_width,
            target_height,
        );
        RgbaImage::from_raw(target_width, target_height, down)
            .expect("resize_rgba_linear matches target dimensions")
    };
    let mut canvas = RgbaImage::from_pixel(side, side, Rgba([0, 0, 0, 0]));
    // Snap the centring offset to a block boundary. The surface is cropped
    // to the content rectangle and must start on a block boundary to be
    // encodable; an image starting mid-block would force the crop outward
    // into the padding, carrying transparency into the surface and costing
    // the 5.2x slower alpha-aware preset. Shifting by up to 3px within the
    // image's own margin is invisible.
    let offset_x = block_aligned_down((side - target_width) / 2);
    let offset_y = block_aligned_down((side - target_height) / 2);
    image::imageops::overlay(
        &mut canvas,
        &fitted,
        i64::from(offset_x),
        i64::from(offset_y),
    );

    // The image's far edge can still end mid-block when its own dimensions
    // are not multiples of 4 — 41% of a sampled catalog. Rather than let the
    // surface extend into transparent padding (which would force the 5.2x
    // slower alpha-aware BC7 preset for the whole image), extend the image's
    // own edge texels across that at-most-3px sliver. The surface stays
    // fully opaque, and the visible cost is a 3px edge repeat on a >=900px
    // image.
    let content_end_x = block_aligned_side(offset_x + target_width).min(side);
    let content_end_y = block_aligned_side(offset_y + target_height).min(side);
    replicate_edges_into(
        &mut canvas,
        URect::new(
            offset_x,
            offset_y,
            offset_x + target_width,
            offset_y + target_height,
        ),
        UVec2::new(content_end_x, content_end_y),
    );

    Ok(DecodedImage {
        side,
        rgba: canvas.into_raw(),
        content: URect::new(offset_x, offset_y, content_end_x, content_end_y),
        atlas_content: None,
        video_letterboxed: false,
    })
}

/// Extends `image`'s right and bottom edge texels out to `extended`.
///
/// Block alignment can only round the surface's extent *up*, so when an
/// image ends mid-block the last block holds transparent padding and the
/// whole surface has to be encoded alpha-aware. Repeating the edge texel
/// across that sliver keeps it opaque. The sliver is at most
/// `TEXTURE_BLOCK_SIDE - 1` texels wide on each axis.
#[cfg(test)]
fn replicate_edges_into(canvas: &mut RgbaImage, image: URect, extended: UVec2) {
    for y in image.min.y..extended.y.min(canvas.height()) {
        let source_y = y.min(image.max.y - 1);
        for x in image.min.x..extended.x.min(canvas.width()) {
            if x < image.max.x && y < image.max.y {
                continue;
            }
            let source_x = x.min(image.max.x - 1);
            let texel = *canvas.get_pixel(source_x, source_y);
            canvas.put_pixel(x, y, texel);
        }
    }
}

pub fn video_decode_side(max_texture_side: u32) -> u32 {
    if max_texture_side == 0 {
        1024
    } else {
        block_aligned_side(max_texture_side.max(1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fit_rgba_to_square_pads_mismatched_aspect_with_transparency() {
        // 8x3 on a 8px square: the image is 3 rows tall, so row 3 is inside
        // the aligned block and gets the edge repeated into it, while rows
        // 4-7 are true padding and stay transparent.
        let source = RgbaImage::from_pixel(8, 3, Rgba([10, 20, 30, 255]));

        let decoded = fit_rgba_to_square(source, 0).expect("image should fit");

        assert_eq!(decoded.side, 8);
        assert_eq!(decoded.rgba.len(), 8 * 8 * 4);
        let opaque = decoded
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| pixel[3] == 255)
            .count();
        // 8x3 image plus the 8x1 replicated alignment row.
        assert_eq!(opaque, 8 * 4, "image rows plus the block-alignment row");
        let transparent = decoded
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| pixel[3] == 0)
            .count();
        assert_eq!(transparent, 8 * 4, "the remaining rows stay padding");
    }

    /// Edge replication exists only to fill a block-alignment sliver. It must
    /// never spill further than that, or a small image would be smeared
    /// across its own margin instead of being letterboxed.
    #[test]
    fn edge_replication_never_exceeds_one_block() {
        for (width, height) in [(4031u32, 2887u32), (999, 501), (2, 1), (1000, 1000)] {
            let decoded = padded_gradient(width, height);
            let content = decoded.content;
            let image_width = width.min(decoded.side);
            let image_height = height.min(decoded.side);
            assert!(
                content.width() - image_width < TEXTURE_BLOCK_SIDE,
                "{width}x{height}: replicated {} columns",
                content.width() - image_width
            );
            assert!(
                content.height() - image_height < TEXTURE_BLOCK_SIDE,
                "{width}x{height}: replicated {} rows",
                content.height() - image_height
            );
        }
    }

    #[test]
    fn fit_rgba_to_square_scales_to_maximum_side() {
        let source = RgbaImage::from_pixel(4, 2, Rgba([10, 20, 30, 255]));

        let decoded = fit_rgba_to_square(source, 2).expect("image should fit");

        // Requested 2px, block-aligned up to 4px; the image is still scaled
        // to the 2px limit, so alignment costs margin and not detail.
        assert_eq!(decoded.side, 4);
        assert_eq!(decoded.rgba.len(), 4 * 4 * 4);
    }

    #[test]
    fn a_square_side_is_always_encodable_as_blocks() {
        // 4031 is a real catalog size, and one of the 21% that are not a
        // multiple of 4. A square that missed alignment would have no valid
        // BC7 encoding for its last row and column.
        for source_side in [1u32, 2, 3, 5, 215, 1023, 4031, 5375] {
            let source = RgbaImage::from_pixel(source_side, source_side, Rgba([9, 9, 9, 255]));
            let decoded = fit_rgba_to_square(source, 0).expect("image should fit");
            assert_eq!(
                decoded.side % TEXTURE_BLOCK_SIDE,
                0,
                "side {} produced unaligned square {}",
                source_side,
                decoded.side
            );
            assert!(decoded.side >= source_side, "alignment never shrinks");
            assert!(
                decoded.side - source_side < TEXTURE_BLOCK_SIDE,
                "alignment adds less than one block of padding"
            );
        }
    }

    #[test]
    fn bc7_surfaces_are_a_quarter_the_size_and_visually_lossless() {
        // A gradient rather than a flat fill: a constant image compresses
        // perfectly in any format and would prove nothing about quality.
        let mut source = RgbaImage::new(64, 64);
        for (x, y, pixel) in source.enumerate_pixels_mut() {
            *pixel = Rgba([(x * 4) as u8, (y * 4) as u8, ((x + y) * 2) as u8, 255]);
        }
        let decoded = fit_rgba_to_square(source.clone(), 0).expect("image should fit");

        let rgba = encode_billboard_surface(&decoded, BillboardTextureFormat::Rgba8);
        let bc7 = encode_billboard_surface(&decoded, BillboardTextureFormat::Bc7);
        let rgba_surface = rgba.surface.expect("a surface");
        let bc7_surface = bc7.surface.as_ref().expect("a surface");
        assert_eq!(rgba_surface.mip_level_count, hero_mip_level_count(64, 64));
        assert_eq!(bc7_surface.mip_level_count, hero_mip_level_count(64, 64));
        assert_eq!(
            rgba_surface.pixels.len(),
            BillboardTextureFormat::Rgba8.surface_bytes(64, 64)
        );
        assert_eq!(
            bc7_surface.pixels.len(),
            BillboardTextureFormat::Bc7.surface_bytes(64, 64)
        );
        assert_eq!(
            BillboardTextureFormat::Bc7.mip_level_bytes(64, 64) * 4,
            BillboardTextureFormat::Rgba8.mip_level_bytes(64, 64),
            "BC7 mip 0 is one byte per texel"
        );

        // Decode the blocks back and measure real error, so a change that
        // silently produced garbage blocks of the right length still fails.
        let surface = bc7.surface.as_ref().expect("a surface");
        let mut restored = vec![0u8; (surface.width * surface.height * 4) as usize];
        let blocks_x = (surface.width / TEXTURE_BLOCK_SIDE) as usize;
        for block_y in 0..(surface.height / TEXTURE_BLOCK_SIDE) as usize {
            for block_x in 0..blocks_x {
                let block = &surface.pixels[(block_y * blocks_x + block_x) * 16..][..16];
                let mut texels = [0u8; 64];
                bcdec_rs::bc7(block, &mut texels, 16);
                for row in 0..4 {
                    let start = ((block_y * 4 + row) * surface.width as usize + block_x * 4) * 4;
                    restored[start..start + 16].copy_from_slice(&texels[row * 16..row * 16 + 16]);
                }
            }
        }
        let squared_error: f64 = decoded
            .rgba
            .iter()
            .zip(restored.iter())
            .map(|(source, restored)| {
                let error = f64::from(source.abs_diff(*restored));
                error * error
            })
            .sum();
        let mse = squared_error / decoded.rgba.len() as f64;
        let psnr = 10.0 * (255.0f64 * 255.0 / mse.max(f64::EPSILON)).log10();
        assert!(psnr > 40.0, "BC7 round trip only reached {psnr:.1} dB");
    }

    /// Builds a `width` x `height` opaque gradient centred on a transparent
    /// square, the way a real catalog image arrives.
    fn padded_gradient(width: u32, height: u32) -> DecodedImage {
        let mut source = RgbaImage::new(width, height);
        for (x, y, pixel) in source.enumerate_pixels_mut() {
            *pixel = Rgba([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8, 255]);
        }
        fit_rgba_to_square(source, 0).expect("image should fit")
    }

    #[test]
    fn alpha_classification_finds_a_source_image_s_own_transparency() {
        assert_eq!(
            classify_surface_alpha(&[7, 7, 7, 255]),
            SurfaceAlpha::Opaque
        );
        assert_eq!(classify_surface_alpha(&[0, 0, 0, 0]), SurfaceAlpha::Mixed);
        assert_eq!(
            classify_surface_alpha(&[7, 7, 7, 255, 0, 0, 0, 0]),
            SurfaceAlpha::Mixed
        );
        // A soft edge is neither fully on nor fully off, and must not be
        // encoded as opaque — that would erase it.
        assert_eq!(classify_surface_alpha(&[7, 7, 7, 128]), SurfaceAlpha::Mixed);
    }

    /// The surface must cover every image pixel and no padding at all.
    ///
    /// Missing part of the content would render the billboard with a hole in
    /// it; including padding would put transparency in the surface and force
    /// the 5.2x slower alpha-aware BC7 preset.
    #[test]
    fn the_surface_covers_the_image_and_nothing_but_the_image() {
        for (width, height) in [
            (2600u32, 3900u32),
            (1024, 3072),
            (3000, 1952),
            (1000, 1000),
            (4031, 2887),
            (512, 4096),
        ] {
            let decoded = padded_gradient(width, height);
            let encoded = encode_billboard_surface(&decoded, BillboardTextureFormat::Bc7);
            let surface = encoded.surface.as_ref().expect("a surface");
            let content = decoded.content;

            let rect = URect::new(
                surface.x,
                surface.y,
                surface.x + surface.width,
                surface.y + surface.height,
            );
            assert_eq!(
                rect, content,
                "{width}x{height}: surface {rect:?} does not match content {content:?}"
            );
            assert!(
                rect.max.x <= decoded.side && rect.max.y <= decoded.side,
                "{width}x{height}: surface left the canvas"
            );
        }
    }

    /// Cropping to the image is the whole point of the content rectangle: no
    /// surface should contain padding, so none should need the 5.2x slower
    /// alpha-aware preset.
    ///
    /// This holds even for sides that are not multiples of 4 (41% of the
    /// catalog) because `fit_rgba_to_square` replicates the image's own edge
    /// texels across the block-alignment sliver.
    #[test]
    fn cropping_to_the_image_leaves_the_surface_opaque() {
        for (width, height) in [
            (2600u32, 3900u32),
            (1024, 3072),
            (3000, 1952),
            (512, 4096),
            (4031, 2887),
        ] {
            let decoded = padded_gradient(width, height);
            let encoded = encode_billboard_surface(&decoded, BillboardTextureFormat::Bc7);
            assert_eq!(
                encoded.encode_tally.mixed_surfaces, 0,
                "{width}x{height} needed the alpha-aware preset"
            );
            assert_eq!(encoded.encode_tally.opaque_surfaces, 1);
        }
    }

    /// A source image that carries its own transparency must keep it. The
    /// crop excludes the padding, so this is the only way alpha can reach a
    /// surface — and encoding it opaque would erase it.
    #[test]
    fn a_transparent_source_image_still_encodes_alpha_aware() {
        let mut source = RgbaImage::new(64, 64);
        for (x, y, pixel) in source.enumerate_pixels_mut() {
            let alpha = if x < 32 { 255 } else { 0 };
            *pixel = Rgba([(x * 4) as u8, (y * 4) as u8, 0, alpha]);
        }
        let decoded = fit_rgba_to_square(source, 0).expect("image should fit");
        let encoded = encode_billboard_surface(&decoded, BillboardTextureFormat::Bc7);
        assert_eq!(encoded.encode_tally.mixed_surfaces, 1);
        assert_eq!(encoded.encode_tally.opaque_surfaces, 0);
    }

    /// Block alignment has to grow the surface *outward* from the image.
    /// Growing inward would silently crop a strip of pixels off every edge.
    #[test]
    fn the_surface_is_block_aligned_without_cropping_image_pixels() {
        // 4031x2887: both sides are odd and neither is a multiple of 4, so
        // the centred image starts and ends off a block boundary on both
        // axes before `fit_rgba_to_square` snaps and extends it.
        let decoded = padded_gradient(4031, 2887);
        let encoded = encode_billboard_surface(&decoded, BillboardTextureFormat::Bc7);
        let surface = encoded.surface.as_ref().expect("a surface");

        assert_eq!(surface.x % TEXTURE_BLOCK_SIDE, 0, "unaligned origin");
        assert_eq!(surface.y % TEXTURE_BLOCK_SIDE, 0, "unaligned origin");
        assert_eq!(surface.width % TEXTURE_BLOCK_SIDE, 0, "unaligned width");
        assert_eq!(surface.height % TEXTURE_BLOCK_SIDE, 0, "unaligned height");
        assert!(
            surface.width >= 4031 && surface.height >= 2887,
            "alignment cropped image pixels"
        );
        assert!(
            surface.width - 4031 < TEXTURE_BLOCK_SIDE && surface.height - 2887 < TEXTURE_BLOCK_SIDE,
            "alignment grew by more than one block"
        );
    }

    /// The VRAM budget charges a point before its decode starts, using
    /// `billboard_surface_bytes`. If that estimate and the encoder disagree,
    /// the budget either overshoots VRAM or leaves part of it permanently
    /// unusable — so they are pinned to each other here across the aspect
    /// ratios that dominate the catalog (2:3 and 3:4 portrait, 3:2
    /// landscape, and square).
    #[test]
    fn the_vram_estimate_matches_what_encoding_actually_produces() {
        for (width, height) in [
            (1024u32, 1536u32),
            (1536, 2048),
            (3000, 2000),
            (2048, 2048),
            (512, 3072),
            (1000, 1000),
            (4031, 2887),
        ] {
            let decoded = padded_gradient(width, height);
            for format in [BillboardTextureFormat::Bc7, BillboardTextureFormat::Rgba8] {
                let encoded = encode_billboard_surface(&decoded, format);
                let actual = encoded.surface.expect("a surface").pixels.len();
                let estimated = billboard_surface_bytes(UVec2::new(width, height), format);
                assert_eq!(
                    estimated, actual,
                    "{width}x{height} {format:?}: estimate {estimated} != actual {actual}"
                );
            }
        }
    }

    #[test]
    fn video_timing_plays_native_rates_up_to_the_cap() {
        let native = VideoTiming::new(Some(24.0), DEFAULT_MAX_VIDEO_FPS);
        assert_eq!(native.fps(), 24.0);

        let capped = VideoTiming::new(Some(120.0), DEFAULT_MAX_VIDEO_FPS);
        assert_eq!(capped.fps(), DEFAULT_MAX_VIDEO_FPS);

        let unknown = VideoTiming::new(None, 30.0);
        assert_eq!(unknown.fps(), 30.0);
    }

    #[test]
    fn video_time_maps_to_stable_frame_indices() {
        let timing = VideoTiming::new(Some(30.0), DEFAULT_MAX_VIDEO_FPS);
        assert_eq!(timing.frame_index(0.0), 0);
        assert_eq!(timing.frame_index(0.05), 1);
    }

    #[test]
    fn filter_paths_survive_both_unescaping_levels() {
        assert_eq!(
            filter_graph_path(Path::new(r"E:\Shows\A [1].mkv")),
            r"'E\:\\Shows\\A [1].mkv'"
        );
        // The quote steps outside the graph-level quotes; the option level
        // then unescapes `\'`.
        assert_eq!(
            filter_graph_path(Path::new("Frieren's Journey.mkv")),
            r"'Frieren\'\''s Journey.mkv'"
        );
    }

    #[test]
    fn subtitles_are_drawn_on_the_file_clock_less_their_delay() {
        let timing = VideoTiming::new(Some(10.0), DEFAULT_MAX_VIDEO_FPS);
        let source = VideoSource {
            location: MediaLocation::File(PathBuf::from("a.mkv")),
            video_stream_index: Some(0),
            subtitles: Some(SubtitleBurn {
                track_kind_index: 2,
                delay_seconds: 0.5,
                file_start_seconds: 0.25,
            }),
        };
        let arguments: Vec<String> = video_stream_arguments(&source, timing, 40, 64)
            .into_iter()
            .map(|argument| argument.to_string_lossy().into_owned())
            .collect();
        assert!(arguments.windows(2).any(|pair| pair == ["-map", "0:0"]));
        let filters = &arguments[arguments.iter().position(|a| a == "-vf").expect("filters") + 1];
        assert!(filters.starts_with(
            "fps=10,setpts=PTS+3.750000/TB,subtitles=filename='a.mkv':si=2,setpts=PTS-3.750000/TB,"
        ));
    }

    use crate::ffmpeg_pipe::test_support::TempDirGuard;

    fn write_test_png(path: &Path, rgba: [u8; 4]) {
        let image = RgbaImage::from_pixel(4, 4, Rgba(rgba));
        image.save(path).expect("write test png");
    }

    #[test]
    fn open_image_file_reads_regular_png_and_rejects_directories_and_oversized_files() {
        let dir = TempDirGuard::new("spatial_viewer_open_image_regular");
        let png_path = dir.path().join("ok.png");
        write_test_png(&png_path, [12, 34, 56, 255]);

        let decoded = open_image_file(&png_path).expect("regular PNG decodes");
        assert_eq!(decoded.dimensions(), (4, 4));
        assert_eq!(decoded.get_pixel(0, 0).0, [12, 34, 56, 255]);

        assert!(
            open_image_file(dir.path()).is_err(),
            "directories must be rejected as non-regular files"
        );

        let empty_path = dir.path().join("empty.png");
        File::create(&empty_path).expect("create empty file");
        assert!(open_image_file(&empty_path).is_err());

        let oversized_path = dir.path().join("oversized.png");
        let oversized = File::create(&oversized_path).expect("create sparse file");
        oversized
            .set_len(MAX_IMAGE_FILE_BYTES + 1)
            .expect("set sparse length");
        drop(oversized);
        let error = open_image_file(&oversized_path).expect_err("oversized file rejected");
        assert!(
            error.to_string().contains("exceeds"),
            "unexpected error: {error:#}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn open_image_file_rejects_symlinks_devices_and_fifos_without_blocking() {
        use std::os::unix::fs::symlink;
        use std::time::Duration;

        let dir = TempDirGuard::new("spatial_viewer_open_image_unix");
        let real_png = dir.path().join("real.png");
        write_test_png(&real_png, [200, 100, 50, 255]);

        let link_png = dir.path().join("link.png");
        symlink(&real_png, &link_png).expect("create symlink");
        assert!(
            open_image_file(&link_png).is_err(),
            "symlink leaf must be rejected via O_NOFOLLOW"
        );

        // A FIFO with no writer would block forever without O_NONBLOCK.
        let fifo_path = dir.path().join("hang.png");
        let status = Command::new("mkfifo")
            .arg(&fifo_path)
            .status()
            .expect("run mkfifo");
        assert!(status.success(), "mkfifo failed");

        let started = Instant::now();
        let error = open_image_file(&fifo_path).expect_err("FIFO must be rejected");
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "open_image_file blocked on FIFO for {:?}",
            started.elapsed()
        );
        assert!(
            error.to_string().contains("non-regular"),
            "unexpected FIFO error: {error:#}"
        );

        // Character device must also be rejected immediately without reading.
        let dev_started = Instant::now();
        assert!(
            open_image_file(Path::new("/dev/zero")).is_err(),
            "/dev/zero must be rejected"
        );
        assert!(dev_started.elapsed() < Duration::from_secs(2));
    }

    #[test]
    fn windows_device_path_guard_blocks_mixed_slashes_nt_global_and_dos_devices() {
        for bad in [
            r"\\.\PhysicalDrive0",
            r"//./pipe/test",
            r"\\./pipe/test",
            r"//.\pipe\test",
            r"\\?\pipe\foo",
            r"//?/pipe/foo",
            r"\\?\global\pipe\foo",
            r"\\?\globalroot\device\harddisk0\partition0",
            r"C:\tmp\CON.png",
            r"C:/tmp/nul .png",
            r"C:\tmp\AUX",
            r"C:\tmp\PRN.jpg",
            r"C:\tmp\COM1.webp",
            r"C:\tmp\LPT9:stream",
            r"C:\tmp\CONIN$.png",
            r"C:\tmp\conout$.png",
            r"C:\CON\image.png",
        ] {
            assert!(
                is_windows_device_path_str(bad),
                "device path must be rejected: {bad}"
            );
        }
        for ok in [
            r"C:\tmp\console.png",
            r"C:\tmp\com10.png",
            r"C:\tmp\lpt0.png",
            r"C:\tmp\null_image.png",
            r"\\?\C:\Users\demo\pic.png",
        ] {
            assert!(
                !is_windows_device_path_str(ok),
                "regular path must be accepted: {ok}"
            );
        }
    }

    #[test]
    fn base_tile_mip_layout_partitions_exact_byte_counts() {
        for (bc1, expected_total) in [(true, BASE_TILE_BC1_BYTES), (false, BASE_TILE_RGBA8_BYTES)] {
            let mut cursor = 0usize;
            for mip in 0..BASE_TILE_MIP_LEVELS {
                let (offset, len) = base_tile_mip_byte_range(mip, bc1);
                assert_eq!(offset, cursor, "mip {mip} (bc1={bc1}) gap/overlap");
                assert!(len > 0);
                cursor += len;
            }
            assert_eq!(cursor, expected_total);
        }
        assert_eq!(base_tile_mip_side(0), 128);
        assert_eq!(base_tile_mip_side(BASE_TILE_MIP_LEVELS - 1), 4);
    }

    #[test]
    fn base_tile_bc1_round_trips_gradient_with_high_psnr() {
        let mut src = RgbaImage::new(256, 384);
        for (x, y, pixel) in src.enumerate_pixels_mut() {
            *pixel = Rgba([
                x as u8,
                ((y * 255) / 383) as u8,
                (((x + y) * 255) / 639) as u8,
                255,
            ]);
        }
        let tile = encode_base_tile_from_rgba(src.as_raw(), 256, 384, UVec2::new(256, 384), true);
        assert!(tile.bc1);
        assert!(!tile.has_alpha);
        assert_eq!(tile.mips.len(), BASE_TILE_BC1_BYTES);
        assert_eq!(tile.source_size, UVec2::new(256, 384));

        // Compare mip 0 BC1 round-trip against the RGBA reference.
        let ref_rgba = resample_to_base_tile_rgba(src.as_raw(), 256, 384);
        let (mip0_off, mip0_len) = base_tile_mip_byte_range(0, true);
        let mip0_blocks = &tile.mips[mip0_off..mip0_off + mip0_len];
        let mut restored = vec![0u8; (BASE_TILE_SIDE * BASE_TILE_SIDE * 4) as usize];
        let blocks_x = (BASE_TILE_SIDE / 4) as usize;
        for by in 0..blocks_x {
            for bx in 0..blocks_x {
                let block = &mip0_blocks[(by * blocks_x + bx) * 8..][..8];
                let mut texels = [0u8; 64];
                bcdec_rs::bc1(block, &mut texels, 16);
                for row in 0..4 {
                    let start = ((by * 4 + row) * BASE_TILE_SIDE as usize + bx * 4) * 4;
                    restored[start..start + 16].copy_from_slice(&texels[row * 16..row * 16 + 16]);
                }
            }
        }
        let sq_err: f64 = ref_rgba
            .iter()
            .zip(restored.iter())
            .map(|(a, b)| {
                let d = f64::from(a.abs_diff(*b));
                d * d
            })
            .sum();
        let mse = sq_err / ref_rgba.len() as f64;
        let psnr = 10.0 * (255.0f64 * 255.0 / mse.max(f64::EPSILON)).log10();
        assert!(
            psnr > 32.0,
            "BC1 base tile round trip only reached {psnr:.1} dB"
        );
    }

    #[test]
    fn base_tile_bc1_preserves_punchthrough_cutout_alpha() {
        let mut src = RgbaImage::new(128, 128);
        for (x, _y, pixel) in src.enumerate_pixels_mut() {
            if x < 64 {
                *pixel = Rgba([220, 80, 40, 255]);
            } else {
                *pixel = Rgba([0, 0, 0, 0]);
            }
        }
        let tile = encode_base_tile_from_rgba(src.as_raw(), 128, 128, UVec2::new(128, 128), true);
        assert!(tile.has_alpha);

        let (mip0_off, mip0_len) = base_tile_mip_byte_range(0, true);
        let mip0_blocks = &tile.mips[mip0_off..mip0_off + mip0_len];
        let mut restored = vec![0u8; (BASE_TILE_SIDE * BASE_TILE_SIDE * 4) as usize];
        let blocks_x = (BASE_TILE_SIDE / 4) as usize;
        for by in 0..blocks_x {
            for bx in 0..blocks_x {
                let block = &mip0_blocks[(by * blocks_x + bx) * 8..][..8];
                let mut texels = [0u8; 64];
                bcdec_rs::bc1(block, &mut texels, 16);
                for row in 0..4 {
                    let start = ((by * 4 + row) * BASE_TILE_SIDE as usize + bx * 4) * 4;
                    restored[start..start + 16].copy_from_slice(&texels[row * 16..row * 16 + 16]);
                }
            }
        }
        for y in 0..128usize {
            for x in 0..128usize {
                let alpha = restored[(y * 128 + x) * 4 + 3];
                if x < 64 {
                    assert_eq!(alpha, 255, "opaque pixel ({x}, {y}) lost alpha");
                } else {
                    assert_eq!(alpha, 0, "transparent pixel ({x}, {y}) became opaque");
                }
            }
        }
    }

    #[test]
    fn encode_still_billboard_surface_matches_surface_bytes_and_piggybacks_base_tile() {
        for (width, height) in [(300u32, 450u32), (403, 287), (256, 256), (99, 51)] {
            let mut src = RgbaImage::new(width, height);
            for (x, y, pixel) in src.enumerate_pixels_mut() {
                *pixel = Rgba([(x % 256) as u8, (y % 256) as u8, 120, 255]);
            }
            let (encoded, base_tile) =
                encode_still_billboard_surface(src, 0, BillboardTextureFormat::Bc7, Some(true))
                    .expect("still encode succeeds");
            let surface = encoded.surface.expect("surface produced");
            assert_eq!(
                surface.pixels.len(),
                billboard_surface_bytes(UVec2::new(width, height), BillboardTextureFormat::Bc7),
                "{width}x{height} still encode byte length must match VRAM budget estimate"
            );
            assert_eq!(encoded.encode_tally.opaque_surfaces, 1);
            assert_eq!(encoded.encode_tally.mixed_surfaces, 0);
            let tile = base_tile.expect("piggybacked base tile");
            assert_eq!(tile.source_size, UVec2::new(width, height));
            assert_eq!(tile.mips.len(), BASE_TILE_BC1_BYTES);
            assert!(!tile.has_alpha);
        }
    }

    #[test]
    fn striped_rgb8_bc7_matches_rgba8_encode_bit_for_bit() {
        // Non-block-aligned dimensions spanning multiple 64-row strips verify
        // edge-pixel clamping and strip-boundary alignment match the RGBA path.
        for (width, height) in [(131u32, 195u32), (256, 130), (77, 133)] {
            let mut rgb = image::RgbImage::new(width, height);
            let mut rgba = RgbaImage::new(width, height);
            for y in 0..height {
                for x in 0..width {
                    let r = ((x * 7 + y * 3) % 256) as u8;
                    let g = ((x * 5 + y * 11) % 256) as u8;
                    let b = ((x * 13 + y * 2) % 256) as u8;
                    rgb.put_pixel(x, y, image::Rgb([r, g, b]));
                    rgba.put_pixel(x, y, Rgba([r, g, b, 255]));
                }
            }
            let (dyn_encoded, dyn_tile) = encode_still_billboard_surface_dynamic(
                image::DynamicImage::ImageRgb8(rgb),
                0,
                BillboardTextureFormat::Bc7,
                Some(true),
            )
            .expect("dynamic RGB8 encode succeeds");
            let (rgba_encoded, rgba_tile) =
                encode_still_billboard_surface(rgba, 0, BillboardTextureFormat::Bc7, Some(true))
                    .expect("RGBA8 encode succeeds");
            let dyn_surf = dyn_encoded.surface.expect("dynamic surface");
            let rgba_surf = rgba_encoded.surface.expect("rgba surface");
            assert_eq!(
                (dyn_surf.x, dyn_surf.y, dyn_surf.width, dyn_surf.height),
                (rgba_surf.x, rgba_surf.y, rgba_surf.width, rgba_surf.height),
                "{width}x{height} surface geometry must match"
            );
            assert_eq!(
                dyn_surf.pixels, rgba_surf.pixels,
                "{width}x{height} striped RGB8->BC7 blocks must be bit-identical to RGBA8->BC7"
            );
            let dt = dyn_tile.expect("dynamic base tile");
            let rt = rgba_tile.expect("rgba base tile");
            assert_eq!(dt.source_size, rt.source_size);
            assert_eq!(dt.has_alpha, rt.has_alpha);
            assert_eq!(dt.mips.len(), rt.mips.len());
            assert_eq!(dt.mips, rt.mips);
        }
    }

    #[test]
    fn srgb_linear_lut_round_trips_every_u8_bit_exactly() {
        let srgb_to_lin = &*SRGB_TO_LINEAR_U16;
        let lin_to_srgb = &*LINEAR_U14_TO_SRGB;
        for v in 0u8..=255 {
            let lin = u64::from(srgb_to_lin[v as usize]);
            assert_eq!(
                linear_u16_to_srgb(lin, lin_to_srgb),
                v,
                "sRGB {v} did not round-trip bit-exactly via linear LUT"
            );
        }
        // Physical linear midpoint of 0 and 255 is sRGB 188 (0.5^(1/2.4)), not 128.
        let mid_lin = (u64::from(srgb_to_lin[0]) + u64::from(srgb_to_lin[255])).div_ceil(2);
        assert_eq!(linear_u16_to_srgb(mid_lin, lin_to_srgb), 188);
    }

    #[test]
    fn base_tile_and_capped_hero_preserve_linear_checkerboard_luminance() {
        // 1px black/white checkerboard (256x256): physical linear mean is 0.5 -> sRGB 188.
        let mut rgb = RgbImage::new(256, 256);
        let mut rgba = RgbaImage::new(256, 256);
        for y in 0..256 {
            for x in 0..256 {
                let v = if (x ^ y) & 1 == 0 { 255u8 } else { 0u8 };
                rgb.put_pixel(x, y, image::Rgb([v, v, v]));
                rgba.put_pixel(x, y, Rgba([v, v, v, 255]));
            }
        }
        // Base tile (box downsample 256 -> 128 + mip chain down to 4x4)
        let tile_rgb =
            encode_base_tile_from_rgb(rgb.as_raw(), 256, 256, UVec2::new(256, 256), false);
        let tile_rgba =
            encode_base_tile_from_rgba(rgba.as_raw(), 256, 256, UVec2::new(256, 256), false);
        assert_eq!(tile_rgb.mips, tile_rgba.mips);
        for (ch, &val) in tile_rgb.avg_rgba.iter().enumerate().take(3) {
            assert!(
                val.abs_diff(188) <= 1,
                "base tile linear average channel {ch} was {val}, expected ~188"
            );
        }

        // Capped Hero (<2x shrink via separable linear triangle filter: 256 -> 192)
        let (capped_rgb, _) = encode_still_billboard_surface_dynamic(
            DynamicImage::ImageRgb8(rgb.clone()),
            192,
            BillboardTextureFormat::Bc7,
            None,
        )
        .expect("capped rgb encode");
        let (capped_rgba, _) =
            encode_still_billboard_surface(rgba.clone(), 192, BillboardTextureFormat::Bc7, None)
                .expect("capped rgba encode");
        let sr = capped_rgb.surface.expect("rgb surface");
        let sa = capped_rgba.surface.expect("rgba surface");
        assert_eq!(
            sr.pixels, sa.pixels,
            "capped linear resize RGB8 vs RGBA8 must be bit-identical"
        );
        // Decode mip 2 (48x48) from BC7 and check linear-light average (~188, not 128).
        let mip0_len = BillboardTextureFormat::Bc7.mip_level_bytes(sr.width, sr.height);
        let mip1_len = BillboardTextureFormat::Bc7.mip_level_bytes(sr.width >> 1, sr.height >> 1);
        let mip2_block = &sr.pixels[mip0_len + mip1_len..mip0_len + mip1_len + 16];
        let mut texels = [0u8; 64];
        bcdec_rs::bc7(mip2_block, &mut texels, 16);
        let mean_r: u32 = texels
            .as_chunks::<4>()
            .0
            .iter()
            .map(|p| u32::from(p[0]))
            .sum::<u32>()
            / 16;
        assert!(
            mean_r.abs_diff(188) <= 4,
            "capped hero mip2 linear average was {mean_r}, expected ~188"
        );
    }

    #[test]
    fn hero_mip_chain_matches_wgpu_layout_and_preserves_linear_luminance() {
        for (width, height) in [(131u32, 195u32), (403, 287), (64, 64), (16, 4)] {
            let mut src = RgbaImage::new(width, height);
            for (x, y, pixel) in src.enumerate_pixels_mut() {
                let v = if (x ^ y) & 1 == 0 { 255u8 } else { 0u8 };
                *pixel = Rgba([v, v, v, 255]);
            }
            for format in [BillboardTextureFormat::Rgba8, BillboardTextureFormat::Bc7] {
                let (encoded, _) = encode_still_billboard_surface(src.clone(), 0, format, None)
                    .expect("hero encode");
                let surface = encoded.surface.expect("surface");
                let expected_mips = hero_mip_level_count(surface.width, surface.height);
                assert_eq!(surface.mip_level_count, expected_mips);
                assert_eq!(
                    surface.pixels.len(),
                    format.surface_bytes(surface.width, surface.height)
                );

                // Verify wgpu Image descriptor & trilinear anisotropic sampler.
                let mip_count = surface.mip_level_count;
                let w = surface.width;
                let h = surface.height;
                let pixels = surface.pixels.clone();
                let bevy_img = billboard_surface_to_bevy_image(surface);
                assert_eq!(bevy_img.texture_descriptor.mip_level_count, mip_count);
                match bevy_img.sampler {
                    ImageSampler::Descriptor(desc) => {
                        assert_eq!(desc.mag_filter, ImageFilterMode::Linear);
                        assert_eq!(desc.min_filter, ImageFilterMode::Linear);
                        assert_eq!(desc.mipmap_filter, ImageFilterMode::Linear);
                        assert_eq!(desc.anisotropy_clamp, 4);
                    }
                    other => panic!("expected explicit trilinear sampler, got {other:?}"),
                }

                // Walk to the final 1x1 mip and confirm linear luminance (~188).
                let mut offset = 0usize;
                for mip in 0..mip_count - 1 {
                    let mw = (w >> mip).max(1);
                    let mh = (h >> mip).max(1);
                    offset += format.mip_level_bytes(mw, mh);
                }
                let last_slice = &pixels[offset..];
                let last_r = match format {
                    BillboardTextureFormat::Rgba8 => {
                        assert_eq!(last_slice.len(), 4);
                        last_slice[0]
                    }
                    BillboardTextureFormat::Bc7 => {
                        assert_eq!(last_slice.len(), 16);
                        let mut texels = [0u8; 64];
                        bcdec_rs::bc7(last_slice, &mut texels, 16);
                        texels[0]
                    }
                };
                assert!(
                    last_r.abs_diff(188) <= 3,
                    "{width}x{height} {format:?} 1x1 mip was {last_r}, expected ~188"
                );
            }
        }
    }

    #[test]
    fn bc1_ramp_cpu_decode_matches_rgb565_quantization() {
        // Confirms CPU intel_tex_2::bc1 + bcdec_rs::bc1 reproduces the exact
        // RGB565 bit-replication bias observed on GPU for flat gray blocks
        // (inherent to BC1's 5-6-5 endpoint format, not a GPU decode mismatch).
        let ramp = [0u8, 32, 64, 96, 128, 160, 192, 224, 255];
        let mut decoded_rgb = Vec::new();
        for v in ramp {
            let rgba = [v, v, v, 255].repeat(16);
            let surface = RgbaSurface {
                width: 4,
                height: 4,
                stride: 16,
                data: &rgba,
            };
            let block = bc1::compress_blocks(&surface);
            let mut out = [0u8; 64];
            bcdec_rs::bc1(&block, &mut out, 16);
            decoded_rgb.push((v, [out[0], out[1], out[2]]));
        }
        // Exact RGB565 quantization emitted by intel_tex_2::bc1 and decoded
        // identically by bcdec_rs::bc1 on CPU and Vulkan GPU hardware.
        assert_eq!(
            decoded_rgb,
            vec![
                (0, [0, 0, 0]),
                (32, [33, 32, 33]),
                (64, [66, 65, 66]),
                (96, [99, 97, 99]),
                (128, [132, 130, 132]),
                (160, [156, 162, 156]),
                (192, [189, 190, 189]),
                (224, [222, 223, 222]),
                (255, [255, 255, 255]),
            ]
        );
    }

    #[test]
    fn video_poster_non_multiple_of_4_normalizes_for_bc7_full_mip_layout() {
        assert_eq!(video_decode_side(66), 68);
        let raw_rgba = vec![180u8; 66 * 66 * 4];
        let decoded = DecodedImage::full(66, raw_rgba);

        let encoded = encode_billboard_surface(&decoded, BillboardTextureFormat::Bc7);
        let surface = encoded.surface.expect("aligned BC7 video poster surface");

        assert_eq!(encoded.side, 68);
        assert_eq!(surface.x, 0);
        assert_eq!(surface.y, 0);
        assert_eq!(surface.width, 68);
        assert_eq!(surface.height, 68);
        assert_eq!(surface.width % TEXTURE_BLOCK_SIDE, 0);
        assert_eq!(surface.height % TEXTURE_BLOCK_SIDE, 0);
        assert_eq!(
            surface.mip_level_count,
            hero_mip_level_count(surface.width, surface.height)
        );
        assert_eq!(
            surface.pixels.len(),
            BillboardTextureFormat::Bc7.surface_bytes(surface.width, surface.height)
        );
    }

    #[test]
    fn odd_size_mip_halving_uses_exact_fractional_area_weights() {
        // 5x1 strip [W, W, B, B, B]: true area-weighted linear mean is 2/5 = 0.4,
        // which encodes to sRGB 170 (NOT 188 from biased 2+3 integer binning).
        let rgb_5: Vec<u8> = [255u8, 255, 0, 0, 0]
            .into_iter()
            .flat_map(|v| [v, v, v])
            .collect();
        let rgba_5: Vec<u8> = [255u8, 255, 0, 0, 0]
            .into_iter()
            .flat_map(|v| [v, v, v, 255])
            .collect();

        let rgb_2 = downsample_mip_rgb(&rgb_5, 5, 1, 2, 1);
        let rgba_2 = downsample_mip_rgba(&rgba_5, 5, 1, 2, 1);
        assert_eq!(rgb_2[0], rgba_2[0]);
        assert_eq!(rgb_2[3], rgba_2[4]);
        // Pixel 0 covers 4/5 white -> sRGB(0.8) = 231; Pixel 1 covers 5/5 black -> 0.
        assert!(
            rgb_2[0].abs_diff(231) <= 1,
            "expected ~231, got {}",
            rgb_2[0]
        );
        assert_eq!(rgb_2[3], 0);

        let rgb_1 = downsample_mip_rgb(&rgb_2, 2, 1, 1, 1);
        let rgba_1 = downsample_mip_rgba(&rgba_2, 2, 1, 1, 1);
        assert_eq!(rgb_1[0], rgba_1[0]);
        assert!(
            rgb_1[0].abs_diff(170) <= 1,
            "5->2->1 area-weighted mean should be sRGB ~170, got {}",
            rgb_1[0]
        );

        // Alpha-weighted transparent cutout on 5x1 -> 2x1 -> 1x1:
        // 2 opaque red pixels + 3 fully transparent black pixels -> alpha = 0.4*255 = 102,
        // color stays pure red (255, 0, 0) with zero dark fringe.
        let cutout_5: Vec<u8> = [
            [255, 0, 0, 255],
            [255, 0, 0, 255],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
            [0, 0, 0, 0],
        ]
        .into_iter()
        .flatten()
        .collect();
        let cutout_2 = downsample_mip_rgba(&cutout_5, 5, 1, 2, 1);
        assert_eq!(&cutout_2[0..4], &[255, 0, 0, 204]);
        assert_eq!(&cutout_2[4..8], &[0, 0, 0, 0]);
        let cutout_1 = downsample_mip_rgba(&cutout_2, 2, 1, 1, 1);
        assert_eq!(&cutout_1[0..4], &[255, 0, 0, 102]);
    }

    #[test]
    fn letterboxed_16_9_video_poster_crops_bars_for_base_and_mid_without_altering_hero() {
        let side = 512u32;
        let bar_h = 112u32; // 512x288 (16:9) centered inside 512x512
        let mut rgba = vec![0u8; (side * side * 4) as usize];
        for y in bar_h..(side - bar_h) {
            for x in 0..side {
                let p = ((y * side + x) * 4) as usize;
                rgba[p] = 200;
                rgba[p + 1] = 120;
                rgba[p + 2] = 60;
                rgba[p + 3] = 255;
            }
        }
        let decoded = DecodedImage::video_letterboxed(side, rgba);
        // Hero layout keeps the full square surface so live video playback
        // swaps textures on the exact same quad without stretching.
        assert_eq!(decoded.content, URect::new(0, 0, side, side));
        assert_eq!(
            decoded.atlas_content,
            Some(URect::new(0, bar_h, side, side - bar_h))
        );
        let hero = encode_billboard_surface(&decoded, BillboardTextureFormat::Rgba8);
        let hero_surf = hero.surface.expect("hero surface");
        assert_eq!(
            (hero_surf.x, hero_surf.y, hero_surf.width, hero_surf.height),
            (0, 0, side, side)
        );

        // Base and Mid crop out the transparent letterbox bars so they stay
        // opaque (`has_alpha == false`) and never double-letterbox when the
        // atlas quad applies the 16:9 source aspect ratio!
        let base = encode_base_tile_from_decoded(&decoded, Some(UVec2::new(1920, 1080)), false)
            .expect("base tile");
        let mid = encode_mid_tile_from_decoded(&decoded, Some(UVec2::new(1920, 1080)), false)
            .expect("mid tile");
        assert!(
            !base.has_alpha,
            "cropped 16:9 video Base tile must be opaque"
        );
        assert!(!mid.has_alpha, "cropped 16:9 video Mid tile must be opaque");
        assert_eq!(base.source_size, UVec2::new(1920, 1080));
        assert_eq!(mid.source_size, UVec2::new(1920, 1080));
        // Top-most row of Base and Mid mip-0 must be actual video orange, NOT black transparent bar!
        assert_eq!(&base.mips[0..4], &[200, 120, 60, 255]);
        assert_eq!(&mid.mips[0..4], &[200, 120, 60, 255]);
        assert_eq!(base.avg_rgba, [200, 120, 60, 255]);
        assert_eq!(mid.avg_rgba, [200, 120, 60, 255]);

        // Square alpha video with transparent border + non-uniform silhouette:
        // scale-and-pad geometry MUST NOT crop source alpha transparency!
        let sq = 64u32;
        let mut sq_rgba = vec![0u8; (sq * sq * 4) as usize];
        // Narrow center at top/mid/bottom rows [22..42), wide arms on row 10 [4..60).
        for y in 0..sq {
            let (x0, x1) = if y == 10 { (4, 60) } else { (22, 42) };
            for x in x0..x1 {
                let p = ((y * sq + x) * 4) as usize;
                sq_rgba[p] = 255;
                sq_rgba[p + 3] = 255;
            }
        }
        let sq_decoded = DecodedImage::video_letterboxed(sq, sq_rgba);
        // With known square `source_size`, `atlas_content_rect` returns full 64x64.
        assert_eq!(
            atlas_content_geometry(&sq_decoded, Some(UVec2::new(64, 64))).0,
            URect::new(0, 0, sq, sq)
        );
        // Even with unknown `source_size`, full-frame scan captures [4..60), NOT [22..42)!
        assert_eq!(
            atlas_content_geometry(&sq_decoded, None).0,
            URect::new(4, 0, 60, sq)
        );
        let sq_mid = encode_mid_tile_from_decoded(&sq_decoded, Some(UVec2::new(64, 64)), false)
            .expect("square alpha mid");
        assert!(
            sq_mid.has_alpha,
            "square alpha video Mid tile must preserve transparent border"
        );
        // Top-left corner (0, 0) stays transparent (alpha == 0), proving no crop occurred.
        assert_eq!(sq_mid.mips[3], 0);

        // Rotated 90-degree 640x360 MP4: FFmpeg applies rotation before padding,
        // so bars are on left/right [112..400) rather than top/bottom!
        // `atlas_content_rect` MUST detect that coded-dimension crop would clip
        // opaque pixels and pick the rotated (360x640 -> [112, 0, 400, 512]) rect!
        let mut rot_rgba = vec![0u8; (side * side * 4) as usize];
        for y in 0..side {
            for x in bar_h..(side - bar_h) {
                let p = ((y * side + x) * 4) as usize;
                rot_rgba[p] = 80;
                rot_rgba[p + 1] = 180;
                rot_rgba[p + 2] = 240;
                rot_rgba[p + 3] = 255;
            }
        }
        let rot_decoded = DecodedImage::video_letterboxed(side, rot_rgba);
        assert_eq!(
            atlas_content_geometry(&rot_decoded, Some(UVec2::new(640, 360))),
            (URect::new(bar_h, 0, side - bar_h, side), UVec2::new(360, 640)),
            "90-degree rotated 640x360 video must crop left/right side bars, never top/bottom content"
        );
        let coded_size = Some(UVec2::new(640, 360));
        let displayed_size = UVec2::new(360, 640);
        assert_eq!(
            rot_decoded.video_picture_size(coded_size),
            Some(displayed_size)
        );
        let base = encode_base_tile_from_decoded(&rot_decoded, coded_size, false).unwrap();
        let mid = encode_mid_tile_from_decoded(&rot_decoded, coded_size, false).unwrap();
        assert_eq!(base.source_size, displayed_size);
        assert_eq!(mid.source_size, displayed_size);
        assert!(!base.has_alpha && !mid.has_alpha);
    }

    /// A letterboxed square with an opaque picture of this size.
    fn letterboxed_rgba(side: u32, size: UVec2) -> Vec<u8> {
        let corner = (UVec2::splat(side) - size) / 2;
        let picture = URect::from_corners(corner, corner + size);
        (0..side * side)
            .flat_map(|index| {
                let (x, y) = (index % side, index / side);
                let inside = (picture.min.x..picture.max.x).contains(&x)
                    && (picture.min.y..picture.max.y).contains(&y);
                [0, 0, 0, if inside { u8::MAX } else { 0 }]
            })
            .collect()
    }

    #[test]
    fn a_frame_without_alpha_tells_its_own_shape() {
        const SIDE: u32 = 128;
        let file = Some(UVec2::new(1920, 1080));
        for (picture, size) in [
            ((128, 72), (1920, 1080)),
            ((128, 71), (1920, 1080)),
            ((72, 128), (1080, 1920)),
            // All of these have room for, or fit into, the file's own shape.
            ((128, 54), (128, 54)),
            ((54, 128), (54, 128)),
            ((128, 96), (128, 96)),
            ((128, 128), (128, 128)),
        ] {
            let frame = DecodedImage::full(SIDE, letterboxed_rgba(SIDE, picture.into()));
            let shown = frame.opaque_stream_picture_size(file);
            assert_eq!(shown, Some(size.into()));
            assert_eq!(frame.opaque_stream_picture_size(None), Some(picture.into()));
        }
        let nothing = DecodedImage::full(SIDE, vec![0; (SIDE * SIDE * 4) as usize]);
        assert_eq!(nothing.opaque_stream_picture_size(file), None);
    }

    #[test]
    fn a_loaded_video_still_and_its_tiles_have_one_shape() {
        const SIDE: u32 = 128;
        for picture in [(128, 72), (72, 128), (128, 54), (96, 128), (128, 96)] {
            for file in [None, Some(UVec2::new(1920, 1080)), Some(UVec2::ONE)] {
                let rgba = letterboxed_rgba(SIDE, picture.into());
                let still = DecodedImage::video_letterboxed(SIDE, rgba);
                let (crop, size) = atlas_content_geometry(&still, file);
                assert_eq!(still.video_picture_size(file), Some(size), "{picture:?}");
                let shape = |size: UVec2| size.x as f32 / size.y as f32;
                assert!((shape(crop.size()) - shape(size)).abs() < 0.02);
            }
        }
    }

    #[test]
    fn skinny_striped_still_matches_linear_luminance_between_base_and_mid() {
        // 1536x256 repeating [0, 255, 0] vertical stripes -> exact 1/3 linear
        // luminance (sRGB ~156). Mid upsamples Y (256 -> 512) while X downsamples
        // 1536 -> 512 (3:1), so X MUST area-integrate instead of bilinear sampling!
        let w = 1536u32;
        let h = 256u32;
        let mut rgb = vec![0u8; (w * h * 3) as usize];
        let mut rgba = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = if x % 3 == 1 { 255u8 } else { 0u8 };
                let p3 = ((y * w + x) * 3) as usize;
                rgb[p3] = v;
                rgb[p3 + 1] = v;
                rgb[p3 + 2] = v;
                let p4 = ((y * w + x) * 4) as usize;
                rgba[p4] = v;
                rgba[p4 + 1] = v;
                rgba[p4 + 2] = v;
                rgba[p4 + 3] = 255;
            }
        }
        let base_rgb = encode_base_tile_from_rgb(&rgb, w, h, UVec2::new(w, h), false);
        let mid_rgb = encode_mid_tile_from_rgb(&rgb, w, h, UVec2::new(w, h), false);
        let base_rgba = encode_base_tile_from_rgba(&rgba, w, h, UVec2::new(w, h), false);
        let mid_rgba = encode_mid_tile_from_rgba(&rgba, w, h, UVec2::new(w, h), false);

        assert!(
            base_rgb.avg_rgba[0].abs_diff(mid_rgb.avg_rgba[0]) <= 1,
            "skinny RGB Base ({}) vs Mid ({}) luminance diverged",
            base_rgb.avg_rgba[0],
            mid_rgb.avg_rgba[0]
        );
        assert!(
            base_rgba.avg_rgba[0].abs_diff(mid_rgba.avg_rgba[0]) <= 1,
            "skinny RGBA Base ({}) vs Mid ({}) luminance diverged",
            base_rgba.avg_rgba[0],
            mid_rgba.avg_rgba[0]
        );
        // Linear 1/3 -> sRGB ~156 (NOT 255 from aliased center-column sampling!).
        assert!(
            mid_rgb.avg_rgba[0].abs_diff(156) <= 2,
            "expected ~156 sRGB for 1/3 linear luminance, got {}",
            mid_rgb.avg_rgba[0]
        );
    }

    #[test]
    fn fast_u64_area_box_downsample_is_bit_exact_across_odd_prime_and_extreme_ratios() {
        let srgb_to_lin = &*SRGB_TO_LINEAR_U16;
        let lin_to_srgb = &*LINEAR_U14_TO_SRGB;

        let reference_rgb = |src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize| -> Vec<u8> {
            let x_spans = build_area_axis_spans(sw, dw);
            let y_spans = build_area_axis_spans(sh, dh);
            let mut accum = vec![[0u64; 4]; dw];
            let mut out = vec![0u8; dw * dh * 3];
            for (dy, &ys) in y_spans.iter().enumerate() {
                accum.fill([0; 4]);
                for sy in ys.s0..ys.s1 {
                    let wy = axis_span_weight(ys, sy);
                    let row = &src[sy * sw * 3..(sy + 1) * sw * 3];
                    for (dx, &xs) in x_spans.iter().enumerate() {
                        let (mut r, mut g, mut b, mut wxs) = (0u64, 0u64, 0u64, 0u64);
                        for sx in xs.s0..xs.s1 {
                            let wx = axis_span_weight(xs, sx);
                            let p = sx * 3;
                            r += u64::from(srgb_to_lin[row[p] as usize]) * wx;
                            g += u64::from(srgb_to_lin[row[p + 1] as usize]) * wx;
                            b += u64::from(srgb_to_lin[row[p + 2] as usize]) * wx;
                            wxs += wx;
                        }
                        accum[dx][0] += r * wy;
                        accum[dx][1] += g * wy;
                        accum[dx][2] += b * wy;
                        accum[dx][3] += wxs * wy;
                    }
                }
                for (dx, acc) in accum.iter().enumerate() {
                    let tw = acc[3].max(1);
                    let half = tw / 2;
                    let p = (dy * dw + dx) * 3;
                    out[p] = linear_u16_to_srgb((acc[0] + half) / tw, lin_to_srgb);
                    out[p + 1] = linear_u16_to_srgb((acc[1] + half) / tw, lin_to_srgb);
                    out[p + 2] = linear_u16_to_srgb((acc[2] + half) / tw, lin_to_srgb);
                }
            }
            out
        };

        let reference_rgba_alpha =
            |src: &[u8], sw: usize, sh: usize, dw: usize, dh: usize| -> Vec<u8> {
                let x_spans = build_area_axis_spans(sw, dw);
                let y_spans = build_area_axis_spans(sh, dh);
                let mut accum = vec![[0u64; 5]; dw];
                let mut out = vec![0u8; dw * dh * 4];
                for (dy, &ys) in y_spans.iter().enumerate() {
                    accum.fill([0; 5]);
                    for sy in ys.s0..ys.s1 {
                        let wy = axis_span_weight(ys, sy);
                        let row = &src[sy * sw * 4..(sy + 1) * sw * 4];
                        for (dx, &xs) in x_spans.iter().enumerate() {
                            let (mut r, mut g, mut b, mut a, mut wxs) =
                                (0u64, 0u64, 0u64, 0u64, 0u64);
                            for sx in xs.s0..xs.s1 {
                                let wx = axis_span_weight(xs, sx);
                                let p = sx * 4;
                                let aw = u64::from(row[p + 3]) * wx;
                                r += u64::from(srgb_to_lin[row[p] as usize]) * aw;
                                g += u64::from(srgb_to_lin[row[p + 1] as usize]) * aw;
                                b += u64::from(srgb_to_lin[row[p + 2] as usize]) * aw;
                                a += aw;
                                wxs += wx;
                            }
                            accum[dx][0] += r * wy;
                            accum[dx][1] += g * wy;
                            accum[dx][2] += b * wy;
                            accum[dx][3] += a * wy;
                            accum[dx][4] += wxs * wy;
                        }
                    }
                    for (dx, acc) in accum.iter().enumerate() {
                        let tw = acc[4].max(1);
                        let a_sum = acc[3];
                        let alpha = ((a_sum + tw / 2) / tw).min(255) as u8;
                        let (r, g, b) = if a_sum > 0 {
                            let half = a_sum / 2;
                            (
                                linear_u16_to_srgb((acc[0] + half) / a_sum, lin_to_srgb),
                                linear_u16_to_srgb((acc[1] + half) / a_sum, lin_to_srgb),
                                linear_u16_to_srgb((acc[2] + half) / a_sum, lin_to_srgb),
                            )
                        } else {
                            (0, 0, 0)
                        };
                        let p = (dy * dw + dx) * 4;
                        out[p] = r;
                        out[p + 1] = g;
                        out[p + 2] = b;
                        out[p + 3] = alpha;
                    }
                }
                out
            };

        for &(sw, sh, dw, dh) in &[
            (13u32, 17u32, 5u32, 7u32),
            (199, 101, 64, 31),
            (513, 257, 128, 128),
            (32_768, 64, 128, 16),
        ] {
            let mut rgb = vec![0u8; (sw * sh * 3) as usize];
            let mut rgba_mixed = vec![0u8; (sw * sh * 4) as usize];
            let mut rgba_opaque = vec![0u8; (sw * sh * 4) as usize];
            for i in 0..(sw * sh) as usize {
                let r = ((i * 73 + 19) % 256) as u8;
                let g = ((i * 137 + 53) % 256) as u8;
                let b = ((i * 211 + 97) % 256) as u8;
                let a = if i % 7 == 0 {
                    0
                } else if i % 5 == 0 {
                    12
                } else {
                    255
                };
                rgb[i * 3] = r;
                rgb[i * 3 + 1] = g;
                rgb[i * 3 + 2] = b;
                rgba_mixed[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, a]);
                rgba_opaque[i * 4..i * 4 + 4].copy_from_slice(&[r, g, b, 255]);
            }
            assert_eq!(
                box_downsample_rgb(&rgb, sw, sh, dw, dh),
                reference_rgb(&rgb, sw as usize, sh as usize, dw as usize, dh as usize),
                "RGB mismatch for {sw}x{sh} -> {dw}x{dh}"
            );
            assert_eq!(
                box_downsample_rgba(&rgba_mixed, sw, sh, dw, dh),
                reference_rgba_alpha(
                    &rgba_mixed,
                    sw as usize,
                    sh as usize,
                    dw as usize,
                    dh as usize
                ),
                "mixed-alpha RGBA mismatch for {sw}x{sh} -> {dw}x{dh}"
            );
            let fast_opaque_rgba = box_downsample_rgba(&rgba_opaque, sw, sh, dw, dh);
            let ref_rgb = reference_rgb(&rgb, sw as usize, sh as usize, dw as usize, dh as usize);
            for px in 0..(dw * dh) as usize {
                assert_eq!(
                    &fast_opaque_rgba[px * 4..px * 4 + 3],
                    &ref_rgb[px * 3..px * 3 + 3]
                );
                assert_eq!(fast_opaque_rgba[px * 4 + 3], 255);
            }
        }
    }

    #[test]
    fn mid_mip2_base_piggyback_matches_direct_base_and_guards_mixed_alpha_and_small_axes() {
        // 1. Opaque 1024x1024 -> uses Mid mip 2 shortcut, matches direct Base luminance within 1 LSB.
        let mut opaque = RgbImage::new(1024, 1024);
        for (x, y, px) in opaque.enumerate_pixels_mut() {
            let checker = ((x / 4 + y / 4) % 2) as u8 * 255;
            *px = image::Rgb([checker, (x % 256) as u8, (y % 256) as u8]);
        }
        let dyn_opaque = DynamicImage::ImageRgb8(opaque);
        let (mid_opt, base_via_mid) =
            encode_mid_and_optional_base_tile_from_dynamic(&dyn_opaque, false, Some(false));
        let direct_base = encode_base_tile_from_dynamic(&dyn_opaque, false).unwrap();
        let base_via_mid = base_via_mid.expect("opaque >=512 piggyback base");
        assert!(mid_opt.is_some());
        assert!(!base_via_mid.has_alpha);
        for c in 0..3 {
            assert!(
                base_via_mid.avg_rgba[c].abs_diff(direct_base.avg_rgba[c]) <= 1,
                "channel {c} luminance mismatch: {} vs {}",
                base_via_mid.avg_rgba[c],
                direct_base.avg_rgba[c]
            );
        }

        // 2. Mixed-alpha 1024x1024 with thin alpha=12 cutout (< BASE_TILE_ALPHA_CUTOFF = 13):
        // MUST fall back to direct area resampling so alpha cutout parity is exact!
        let mut mixed = RgbaImage::from_pixel(1024, 1024, Rgba([220, 140, 80, 255]));
        for y in 0..16 {
            for x in 0..16 {
                mixed.put_pixel(x, y, Rgba([220, 140, 80, 0]));
            }
        }
        let dyn_mixed = DynamicImage::ImageRgba8(mixed);
        let (_, base_mixed_via_mid) =
            encode_mid_and_optional_base_tile_from_dynamic(&dyn_mixed, false, Some(false));
        let direct_mixed_base = encode_base_tile_from_dynamic(&dyn_mixed, false).unwrap();
        let base_mixed_via_mid = base_mixed_via_mid.expect("mixed piggyback base");
        assert_eq!(base_mixed_via_mid.has_alpha, direct_mixed_base.has_alpha);
        assert_eq!(base_mixed_via_mid.mips, direct_mixed_base.mips);

        // 3. Skinny 1024x256 (one axis < 512): MUST NOT reuse Mid mip 2 (direct Base exact).
        let skinny = DynamicImage::ImageRgb8(RgbImage::from_fn(1024, 256, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, ((x + y) % 256) as u8])
        }));
        let (_, base_skinny_via_mid) =
            encode_mid_and_optional_base_tile_from_dynamic(&skinny, false, Some(false));
        let direct_skinny_base = encode_base_tile_from_dynamic(&skinny, false).unwrap();
        assert_eq!(base_skinny_via_mid.unwrap().mips, direct_skinny_base.mips);

        // 4. 1024x1024 RGBA with a SINGLE alpha=254 texel: averaging 2x2 to 512x512
        // rounds (254 + 255 + 255 + 255 + 2) / 4 = 255 (opaque in mip0!), so checking
        // opacity on mip0 would falsely take the Mid mip 2 shortcut! Because opacity
        // is checked on the ORIGINAL source, Base must take the direct path (bit-exact
        // against `encode_base_tile_from_dynamic`) rather than Mid's linear mip 2.
        let mut subtle_alpha = RgbaImage::from_fn(1024, 1024, |x, y| {
            // High-frequency checkerboard so linear-light mip 2 differs from
            // direct sRGB area box resampling, proving which path ran.
            let v = if ((x ^ y) & 1) == 0 { 255 } else { 0 };
            Rgba([v, 0, 255 - v, 255])
        });
        subtle_alpha.put_pixel(0, 0, Rgba([255, 0, 0, 254]));
        // Confirm mip0 truly rounds to opaque (proving the trap this test guards).
        let mip0_check = resample_to_tile_rgba(subtle_alpha.as_raw(), 1024, 1024, MID_TILE_SIDE);
        assert_eq!(classify_surface_alpha(&mip0_check), SurfaceAlpha::Opaque);

        let dyn_subtle = DynamicImage::ImageRgba8(subtle_alpha);
        let (_, base_subtle_via_mid) =
            encode_mid_and_optional_base_tile_from_dynamic(&dyn_subtle, false, Some(false));
        let direct_subtle_base = encode_base_tile_from_dynamic(&dyn_subtle, false).unwrap();
        let base_subtle_via_mid = base_subtle_via_mid.expect("subtle alpha piggyback base");
        assert_eq!(
            base_subtle_via_mid.mips, direct_subtle_base.mips,
            "1024x1024 with single alpha=254 texel must NOT take opaque-only Mid mip 2 shortcut"
        );

        // 5. Cancellation between Mid and Base skips Base encode cleanly.
        let cancel_calls = std::cell::Cell::new(0u32);
        let (mid_c, base_c) = encode_mid_and_optional_base_tile_from_dynamic_cancellable(
            &dyn_subtle,
            false,
            Some(false),
            || {
                let n = cancel_calls.get();
                cancel_calls.set(n + 1);
                // Cancel once Mid mip loop finishes (right before Base encode).
                n >= MID_TILE_MIP_LEVELS + 3
            },
        );
        assert!(mid_c.is_some());
        assert!(
            base_c.is_none(),
            "cancellation between Mid and Base must skip Base encoding"
        );

        // 6. Decoded video frames (potentially pre-scaled by FFmpeg) must NEVER
        // take the opaque-only Mid mip 2 shortcut — Base must match direct encode bit-for-bit.
        let mut vid_rgba = vec![0u8; 512 * 512 * 4];
        for y in 0..512u32 {
            for x in 0..512u32 {
                let idx = ((y * 512 + x) * 4) as usize;
                let v = if ((x / 2 + y / 2) & 1) == 0 { 250 } else { 15 };
                vid_rgba[idx..idx + 4].copy_from_slice(&[v, (x % 256) as u8, (y % 256) as u8, 255]);
            }
        }
        let decoded_vid = DecodedImage::full(512, vid_rgba);
        let (mid_vid, base_vid) = encode_mid_and_optional_base_tile_from_decoded(
            &decoded_vid,
            Some(UVec2::new(512, 512)),
            false,
            Some(false),
        );
        let direct_vid_base =
            encode_base_tile_from_decoded(&decoded_vid, Some(UVec2::new(512, 512)), false).unwrap();
        assert!(mid_vid.is_some());
        assert_eq!(
            base_vid.expect("video piggyback base").mips,
            direct_vid_base.mips,
            "decoded video stills must always use direct Base resampling"
        );
    }

    #[test]
    fn hero_mip_piggyback_captures_unpadded_opaque_and_guards_padded_and_skinny_sources() {
        // 1. Clean unpadded 2048x2048 opaque RGB -> captures unpadded Hero mip and drops DynamicImage!
        let big = DynamicImage::ImageRgb8(RgbImage::from_fn(2048, 2048, |x, y| {
            image::Rgb([(x % 256) as u8, (y % 256) as u8, 128])
        }));
        let (_, base_opt, captured_mid, fallback_src) =
            encode_still_billboard_surface_with_piggybacks(
                big,
                2048,
                BillboardTextureFormat::Bc7,
                Some(false),
                true,
            )
            .unwrap();
        assert!(base_opt.is_some());
        assert!(
            captured_mid.is_some(),
            "unpadded 2048x2048 opaque Hero must capture intermediate mip for Mid"
        );
        assert!(
            fallback_src.is_none(),
            "full-resolution DynamicImage must be dropped once Hero mip is captured"
        );
        let mid_tile = encode_mid_tile_from_captured_mip(captured_mid.as_ref().unwrap(), false);
        assert_eq!(mid_tile.source_size, UVec2::new(2048, 2048));

        // 2. Non-multiple-of-4 (1026x1026) has BC7 edge padding -> MUST NOT capture padded Hero mip!
        let padded =
            DynamicImage::ImageRgb8(RgbImage::from_pixel(1026, 1026, image::Rgb([10, 20, 30])));
        let (_, base_opt, captured_mid, fallback_src) =
            encode_still_billboard_surface_with_piggybacks(
                padded,
                2048,
                BillboardTextureFormat::Bc7,
                Some(false),
                true,
            )
            .unwrap();
        assert!(base_opt.is_some());
        assert!(
            captured_mid.is_none(),
            "padded BC7 surface must never feed Hero mip to Mid"
        );
        assert!(
            fallback_src.is_some(),
            "padded BC7 surface must keep original DynamicImage for Mid"
        );

        // 3. Extreme aspect ratio 4096x256 (height < 512) -> mip 1 is 2048x128 (< min(256, 512) = 256!),
        // so MUST NOT shrink height below 256 before Mid!
        let skinny =
            DynamicImage::ImageRgb8(RgbImage::from_pixel(4096, 256, image::Rgb([40, 80, 120])));
        let (_, base_opt, captured_mid, fallback_src) =
            encode_still_billboard_surface_with_piggybacks(
                skinny,
                4096,
                BillboardTextureFormat::Bc7,
                Some(false),
                true,
            )
            .unwrap();
        assert!(base_opt.is_some());
        assert!(
            captured_mid.is_none(),
            "4096x256 must not undersample height below 256 for Mid"
        );
        assert!(fallback_src.is_some());
    }

    #[cfg(unix)]
    #[test]
    fn decode_video_still_hanging_stand_in_times_out_and_cleans_up() {
        use crate::ffmpeg_pipe::test_support::{
            describe_process_state, is_process_gone, read_recorded_pids, run_with_watchdog,
            wait_until_process_gone, write_script, PidFileCleanupGuard,
        };

        let dir = TempDirGuard::new("spatial_viewer_video_still_hang");
        let pid_file = dir.path().join("pids.txt");
        let _cleanup = PidFileCleanupGuard(pid_file.clone());
        let script = dir.path().join("fake_ffmpeg.sh");
        write_script(
            &script,
            &format!(
                "#!/bin/sh\nsleep 30 &\nchild=$!\nprintf '%s\\n%s\\n' \"$$\" \"$child\" > \"{tmp}\" && mv \"{tmp}\" \"{dst}\"\nwait\n",
                tmp = dir.path().join("pids.tmp").display(),
                dst = pid_file.display(),
            ),
        );
        let fake_video = dir.path().join("hang.mp4");
        std::fs::write(&fake_video, b"synthetic").expect("write dummy video");

        let timeout = Duration::from_millis(750);
        let started = Instant::now();
        let script_clone = script.clone();
        let video_clone = fake_video.clone();
        let error = run_with_watchdog(
            Duration::from_secs(10),
            "decode_video_still hanging stand-in",
            move || {
                decode_video_still_with(script_clone.as_os_str(), timeout, &video_clone, 1.0, 64)
            },
        )
        .expect_err("hanging stand-in must return an error");
        let elapsed = started.elapsed();

        assert!(
            error.downcast_ref::<CommandTimedOut>().is_some(),
            "expected CommandTimedOut, got: {error:#}"
        );
        let top_message = error.to_string();
        assert!(
            top_message.contains("hang.mp4") && top_message.contains("0.8s"),
            "outermost error message must name file and timeout, got: {top_message}"
        );
        assert!(
            elapsed >= timeout * 2 / 3,
            "returned too early ({elapsed:?}) for timeout {timeout:?}"
        );
        assert!(
            elapsed < timeout + Duration::from_secs(2),
            "returned too late ({elapsed:?}) for timeout {timeout:?}"
        );

        let pids = read_recorded_pids(&pid_file);
        assert_eq!(
            pids.len(),
            2,
            "expected parent and background child PIDs in {}",
            pid_file.display()
        );
        assert!(
            is_process_gone(pids[0]),
            "direct stand-in process was not reaped: {}",
            describe_process_state(pids[0])
        );
        assert!(
            wait_until_process_gone(pids[1], Duration::from_secs(2)),
            "background child process was left behind: {}",
            describe_process_state(pids[1])
        );
    }

    #[cfg(unix)]
    #[test]
    fn decode_video_still_skips_fallback_after_seek_timeout() {
        use crate::ffmpeg_pipe::test_support::{
            assert_single_pid_reaped, run_with_watchdog, write_script, PidFileCleanupGuard,
        };

        let dir = TempDirGuard::new("spatial_viewer_video_still_one_attempt");
        let seek_pid_file = dir.path().join("seek_pid.txt");
        let fallback_pid_file = dir.path().join("fallback_pid.txt");
        let _cleanup_seek = PidFileCleanupGuard(seek_pid_file.clone());
        let _cleanup_fallback = PidFileCleanupGuard(fallback_pid_file.clone());
        let script = dir.path().join("count_and_hang.sh");
        write_script(
            &script,
            &format!(
                "#!/bin/sh\nfor arg in \"$@\"; do\n  if [ \"$arg\" = \"-ss\" ]; then\n    printf '%s\\n' \"$$\" > \"{stmp}\" && mv \"{stmp}\" \"{sdst}\"\n    sleep 30\n  fi\ndone\nprintf '%s\\n' \"$$\" > \"{ftmp}\" && mv \"{ftmp}\" \"{fdst}\"\nsleep 30\n",
                stmp = dir.path().join("seek.tmp").display(),
                sdst = seek_pid_file.display(),
                ftmp = dir.path().join("fallback.tmp").display(),
                fdst = fallback_pid_file.display(),
            ),
        );
        let fake_video = dir.path().join("seek_hang.mp4");
        std::fs::write(&fake_video, b"synthetic").expect("write dummy video");

        let timeout = Duration::from_millis(750);
        let script_clone = script.clone();
        let video_clone = fake_video.clone();
        let error = run_with_watchdog(
            Duration::from_secs(10),
            "decode_video_still seek timeout skip",
            move || {
                decode_video_still_with(script_clone.as_os_str(), timeout, &video_clone, 5.0, 64)
            },
        )
        .expect_err("hanging seek must return an error");
        assert!(error.downcast_ref::<CommandTimedOut>().is_some());

        assert!(
            !fallback_pid_file.exists(),
            "timeout on seek must not launch a fallback attempt"
        );
        assert_single_pid_reaped(&seek_pid_file, "seek-timeout skip");
    }

    #[cfg(unix)]
    #[test]
    fn decode_video_still_shares_budget_across_seek_failure_and_fallback() {
        use crate::ffmpeg_pipe::test_support::{
            assert_single_pid_reaped, run_with_watchdog, write_script, PidFileCleanupGuard,
        };

        let dir = TempDirGuard::new("spatial_viewer_video_still_shared_budget");
        let seek_pid_file = dir.path().join("seek_pid.txt");
        let fallback_pid_file = dir.path().join("fallback_pid.txt");
        let _cleanup_seek = PidFileCleanupGuard(seek_pid_file.clone());
        let _cleanup_fallback = PidFileCleanupGuard(fallback_pid_file.clone());
        let script = dir.path().join("slow_seek_then_hang.sh");
        // Seek sleeps 0.7s then exits 1; fallback hangs. With a 1.2s total
        // budget, a shared budget finishes near 1.2s while an unshared budget
        // would take at least 1.9s.
        write_script(
            &script,
            &format!(
                "#!/bin/sh\nfor arg in \"$@\"; do\n  if [ \"$arg\" = \"-ss\" ]; then\n    printf '%s\\n' \"$$\" > \"{stmp}\" && mv \"{stmp}\" \"{sdst}\"\n    sleep 0.7\n    exit 1\n  fi\ndone\nprintf '%s\\n' \"$$\" > \"{ftmp}\" && mv \"{ftmp}\" \"{fdst}\"\nsleep 30\n",
                stmp = dir.path().join("seek.tmp").display(),
                sdst = seek_pid_file.display(),
                ftmp = dir.path().join("fallback.tmp").display(),
                fdst = fallback_pid_file.display(),
            ),
        );
        let fake_video = dir.path().join("shared_budget.mp4");
        std::fs::write(&fake_video, b"synthetic").expect("write dummy video");

        let timeout = Duration::from_millis(1200);
        let started = Instant::now();
        let script_clone = script.clone();
        let video_clone = fake_video.clone();
        let error = run_with_watchdog(
            Duration::from_secs(10),
            "decode_video_still shared budget",
            move || {
                decode_video_still_with(script_clone.as_os_str(), timeout, &video_clone, 5.0, 64)
            },
        )
        .expect_err("hanging fallback must time out within shared budget");
        let elapsed = started.elapsed();

        assert!(
            error.downcast_ref::<CommandTimedOut>().is_some(),
            "expected CommandTimedOut, got: {error:#}"
        );
        let top_message = error.to_string();
        assert!(
            top_message.contains("shared_budget.mp4") && top_message.contains("1.2s"),
            "outermost timeout error must name file and full budget, got: {top_message}"
        );
        assert!(
            elapsed < Duration::from_millis(1650),
            "shared budget exceeded (would indicate unshared per-attempt budget): {elapsed:?}"
        );

        assert_single_pid_reaped(&seek_pid_file, "shared-budget seek attempt");
        assert_single_pid_reaped(&fallback_pid_file, "shared-budget fallback attempt");
    }

    #[cfg(unix)]
    #[test]
    fn decode_video_still_succeeds_from_stand_in() {
        use crate::ffmpeg_pipe::test_support::write_script;

        let dir = TempDirGuard::new("spatial_viewer_video_still_ok");
        let side = video_decode_side(64);
        let frame_bytes = side as usize * side as usize * 4;
        let script = dir.path().join("emit_frame.sh");
        write_script(
            &script,
            &format!(
                "#!/bin/sh\nprintf 'RGBA'\ndd if=/dev/zero bs={} count=1 2>/dev/null\n",
                frame_bytes - 4
            ),
        );
        let fake_video = dir.path().join("ok.mp4");
        std::fs::write(&fake_video, b"synthetic").expect("write dummy video");

        let decoded = decode_video_still_with(
            script.as_os_str(),
            Duration::from_secs(5),
            &fake_video,
            1.0,
            64,
        )
        .expect("stand-in returning one frame must succeed");
        assert_eq!(decoded.side, side);
        assert_eq!(decoded.rgba.len(), frame_bytes);
        assert_eq!(&decoded.rgba[..4], b"RGBA");
        assert!(decoded.video_letterboxed);
    }

    #[cfg(unix)]
    #[test]
    fn decode_video_still_falls_back_to_first_frame_on_seek_miss() {
        use crate::ffmpeg_pipe::test_support::write_script;

        let dir = TempDirGuard::new("spatial_viewer_video_still_fallback");
        let side = video_decode_side(64);
        let frame_bytes = side as usize * side as usize * 4;
        let script = dir.path().join("seek_miss.sh");
        write_script(
            &script,
            &format!(
                "#!/bin/sh\nfor arg in \"$@\"; do\n  if [ \"$arg\" = \"-ss\" ]; then\n    exit 1\n  fi\ndone\ndd if=/dev/zero bs={frame_bytes} count=1 2>/dev/null\n"
            ),
        );
        let fake_video = dir.path().join("short.mp4");
        std::fs::write(&fake_video, b"synthetic").expect("write dummy video");

        let decoded = decode_video_still_with(
            script.as_os_str(),
            Duration::from_secs(5),
            &fake_video,
            10.0,
            64,
        )
        .expect("seek miss must fall back to first frame");
        assert_eq!(decoded.side, side);
        assert_eq!(decoded.rgba.len(), frame_bytes);
    }

    #[cfg(unix)]
    #[test]
    fn decode_video_still_rejects_empty_and_truncated_stdout_on_exit_zero() {
        use crate::ffmpeg_pipe::test_support::write_script;

        let dir = TempDirGuard::new("spatial_viewer_video_still_short");
        let side = video_decode_side(64);
        let frame_bytes = side as usize * side as usize * 4;
        let fake_video = dir.path().join("short_out.mp4");
        std::fs::write(&fake_video, b"synthetic").expect("write dummy video");

        for (name, bytes) in [("empty.sh", 0usize), ("partial.sh", frame_bytes - 1)] {
            let script = dir.path().join(name);
            let body = if bytes == 0 {
                "#!/bin/sh\nexit 0\n".to_owned()
            } else {
                format!("#!/bin/sh\ndd if=/dev/zero bs={bytes} count=1 2>/dev/null\n")
            };
            write_script(&script, &body);

            let error = decode_video_still_with(
                script.as_os_str(),
                Duration::from_secs(5),
                &fake_video,
                0.0,
                64,
            )
            .expect_err("short stdout must fail");
            assert!(
                error.downcast_ref::<CommandTimedOut>().is_none(),
                "short stdout must not be classified as timeout: {error:#}"
            );
            assert!(
                format!("{error:#}").contains("no frame"),
                "unexpected error for {name}: {error:#}"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn decode_video_still_bounds_stderr_and_stdout_on_failure() {
        use crate::ffmpeg_pipe::test_support::write_script;

        let dir = TempDirGuard::new("spatial_viewer_video_still_bounded_err");
        let script = dir.path().join("noisy_fail.sh");
        // Write >2 MiB to stderr BEFORE stdout to prove concurrent draining
        // prevents pipe deadlock while the caller waits on stdout.
        write_script(
            &script,
            "#!/bin/sh\nprintf 'STDERR_SENTINEL_PREFIX\\n' >&2\ndd if=/dev/zero bs=65536 count=32 2>/dev/null | tr '\\0' 'e' >&2\ndd if=/dev/zero bs=65536 count=32 2>/dev/null\nexit 1\n",
        );
        let fake_video = dir.path().join("noisy.mp4");
        std::fs::write(&fake_video, b"synthetic").expect("write dummy video");

        let error = decode_video_still_with(
            script.as_os_str(),
            Duration::from_secs(10),
            &fake_video,
            0.0,
            64,
        )
        .expect_err("noisy failure must return Err");
        assert!(
            error.downcast_ref::<CommandTimedOut>().is_none(),
            "noisy failure must not time out: {error:#}"
        );
        let full = format!("{error:#}");
        assert!(
            full.contains("STDERR_SENTINEL_PREFIX"),
            "leading stderr must be preserved, got len={}",
            full.len()
        );
        assert!(
            full.len() <= 16 * 1024 + 1024,
            "error message must stay bounded near 16 KiB, got {} bytes",
            full.len()
        );
    }

    #[cfg(unix)]
    #[test]
    fn decode_video_still_times_out_on_endless_stdout_and_cleans_up() {
        use crate::ffmpeg_pipe::test_support::{
            assert_single_pid_reaped, run_with_watchdog, write_script, PidFileCleanupGuard,
        };

        let dir = TempDirGuard::new("spatial_viewer_video_still_endless");
        let pid_file = dir.path().join("pids.txt");
        let _cleanup = PidFileCleanupGuard(pid_file.clone());
        let script = dir.path().join("endless_stdout.sh");
        write_script(
            &script,
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$$\" > \"{tmp}\" && mv \"{tmp}\" \"{dst}\"\nexec cat /dev/zero\n",
                tmp = dir.path().join("pids.tmp").display(),
                dst = pid_file.display(),
            ),
        );
        let fake_video = dir.path().join("endless.mp4");
        std::fs::write(&fake_video, b"synthetic").expect("write dummy video");

        let timeout = Duration::from_millis(750);
        let started = Instant::now();
        let script_clone = script.clone();
        let video_clone = fake_video.clone();
        let error = run_with_watchdog(
            Duration::from_secs(10),
            "decode_video_still endless stdout",
            move || {
                decode_video_still_with(script_clone.as_os_str(), timeout, &video_clone, 0.0, 64)
            },
        )
        .expect_err("endless stdout must time out");
        assert!(error.downcast_ref::<CommandTimedOut>().is_some());
        assert!(started.elapsed() < timeout + Duration::from_secs(2));
        assert_single_pid_reaped(&pid_file, "endless stdout");
    }

    #[cfg(unix)]
    #[test]
    fn decode_video_still_close_stdout_then_hang_times_out_and_cleans_up() {
        use crate::ffmpeg_pipe::test_support::{
            assert_single_pid_reaped, run_with_watchdog, write_script, PidFileCleanupGuard,
        };

        let dir = TempDirGuard::new("spatial_viewer_video_still_close_stdout");
        let pid_file = dir.path().join("pids.txt");
        let closed_marker = dir.path().join("stdout_closed");
        let _cleanup = PidFileCleanupGuard(pid_file.clone());
        let side = video_decode_side(64);
        let frame_bytes = side as usize * side as usize * 4;
        let script = dir.path().join("frame_then_hang.sh");
        write_script(
            &script,
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$$\" > \"{tmp}\" && mv \"{tmp}\" \"{dst}\"\ndd if=/dev/zero bs={frame_bytes} count=1 2>/dev/null\nexec 1>&-\n: > \"{closed}\"\nsleep 30\n",
                tmp = dir.path().join("pids.tmp").display(),
                dst = pid_file.display(),
                closed = closed_marker.display(),
            ),
        );
        let fake_video = dir.path().join("close_stdout.mp4");
        std::fs::write(&fake_video, b"synthetic").expect("write dummy video");

        let timeout = Duration::from_millis(750);
        let started = Instant::now();
        let script_clone = script.clone();
        let video_clone = fake_video.clone();
        let error = run_with_watchdog(
            Duration::from_secs(10),
            "decode_video_still close stdout then hang",
            move || {
                decode_video_still_with(script_clone.as_os_str(), timeout, &video_clone, 0.0, 64)
            },
        )
        .expect_err("stand-in hanging after closing stdout must time out");
        assert!(error.downcast_ref::<CommandTimedOut>().is_some());
        assert!(
            closed_marker.exists(),
            "stand-in must have closed stdout before timing out so the post-EOF wait loop ran"
        );
        assert!(started.elapsed() < timeout + Duration::from_secs(2));
        assert_single_pid_reaped(&pid_file, "close stdout then hang");
    }

    #[test]
    fn large_sub_2x_rgba_downscale_routes_to_bounded_box_resampler() {
        // 6000x4000 -> 3540x2360 triangle resize would allocate ~226 MiB float
        // horizontal buffer (~339 MiB total); bounded box resampler avoids it.
        assert!(should_use_box_downsample_rgba(6000, 4000, 3540, 2360));
        // Smaller sub-2x downscales stay well under 256 MiB and keep triangle resize.
        assert!(!should_use_box_downsample_rgba(1600, 1200, 1200, 900));
        // >= 2x downscales on both axes always use exact-area box downsampling.
        assert!(should_use_box_downsample_rgba(2000, 1000, 1000, 500));
    }
}
