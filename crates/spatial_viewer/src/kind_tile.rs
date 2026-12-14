//! The face of an item that has no picture of its own, and procedural status
//! cards for queued, generating, and failed placeholders.
//!
//! A host can list things the viewer cannot draw directly: a document, a sound,
//! a file whose thumbnail failed, or a reactive placeholder waiting for media.
//! Instead of dropping them, the viewer draws a procedural tile named by the
//! item's `face_label` (or its file name). A tile depends only on its kind or
//! quantized status card fields, so identical cards share cached pixel buffers.

use std::collections::{HashMap, VecDeque};
use std::path::Path;
use std::sync::{Arc, Mutex, OnceLock};

use ab_glyph::{point, Font, PxScale, ScaleFont};
use spatial_api::{PointStatus, ProjectionPoint};

use crate::image_loading::BillboardPoint;
use crate::label_font::{load_label_font, LabelFont};
use crate::media_decode::DecodedImage;

/// Side of a tile's texture, in texels. A multiple of the block size, so it
/// encodes as any surface does.
pub(crate) const TILE_SIDE: u32 = 256;
/// Number of discrete progress buckets spanning `0.0..=1.0` (5% per step).
pub(crate) const PROGRESS_BUCKET_COUNT: u8 = 20;
/// Maximum cached status-card RGBA buffers kept in memory at once.
const STATUS_CARD_CACHE_CAPACITY: usize = 128;
/// Characters of a label a tile shows before it is cut.
const LABEL_CHARS: usize = 44;
const LABEL_LINE_CHARS: usize = 16;
const LABEL_LINES: usize = 3;
const GENERATING_LABEL_LINES: usize = 2;

/// What kind of thing a generic tile stands for, which sets its color and badge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TileKind {
    /// The short text on the badge: `PDF`, `AUDIO`, the file's extension.
    pub badge: String,
    /// Where on the color wheel the tile sits, 0 to 359.
    hue: u16,
}

/// Lifecycle states rendered as procedural status cards.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum StatusCardKind {
    Queued,
    Generating,
    Failed,
}

impl StatusCardKind {
    pub(crate) const fn badge(self) -> &'static str {
        match self {
            Self::Queued => "QUEUED",
            Self::Generating => "GENERATING",
            Self::Failed => "FAILED",
        }
    }
}

/// Cache key for rendered [`StatusCardFace`] RGBA pixel buffers.
///
/// Progress is quantized into discrete buckets so frequent progress updates
/// do not thrash texture allocations or GPU uploads.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct StatusCardCacheKey {
    pub status: StatusCardKind,
    pub progress_bucket: Option<u8>,
    pub label_hash: u64,
}

/// Procedural status card parameters for a queued, generating, or failed item.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct StatusCardFace {
    pub status: StatusCardKind,
    pub label: Arc<str>,
    /// Quantized progress bucket in `0..=PROGRESS_BUCKET_COUNT` while
    /// `status == StatusCardKind::Generating` and finite progress is supplied.
    pub progress_bucket: Option<u8>,
}

impl StatusCardFace {
    pub(crate) fn new(
        status: StatusCardKind,
        label: impl Into<Arc<str>>,
        progress: Option<f32>,
    ) -> Self {
        let progress_bucket = match status {
            StatusCardKind::Generating => quantize_progress(progress),
            StatusCardKind::Queued | StatusCardKind::Failed => None,
        };
        Self {
            status,
            label: label.into(),
            progress_bucket,
        }
    }

    /// Rounded percentage (`0..=100`) represented by [`Self::progress_bucket`].
    pub(crate) fn progress_pct(&self) -> Option<u8> {
        self.progress_bucket.map(|bucket| {
            ((u16::from(bucket.min(PROGRESS_BUCKET_COUNT)) * 100)
                / u16::from(PROGRESS_BUCKET_COUNT)) as u8
        })
    }

    pub(crate) fn cache_key(&self) -> StatusCardCacheKey {
        StatusCardCacheKey {
            status: self.status,
            progress_bucket: self.progress_bucket,
            label_hash: label_hash(&self.label),
        }
    }
}

/// Everything a tile is drawn from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum TileFace {
    /// Generic kind card for a ready item that has no image/video face.
    Kind { kind: TileKind, label: Arc<str> },
    /// Lifecycle status card for queued, generating, or failed placeholders.
    StatusCard(StatusCardFace),
}

impl TileFace {
    #[cfg(test)]
    pub(crate) fn badge(&self) -> &str {
        match self {
            Self::Kind { kind, .. } => &kind.badge,
            Self::StatusCard(card) => card.status.badge(),
        }
    }

    #[cfg(test)]
    pub(crate) fn label(&self) -> &str {
        match self {
            Self::Kind { label, .. } => label,
            Self::StatusCard(card) => &card.label,
        }
    }

    #[cfg(test)]
    pub(crate) fn status_card(&self) -> Option<&StatusCardFace> {
        match self {
            Self::StatusCard(card) => Some(card),
            Self::Kind { .. } => None,
        }
    }
}

/// Quantizes normalized progress (`0.0..=1.0`) into `0..=PROGRESS_BUCKET_COUNT`
/// (5% increments). Non-finite values yield `None`.
pub(crate) fn quantize_progress(progress: Option<f32>) -> Option<u8> {
    let value = progress.filter(|v| v.is_finite())?;
    let clamped = value.clamp(0.0, 1.0);
    Some((clamped * f32::from(PROGRESS_BUCKET_COUNT)).round() as u8)
}

/// Deterministic 64-bit FNV-1a hash of a card label for [`StatusCardCacheKey`].
pub(crate) fn label_hash(label: &str) -> u64 {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;
    label.bytes().fold(OFFSET_BASIS, |hash, byte| {
        (hash ^ u64::from(byte)).wrapping_mul(PRIME)
    })
}

/// The media types the viewer draws a picture of.
fn is_pictured_type(media_type: &str) -> bool {
    matches!(media_type, "image" | "video")
}

/// Whether `point` is drawn from a procedural tile rather than a decoded media
/// file: ready items without a picture, queued/failed placeholders, and
/// generating placeholders that do not yet carry a live preview file.
pub(crate) fn needs_tile(point: &ProjectionPoint) -> bool {
    if point.media_type == "query" {
        return false;
    }
    match point.status {
        PointStatus::Queued | PointStatus::Failed => true,
        PointStatus::Generating | PointStatus::Ready => point.display_face_path().is_none(),
        PointStatus::Unexplored | PointStatus::Unknown => false,
    }
}

/// The last component of `path`, whichever separator it uses.
fn display_file_name(path: &str) -> Option<String> {
    let name = path
        .trim_end_matches(['/', '\\'])
        .rsplit(['/', '\\'])
        .next()
        .filter(|name| !name.is_empty())?;
    Some(name.to_owned())
}

/// The text a generic kind tile carries: the host's `face_label` when it gave
/// one, else the file name, else the media type.
pub(crate) fn tile_label(point: &ProjectionPoint) -> String {
    let named = point
        .face_label
        .as_deref()
        .map(str::trim)
        .filter(|label| !label.is_empty())
        .map(str::to_owned);
    named
        .or_else(|| display_file_name(&point.path))
        .unwrap_or_else(|| {
            if point.media_type.is_empty() {
                "item".to_owned()
            } else {
                point.media_type.clone()
            }
        })
}

/// The subtitle text on a status card: the host's `face_label` when non-empty,
/// else the file name when present, else empty so the header badge stands alone.
fn status_card_label(point: &ProjectionPoint) -> String {
    point
        .face_label
        .as_deref()
        .map(str::trim)
        .filter(|label| !label.is_empty())
        .map(str::to_owned)
        .or_else(|| display_file_name(&point.path))
        .unwrap_or_default()
}

fn tile_kind(point: &ProjectionPoint) -> TileKind {
    let extension = Path::new(&point.path)
        .extension()
        .map(|extension| extension.to_string_lossy().to_ascii_uppercase())
        .filter(|extension| !extension.is_empty() && extension.chars().count() <= 5);
    let badge = if !point.media_type.is_empty()
        && (!is_pictured_type(&point.media_type) || point.path.is_empty())
    {
        point
            .media_type
            .to_ascii_uppercase()
            .chars()
            .take(8)
            .collect()
    } else {
        extension.unwrap_or_else(|| "ITEM".to_owned())
    };
    // The hue comes from the badge, so every item of a kind matches.
    let hue = badge.bytes().fold(7_u32, |hash, byte| {
        hash.wrapping_mul(31).wrapping_add(u32::from(byte))
    }) % 360;
    TileKind {
        badge,
        hue: hue as u16,
    }
}

/// The tile `point` is drawn as, or `None` when it has a picture or live
/// preview to decode (or is an unexplored/query marker).
pub(crate) fn face_for(point: &ProjectionPoint) -> Option<TileFace> {
    if !needs_tile(point) {
        return None;
    }
    let status_kind = match point.status {
        PointStatus::Queued => Some(StatusCardKind::Queued),
        PointStatus::Generating => Some(StatusCardKind::Generating),
        PointStatus::Failed => Some(StatusCardKind::Failed),
        PointStatus::Ready | PointStatus::Unexplored | PointStatus::Unknown => None,
    };
    if let Some(status) = status_kind {
        let label = status_card_label(point);
        return Some(TileFace::StatusCard(StatusCardFace::new(
            status,
            label.as_str(),
            point.progress,
        )));
    }
    Some(TileFace::Kind {
        kind: tile_kind(point),
        label: Arc::from(tile_label(point).as_str()),
    })
}

fn hsv_to_rgb(hue: u16, saturation: f32, value: f32) -> [u8; 3] {
    let chroma = value * saturation;
    let sector = f32::from(hue % 360) / 60.0;
    let x = chroma * (1.0 - (sector % 2.0 - 1.0).abs());
    let (red, green, blue) = match sector as u32 {
        0 => (chroma, x, 0.0),
        1 => (x, chroma, 0.0),
        2 => (0.0, chroma, x),
        3 => (0.0, x, chroma),
        4 => (x, 0.0, chroma),
        _ => (chroma, 0.0, x),
    };
    let lift = value - chroma;
    [red, green, blue].map(|channel| ((channel + lift) * 255.0).round() as u8)
}

fn tile_font() -> &'static LabelFont {
    static FONT: OnceLock<LabelFont> = OnceLock::new();
    FONT.get_or_init(load_label_font)
}

fn text_width(font: &LabelFont, size: f32, text: &str) -> f32 {
    let scale = PxScale::from(size);
    text.chars()
        .map(|character| {
            let (face, glyph_id) = font.resolve(character);
            face.as_scaled(scale).h_advance(glyph_id)
        })
        .sum()
}

/// Draws `text` with its left edge at `x` and baseline at `y` using the shared
/// [`LabelFont`] fallback chain.
fn draw_text(
    pixels: &mut [u8],
    font: &LabelFont,
    size: f32,
    x: f32,
    baseline: f32,
    text: &str,
    ink: [u8; 3],
) {
    let scale = PxScale::from(size);
    let mut cursor = x;
    for character in text.chars() {
        let (face, glyph_id) = font.resolve(character);
        let scaled = face.as_scaled(scale);
        let glyph = glyph_id.with_scale_and_position(scale, point(cursor, baseline));
        cursor += scaled.h_advance(glyph_id);
        let Some(outline) = face.outline_glyph(glyph) else {
            continue;
        };
        let bounds = outline.px_bounds();
        outline.draw(|dx, dy, coverage| {
            let px = bounds.min.x as i64 + i64::from(dx);
            let py = bounds.min.y as i64 + i64::from(dy);
            if px < 0 || py < 0 || px >= i64::from(TILE_SIDE) || py >= i64::from(TILE_SIDE) {
                return;
            }
            let at = (py as usize * TILE_SIDE as usize + px as usize) * 4;
            for channel in 0..3 {
                let under = f32::from(pixels[at + channel]);
                let over = f32::from(ink[channel]);
                pixels[at + channel] = (under + (over - under) * coverage).round() as u8;
            }
        });
    }
}

fn fill_rect(pixels: &mut [u8], x0: usize, y0: usize, x1: usize, y1: usize, rgb: [u8; 3]) {
    let side = TILE_SIDE as usize;
    let x0 = x0.min(side);
    let x1 = x1.min(side);
    let y0 = y0.min(side);
    let y1 = y1.min(side);
    for y in y0..y1 {
        let row = y * side;
        for x in x0..x1 {
            let at = (row + x) * 4;
            pixels[at] = rgb[0];
            pixels[at + 1] = rgb[1];
            pixels[at + 2] = rgb[2];
            pixels[at + 3] = 255;
        }
    }
}

fn stroke_rect(
    pixels: &mut [u8],
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    thickness: usize,
    rgb: [u8; 3],
) {
    if x1 <= x0 || y1 <= y0 || thickness == 0 {
        return;
    }
    let t = thickness.min((x1 - x0) / 2).min((y1 - y0) / 2).max(1);
    fill_rect(pixels, x0, y0, x1, y0 + t, rgb);
    fill_rect(pixels, x0, y1 - t, x1, y1, rgb);
    fill_rect(pixels, x0, y0, x0 + t, y1, rgb);
    fill_rect(pixels, x1 - t, y0, x1, y1, rgb);
}

fn fill_vertical_card_background(
    top: [u8; 3],
    bottom: [u8; 3],
    border: [u8; 3],
    border_px: usize,
) -> Vec<u8> {
    let side = TILE_SIDE as usize;
    let mut pixels = vec![255_u8; side * side * 4];
    for y in 0..side {
        let blend = y as f32 / (side - 1) as f32;
        for x in 0..side {
            let edge =
                x < border_px || y < border_px || x >= side - border_px || y >= side - border_px;
            let at = (y * side + x) * 4;
            for channel in 0..3 {
                pixels[at + channel] = if edge {
                    border[channel]
                } else {
                    (f32::from(top[channel]) * (1.0 - blend) + f32::from(bottom[channel]) * blend)
                        .round() as u8
                };
            }
        }
    }
    pixels
}

/// Splits `label` into at most [`LABEL_LINES`] lines of
/// [`LABEL_LINE_CHARS`] characters, cutting on spaces where it can, and
/// ending in an ellipsis when it does not all fit.
pub(crate) fn wrap_label(label: &str) -> Vec<String> {
    wrap_label_lines(label, LABEL_LINES)
}

fn wrap_label_lines(label: &str, max_lines: usize) -> Vec<String> {
    let shortened: String = if label.chars().count() > LABEL_CHARS {
        let kept: String = label.chars().take(LABEL_CHARS - 1).collect();
        format!("{kept}\u{2026}")
    } else {
        label.to_owned()
    };
    let mut lines: Vec<String> = Vec::new();
    let mut current = String::new();
    for word in shortened.split_whitespace() {
        let mut word = word.to_owned();
        while word.chars().count() > LABEL_LINE_CHARS {
            if !current.is_empty() {
                lines.push(std::mem::take(&mut current));
            }
            let head: String = word.chars().take(LABEL_LINE_CHARS).collect();
            word = word.chars().skip(LABEL_LINE_CHARS).collect();
            lines.push(head);
        }
        let joined = if current.is_empty() {
            word.clone()
        } else {
            format!("{current} {word}")
        };
        if joined.chars().count() <= LABEL_LINE_CHARS {
            current = joined;
        } else {
            lines.push(std::mem::take(&mut current));
            current = word;
        }
    }
    if !current.is_empty() {
        lines.push(current);
    }
    if lines.len() > max_lines {
        lines.truncate(max_lines);
        if let Some(last) = lines.last_mut() {
            let kept: String = last.chars().take(LABEL_LINE_CHARS - 1).collect();
            *last = format!("{kept}\u{2026}");
        }
    }
    lines
}

struct StatusCardCacheEntry {
    label: Arc<str>,
    rgba: Arc<[u8]>,
}

/// Bounded cache of rendered [`StatusCardFace`] RGBA pixel buffers keyed by
/// [`StatusCardCacheKey`].
pub(crate) struct StatusCardCache {
    capacity: usize,
    entries: HashMap<StatusCardCacheKey, StatusCardCacheEntry>,
    order: VecDeque<StatusCardCacheKey>,
    #[cfg(test)]
    hits: u64,
    #[cfg(test)]
    misses: u64,
}

impl StatusCardCache {
    pub(crate) fn new(capacity: usize) -> Self {
        Self {
            capacity: capacity.max(1),
            entries: HashMap::new(),
            order: VecDeque::new(),
            #[cfg(test)]
            hits: 0,
            #[cfg(test)]
            misses: 0,
        }
    }

    /// Returns a shared RGBA buffer for `card`, rendering once per distinct
    /// `(status, progress_bucket, label_hash)` (with exact label verification).
    pub(crate) fn get_or_render(&mut self, card: &StatusCardFace) -> Arc<[u8]> {
        let key = card.cache_key();
        if let Some(entry) = self.entries.get(&key) {
            if entry.label == card.label {
                #[cfg(test)]
                {
                    self.hits += 1;
                }
                return entry.rgba.clone();
            }
        }
        #[cfg(test)]
        {
            self.misses += 1;
        }
        let rgba: Arc<[u8]> = render_status_card_rgba(card).into();
        if !self.entries.contains_key(&key) {
            while self.entries.len() >= self.capacity {
                let Some(evicted) = self.order.pop_front() else {
                    break;
                };
                self.entries.remove(&evicted);
            }
            self.order.push_back(key);
        }
        self.entries.insert(
            key,
            StatusCardCacheEntry {
                label: card.label.clone(),
                rgba: rgba.clone(),
            },
        );
        rgba
    }

    #[cfg(test)]
    pub(crate) fn len(&self) -> usize {
        self.entries.len()
    }

    #[cfg(test)]
    pub(crate) fn hits(&self) -> u64 {
        self.hits
    }

    #[cfg(test)]
    pub(crate) fn misses(&self) -> u64 {
        self.misses
    }
}

fn global_status_card_cache() -> &'static Mutex<StatusCardCache> {
    static CACHE: OnceLock<Mutex<StatusCardCache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(StatusCardCache::new(STATUS_CARD_CACHE_CAPACITY)))
}

fn render_status_card_rgba(card: &StatusCardFace) -> Vec<u8> {
    let font = tile_font();
    let side = TILE_SIDE as usize;
    let border_px = 4;

    match card.status {
        StatusCardKind::Queued => {
            // Crisp slate-blue palette aligned with `scores.rs` Queued accent.
            let mut pixels = fill_vertical_card_background(
                [26, 39, 52],
                [17, 25, 35],
                [92, 166, 186],
                border_px,
            );
            fill_rect(
                &mut pixels,
                border_px,
                border_px,
                side - border_px,
                14,
                [133, 209, 222],
            );

            // Subtle pill framing around the header badge.
            fill_rect(&mut pixels, 32, 42, side - 32, 96, [34, 55, 71]);
            stroke_rect(&mut pixels, 32, 42, side - 32, 96, 2, [110, 184, 200]);

            let badge = card.status.badge();
            let badge_size = 36.0;
            let badge_width = text_width(font, badge_size, badge);
            draw_text(
                &mut pixels,
                font,
                badge_size,
                ((TILE_SIDE as f32 - badge_width) * 0.5).max(8.0),
                81.0,
                badge,
                [232, 246, 250],
            );

            // Three crisp queue pips so an unlabelled queued card reads clearly.
            for (idx, tint) in [[133, 209, 222], [94, 160, 178], [62, 110, 128]]
                .into_iter()
                .enumerate()
            {
                let x0 = 94 + idx * 28;
                fill_rect(&mut pixels, x0, 118, x0 + 12, 130, tint);
            }

            for (row, line) in wrap_label(&card.label).iter().enumerate() {
                let width = text_width(font, 24.0, line);
                draw_text(
                    &mut pixels,
                    font,
                    24.0,
                    ((TILE_SIDE as f32 - width) * 0.5).max(8.0),
                    166.0 + row as f32 * 28.0,
                    line,
                    [194, 214, 224],
                );
            }
            pixels
        }
        StatusCardKind::Generating => {
            // Warm amber palette aligned with `scores.rs` Generating accent.
            let mut pixels = fill_vertical_card_background(
                [48, 36, 22],
                [29, 21, 14],
                [214, 152, 68],
                border_px,
            );
            fill_rect(
                &mut pixels,
                border_px,
                border_px,
                side - border_px,
                14,
                [245, 171, 77],
            );

            let badge = card.status.badge();
            let badge_size = 32.0;
            let badge_width = text_width(font, badge_size, badge);
            draw_text(
                &mut pixels,
                font,
                badge_size,
                ((TILE_SIDE as f32 - badge_width) * 0.5).max(8.0),
                74.0,
                badge,
                [252, 241, 224],
            );

            // Horizontal progress bar track.
            let bar_x0 = 28;
            let bar_x1 = side - 28;
            let bar_y0 = 104;
            let bar_y1 = 126;
            fill_rect(&mut pixels, bar_x0, bar_y0, bar_x1, bar_y1, [24, 18, 12]);
            stroke_rect(
                &mut pixels,
                bar_x0,
                bar_y0,
                bar_x1,
                bar_y1,
                2,
                [172, 124, 62],
            );

            let inner_x0 = bar_x0 + 3;
            let inner_x1 = bar_x1 - 3;
            let inner_y0 = bar_y0 + 3;
            let inner_y1 = bar_y1 - 3;
            let inner_width = inner_x1.saturating_sub(inner_x0);

            let readout = match card.progress_pct() {
                Some(pct) => {
                    let fill_width =
                        ((inner_width as f32) * (f32::from(pct) / 100.0)).round() as usize;
                    if fill_width > 0 {
                        let fill_end = (inner_x0 + fill_width).min(inner_x1);
                        fill_rect(
                            &mut pixels,
                            inner_x0,
                            inner_y0,
                            fill_end,
                            inner_y1,
                            [245, 171, 77],
                        );
                        let highlight_y1 = (inner_y0 + 4).min(inner_y1);
                        fill_rect(
                            &mut pixels,
                            inner_x0,
                            inner_y0,
                            fill_end,
                            highlight_y1,
                            [255, 206, 122],
                        );
                    }
                    format!("{pct}%")
                }
                None => {
                    // Indeterminate centered segment distinct from explicit 0%.
                    let seg_w = (inner_width * 3) / 10;
                    let seg_x0 = inner_x0 + (inner_width.saturating_sub(seg_w)) / 2;
                    fill_rect(
                        &mut pixels,
                        seg_x0,
                        inner_y0,
                        seg_x0 + seg_w,
                        inner_y1,
                        [184, 128, 58],
                    );
                    "...".to_owned()
                }
            };

            let readout_size = 28.0;
            let readout_width = text_width(font, readout_size, &readout);
            draw_text(
                &mut pixels,
                font,
                readout_size,
                ((TILE_SIDE as f32 - readout_width) * 0.5).max(8.0),
                160.0,
                &readout,
                [252, 234, 200],
            );

            for (row, line) in wrap_label_lines(&card.label, GENERATING_LABEL_LINES)
                .iter()
                .enumerate()
            {
                let width = text_width(font, 22.0, line);
                draw_text(
                    &mut pixels,
                    font,
                    22.0,
                    ((TILE_SIDE as f32 - width) * 0.5).max(8.0),
                    198.0 + row as f32 * 26.0,
                    line,
                    [226, 214, 198],
                );
            }
            pixels
        }
        StatusCardKind::Failed => {
            // Distinct error crimson/vermilion palette aligned with `scores.rs` Failed accent.
            let mut pixels =
                fill_vertical_card_background([58, 24, 25], [35, 14, 16], [224, 96, 92], border_px);
            fill_rect(
                &mut pixels,
                border_px,
                border_px,
                side - border_px,
                14,
                [237, 102, 97],
            );

            let badge = card.status.badge();
            let badge_size = 42.0;
            let badge_width = text_width(font, badge_size, badge);
            draw_text(
                &mut pixels,
                font,
                badge_size,
                ((TILE_SIDE as f32 - badge_width) * 0.5).max(8.0),
                90.0,
                badge,
                [255, 232, 232],
            );

            fill_rect(&mut pixels, 36, 110, side - 36, 113, [196, 80, 78]);

            for (row, line) in wrap_label(&card.label).iter().enumerate() {
                let width = text_width(font, 24.0, line);
                draw_text(
                    &mut pixels,
                    font,
                    24.0,
                    ((TILE_SIDE as f32 - width) * 0.5).max(8.0),
                    150.0 + row as f32 * 28.0,
                    line,
                    [242, 206, 204],
                );
            }
            pixels
        }
    }
}

fn render_kind_tile(kind: &TileKind, label: &str) -> DecodedImage {
    let top = hsv_to_rgb(kind.hue, 0.45, 0.36);
    let bottom = hsv_to_rgb(kind.hue, 0.55, 0.22);
    let border = hsv_to_rgb(kind.hue, 0.35, 0.72);
    let mut pixels = fill_vertical_card_background(top, bottom, border, 4);
    let font = tile_font();
    let ink = [244, 244, 246];
    let badge_size = if kind.badge.chars().count() > 5 {
        40.0
    } else {
        64.0
    };
    let badge_width = text_width(font, badge_size, &kind.badge);
    draw_text(
        &mut pixels,
        font,
        badge_size,
        ((TILE_SIDE as f32 - badge_width) / 2.0).max(8.0),
        104.0,
        &kind.badge,
        ink,
    );
    let lines = wrap_label(label);
    for (row, line) in lines.iter().enumerate() {
        let width = text_width(font, 26.0, line);
        draw_text(
            &mut pixels,
            font,
            26.0,
            ((TILE_SIDE as f32 - width) / 2.0).max(8.0),
            158.0 + row as f32 * 30.0,
            line,
            [218, 220, 226],
        );
    }
    DecodedImage::full(TILE_SIDE, pixels)
}

/// Draws the tile: either a cached [`StatusCardFace`] or a generic kind card.
pub(crate) fn render_tile(face: &TileFace) -> DecodedImage {
    match face {
        TileFace::Kind { kind, label } => render_kind_tile(kind, label),
        TileFace::StatusCard(card) => {
            let rgba = global_status_card_cache()
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .get_or_render(card);
            DecodedImage::full(TILE_SIDE, rgba.to_vec())
        }
    }
}

/// Renders a fallback `StatusCard` when a `Generating` billboard carries a
/// live preview path that is not readable yet (or failed to decode).
pub(crate) fn render_status_card_fallback(point: &BillboardPoint) -> DecodedImage {
    let status = match point.status {
        PointStatus::Queued => StatusCardKind::Queued,
        PointStatus::Failed => StatusCardKind::Failed,
        _ => StatusCardKind::Generating,
    };
    let label = display_file_name(&point.path).unwrap_or_default();
    let card = StatusCardFace::new(status, label.as_str(), None);
    render_tile(&TileFace::StatusCard(card))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn point(media_type: &str, path: &str, status: PointStatus) -> ProjectionPoint {
        ProjectionPoint {
            image_id: 1,
            point_key: Some("k".to_owned()),
            path: path.to_owned(),
            position: [0.0; 3],
            metric_position: None,
            group: None,
            width: None,
            height: None,
            media_type: media_type.to_owned(),
            duration_seconds: None,
            coordinate_labels: [None, None, None],
            web: None,
            score: None,
            status,
            semantic_target_eligible: false,
            mutable_position: false,
            media_rev: 0,
            primary_rev: 0,
            caps: Vec::new(),
            face_path: None,
            face_label: None,
            score_detail: None,
            progress: None,
            position_provisional: false,
        }
    }

    #[test]
    fn a_ready_picture_with_a_file_keeps_its_own_face() {
        assert!(face_for(&point("image", "/m/a.png", PointStatus::Ready)).is_none());
        assert!(face_for(&point("video", "/m/a.mp4", PointStatus::Ready)).is_none());
    }

    #[test]
    fn items_with_no_picture_get_a_tile_instead_of_vanishing() {
        let pdf = face_for(&point("pdf", "/m/report.pdf", PointStatus::Ready)).expect("tile");
        assert_eq!(pdf.badge(), "PDF");
        assert_eq!(pdf.label(), "report.pdf");
        let audio = face_for(&point("audio", "/m/song.flac", PointStatus::Ready)).expect("tile");
        assert_eq!(audio.badge(), "AUDIO");
        let no_path = face_for(&point("image", "", PointStatus::Ready)).expect("tile");
        assert_eq!(no_path.label(), "image");
        let failed = face_for(&point("image", "/m/broken.png", PointStatus::Failed)).expect("tile");
        assert_eq!(failed.badge(), "FAILED");
        assert_eq!(failed.label(), "broken.png");
    }

    #[test]
    fn the_hosts_face_label_wins_over_the_file_name() {
        let mut item = point("document", "/m/a1b2.bin", PointStatus::Ready);
        assert_eq!(tile_label(&item), "a1b2.bin");
        item.face_label = Some("  Quarterly report ".to_owned());
        assert_eq!(tile_label(&item), "Quarterly report");
        item.face_label = Some("   ".to_owned());
        assert_eq!(tile_label(&item), "a1b2.bin");
        let mut failed = point("image", "/m/thumb.jpg", PointStatus::Failed);
        failed.face_label = Some("Scan 12".to_owned());
        let face = face_for(&failed).expect("tile");
        assert_eq!(face.label(), "Scan 12");
    }

    #[test]
    fn queued_generating_without_preview_and_failed_get_status_cards_while_unexplored_and_queries_do_not(
    ) {
        let queued = face_for(&point("image", "", PointStatus::Queued)).expect("queued card");
        assert_eq!(queued.badge(), "QUEUED");
        assert_eq!(queued.status_card().unwrap().status, StatusCardKind::Queued);

        let mut generating = point("image", "", PointStatus::Generating);
        generating.progress = Some(0.5);
        generating.face_label = Some("Step 10/20".to_owned());
        let card = face_for(&generating).expect("generating card");
        assert_eq!(card.badge(), "GENERATING");
        assert_eq!(card.status_card().unwrap().progress_pct(), Some(50));
        assert_eq!(card.label(), "Step 10/20");

        // Once a Generating placeholder carries a live preview file, `face_for`
        // yields None so the preview image itself is decoded as the billboard.
        generating.face_path = Some("/cache/preview_1.png".to_owned());
        assert!(face_for(&generating).is_none());

        for status in [PointStatus::Unexplored, PointStatus::Unknown] {
            assert!(face_for(&point("pdf", "", status)).is_none(), "{status:?}");
        }
        assert!(face_for(&point("query", "", PointStatus::Ready)).is_none());
        assert!(face_for(&point("query", "", PointStatus::Queued)).is_none());
    }

    #[test]
    fn status_cards_produce_distinct_opaque_pixels_across_lifecycle_and_progress() {
        let mut queued_pt = point("image", "", PointStatus::Queued);
        queued_pt.face_label = Some("Waiting".to_owned());
        let queued = render_tile(&face_for(&queued_pt).expect("queued"));

        let mut gen_none_pt = point("image", "", PointStatus::Generating);
        gen_none_pt.face_label = Some("Working".to_owned());
        let gen_none = render_tile(&face_for(&gen_none_pt).expect("generating none"));

        let mut gen_0_pt = gen_none_pt.clone();
        gen_0_pt.progress = Some(0.0);
        let gen_0 = render_tile(&face_for(&gen_0_pt).expect("generating 0.0"));

        let mut gen_50_pt = gen_none_pt.clone();
        gen_50_pt.progress = Some(0.5);
        let gen_50 = render_tile(&face_for(&gen_50_pt).expect("generating 0.5"));

        let mut gen_100_pt = gen_none_pt.clone();
        gen_100_pt.progress = Some(1.0);
        let gen_100 = render_tile(&face_for(&gen_100_pt).expect("generating 1.0"));

        let mut failed_pt = point("image", "", PointStatus::Failed);
        failed_pt.face_label = Some("Out of memory".to_owned());
        let failed = render_tile(&face_for(&failed_pt).expect("failed"));

        let variants = [
            ("queued", &queued),
            ("generating(None)", &gen_none),
            ("generating(0.0)", &gen_0),
            ("generating(0.5)", &gen_50),
            ("generating(1.0)", &gen_100),
            ("failed", &failed),
        ];
        for (name, img) in &variants {
            assert_eq!(img.side, TILE_SIDE, "{name}");
            assert_eq!(
                img.rgba.len(),
                (TILE_SIDE * TILE_SIDE * 4) as usize,
                "{name}"
            );
            assert!(
                img.rgba.as_chunks::<4>().0.iter().all(|px| px[3] == 255),
                "{name} must stay fully opaque"
            );
        }
        for i in 0..variants.len() {
            for j in (i + 1)..variants.len() {
                assert_ne!(
                    variants[i].1.rgba, variants[j].1.rgba,
                    "{} and {} must render distinct pixels",
                    variants[i].0, variants[j].0
                );
            }
        }

        // Verify the progress bar actually fills monotonically from 0% -> 50% -> 100%.
        let count_bar_fill = |img: &DecodedImage| -> usize {
            let side = TILE_SIDE as usize;
            let mut count = 0;
            for y in 107..123 {
                for x in 31..(side - 31) {
                    let at = (y * side + x) * 4;
                    if img.rgba[at] > 200 && img.rgba[at + 1] > 140 {
                        count += 1;
                    }
                }
            }
            count
        };
        let fill_0 = count_bar_fill(&gen_0);
        let fill_50 = count_bar_fill(&gen_50);
        let fill_100 = count_bar_fill(&gen_100);
        assert_eq!(fill_0, 0);
        assert!(fill_50 > fill_0 && fill_100 > fill_50);
    }

    #[test]
    fn status_card_cache_quantizes_progress_reuses_allocations_and_evicts_cleanly() {
        assert_eq!(quantize_progress(None), None);
        assert_eq!(quantize_progress(Some(f32::NAN)), None);
        assert_eq!(quantize_progress(Some(f32::INFINITY)), None);
        assert_eq!(quantize_progress(Some(f32::NEG_INFINITY)), None);
        assert_eq!(quantize_progress(Some(-0.2)), Some(0));
        assert_eq!(quantize_progress(Some(0.0)), Some(0));
        assert_eq!(quantize_progress(Some(0.50)), Some(10));
        assert_eq!(quantize_progress(Some(0.51)), Some(10));
        assert_eq!(quantize_progress(Some(0.55)), Some(11));
        assert_eq!(quantize_progress(Some(1.5)), Some(PROGRESS_BUCKET_COUNT));

        let mut cache = StatusCardCache::new(2);
        let card_a = StatusCardFace::new(StatusCardKind::Generating, "Draft", Some(0.50));
        let card_a_jitter = StatusCardFace::new(StatusCardKind::Generating, "Draft", Some(0.51));
        assert_eq!(card_a, card_a_jitter);
        assert_eq!(card_a.cache_key(), card_a_jitter.cache_key());

        let first = cache.get_or_render(&card_a);
        let second = cache.get_or_render(&card_a_jitter);
        assert!(
            Arc::ptr_eq(&first, &second),
            "quantized progress must reuse cached buffer"
        );
        assert_eq!(cache.misses(), 1);
        assert_eq!(cache.hits(), 1);
        assert_eq!(cache.len(), 1);

        let card_b = StatusCardFace::new(StatusCardKind::Generating, "Draft", Some(0.55));
        assert_ne!(card_a.cache_key(), card_b.cache_key());
        let third = cache.get_or_render(&card_b);
        assert!(!Arc::ptr_eq(&first, &third));
        assert_eq!(cache.len(), 2);

        // Third distinct key evicts the oldest entry and stays within capacity.
        let card_c = StatusCardFace::new(StatusCardKind::Queued, "Waiting", None);
        let _ = cache.get_or_render(&card_c);
        assert_eq!(cache.len(), 2);
        assert_eq!(cache.misses(), 3);
    }

    #[test]
    fn labels_wrap_and_cut_deterministically() {
        assert_eq!(wrap_label("Short"), ["Short"]);
        assert_eq!(
            wrap_label("alpha beta gamma delta"),
            ["alpha beta gamma", "delta"]
        );
        let long = "a".repeat(100);
        let lines = wrap_label(&long);
        assert!(lines.len() <= LABEL_LINES);
        assert!(lines.last().is_some_and(|line| line.ends_with('\u{2026}')));
        assert!(lines
            .iter()
            .all(|line| line.chars().count() <= LABEL_LINE_CHARS));
    }

    #[test]
    fn a_tile_is_the_same_every_time_and_differs_by_kind_and_label() {
        let pdf = face_for(&point("pdf", "/m/report.pdf", PointStatus::Ready)).expect("tile");
        let first = render_tile(&pdf);
        let second = render_tile(&pdf);
        assert_eq!(first.rgba, second.rgba);
        assert_eq!(first.side, TILE_SIDE);
        assert_eq!(first.rgba.len(), (TILE_SIDE * TILE_SIDE * 4) as usize);
        assert!(first
            .rgba
            .as_chunks::<4>()
            .0
            .iter()
            .all(|pixel| pixel[3] == 255));

        let TileFace::Kind { kind, .. } = pdf.clone() else {
            panic!("expected Kind tile");
        };
        let other_label = TileFace::Kind {
            kind: kind.clone(),
            label: Arc::from("other.pdf"),
        };
        assert_ne!(first.rgba, render_tile(&other_label).rgba);
        let audio = face_for(&point("audio", "/m/report.pdf", PointStatus::Ready)).expect("tile");
        assert_ne!(first.rgba, render_tile(&audio).rgba);
        // The label is drawn: the tile is not a flat gradient.
        let blank = TileFace::Kind {
            kind,
            label: Arc::from(""),
        };
        assert_ne!(first.rgba, render_tile(&blank).rgba);

        // Empty and multi-byte Unicode/CJK/emoji status cards render cleanly and stay opaque.
        for label in ["", "生成中 ステップ 10/20", "Preview 🎨✨"] {
            let mut gen = point("image", "", PointStatus::Generating);
            gen.face_label = Some(label.to_owned());
            gen.progress = Some(0.45);
            let card = face_for(&gen).expect("generating status card");
            let rendered = render_tile(&card);
            assert_eq!(rendered.side, TILE_SIDE);
            assert_eq!(rendered.rgba.len(), (TILE_SIDE * TILE_SIDE * 4) as usize);
            assert!(rendered
                .rgba
                .as_chunks::<4>()
                .0
                .iter()
                .all(|px| px[3] == 255));
        }
    }
}
