//! The face of an item that has no picture of its own.
//!
//! A host can list things the viewer cannot draw: a document, a sound, a
//! file whose thumbnail failed. Instead of dropping them, the viewer draws a
//! tile for their kind, named by the item's `face_label` (or its file name).
//! A tile depends on nothing but its kind and label, so the same item always
//! looks the same.

use std::path::Path;
use std::sync::Arc;

use ab_glyph::{point, Font, FontArc, PxScale, ScaleFont};
use spatial_api::{PointStatus, ProjectionPoint};

use crate::media_decode::DecodedImage;

/// Side of a tile's texture, in texels. A multiple of the block size, so it
/// encodes as any surface does.
pub(crate) const TILE_SIDE: u32 = 256;
/// Characters of a label a tile shows before it is cut.
const LABEL_CHARS: usize = 44;
const LABEL_LINE_CHARS: usize = 16;
const LABEL_LINES: usize = 3;

/// What kind of thing a tile stands for, which sets its color and badge.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TileKind {
    /// The short text on the badge: `PDF`, `AUDIO`, the file's extension.
    pub badge: String,
    /// Where on the color wheel the tile sits, 0 to 359.
    hue: u16,
}

/// Everything a tile is drawn from.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TileFace {
    pub kind: TileKind,
    pub label: Arc<str>,
}

/// The media types the viewer draws a picture of.
fn is_pictured_type(media_type: &str) -> bool {
    matches!(media_type, "image" | "video")
}

/// Whether `point` has a face the viewer can draw from a file: a ready
/// image or video with a path. Anything else gets a tile, except a point
/// still being made (queued, generating) or a query marker, which are not
/// shown.
pub(crate) fn needs_tile(point: &ProjectionPoint) -> bool {
    if point.media_type == "query" {
        return false;
    }
    match point.status {
        PointStatus::Failed => true,
        PointStatus::Ready => point.display_face_path().is_none(),
        PointStatus::Unexplored
        | PointStatus::Queued
        | PointStatus::Generating
        | PointStatus::Unknown => false,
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

/// The text a tile carries: the host's `face_label` when it gave one, else
/// the file name, else the media type.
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

fn tile_kind(point: &ProjectionPoint) -> TileKind {
    let extension = Path::new(&point.path)
        .extension()
        .map(|extension| extension.to_string_lossy().to_ascii_uppercase())
        .filter(|extension| !extension.is_empty() && extension.chars().count() <= 5);
    let badge = if point.status == PointStatus::Failed {
        "FAILED".to_owned()
    } else if !point.media_type.is_empty()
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

/// The tile `point` is drawn as, or `None` when it has a picture to draw.
pub(crate) fn face_for(point: &ProjectionPoint) -> Option<TileFace> {
    needs_tile(point).then(|| TileFace {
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

fn font() -> FontArc {
    FontArc::try_from_slice(bevy::text::DEFAULT_FONT_DATA).expect("embedded font parses")
}

fn text_width(font: &FontArc, size: f32, text: &str) -> f32 {
    let scaled = font.as_scaled(PxScale::from(size));
    text.chars()
        .map(|character| scaled.h_advance(scaled.glyph_id(character)))
        .sum()
}

/// Draws `text` with its left edge at `x` and baseline at `y`.
fn draw_text(
    pixels: &mut [u8],
    font: &FontArc,
    size: f32,
    x: f32,
    baseline: f32,
    text: &str,
    ink: [u8; 3],
) {
    let scaled = font.as_scaled(PxScale::from(size));
    let mut cursor = x;
    for character in text.chars() {
        let glyph_id = scaled.glyph_id(character);
        let glyph = glyph_id.with_scale_and_position(PxScale::from(size), point(cursor, baseline));
        cursor += scaled.h_advance(glyph_id);
        let Some(outline) = font.outline_glyph(glyph) else {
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

/// Splits `label` into at most [`LABEL_LINES`] lines of
/// [`LABEL_LINE_CHARS`] characters, cutting on spaces where it can, and
/// ending in an ellipsis when it does not all fit.
pub(crate) fn wrap_label(label: &str) -> Vec<String> {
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
    if lines.len() > LABEL_LINES {
        lines.truncate(LABEL_LINES);
        if let Some(last) = lines.last_mut() {
            let kept: String = last.chars().take(LABEL_LINE_CHARS - 1).collect();
            *last = format!("{kept}\u{2026}");
        }
    }
    lines
}

/// Draws the tile: the kind's color, a badge, and the label.
pub(crate) fn render_tile(face: &TileFace) -> DecodedImage {
    let side = TILE_SIDE as usize;
    let top = hsv_to_rgb(face.kind.hue, 0.45, 0.36);
    let bottom = hsv_to_rgb(face.kind.hue, 0.55, 0.22);
    let border = hsv_to_rgb(face.kind.hue, 0.35, 0.72);
    let mut pixels = vec![255_u8; side * side * 4];
    for y in 0..side {
        let blend = y as f32 / (side - 1) as f32;
        for x in 0..side {
            let edge = x < 4 || y < 4 || x >= side - 4 || y >= side - 4;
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
    let font = font();
    let ink = [244, 244, 246];
    let badge_size = if face.kind.badge.chars().count() > 5 {
        40.0
    } else {
        64.0
    };
    let badge_width = text_width(&font, badge_size, &face.kind.badge);
    draw_text(
        &mut pixels,
        &font,
        badge_size,
        ((TILE_SIDE as f32 - badge_width) / 2.0).max(8.0),
        104.0,
        &face.kind.badge,
        ink,
    );
    let lines = wrap_label(&face.label);
    for (row, line) in lines.iter().enumerate() {
        let width = text_width(&font, 26.0, line);
        draw_text(
            &mut pixels,
            &font,
            26.0,
            ((TILE_SIDE as f32 - width) / 2.0).max(8.0),
            158.0 + row as f32 * 30.0,
            line,
            [218, 220, 226],
        );
    }
    DecodedImage::full(TILE_SIDE, pixels)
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
            group: None,
            width: None,
            height: None,
            media_type: media_type.to_owned(),
            duration_seconds: None,
            coordinate_labels: [None, None, None],
            web: None,
            score: None,
            status,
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
        assert_eq!(pdf.kind.badge, "PDF");
        assert_eq!(&*pdf.label, "report.pdf");
        let audio = face_for(&point("audio", "/m/song.flac", PointStatus::Ready)).expect("tile");
        assert_eq!(audio.kind.badge, "AUDIO");
        let no_path = face_for(&point("image", "", PointStatus::Ready)).expect("tile");
        assert_eq!(&*no_path.label, "image");
        let failed = face_for(&point("image", "/m/broken.png", PointStatus::Failed)).expect("tile");
        assert_eq!(failed.kind.badge, "FAILED");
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
        assert_eq!(&*face.label, "Scan 12");
    }

    #[test]
    fn placeholders_still_being_made_and_queries_are_not_tiled() {
        for status in [
            PointStatus::Queued,
            PointStatus::Generating,
            PointStatus::Unexplored,
        ] {
            assert!(face_for(&point("pdf", "", status)).is_none(), "{status:?}");
        }
        assert!(face_for(&point("query", "", PointStatus::Ready)).is_none());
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
        assert!(first.rgba.chunks_exact(4).all(|pixel| pixel[3] == 255));

        let other_label = TileFace {
            label: Arc::from("other.pdf"),
            ..pdf.clone()
        };
        assert_ne!(first.rgba, render_tile(&other_label).rgba);
        let audio = face_for(&point("audio", "/m/report.pdf", PointStatus::Ready)).expect("tile");
        assert_ne!(first.rgba, render_tile(&audio).rgba);
        // The label is drawn: the tile is not a flat gradient.
        let blank = TileFace {
            label: Arc::from(""),
            ..pdf
        };
        assert_ne!(first.rgba, render_tile(&blank).rgba);
    }
}
