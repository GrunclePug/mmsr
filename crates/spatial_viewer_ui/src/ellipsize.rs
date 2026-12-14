//! Width-aware text ellipsis helpers supporting both end truncation (titles,
//! captions) and path-aware middle truncation (keeping the leaf folder or file
//! segment intact, e.g. `Pictures/…/landscapes`).

use std::collections::HashMap;
use std::sync::{Arc, OnceLock};

use spatial_theme::Theme;

use crate::hud_style::{embedded_font_bytes, HudFonts, TextRole};

const ELLIPSIS: &str = "…";

/// Where truncation removes characters when a string exceeds its pixel budget.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum EllipsisMode {
    /// Keep the beginning and append `…`.
    End,
    /// Cut from the middle. For slash- or backslash-delimited paths, cuts
    /// before the last path segment so the leaf stays intact (e.g.
    /// `Pictures/…/landscapes`) whenever it fits.
    Middle,
}

/// Width-aware ellipsis using an explicit average character width in logical
/// pixels. Returns `(display_text, was_truncated)`.
pub fn ellipsize(
    text: &str,
    max_px: f32,
    char_width_px: f32,
    mode: EllipsisMode,
) -> (String, bool) {
    let char_w = char_width_px.max(0.0);
    if char_w <= 0.0 {
        return (text.to_owned(), false);
    }
    ellipsize_with(text, max_px, mode, |s| s.chars().count() as f32 * char_w)
}

/// Width-aware ellipsis measured against the real embedded font metrics for
/// `role` under `theme` (Inter, Noto Sans Mono, Geist, Geist Mono, Doto),
/// falling back to a proportional character-width estimate for non-embedded
/// families.
pub fn ellipsize_for_role(
    text: &str,
    max_px: f32,
    role: TextRole,
    theme: &Theme,
    mode: EllipsisMode,
) -> (String, bool) {
    ellipsize_with(text, max_px, mode, |s| measure_text_width(s, role, theme))
}

/// Width-aware ellipsis measured against the active [`HudFonts`] override (or
/// `theme`'s embedded font when no override is active), falling back to a
/// proportional character-width estimate when no `hmtx` advance table exists.
pub fn ellipsize_for_fonts(
    text: &str,
    max_px: f32,
    role: TextRole,
    theme: &Theme,
    fonts: Option<&HudFonts>,
    mode: EllipsisMode,
) -> (String, bool) {
    ellipsize_with(text, max_px, mode, |s| {
        measure_text_width_with_fonts(s, role, theme, fonts)
    })
}

/// Measures single-line advance width of `text` in logical pixels for `role`
/// under `theme` using the embedded font's TrueType `hmtx` advance table when
/// available.
pub fn measure_text_width(text: &str, role: TextRole, theme: &Theme) -> f32 {
    measure_text_width_with_fonts(text, role, theme, None)
}

/// Measures single-line advance width of `text` in logical pixels for `role`
/// using the active [`HudFonts`] advance table when a user font override is
/// loaded, otherwise falling back to `theme`'s embedded font metrics.
pub fn measure_text_width_with_fonts(
    text: &str,
    role: TextRole,
    theme: &Theme,
    fonts: Option<&HudFonts>,
) -> f32 {
    let (family, size_px) = role_family_and_size(role, theme);
    if let Some(metrics) = fonts.and_then(|f| f.active_advance_table(role)) {
        metrics.measure(text, size_px)
    } else if let Some(metrics) = font_metrics(family) {
        metrics.measure(text, size_px)
    } else {
        let ratio = match role {
            TextRole::Label | TextRole::Mono => 0.60,
            TextRole::Display => 0.65,
            TextRole::Body | TextRole::Control | TextRole::Title => 0.56,
        };
        text.chars().count() as f32 * size_px * ratio
    }
}

/// Width-aware ellipsis driven by any monotonic width measurement function
/// `measure(&str) -> f32` (in logical pixels). Returns `(display_text, was_truncated)`.
pub fn ellipsize_with<F>(text: &str, max_px: f32, mode: EllipsisMode, measure: F) -> (String, bool)
where
    F: Fn(&str) -> f32,
{
    if text.is_empty() {
        return (String::new(), false);
    }
    if measure(text) <= max_px + 1e-4 {
        return (text.to_owned(), false);
    }
    if max_px <= 0.0 || measure(ELLIPSIS) > max_px + 1e-4 {
        return (String::new(), true);
    }
    match mode {
        EllipsisMode::End => (truncate_end(text, max_px, &measure), true),
        EllipsisMode::Middle => (truncate_middle(text, max_px, &measure), true),
    }
}

fn char_boundaries(text: &str) -> Vec<usize> {
    text.char_indices()
        .map(|(idx, _)| idx)
        .chain(std::iter::once(text.len()))
        .collect()
}

fn truncate_end<F: Fn(&str) -> f32>(text: &str, max_px: f32, measure: &F) -> String {
    let bounds = char_boundaries(text);
    let mut lo = 0usize;
    let mut hi = bounds.len().saturating_sub(1);
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let candidate = format!("{}{ELLIPSIS}", &text[..bounds[mid]]);
        if measure(&candidate) <= max_px + 1e-4 {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    format!("{}{ELLIPSIS}", &text[..bounds[lo]])
}

fn truncate_middle<F: Fn(&str) -> f32>(text: &str, max_px: f32, measure: &F) -> String {
    // Path-aware branch: preserve the leaf segment intact whenever possible.
    let trimmed = text.trim_end_matches(['/', '\\']);
    if let Some(sep_idx) = trimmed.rfind(['/', '\\']) {
        let sep = &text[sep_idx..sep_idx + 1];
        let leaf = &text[sep_idx + 1..];
        let head = &text[..sep_idx];
        let bare_tail = format!("{ELLIPSIS}{sep}{leaf}");
        if !leaf.is_empty() && measure(&bare_tail) <= max_px + 1e-4 {
            // 1. Prefer keeping whole leading path segments: `Pictures/…/landscapes`.
            let seg_tail = format!("{sep}{ELLIPSIS}{sep}{leaf}");
            let mut best_segment: Option<String> = None;
            let mut search_end = head.len();
            while let Some(pos) = head[..search_end].rfind(['/', '\\']) {
                let prefix = &head[..pos];
                if !prefix.is_empty() {
                    let candidate = format!("{prefix}{seg_tail}");
                    if measure(&candidate) <= max_px + 1e-4 {
                        best_segment = Some(candidate);
                        break;
                    }
                }
                search_end = pos;
            }
            if let Some(segment) = best_segment {
                return segment;
            }
            // Also try the whole `head` only when it contains no separator and
            // we still couldn't fit `head/…/leaf` (or `head` itself is one segment).
            if !head.is_empty() && !head.contains(['/', '\\']) {
                let candidate = format!("{head}{seg_tail}");
                if measure(&candidate) <= max_px + 1e-4 {
                    return candidate;
                }
            }
            // 2. Otherwise fit as many leading characters of `head` as possible
            //    before `…/<leaf>` while keeping the entire leaf intact.
            let head_bounds = char_boundaries(head);
            let mut lo = 0usize;
            let mut hi = head_bounds.len().saturating_sub(1);
            while lo < hi {
                let mid = (lo + hi).div_ceil(2);
                let candidate = format!("{}{bare_tail}", &head[..head_bounds[mid]]);
                if measure(&candidate) <= max_px + 1e-4 {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            return format!("{}{bare_tail}", &head[..head_bounds[lo]]);
        }
    }

    // Balanced middle truncation for non-paths or when the leaf alone exceeds max_px.
    let bounds = char_boundaries(text);
    let total_chars = bounds.len().saturating_sub(1);
    let mut lo = 0usize;
    let mut hi = total_chars.saturating_sub(1);
    let make_candidate = |keep: usize| -> String {
        let left_chars = keep.div_ceil(2);
        let right_chars = keep - left_chars;
        let left = &text[..bounds[left_chars]];
        let right = &text[bounds[total_chars - right_chars]..];
        format!("{left}{ELLIPSIS}{right}")
    };
    while lo < hi {
        let mid = (lo + hi).div_ceil(2);
        let candidate = make_candidate(mid);
        if measure(&candidate) <= max_px + 1e-4 {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    make_candidate(lo)
}

fn role_family_and_size(role: TextRole, theme: &Theme) -> (&'static str, f32) {
    let t = &theme.typography;
    match role {
        TextRole::Body => (t.sans_family, t.body_px),
        TextRole::Control => (t.sans_family, t.control_px),
        TextRole::Label => (t.mono_family, t.label_px),
        TextRole::Title => (t.sans_family, t.title_px),
        TextRole::Mono => (t.mono_family, t.body_px),
        TextRole::Display => (t.display_family, t.display_px),
    }
}

/// Minimal safe TrueType horizontal advance table parsed from TTF/OTF data.
#[derive(Debug)]
pub(crate) struct TtfAdvanceTable {
    units_per_em: f32,
    fallback_advance: u16,
    glyph_advances: Vec<u16>,
    cmap: HashMap<u32, u16>,
}

/// Parse an `hmtx` advance table from raw TTF/OTF bytes for dynamic system font
/// measurement.
pub(crate) fn parse_advance_table(bytes: &[u8]) -> Option<Arc<TtfAdvanceTable>> {
    TtfAdvanceTable::parse(bytes).map(Arc::new)
}

/// Cached advance table for one of the bundled embedded font families.
pub(crate) fn embedded_advance_table(family: &str) -> Option<Arc<TtfAdvanceTable>> {
    font_metrics_arc(family)
}

impl TtfAdvanceTable {
    fn parse(bytes: &[u8]) -> Option<Self> {
        let num_tables = read_u16(bytes, 4)? as usize;
        let mut head = None;
        let mut hhea = None;
        let mut hmtx = None;
        let mut cmap = None;
        for i in 0..num_tables {
            let rec = 12 + i * 16;
            let tag = bytes.get(rec..rec + 4)?;
            let offset = read_u32(bytes, rec + 8)? as usize;
            let len = read_u32(bytes, rec + 12)? as usize;
            let slice = bytes.get(offset..offset.checked_add(len)?)?;
            match tag {
                b"head" => head = Some(slice),
                b"hhea" => hhea = Some(slice),
                b"hmtx" => hmtx = Some(slice),
                b"cmap" => cmap = Some(slice),
                _ => {}
            }
        }
        let units_per_em = read_u16(head?, 18)? as f32;
        if units_per_em <= 0.0 {
            return None;
        }
        let number_of_hmetrics = read_u16(hhea?, 34)? as usize;
        let hmtx = hmtx?;
        if number_of_hmetrics == 0 || hmtx.len() < number_of_hmetrics * 4 {
            return None;
        }
        let mut glyph_advances = Vec::with_capacity(number_of_hmetrics);
        for i in 0..number_of_hmetrics {
            glyph_advances.push(read_u16(hmtx, i * 4)?);
        }
        let fallback_advance = *glyph_advances.last().unwrap_or(&0);
        let cmap_map = parse_cmap(cmap?)?;
        Some(Self {
            units_per_em,
            fallback_advance,
            glyph_advances,
            cmap: cmap_map,
        })
    }

    fn measure(&self, text: &str, size_px: f32) -> f32 {
        let scale = size_px / self.units_per_em;
        let mut total_units = 0u64;
        for ch in text.chars() {
            let adv = match self.cmap.get(&(ch as u32)).copied() {
                Some(gid) if gid != 0 => self
                    .glyph_advances
                    .get(gid as usize)
                    .copied()
                    .unwrap_or(self.fallback_advance),
                _ => fallback_char_units(ch, self.units_per_em, self.fallback_advance),
            };
            total_units += adv as u64;
        }
        total_units as f32 * scale
    }
}

/// Conservative advance width in font units for UTF-8 characters absent from
/// the embedded face's `cmap` (rendered via system font fallback).
fn fallback_char_units(ch: char, units_per_em: f32, fallback_advance: u16) -> u16 {
    let cp = ch as u32;
    // Zero-width joiners, variation selectors, and combining marks.
    if matches!(
        cp,
        0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x200B..=0x200F | 0x20D0..=0x20FF | 0xFE00..=0xFE0F | 0xE0100..=0xE01EF
    ) {
        return 0;
    }
    // Color emoji & symbol blocks often render wider than 1 em.
    let emoji = matches!(
        cp,
        0x2600..=0x27BF | 0x1F1E6..=0x1F1FF | 0x1F300..=0x1FAFF
    );
    if emoji {
        return (units_per_em * 1.25).round() as u16;
    }
    // East Asian fullwidth / CJK / Hangul / Kana blocks take ~1 em.
    let wide = matches!(
        cp,
        0x1100..=0x115F
            | 0x2E80..=0x303E
            | 0x3040..=0x33FF
            | 0x3400..=0x4DBF
            | 0x4E00..=0x9FFF
            | 0xA000..=0xA4CF
            | 0xAC00..=0xD7A3
            | 0xF900..=0xFAFF
            | 0xFE10..=0xFE6F
            | 0xFF01..=0xFF60
            | 0xFFE0..=0xFFE6
            | 0x20000..=0x3FFFF
    );
    if wide {
        units_per_em.round() as u16
    } else {
        fallback_advance
    }
}

fn parse_cmap(cmap: &[u8]) -> Option<HashMap<u32, u16>> {
    let num_subtables = read_u16(cmap, 2)? as usize;
    let mut format12_offset = None;
    let mut format4_offset = None;
    for i in 0..num_subtables {
        let rec = 4 + i * 8;
        let platform_id = read_u16(cmap, rec)?;
        let encoding_id = read_u16(cmap, rec + 2)?;
        let offset = read_u32(cmap, rec + 4)? as usize;
        let format = read_u16(cmap, offset)?;
        let unicode_subtable =
            platform_id == 0 || (platform_id == 3 && matches!(encoding_id, 1 | 10));
        if unicode_subtable {
            if format == 12 {
                format12_offset = Some(offset);
            } else if format == 4 && format4_offset.is_none() {
                format4_offset = Some(offset);
            }
        }
    }
    let mut map = HashMap::new();
    if let Some(off) = format12_offset {
        let num_groups = read_u32(cmap, off + 12)? as usize;
        for i in 0..num_groups {
            let g = off + 16 + i * 12;
            let start = read_u32(cmap, g)?;
            let end = read_u32(cmap, g + 4)?;
            let start_gid = read_u32(cmap, g + 8)?;
            for code in start..=end {
                let gid = start_gid.wrapping_add(code - start) as u16;
                map.insert(code, gid);
            }
        }
        return Some(map);
    }
    if let Some(off) = format4_offset {
        let seg_count = (read_u16(cmap, off + 6)? / 2) as usize;
        let end_codes = off + 14;
        let start_codes = end_codes + seg_count * 2 + 2;
        let id_deltas = start_codes + seg_count * 2;
        let id_range_offsets = id_deltas + seg_count * 2;
        for i in 0..seg_count {
            let end = read_u16(cmap, end_codes + i * 2)?;
            let start = read_u16(cmap, start_codes + i * 2)?;
            if start == 0xFFFF && end == 0xFFFF {
                break;
            }
            let delta = read_u16(cmap, id_deltas + i * 2)? as i16;
            let range_off_pos = id_range_offsets + i * 2;
            let range_off = read_u16(cmap, range_off_pos)? as usize;
            for code in start..=end {
                let gid = if range_off == 0 {
                    (code as i32 + delta as i32) as u16
                } else {
                    let glyph_pos = range_off_pos + range_off + ((code - start) as usize) * 2;
                    let raw = read_u16(cmap, glyph_pos).unwrap_or(0);
                    if raw == 0 {
                        0
                    } else {
                        (raw as i32 + delta as i32) as u16
                    }
                };
                if gid != 0 {
                    map.insert(code as u32, gid);
                }
            }
        }
        return Some(map);
    }
    None
}

fn read_u16(bytes: &[u8], offset: usize) -> Option<u16> {
    let slice = bytes.get(offset..offset + 2)?;
    Some(u16::from_be_bytes([slice[0], slice[1]]))
}

fn read_u32(bytes: &[u8], offset: usize) -> Option<u32> {
    let slice = bytes.get(offset..offset + 4)?;
    Some(u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]]))
}

fn font_metrics_arc(family: &str) -> Option<Arc<TtfAdvanceTable>> {
    static INTER_METRICS: OnceLock<Option<Arc<TtfAdvanceTable>>> = OnceLock::new();
    static NOTO_SANS_MONO_METRICS: OnceLock<Option<Arc<TtfAdvanceTable>>> = OnceLock::new();
    static GEIST_METRICS: OnceLock<Option<Arc<TtfAdvanceTable>>> = OnceLock::new();
    static GEIST_MONO_METRICS: OnceLock<Option<Arc<TtfAdvanceTable>>> = OnceLock::new();
    static DOTO_METRICS: OnceLock<Option<Arc<TtfAdvanceTable>>> = OnceLock::new();

    let cell = match family {
        "Inter" => &INTER_METRICS,
        "Noto Sans Mono" => &NOTO_SANS_MONO_METRICS,
        "Geist" => &GEIST_METRICS,
        "Geist Mono" => &GEIST_MONO_METRICS,
        "Doto" => &DOTO_METRICS,
        _ => return None,
    };
    cell.get_or_init(|| {
        embedded_font_bytes(family)
            .and_then(TtfAdvanceTable::parse)
            .map(Arc::new)
    })
    .clone()
}

fn font_metrics(family: &str) -> Option<Arc<TtfAdvanceTable>> {
    font_metrics_arc(family)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn end_ellipsis_fits_within_budget_and_reports_truncation() {
        let (unchanged, cut) = ellipsize("short", 100.0, 8.0, EllipsisMode::End);
        assert_eq!(unchanged, "short");
        assert!(!cut);

        let (trimmed, cut) = ellipsize("dark → bright", 64.0, 8.0, EllipsisMode::End);
        assert!(cut);
        assert!(trimmed.ends_with('…'));
        assert!(trimmed.chars().count() * 8 <= 64);
        assert_eq!(trimmed, "dark → …");
    }

    #[test]
    fn middle_ellipsis_preserves_leaf_folder_segment() {
        // "Pictures/catalog/landscapes" is 27 chars; budget 21 chars fits "Pictures/…/landscapes".
        let (display, cut) = ellipsize(
            "Pictures/catalog/landscapes",
            21.0 * 8.0,
            8.0,
            EllipsisMode::Middle,
        );
        assert!(cut);
        assert_eq!(display, "Pictures/…/landscapes");

        // Narrower budget still keeps leaf "landscapes" intact.
        let (narrow, cut) = ellipsize(
            "Pictures/catalog/landscapes",
            14.0 * 8.0,
            8.0,
            EllipsisMode::Middle,
        );
        assert!(cut);
        assert!(narrow.ends_with("/landscapes"), "got {narrow:?}");
        assert!(narrow.chars().count() <= 14);

        // Windows backslash paths also preserve leaf segment.
        let (win, cut) = ellipsize(
            r"C:\Users\tommy\Pictures\landscapes",
            22.0 * 8.0,
            8.0,
            EllipsisMode::Middle,
        );
        assert!(cut);
        assert!(win.ends_with(r"\landscapes"), "got {win:?}");
        assert!(win.chars().count() <= 22);
    }

    #[test]
    fn middle_ellipsis_handles_non_paths_and_tiny_budgets() {
        let (mid, cut) = ellipsize("abcdefghijklmnop", 9.0 * 8.0, 8.0, EllipsisMode::Middle);
        assert!(cut);
        assert_eq!(mid, "abcd…mnop");

        let (empty, cut) = ellipsize("hello", 4.0, 8.0, EllipsisMode::End);
        assert!(cut);
        assert_eq!(empty, "");

        let (empty_in, cut) = ellipsize("", 100.0, 8.0, EllipsisMode::Middle);
        assert!(!cut);
        assert_eq!(empty_in, "");
    }

    #[test]
    fn embedded_font_metrics_measure_proportional_and_mono_widths() {
        let theme = Theme::default();
        let narrow = measure_text_width("iiiiii", TextRole::Body, &theme);
        let wide = measure_text_width("WWWWWW", TextRole::Body, &theme);
        assert!(
            narrow > 0.0 && wide > narrow * 2.0,
            "narrow={narrow} wide={wide}"
        );

        let mono_i = measure_text_width("iiiiii", TextRole::Mono, &theme);
        let mono_w = measure_text_width("WWWWWW", TextRole::Mono, &theme);
        assert!(
            (mono_i - mono_w).abs() < 0.01,
            "mono_i={mono_i} mono_w={mono_w}"
        );

        let (ellipsized, cut) = ellipsize_for_role(
            "Pictures/catalog/landscapes",
            140.0,
            TextRole::Control,
            &theme,
            EllipsisMode::Middle,
        );
        assert!(cut);
        assert!(ellipsized.ends_with("/landscapes"), "got {ellipsized:?}");
        assert!(measure_text_width(&ellipsized, TextRole::Control, &theme) <= 140.01);
    }

    #[test]
    fn fallback_utf8_metrics_account_for_wide_and_combining_chars() {
        let theme = Theme::default();
        let cjk = measure_text_width("日本語", TextRole::Body, &theme);
        let expected_min = theme.typography.body_px * 2.9;
        assert!(
            cjk >= expected_min,
            "expected ~1em per CJK character, got {cjk} (min {expected_min})"
        );
        let base = measure_text_width("e", TextRole::Body, &theme);
        let combining = measure_text_width("e\u{0301}", TextRole::Body, &theme);
        assert!(
            (base - combining).abs() < 0.01,
            "combining mark should add zero advance: base={base} combining={combining}"
        );
    }

    #[test]
    fn measure_text_width_with_fonts_tracks_active_font_override() {
        use bevy::prelude::*;

        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Font>()
            .init_resource::<crate::hud_style::FontSettings>()
            .add_systems(Update, crate::hud_style::sync_font_settings);
        crate::hud_style::add_embedded_fonts(&mut app);

        let theme = Theme::default();
        app.update();
        let default_fonts = app.world().resource::<HudFonts>().clone();
        let prop_i =
            measure_text_width_with_fonts("iiiiii", TextRole::Body, &theme, Some(&default_fonts));
        let prop_w =
            measure_text_width_with_fonts("WWWWWW", TextRole::Body, &theme, Some(&default_fonts));
        assert!(
            prop_w > prop_i * 2.0,
            "default Inter should measure proportionally"
        );

        // Switching to Noto Sans Mono makes Body measure with monospace advances.
        app.world_mut()
            .resource_mut::<crate::hud_style::FontSettings>()
            .family = Some("Noto Sans Mono".to_owned());
        app.update();
        let mono_fonts = app.world().resource::<HudFonts>().clone();
        let mono_i =
            measure_text_width_with_fonts("iiiiii", TextRole::Body, &theme, Some(&mono_fonts));
        let mono_w =
            measure_text_width_with_fonts("WWWWWW", TextRole::Body, &theme, Some(&mono_fonts));
        assert!(
            (mono_i - mono_w).abs() < 0.01,
            "overridden Noto Sans Mono should measure equal width for i/W: {mono_i} vs {mono_w}"
        );
        assert!(
            mono_i > prop_i * 1.5,
            "monospaced 'iiiiii' ({mono_i}) should measure wider than proportional Inter ({prop_i})"
        );
    }
}
