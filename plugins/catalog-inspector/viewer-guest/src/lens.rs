//! Core `catalog-lens` summary parser, filter/bucket aggregation, Surface A UI,
//! and Surface B histogram renderer.

use std::collections::BTreeMap;

use serde::Deserialize;
use spatial_viewer_sdk::json;
use spatial_viewer_sdk::types::{
    NodeId, PanelAnchor, SceneContext, SurfaceId, UiSurfaceStyle, UiTextRole, UiTone,
};
use spatial_viewer_sdk::ui::PanelSpec;
use spatial_viewer_sdk::{layout_box, rgba, PanelSpecBuilder, Rgba, RgbaCanvas, UiBuilder};

pub const CHART_SURFACE_ID: SurfaceId = 1;
pub const CHART_WIDTH: u32 = 240;
pub const CHART_HEIGHT: u32 = 96;
pub const SUMMARY_PATH: &str = "/catalog/summary";

// Surface A UI Node IDs.
pub const NODE_ROOT: NodeId = 1;
pub const NODE_HEADER_ROW: NodeId = 2;
pub const NODE_STATUS_BADGE: NodeId = 3;
pub const NODE_BTN_REFRESH: NodeId = 4;
pub const NODE_CHART_CARD: NodeId = 5;
pub const NODE_CHART_CANVAS: NodeId = 6;
pub const NODE_STATS_CARD: NodeId = 7;
pub const NODE_STATS_ROW_1: NodeId = 8;
pub const NODE_STAT_TOTAL: NodeId = 9;
pub const NODE_STAT_VISIBLE: NodeId = 10;
pub const NODE_STATS_ROW_2: NodeId = 11;
pub const NODE_STAT_ORIGINS: NodeId = 12;
pub const NODE_STAT_SCORES: NodeId = 13;
pub const NODE_TOGGLE_FACETS: NodeId = 14;
pub const NODE_TOGGLE_HIDE_MINOR: NodeId = 15;
pub const NODE_DIVIDER: NodeId = 16;
pub const NODE_BREAKDOWN_HEADER: NodeId = 17;
pub const NODE_METER_BASE: NodeId = 20;
pub const MAX_METER_ROWS: usize = 5;

const BAR_PALETTE: &[Rgba] = &[
    rgba(72, 198, 245, 255),
    rgba(246, 184, 72, 255),
    rgba(88, 214, 148, 255),
    rgba(238, 108, 162, 255),
    rgba(166, 134, 248, 255),
    rgba(248, 134, 92, 255),
];

/// Wire payload returned by `catalog-inspector`'s `GET /catalog/summary` route.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
pub struct CatalogSummary {
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub total: u64,
    #[serde(default)]
    pub media_types: BTreeMap<String, u64>,
    #[serde(default)]
    pub origins: BTreeMap<String, u64>,
    #[serde(default)]
    pub facet_cardinalities: BTreeMap<String, u64>,
    #[serde(default)]
    pub score_channels: Vec<String>,
}

/// Live fetch status rendered in the Surface A status badge and empty-chart overlay.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub enum LensStatus {
    #[default]
    Idle,
    Loading,
    Live,
    NoSession,
    Error(String),
}

impl LensStatus {
    pub fn badge(&self) -> (&str, UiTone) {
        match self {
            Self::Idle => ("IDLE", UiTone::Muted),
            Self::Loading => ("LOADING", UiTone::StatusInfo),
            Self::Live => ("LIVE", UiTone::StatusLive),
            Self::NoSession => ("NO SESSION", UiTone::StatusWarning),
            Self::Error(_) => ("ERROR", UiTone::StatusError),
        }
    }
}

/// One aggregated bar in the histogram and Surface A meter list.
#[derive(Debug, Clone, PartialEq)]
pub struct SummaryBar {
    pub label: String,
    pub count: u64,
    pub fraction_of_sum: f32,
    pub fraction_of_max: f32,
}

/// Pure-Rust state machine for `catalog-lens`.
#[derive(Debug)]
pub struct CatalogLensState {
    pub status: LensStatus,
    pub summary: Option<CatalogSummary>,
    pub in_flight_request: Option<u64>,
    pub pending_refresh: bool,
    pub last_coord_revision: Option<u64>,
    pub scene_total_points: u32,
    pub scene_visible_points: u32,
    pub scene_selected_count: u32,
    pub show_facets: bool,
    pub hide_minor: bool,

    pub canvas: RgbaCanvas,
    pub chart_dirty: bool,
    pub ui_dirty: bool,
    pub panel_dirty: bool,
}

impl Default for CatalogLensState {
    fn default() -> Self {
        Self {
            status: LensStatus::Idle,
            summary: None,
            in_flight_request: None,
            pending_refresh: false,
            last_coord_revision: None,
            scene_total_points: 0,
            scene_visible_points: 0,
            scene_selected_count: 0,
            show_facets: false,
            hide_minor: false,

            canvas: RgbaCanvas::new(CHART_WIDTH, CHART_HEIGHT),
            chart_dirty: true,
            ui_dirty: true,
            panel_dirty: true,
        }
    }
}

impl CatalogLensState {
    /// Applies a `SceneContext` update. Returns `true` when `coord_revision` changed and
    /// a fresh `GET /catalog/summary` request should be issued.
    pub fn apply_scene_context(&mut self, ctx: &SceneContext) -> bool {
        let rev_changed = self.last_coord_revision != Some(ctx.coord_revision);
        self.last_coord_revision = Some(ctx.coord_revision);
        if self.scene_total_points != ctx.total_points
            || self.scene_visible_points != ctx.visible_points
            || self.scene_selected_count != ctx.selected_count
        {
            self.scene_total_points = ctx.total_points;
            self.scene_visible_points = ctx.visible_points;
            self.scene_selected_count = ctx.selected_count;
            self.ui_dirty = true;
        }
        if !rev_changed {
            return false;
        }
        if self.in_flight_request.is_none() {
            true
        } else {
            self.pending_refresh = true;
            false
        }
    }

    pub fn mark_loading(&mut self, request_id: u64) {
        self.in_flight_request = Some(request_id);
        self.pending_refresh = false;
        self.status = LensStatus::Loading;
        self.ui_dirty = true;
        if self.summary.is_none() {
            self.chart_dirty = true;
        }
    }

    pub fn mark_request_failed(&mut self, err: String) {
        self.in_flight_request = None;
        self.status = LensStatus::Error(truncate_msg(&err, 48));
        self.ui_dirty = true;
        self.chart_dirty = true;
    }

    /// Processes an asynchronous `BackendHttpResult` response from `GET /catalog/summary`.
    /// Returns `true` when a deferred refresh queued during the in-flight request should now fire.
    pub fn apply_http_result(
        &mut self,
        request_id: u64,
        result: Result<(u16, String), String>,
    ) -> bool {
        if let Some(expected) = self.in_flight_request {
            if expected != request_id {
                return false;
            }
            self.in_flight_request = None;
        }
        match result {
            Ok((200, body)) => match json::parse::<CatalogSummary>(&body) {
                Ok(parsed) => {
                    self.summary = Some(parsed);
                    self.status = LensStatus::Live;
                }
                Err(err) => {
                    self.status = LensStatus::Error(truncate_msg(&err, 48));
                }
            },
            Ok((404, _)) => {
                self.summary = None;
                self.status = LensStatus::NoSession;
            }
            Ok((status, _)) => {
                self.status = LensStatus::Error(format!("HTTP {status}"));
            }
            Err(err) => {
                self.status = LensStatus::Error(truncate_msg(&err, 48));
            }
        }
        self.ui_dirty = true;
        self.chart_dirty = true;
        std::mem::take(&mut self.pending_refresh)
    }

    pub fn set_show_facets(&mut self, show_facets: bool) {
        if self.show_facets != show_facets {
            self.show_facets = show_facets;
            self.ui_dirty = true;
            self.chart_dirty = true;
        }
    }

    pub fn set_hide_minor(&mut self, hide_minor: bool) {
        if self.hide_minor != hide_minor {
            self.hide_minor = hide_minor;
            self.ui_dirty = true;
            self.chart_dirty = true;
        }
    }

    /// Returns deterministically ordered top histogram bars for the active view & filter.
    pub fn active_bars(&self, limit: usize) -> Vec<SummaryBar> {
        let Some(summary) = &self.summary else {
            return Vec::new();
        };
        let source = if self.show_facets {
            &summary.facet_cardinalities
        } else {
            &summary.media_types
        };
        if source.is_empty() {
            return Vec::new();
        }
        let mut entries: Vec<(&String, u64)> = source.iter().map(|(k, &v)| (k, v)).collect();
        entries.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0)));

        let max_count = entries.first().map_or(0, |(_, count)| *count);
        if max_count == 0 {
            return Vec::new();
        }
        let sum_count: u64 = entries
            .iter()
            .fold(0_u64, |acc, (_, count)| acc.saturating_add(*count));
        let min_threshold = if self.hide_minor {
            (max_count as f64 * 0.05).ceil() as u64
        } else {
            0
        };

        entries
            .into_iter()
            .filter(|(_, count)| *count >= min_threshold && *count > 0)
            .take(limit)
            .map(|(label, count)| SummaryBar {
                label: clean_bucket_label(label),
                count,
                fraction_of_sum: if sum_count > 0 {
                    (count as f32 / sum_count as f32).clamp(0.0, 1.0)
                } else {
                    0.0
                },
                fraction_of_max: (count as f32 / max_count as f32).clamp(0.0, 1.0),
            })
            .collect()
    }

    /// Renders the Surface B histogram onto `self.canvas`.
    pub fn render_chart(&mut self) {
        if !self.chart_dirty {
            return;
        }
        let w = CHART_WIDTH as i32;
        let h = CHART_HEIGHT as i32;
        self.canvas.clear(rgba(13, 17, 25, 255));

        // Header bar.
        self.canvas.fill_rect(0, 0, w, 17, rgba(20, 27, 39, 255));
        self.canvas.fill_rect(0, 17, w, 1, rgba(48, 64, 88, 255));
        let title = if self.show_facets {
            "FACET CARDINALITY"
        } else {
            "MEDIA DISTRIBUTION"
        };
        self.canvas
            .draw_bitmap_text(6, 5, title, rgba(206, 224, 245, 255), 1);

        if let Some(summary) = &self.summary {
            let total_txt = format!("N={}", summary.total);
            let (tw, _) = RgbaCanvas::measure_bitmap_text(&total_txt, 1);
            self.canvas
                .draw_bitmap_text(w - tw - 6, 5, &total_txt, rgba(130, 196, 244, 255), 1);
        }

        let bars = self.active_bars(6);
        if bars.is_empty() {
            let msg = match &self.status {
                LensStatus::Loading => "FETCHING SUMMARY...",
                LensStatus::NoSession => "NO LIVE SESSION",
                LensStatus::Error(_) => "SUMMARY UNAVAILABLE",
                LensStatus::Idle | LensStatus::Live => "NO ITEMS IN SUMMARY",
            };
            let (mw, mh) = RgbaCanvas::measure_bitmap_text(msg, 1);
            self.canvas.draw_bitmap_text(
                (w - mw) / 2,
                18 + (h - 18 - mh) / 2,
                msg,
                rgba(148, 166, 192, 230),
                1,
            );
            self.canvas
                .stroke_rect(0, 0, w, h, 1, rgba(56, 74, 100, 255));
            self.chart_dirty = false;
            return;
        }

        // Plot area with vertical reference grid lines at 25%, 50%, 75%, 100%.
        let label_col_w = 64_i32;
        let count_col_w = 36_i32;
        let bar_x = label_col_w + 4;
        let bar_max_w = (w - bar_x - count_col_w - 6).max(20);
        let plot_top = 22_i32;
        let plot_bottom = h - 5;

        for q in 1..=4 {
            let gx = bar_x + (bar_max_w * q) / 4;
            self.canvas.fill_rect(
                gx,
                plot_top,
                1,
                plot_bottom - plot_top,
                rgba(30, 40, 56, 255),
            );
        }

        let row_count = bars.len() as i32;
        let row_step = ((plot_bottom - plot_top) / row_count.max(1)).clamp(10, 14);
        let bar_h = (row_step - 3).max(6);

        for (idx, bar) in bars.iter().enumerate() {
            let y = plot_top + (idx as i32) * row_step;
            let bar_color = BAR_PALETTE[idx % BAR_PALETTE.len()];

            // Truncated category label on left.
            let short_label = truncate_ascii_upper(&bar.label, 10);
            self.canvas
                .draw_bitmap_text(5, y + 1, &short_label, rgba(196, 212, 232, 255), 1);

            // Background bar track + filled bar.
            self.canvas
                .fill_rect(bar_x, y, bar_max_w, bar_h, rgba(24, 33, 48, 255));
            let fill_w =
                ((bar.fraction_of_max * bar_max_w as f32).round() as i32).clamp(2, bar_max_w);
            self.canvas.fill_rect(bar_x, y, fill_w, bar_h, bar_color);
            // Crisp 1px top highlight on bar.
            self.canvas
                .fill_rect(bar_x, y, fill_w, 1, rgba(255, 255, 255, 64));

            // Right-aligned compact count readout.
            let count_txt = compact_count(bar.count);
            let (cw, _) = RgbaCanvas::measure_bitmap_text(&count_txt, 1);
            self.canvas.draw_bitmap_text(
                w - cw - 5,
                y + 1,
                &count_txt,
                rgba(218, 230, 245, 255),
                1,
            );
        }

        self.canvas
            .stroke_rect(0, 0, w, h, 1, rgba(56, 74, 100, 255));
        self.chart_dirty = false;
    }

    /// Builds the Surface A `PanelSpec` for `catalog-lens`.
    pub fn build_panel_spec(&self) -> PanelSpec {
        PanelSpecBuilder::new("Catalog Lens", PanelAnchor::RightColumn)
            .width_px(280.0)
            .max_height_px(520.0)
            .collapsible(true)
            .expanded(true)
            .visible(true)
            .build()
    }

    /// Builds the Surface A retained HUD card (status, refresh, histogram canvas, stats, meters).
    pub fn build_ui(&self) -> UiBuilder {
        let mut ui = UiBuilder::new();
        let (badge_text, badge_tone) = self.status.badge();
        let total_str = self
            .summary
            .as_ref()
            .map_or_else(|| "—".to_owned(), |s| s.total.to_string());
        let origins_str = self
            .summary
            .as_ref()
            .map_or_else(|| "0".to_owned(), |s| s.origins.len().to_string());
        let scores_str = self
            .summary
            .as_ref()
            .map_or_else(|| "0".to_owned(), |s| s.score_channels.len().to_string());
        let visible_str = format!("{}/{}", self.scene_visible_points, self.scene_total_points);

        ui.column(NODE_ROOT, None, layout_box(6.0, 6.0, false))
            .row(
                NODE_HEADER_ROW,
                Some(NODE_ROOT),
                layout_box(8.0, 0.0, false),
            )
            .badge(
                NODE_STATUS_BADGE,
                Some(NODE_HEADER_ROW),
                badge_text,
                badge_tone,
            )
            .button(
                NODE_BTN_REFRESH,
                Some(NODE_HEADER_ROW),
                "Refresh",
                UiTone::AccentSearch,
                self.in_flight_request.is_none(),
                self.in_flight_request.is_some(),
            )
            .card(
                NODE_CHART_CARD,
                Some(NODE_ROOT),
                UiSurfaceStyle::Sunken,
                layout_box(0.0, 4.0, false),
            )
            .pixel_canvas(
                NODE_CHART_CANVAS,
                Some(NODE_CHART_CARD),
                CHART_SURFACE_ID,
                CHART_WIDTH as f32,
                CHART_HEIGHT as f32,
                false,
            )
            .card(
                NODE_STATS_CARD,
                Some(NODE_ROOT),
                UiSurfaceStyle::Tray,
                layout_box(4.0, 6.0, false),
            )
            .row(
                NODE_STATS_ROW_1,
                Some(NODE_STATS_CARD),
                layout_box(8.0, 0.0, true),
            )
            .stat(
                NODE_STAT_TOTAL,
                Some(NODE_STATS_ROW_1),
                "Catalog",
                total_str,
                UiTone::Readout,
            )
            .stat(
                NODE_STAT_VISIBLE,
                Some(NODE_STATS_ROW_1),
                "Scene",
                visible_str,
                UiTone::Secondary,
            )
            .row(
                NODE_STATS_ROW_2,
                Some(NODE_STATS_CARD),
                layout_box(8.0, 0.0, true),
            )
            .stat(
                NODE_STAT_ORIGINS,
                Some(NODE_STATS_ROW_2),
                "Origins",
                origins_str,
                UiTone::Badge,
            )
            .stat(
                NODE_STAT_SCORES,
                Some(NODE_STATS_ROW_2),
                "Scores",
                scores_str,
                UiTone::AccentMeter,
            )
            .toggle(
                NODE_TOGGLE_FACETS,
                Some(NODE_ROOT),
                "Show Facet Cardinalities",
                self.show_facets,
                true,
            )
            .toggle(
                NODE_TOGGLE_HIDE_MINOR,
                Some(NODE_ROOT),
                "Hide Small (<5%)",
                self.hide_minor,
                true,
            )
            .divider(NODE_DIVIDER, Some(NODE_ROOT));

        let heading = match &self.status {
            LensStatus::Error(msg) => format!("Error: {msg}"),
            LensStatus::NoSession => "Attach a live session for summary".to_owned(),
            _ if self.show_facets => "Top Facets".to_owned(),
            _ => "Media Breakdown".to_owned(),
        };
        ui.text(
            NODE_BREAKDOWN_HEADER,
            Some(NODE_ROOT),
            heading,
            UiTextRole::Label,
            UiTone::Header,
        );

        let bars = self.active_bars(MAX_METER_ROWS);
        for (idx, bar) in bars.iter().enumerate() {
            let pct = (bar.fraction_of_sum * 100.0).round() as u32;
            let label = if self.show_facets {
                format!("{}: {} vals", bar.label, bar.count)
            } else {
                format!("{}: {} ({pct}%)", bar.label, bar.count)
            };
            let fraction = if self.show_facets {
                bar.fraction_of_max
            } else {
                bar.fraction_of_sum
            };
            ui.meter(
                NODE_METER_BASE + idx as u32,
                Some(NODE_ROOT),
                fraction,
                Some(label),
                UiTone::AccentMeter,
            );
        }

        ui
    }
}

fn clean_bucket_label(raw: &str) -> String {
    raw.strip_prefix("std.").unwrap_or(raw).to_owned()
}

fn truncate_ascii_upper(raw: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for ch in raw.chars().take(max_chars) {
        if ch.is_ascii() {
            out.push(ch.to_ascii_uppercase());
        } else {
            out.push('?');
        }
    }
    out
}

fn compact_count(n: u64) -> String {
    if n >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1_000_000.0)
    } else if n >= 10_000 {
        format!("{}K", n / 1_000)
    } else if n >= 1_000 {
        format!("{:.1}K", n as f64 / 1_000.0)
    } else {
        n.to_string()
    }
}

fn truncate_msg(raw: &str, max_chars: usize) -> String {
    let clean: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .take(max_chars)
        .collect();
    clean.trim().to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    const SAMPLE_SUMMARY_JSON: &str = r#"{
        "session_id": "sess-1",
        "total": 1000,
        "media_types": { "image": 780, "video": 180, "audio": 35, "document": 5 },
        "origins": { "core.local_fs": 950, "builtin:url-catalog": 50 },
        "facet_cardinalities": { "std.media_type": 4, "std.width": 240, "std.height": 180 },
        "score_channels": ["score:similarity", "score:aesthetic"]
    }"#;

    #[test]
    fn parses_summary_json_filters_minor_buckets_and_switches_modes() {
        let mut state = CatalogLensState::default();
        state.mark_loading(7);
        assert_eq!(state.status, LensStatus::Loading);

        state.apply_http_result(7, Ok((200, SAMPLE_SUMMARY_JSON.to_owned())));
        assert_eq!(state.status, LensStatus::Live);
        assert!(state.in_flight_request.is_none());

        let all_media = state.active_bars(6);
        assert_eq!(all_media.len(), 4);
        assert_eq!(all_media[0].label, "image");
        assert_eq!(all_media[0].count, 780);
        assert_eq!(all_media[3].label, "document");
        assert_eq!(all_media[3].count, 5);

        // Hide small (<5% of max 780 = 39) drops audio (35) and document (5).
        state.set_hide_minor(true);
        let major_media = state.active_bars(6);
        assert_eq!(major_media.len(), 2);
        assert_eq!(major_media[0].label, "image");
        assert_eq!(major_media[1].label, "video");

        // Switch to facet cardinalities mode (`std.` prefix stripped cleanly).
        state.set_hide_minor(false);
        state.set_show_facets(true);
        let facets = state.active_bars(6);
        assert_eq!(facets.len(), 3);
        assert_eq!(facets[0].label, "width");
        assert_eq!(facets[0].count, 240);
        assert_eq!(facets[2].label, "media_type");
    }

    #[test]
    fn handles_404_no_session_and_malformed_json_gracefully() {
        let mut state = CatalogLensState::default();
        state.mark_loading(1);
        state.apply_http_result(
            1,
            Ok((404, r#"{"error":"Unknown catalog session"}"#.into())),
        );
        assert_eq!(state.status, LensStatus::NoSession);
        assert!(state.summary.is_none());
        assert!(state.active_bars(6).is_empty());

        state.mark_loading(2);
        state.apply_http_result(2, Ok((200, "not-valid-json".into())));
        assert!(matches!(state.status, LensStatus::Error(_)));
    }

    #[test]
    fn renders_histogram_pixels_and_valid_surface_a_tree() {
        let mut state = CatalogLensState::default();
        state.apply_http_result(1, Ok((200, SAMPLE_SUMMARY_JSON.to_owned())));
        state.render_chart();

        let (rect, bytes) = state.canvas.take_dirty_rect().expect("chart frame dirty");
        assert_eq!((rect.width, rect.height), (CHART_WIDTH, CHART_HEIGHT));
        assert_eq!(bytes.len(), (CHART_WIDTH * CHART_HEIGHT * 4) as usize);

        // Verify at least one bar pixel in the first palette color was drawn.
        let has_primary_bar = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .any(|px| *px == BAR_PALETTE[0]);
        assert!(has_primary_bar, "expected primary bar color in histogram");

        // Verify Surface A UI tree node integrity and unique IDs.
        let ui = state.build_ui();
        let nodes = ui.into_nodes();
        let mut seen = BTreeSet::new();
        for node in &nodes {
            assert!(seen.insert(node.id), "duplicate node id {}", node.id);
            if let Some(parent) = node.parent {
                assert!(seen.contains(&parent), "missing parent {parent}");
            }
        }
    }

    #[test]
    fn defers_scene_refresh_while_in_flight_ignores_stale_request_id_and_saturates_counts() {
        use spatial_viewer_sdk::types::{CameraPose, SceneContext};
        use spatial_viewer_sdk::{vec2, vec3};

        let mut state = CatalogLensState::default();
        state.mark_loading(10);

        let ctx = SceneContext {
            camera: CameraPose {
                position_world: vec3(0.0, 0.0, 0.0),
                position_cube: vec3(0.0, 0.0, 0.0),
                forward: vec3(0.0, 0.0, -1.0),
                up: vec3(0.0, 1.0, 0.0),
                fov_y_radians: 1.0,
                viewport_px: vec2(1280.0, 720.0),
            },
            billboard_world_size: 1.0,
            bounds_cube: None,
            axis_labels: Vec::new(),
            score_label: None,
            scene_revision: 1,
            coord_revision: 42,
            total_points: 10,
            visible_points: 10,
            selected_count: 0,
            hovered_point: None,
            selected_points: Vec::new(),
            hud_hidden: false,
        };
        assert!(!state.apply_scene_context(&ctx));
        assert!(state.pending_refresh);

        // Stale response with mismatched request_id must be ignored without clearing in_flight.
        assert!(!state.apply_http_result(9, Ok((200, SAMPLE_SUMMARY_JSON.to_owned()))));
        assert_eq!(state.in_flight_request, Some(10));
        assert!(state.summary.is_none());

        // Matching response applies state and signals the deferred refresh should now run.
        let huge_json = format!(
            r#"{{"media_types":{{"image":{},"video":{}}}}}"#,
            u64::MAX,
            u64::MAX
        );
        assert!(state.apply_http_result(10, Ok((200, huge_json))));
        assert!(state.in_flight_request.is_none());
        assert!(!state.pending_refresh);
        let bars = state.active_bars(4);
        assert_eq!(bars.len(), 2);
        assert!(bars[0].fraction_of_sum.is_finite());
    }
}
