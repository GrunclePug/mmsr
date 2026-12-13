//! Hybrid `catalog-lens` WebAssembly viewer module for `builtin:catalog-inspector`.

pub mod lens;

use std::collections::BTreeSet;

use spatial_viewer_sdk::types::{
    HttpMethod, InitInfo, LogLevel, NodeId, SurfaceFilter, ViewerEvent,
};
use spatial_viewer_sdk::{export_viewer_plugin, host, surface, ui, ViewerPlugin};

use crate::lens::{
    CatalogLensState, CHART_HEIGHT, CHART_SURFACE_ID, CHART_WIDTH, NODE_BTN_REFRESH,
    NODE_TOGGLE_FACETS, NODE_TOGGLE_HIDE_MINOR, SUMMARY_PATH,
};

#[derive(Default)]
pub struct CatalogLensPlugin {
    state: CatalogLensState,
    active_ui_nodes: BTreeSet<NodeId>,
}

impl CatalogLensPlugin {
    fn request_summary(&mut self) {
        if self.state.in_flight_request.is_some() {
            return;
        }
        match host::request_plugin_http(HttpMethod::Get, SUMMARY_PATH, None) {
            Ok(req_id) => {
                self.state.mark_loading(req_id);
            }
            Err(err) => {
                host::log(
                    LogLevel::Warn,
                    &format!("summary HTTP request failed: {err}"),
                );
                self.state.mark_request_failed(err);
            }
        }
    }

    fn sync_all(&mut self) {
        if self.state.panel_dirty {
            let spec = self.state.build_panel_spec();
            if let Err(err) = ui::set_panel(&spec) {
                host::log(LogLevel::Warn, &format!("set_panel failed: {err}"));
            }
            self.state.panel_dirty = false;
        }

        if self.state.chart_dirty {
            self.state.render_chart();
            if let Err(err) = self.state.canvas.flush_to_surface(CHART_SURFACE_ID) {
                host::log(LogLevel::Warn, &format!("update_surface failed: {err}"));
            }
        }

        if self.state.ui_dirty {
            let ui_tree = self.state.build_ui();
            if let Err(err) = ui_tree.sync_to_host(&mut self.active_ui_nodes) {
                host::log(LogLevel::Warn, &format!("ui sync failed: {err}"));
            }
            self.state.ui_dirty = false;
        }
    }
}

impl ViewerPlugin for CatalogLensPlugin {
    fn init(&mut self, info: InitInfo) -> Result<(), String> {
        if info.max_pixel_width < CHART_WIDTH || info.max_pixel_height < CHART_HEIGHT {
            return Err(format!(
                "catalog-lens requires at least {CHART_WIDTH}x{CHART_HEIGHT} pixel surface"
            ));
        }
        surface::create_surface(
            CHART_SURFACE_ID,
            CHART_WIDTH,
            CHART_HEIGHT,
            SurfaceFilter::Nearest,
        )?;
        self.request_summary();
        self.sync_all();
        Ok(())
    }

    fn on_event(&mut self, event: ViewerEvent) {
        match event {
            ViewerEvent::SceneChanged(ctx) => {
                if self.state.apply_scene_context(&ctx) {
                    self.request_summary();
                }
            }
            ViewerEvent::BackendHttpResult((req_id, result)) => {
                if self.state.apply_http_result(req_id, result) {
                    self.request_summary();
                }
            }
            ViewerEvent::UiClick(NODE_BTN_REFRESH) => {
                self.request_summary();
            }
            ViewerEvent::UiToggle((NODE_TOGGLE_FACETS, checked)) => {
                self.state.set_show_facets(checked);
            }
            ViewerEvent::UiToggle((NODE_TOGGLE_HIDE_MINOR, checked)) => {
                self.state.set_hide_minor(checked);
            }
            _ => {}
        }
        self.sync_all();
    }
}

export_viewer_plugin!(CatalogLensPlugin);
