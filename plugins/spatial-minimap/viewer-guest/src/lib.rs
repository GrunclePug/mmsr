//! `builtin:spatial-minimap` WebAssembly viewer plugin entrypoint.

pub mod minimap;

use std::collections::BTreeSet;

use spatial_viewer_sdk::types::{
    InitInfo, LogLevel, NodeId, PointerButton, PrimId, SurfaceFilter, ViewerEvent,
};
use spatial_viewer_sdk::{export_viewer_plugin, host, surface, ui, ViewerPlugin};

use crate::minimap::{
    MinimapState, ProjectionPlane, SampledPoint, MAX_SAMPLED_POINTS, NODE_BTN_CLEAR_PINS,
    NODE_BTN_DROP_PIN, NODE_PLANE_SELECT, NODE_TOGGLE_ANCHOR, NODE_TOGGLE_BOUNDS,
    NODE_TOGGLE_BREADCRUMBS, NODE_TOGGLE_WORLD_QUAD, NODE_ZOOM_SLIDER, RADAR_SIZE,
    RADAR_SURFACE_ID,
};

#[derive(Default)]
pub struct SpatialMinimapPlugin {
    state: MinimapState,
    active_ui_nodes: BTreeSet<NodeId>,
    active_prims: BTreeSet<PrimId>,
}

impl SpatialMinimapPlugin {
    fn sync_all(&mut self) {
        if self.state.panel_dirty {
            let spec = self.state.build_panel_spec();
            if let Err(err) = ui::set_panel(&spec) {
                host::log(LogLevel::Warn, &format!("set_panel failed: {err}"));
            }
            self.state.panel_dirty = false;
        }

        if self.state.base_dirty || self.state.overlay_dirty {
            self.state.render_radar();
            if let Err(err) = self.state.canvas.flush_to_surface(RADAR_SURFACE_ID) {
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

        if self.state.scene_3d_dirty {
            let scene_3d = self.state.build_scene_3d();
            if let Err(err) = scene_3d.sync_to_host(&mut self.active_prims) {
                host::log(LogLevel::Warn, &format!("scene sync failed: {err}"));
            }
            self.state.scene_3d_dirty = false;
        }
    }

    fn refresh_sampled_points(&mut self) {
        match host::sample_point_positions(MAX_SAMPLED_POINTS) {
            Ok(raw_points) => {
                let sampled = raw_points
                    .into_iter()
                    .map(|(_key, pos, score)| SampledPoint { pos, score })
                    .collect();
                self.state.set_sampled_points(sampled);
            }
            Err(err) => {
                host::log(LogLevel::Debug, &format!("sample_point_positions: {err}"));
            }
        }
    }
}

impl ViewerPlugin for SpatialMinimapPlugin {
    fn init(&mut self, info: InitInfo) -> Result<(), String> {
        let side = RADAR_SIZE
            .min(info.max_pixel_width)
            .min(info.max_pixel_height);
        if side < RADAR_SIZE {
            return Err(format!(
                "minimap requires at least {RADAR_SIZE}x{RADAR_SIZE} pixel surface (limit {side})"
            ));
        }
        surface::create_surface(
            RADAR_SURFACE_ID,
            RADAR_SIZE,
            RADAR_SIZE,
            SurfaceFilter::Nearest,
        )?;
        self.sync_all();
        Ok(())
    }

    fn on_event(&mut self, event: ViewerEvent) {
        match event {
            ViewerEvent::SceneChanged(ctx) => {
                if self.state.apply_scene_context(&ctx) {
                    self.refresh_sampled_points();
                }
            }
            ViewerEvent::UiSelect((NODE_PLANE_SELECT, idx)) => {
                self.state.set_plane(ProjectionPlane::from_index(idx));
            }
            ViewerEvent::UiSlider((NODE_ZOOM_SLIDER, value)) => {
                self.state.set_zoom(value);
            }
            ViewerEvent::UiToggle((node_id, checked)) => match node_id {
                NODE_TOGGLE_BOUNDS => {
                    self.state.show_bounds_3d = checked;
                    self.state.ui_dirty = true;
                    self.state.scene_3d_dirty = true;
                }
                NODE_TOGGLE_BREADCRUMBS => {
                    self.state.show_breadcrumbs_3d = checked;
                    self.state.ui_dirty = true;
                    self.state.scene_3d_dirty = true;
                }
                NODE_TOGGLE_WORLD_QUAD => {
                    self.state.show_world_quad = checked;
                    self.state.ui_dirty = true;
                    self.state.scene_3d_dirty = true;
                }
                NODE_TOGGLE_ANCHOR => {
                    self.state.anchor_left = checked;
                    self.state.panel_dirty = true;
                    self.state.ui_dirty = true;
                }
                _ => {}
            },
            ViewerEvent::UiClick(NODE_BTN_DROP_PIN) => {
                if let Some(pin) = self.state.drop_pin_at_camera() {
                    host::toast(&format!("Dropped {}", pin.label), false);
                }
            }
            ViewerEvent::UiClick(NODE_BTN_CLEAR_PINS) => {
                self.state.clear_pins();
            }
            ViewerEvent::SurfacePointerDown((RADAR_SURFACE_ID, _pos, PointerButton::Primary)) => {
                self.state.pointer_down_on_radar = true;
            }
            ViewerEvent::SurfacePointerUp((RADAR_SURFACE_ID, pos, PointerButton::Primary)) => {
                if self.state.pointer_down_on_radar {
                    self.state.pointer_down_on_radar = false;
                    if let Some((target, radius)) = self.state.focus_target_from_radar_click(pos) {
                        if let Err(err) = host::request_camera_focus(target, radius) {
                            host::log(LogLevel::Debug, &format!("camera focus refused: {err}"));
                        }
                    }
                }
            }
            ViewerEvent::SurfacePointerLeave(RADAR_SURFACE_ID) => {
                self.state.pointer_down_on_radar = false;
            }
            ViewerEvent::SurfaceScroll((RADAR_SURFACE_ID, _pos, delta)) => {
                self.state.adjust_zoom(delta);
            }
            ViewerEvent::ScenePrimClick((prim_id, PointerButton::Primary, _hit)) => {
                if let Some(pin) = self.state.pin_for_prim_id(prim_id) {
                    let target = pin.position_cube;
                    if let Err(err) = host::request_camera_focus(target, 2.0) {
                        host::log(LogLevel::Debug, &format!("pin focus refused: {err}"));
                    }
                }
            }
            _ => {}
        }

        self.sync_all();
    }
}

export_viewer_plugin!(SpatialMinimapPlugin);
