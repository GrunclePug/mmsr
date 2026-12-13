//! Core spatial minimap projection, dirty-rect radar rendering, UI, and 3D scene logic.
//!
//! Kept free of direct Wasm host calls so native `cargo test` exercises all projection,
//! dirty-rect tracking, breadcrumb, pin, UI tree, and 3D primitive invariants directly.

use spatial_viewer_sdk::scene::PrimTransform;
use spatial_viewer_sdk::types::{
    BillboardMode, MarkerShape, NodeId, PanelAnchor, PrimId, SceneContext, SurfaceId,
    UiSurfaceStyle, UiTone, Vec2, Vec3,
};
use spatial_viewer_sdk::ui::PanelSpec;
use spatial_viewer_sdk::{
    color_rgba, layout_box, rgba, transform_cube, vec2, vec3, PanelSpecBuilder, Rgba, RgbaCanvas,
    SceneBuilder, UiBuilder,
};

pub const RADAR_SURFACE_ID: SurfaceId = 1;
pub const RADAR_SIZE: u32 = 256;
pub const MAX_SAMPLED_POINTS: u32 = 1_024;
pub const MAX_BREADCRUMBS: usize = 96;
pub const BREADCRUMB_MIN_STEP_SQ: f32 = 0.35 * 0.35;
pub const MAX_PINS: usize = 16;
pub const ZOOM_MIN: f32 = 0.5;
pub const ZOOM_MAX: f32 = 4.0;
pub const ZOOM_STEP: f32 = 0.25;

// Surface A UI Node IDs.
pub const NODE_ROOT: NodeId = 1;
pub const NODE_RADAR_CARD: NodeId = 2;
pub const NODE_RADAR_CANVAS: NodeId = 3;
pub const NODE_STATS_ROW: NodeId = 4;
pub const NODE_STAT_POINTS: NodeId = 5;
pub const NODE_STAT_PINS: NodeId = 6;
pub const NODE_STAT_CAM: NodeId = 7;
pub const NODE_DIVIDER_1: NodeId = 8;
pub const NODE_PLANE_SELECT: NodeId = 9;
pub const NODE_ZOOM_SLIDER: NodeId = 10;
pub const NODE_TOGGLE_BOUNDS: NodeId = 11;
pub const NODE_TOGGLE_BREADCRUMBS: NodeId = 12;
pub const NODE_TOGGLE_WORLD_QUAD: NodeId = 13;
pub const NODE_TOGGLE_ANCHOR: NodeId = 14;
pub const NODE_PIN_ROW: NodeId = 15;
pub const NODE_BTN_DROP_PIN: NodeId = 16;
pub const NODE_BTN_CLEAR_PINS: NodeId = 17;

// Surface A 3D Primitive IDs.
pub const PRIM_BOUNDS: PrimId = 1;
pub const PRIM_BREADCRUMBS: PrimId = 2;
pub const PRIM_RADAR_QUAD: PrimId = 3;
pub const PRIM_PIN_MARKER_BASE: PrimId = 100;
pub const PRIM_PIN_LABEL_BASE: PrimId = 200;

/// Orthographic radar projection plane.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ProjectionPlane {
    #[default]
    Xz,
    Xy,
    Zy,
}

impl ProjectionPlane {
    pub fn from_index(idx: u32) -> Self {
        match idx {
            1 => Self::Xy,
            2 => Self::Zy,
            _ => Self::Xz,
        }
    }

    pub fn index(self) -> u32 {
        match self {
            Self::Xz => 0,
            Self::Xy => 1,
            Self::Zy => 2,
        }
    }

    pub fn short_label(self) -> &'static str {
        match self {
            Self::Xz => "XZ",
            Self::Xy => "XY",
            Self::Zy => "ZY",
        }
    }

    pub fn axis_pair_labels(self) -> (&'static str, &'static str) {
        match self {
            Self::Xz => ("+X", "-Z"),
            Self::Xy => ("+X", "+Y"),
            Self::Zy => ("+Z", "+Y"),
        }
    }

    /// Extracts `(u, v)` plane coordinates where `+u` is right and `+v` is up on radar.
    pub fn project_2d(self, p: Vec3) -> (f32, f32) {
        match self {
            Self::Xz => (p.x, -p.z),
            Self::Xy => (p.x, p.y),
            Self::Zy => (p.z, p.y),
        }
    }

    /// Reconstructs a 3D cube-space coordinate from `(u, v)` plus the perpendicular axis from `fallback`.
    pub fn unproject_3d(self, u: f32, v: f32, fallback: Vec3) -> Vec3 {
        match self {
            Self::Xz => vec3(u, fallback.y, -v),
            Self::Xy => vec3(u, v, fallback.z),
            Self::Zy => vec3(fallback.x, v, u),
        }
    }
}

/// Cached point sample from `host::sample_point_positions`.
#[derive(Debug, Clone, Copy)]
pub struct SampledPoint {
    pub pos: Vec3,
    pub score: Option<f32>,
}

/// User-dropped spatial bookmark pin.
#[derive(Debug, Clone)]
pub struct LandmarkPin {
    pub id: u32,
    pub position_cube: Vec3,
    pub label: String,
}

/// Computed 2D orthographic view framing the radar canvas.
#[derive(Debug, Clone, Copy)]
pub struct RadarView {
    pub center_u: f32,
    pub center_v: f32,
    pub half_span: f32,
}

impl RadarView {
    /// Projects a cube-space point into integer canvas pixel coordinates `(px, py)`.
    /// Non-finite inputs return a sentinel far off-canvas; finite extreme values are clamped
    /// to prevent `i32` overflow in downstream pixel arithmetic.
    pub fn world_to_pixel(self, plane: ProjectionPlane, pos: Vec3, size: u32) -> (i32, i32) {
        if !is_finite_vec3(pos)
            || !self.center_u.is_finite()
            || !self.center_v.is_finite()
            || !self.half_span.is_finite()
        {
            return (-100_000, -100_000);
        }
        let (u, v) = plane.project_2d(pos);
        let span = (2.0 * self.half_span).max(1e-4);
        let nx = 0.5 + (u - self.center_u) / span;
        let ny = 0.5 - (v - self.center_v) / span;
        if !nx.is_finite() || !ny.is_finite() {
            return (-100_000, -100_000);
        }
        let max_idx = size.saturating_sub(1) as f32;
        let px = (nx * max_idx).round().clamp(-100_000.0, 100_000.0) as i32;
        let py = (ny * max_idx).round().clamp(-100_000.0, 100_000.0) as i32;
        (px, py)
    }

    /// Unprojects normalized canvas coordinates `norm` in `[0..=1, 0..=1]` back to 3D cube space.
    /// Returns `None` if `norm` or the radar view / fallback contains non-finite values.
    pub fn norm_to_cube(self, plane: ProjectionPlane, norm: Vec2, fallback: Vec3) -> Option<Vec3> {
        if !norm.x.is_finite()
            || !norm.y.is_finite()
            || !is_finite_vec3(fallback)
            || !self.center_u.is_finite()
            || !self.center_v.is_finite()
            || !self.half_span.is_finite()
        {
            return None;
        }
        let nx = norm.x.clamp(0.0, 1.0);
        let ny = norm.y.clamp(0.0, 1.0);
        let u = self.center_u + (nx - 0.5) * 2.0 * self.half_span;
        let v = self.center_v + (0.5 - ny) * 2.0 * self.half_span;
        let target = plane.unproject_3d(u, v, fallback);
        is_finite_vec3(target).then_some(target)
    }
}

/// Pure-Rust state machine for the `spatial-minimap` viewer plugin.
#[derive(Debug)]
pub struct MinimapState {
    pub plane: ProjectionPlane,
    pub zoom: f32,
    pub anchor_left: bool,
    pub show_bounds_3d: bool,
    pub show_breadcrumbs_3d: bool,
    pub show_world_quad: bool,
    pub pointer_down_on_radar: bool,

    pub scene_revision: Option<u64>,
    pub total_points: u32,
    pub visible_points: u32,
    pub selected_count: u32,
    pub bounds_cube: Option<(Vec3, Vec3)>,
    pub camera_cube: Vec3,
    pub camera_forward: Vec3,
    pub hovered_point: Option<Vec3>,
    pub selected_points: Vec<Vec3>,

    pub sampled_points: Vec<SampledPoint>,
    pub breadcrumbs: Vec<Vec3>,
    pub pins: Vec<LandmarkPin>,
    pub next_pin_id: u32,

    pub canvas: RgbaCanvas,
    base_layer: Vec<u8>,
    last_overlay_bbox: Option<(i32, i32, i32, i32)>,
    pub base_dirty: bool,
    pub overlay_dirty: bool,
    pub ui_dirty: bool,
    pub panel_dirty: bool,
    pub scene_3d_dirty: bool,
}

impl Default for MinimapState {
    fn default() -> Self {
        let canvas = RgbaCanvas::new(RADAR_SIZE, RADAR_SIZE);
        let base_layer = vec![0; (RADAR_SIZE as usize) * (RADAR_SIZE as usize) * 4];
        Self {
            plane: ProjectionPlane::Xz,
            zoom: 1.0,
            anchor_left: false,
            show_bounds_3d: true,
            show_breadcrumbs_3d: true,
            show_world_quad: false,
            pointer_down_on_radar: false,

            scene_revision: None,
            total_points: 0,
            visible_points: 0,
            selected_count: 0,
            bounds_cube: None,
            camera_cube: vec3(0.0, 2.0, 6.0),
            camera_forward: vec3(0.0, 0.0, -1.0),
            hovered_point: None,
            selected_points: Vec::new(),

            sampled_points: Vec::new(),
            breadcrumbs: Vec::new(),
            pins: Vec::new(),
            next_pin_id: 1,

            canvas,
            base_layer,
            last_overlay_bbox: None,
            base_dirty: true,
            overlay_dirty: true,
            ui_dirty: true,
            panel_dirty: true,
            scene_3d_dirty: true,
        }
    }
}

impl MinimapState {
    /// Computes the active orthographic radar view framing scene bounds and zoom.
    pub fn radar_view(&self) -> RadarView {
        let (min_b, max_b) = self.effective_bounds();
        let center_cube = vec3(
            min_b.x + 0.5 * (max_b.x - min_b.x),
            min_b.y + 0.5 * (max_b.y - min_b.y),
            min_b.z + 0.5 * (max_b.z - min_b.z),
        );
        let (cu_scene, cv_scene) = self.plane.project_2d(center_cube);
        let (u0, v0) = self.plane.project_2d(min_b);
        let (u1, v1) = self.plane.project_2d(max_b);
        let extent_u = (u1 - u0).abs();
        let extent_v = (v1 - v0).abs();
        let raw_half = 0.5 * extent_u.max(extent_v) * 1.18;
        let base_half = if raw_half.is_finite() {
            raw_half.max(2.5)
        } else {
            5.0
        };
        let zoom = if self.zoom.is_finite() {
            self.zoom.clamp(ZOOM_MIN, ZOOM_MAX)
        } else {
            1.0
        };

        // When zoomed in beyond 1.25x, smoothly bias center toward the camera position.
        let follow = ((zoom - 1.0) / 1.5).clamp(0.0, 1.0);
        let cam = if is_finite_vec3(self.camera_cube) {
            self.camera_cube
        } else {
            center_cube
        };
        let (cu_cam, cv_cam) = self.plane.project_2d(cam);
        let delta_u = cu_cam - cu_scene;
        let delta_v = cv_cam - cv_scene;
        let center_u = if delta_u.is_finite() {
            cu_scene + delta_u * follow
        } else {
            cu_scene
        };
        let center_v = if delta_v.is_finite() {
            cv_scene + delta_v * follow
        } else {
            cv_scene
        };

        RadarView {
            center_u: if center_u.is_finite() { center_u } else { 0.0 },
            center_v: if center_v.is_finite() { center_v } else { 0.0 },
            half_span: (base_half / zoom).max(0.5),
        }
    }

    pub fn effective_bounds(&self) -> (Vec3, Vec3) {
        if let Some((min_b, max_b)) = self.bounds_cube.and_then(|(a, b)| normalize_bounds(a, b)) {
            return (min_b, max_b);
        }
        let mut finite_iter = self
            .sampled_points
            .iter()
            .map(|pt| pt.pos)
            .filter(|&pos| is_finite_vec3(pos));
        if let Some(first) = finite_iter.next() {
            let mut min_v = first;
            let mut max_v = first;
            for pos in finite_iter {
                min_v.x = min_v.x.min(pos.x);
                min_v.y = min_v.y.min(pos.y);
                min_v.z = min_v.z.min(pos.z);
                max_v.x = max_v.x.max(pos.x);
                max_v.y = max_v.y.max(pos.y);
                max_v.z = max_v.z.max(pos.z);
            }
            if let Some(norm) = normalize_bounds(min_v, max_v) {
                return norm;
            }
        }
        (vec3(-5.0, -3.0, -5.0), vec3(5.0, 3.0, 5.0))
    }

    /// Applies an incoming `SceneContext` snapshot. Returns `true` if `scene_revision` changed
    /// and the caller should refresh `sample_point_positions`.
    pub fn apply_scene_context(&mut self, ctx: &SceneContext) -> bool {
        let rev_changed = self.scene_revision != Some(ctx.scene_revision);
        self.scene_revision = Some(ctx.scene_revision);

        let cam_pos_finite = is_finite_vec3(ctx.camera.position_cube);
        let cam_fwd_finite = is_finite_vec3(ctx.camera.forward);

        let stats_changed = self.total_points != ctx.total_points
            || self.visible_points != ctx.visible_points
            || self.selected_count != ctx.selected_count
            || (cam_pos_finite && vec3_diff_gt(self.camera_cube, ctx.camera.position_cube, 0.05));

        self.total_points = ctx.total_points;
        self.visible_points = ctx.visible_points;
        self.selected_count = ctx.selected_count;

        let incoming_bounds = ctx.bounds_cube.and_then(|(a, b)| normalize_bounds(a, b));
        let bounds_changed = match (self.bounds_cube, incoming_bounds) {
            (Some((a0, a1)), Some((b0, b1))) => {
                vec3_diff_gt(a0, b0, 1e-3) || vec3_diff_gt(a1, b1, 1e-3)
            }
            (None, None) => false,
            _ => true,
        };
        if bounds_changed {
            self.bounds_cube = incoming_bounds;
            self.base_dirty = true;
            self.scene_3d_dirty = true;
        }

        let cam_moved = (cam_pos_finite
            && vec3_diff_gt(self.camera_cube, ctx.camera.position_cube, 1e-3))
            || (cam_fwd_finite && vec3_diff_gt(self.camera_forward, ctx.camera.forward, 1e-3));
        if cam_pos_finite {
            self.camera_cube = ctx.camera.position_cube;
            if self.record_breadcrumb(ctx.camera.position_cube) {
                self.scene_3d_dirty = true;
                self.overlay_dirty = true;
            }
        }
        if cam_fwd_finite {
            self.camera_forward = ctx.camera.forward;
        }

        // When zoomed in, the radar view pans with the camera, so base layer must repaint on move.
        if cam_moved {
            if self.zoom > 1.01 {
                self.base_dirty = true;
            } else {
                self.overlay_dirty = true;
            }
        }

        let new_hover = ctx
            .hovered_point
            .as_ref()
            .map(|pt| pt.position_cube)
            .filter(|&pos| is_finite_vec3(pos));
        let hover_changed = match (self.hovered_point, new_hover) {
            (Some(a), Some(b)) => vec3_diff_gt(a, b, 1e-3),
            (None, None) => false,
            _ => true,
        };
        if hover_changed {
            self.hovered_point = new_hover;
            self.overlay_dirty = true;
        }

        let new_selected: Vec<Vec3> = ctx
            .selected_points
            .iter()
            .map(|pt| pt.position_cube)
            .filter(|&pos| is_finite_vec3(pos))
            .collect();
        if new_selected.len() != self.selected_points.len()
            || new_selected
                .iter()
                .zip(&self.selected_points)
                .any(|(&a, &b)| vec3_diff_gt(a, b, 1e-3))
        {
            self.selected_points = new_selected;
            self.overlay_dirty = true;
        }

        if stats_changed {
            self.ui_dirty = true;
        }
        if rev_changed {
            self.base_dirty = true;
            self.scene_3d_dirty = true;
        }
        rev_changed
    }

    /// Replaces cached sampled points from `host::sample_point_positions`, dropping non-finite positions.
    pub fn set_sampled_points(&mut self, points: Vec<SampledPoint>) {
        self.sampled_points = points
            .into_iter()
            .filter(|pt| is_finite_vec3(pt.pos))
            .collect();
        self.base_dirty = true;
        self.overlay_dirty = true;
        self.ui_dirty = true;
    }

    /// Records a camera breadcrumb if it moved beyond the minimum step threshold.
    pub fn record_breadcrumb(&mut self, pos: Vec3) -> bool {
        if !is_finite_vec3(pos) {
            return false;
        }
        if let Some(&last) = self.breadcrumbs.last() {
            if dist_sq(last, pos) < BREADCRUMB_MIN_STEP_SQ {
                return false;
            }
        }
        if self.breadcrumbs.len() >= MAX_BREADCRUMBS {
            self.breadcrumbs.remove(0);
        }
        self.breadcrumbs.push(pos);
        true
    }

    pub fn set_plane(&mut self, plane: ProjectionPlane) {
        if self.plane != plane {
            self.plane = plane;
            self.base_dirty = true;
            self.overlay_dirty = true;
            self.ui_dirty = true;
        }
    }

    pub fn set_zoom(&mut self, zoom: f32) {
        if !zoom.is_finite() {
            return;
        }
        let clamped = (zoom.clamp(ZOOM_MIN, ZOOM_MAX) / ZOOM_STEP).round() * ZOOM_STEP;
        if (self.zoom - clamped).abs() > 1e-3 {
            self.zoom = clamped;
            self.base_dirty = true;
            self.overlay_dirty = true;
            self.ui_dirty = true;
        }
    }

    pub fn adjust_zoom(&mut self, scroll_delta: f32) {
        if !scroll_delta.is_finite() {
            return;
        }
        let dir = if scroll_delta > 0.0 {
            ZOOM_STEP
        } else if scroll_delta < 0.0 {
            -ZOOM_STEP
        } else {
            0.0
        };
        if dir != 0.0 {
            self.set_zoom(self.zoom + dir);
        }
    }

    /// Drops a new landmark pin at the current camera cube position (capped at `MAX_PINS`).
    pub fn drop_pin_at_camera(&mut self) -> Option<&LandmarkPin> {
        if !is_finite_vec3(self.camera_cube) {
            return None;
        }
        if self.pins.len() >= MAX_PINS {
            self.pins.remove(0);
        }
        let id = self.next_pin_id;
        self.next_pin_id = self.next_pin_id.saturating_add(1);
        self.pins.push(LandmarkPin {
            id,
            position_cube: self.camera_cube,
            label: format!("Pin #{id}"),
        });
        self.overlay_dirty = true;
        self.ui_dirty = true;
        self.scene_3d_dirty = true;
        self.pins.last()
    }

    pub fn clear_pins(&mut self) {
        if !self.pins.is_empty() {
            self.pins.clear();
            self.overlay_dirty = true;
            self.ui_dirty = true;
            self.scene_3d_dirty = true;
        }
    }

    /// Computes camera focus target & radius for a click at normalized radar position `norm`.
    /// Returns `None` if `norm` or the computed target is non-finite.
    pub fn focus_target_from_radar_click(&self, norm: Vec2) -> Option<(Vec3, f32)> {
        let view = self.radar_view();
        let target = view.norm_to_cube(self.plane, norm, self.camera_cube)?;
        let radius = (view.half_span * 0.25).clamp(1.25, 4.5);
        radius.is_finite().then_some((target, radius))
    }

    /// Looks up a pin position from a clicked 3D primitive ID.
    pub fn pin_for_prim_id(&self, prim_id: PrimId) -> Option<&LandmarkPin> {
        if prim_id >= PRIM_PIN_MARKER_BASE && prim_id < PRIM_PIN_MARKER_BASE + (MAX_PINS as u32) {
            let idx = (prim_id - PRIM_PIN_MARKER_BASE) as usize;
            return self.pins.get(idx);
        }
        if prim_id >= PRIM_PIN_LABEL_BASE && prim_id < PRIM_PIN_LABEL_BASE + (MAX_PINS as u32) {
            let idx = (prim_id - PRIM_PIN_LABEL_BASE) as usize;
            return self.pins.get(idx);
        }
        None
    }

    /// Renders radar changes onto `self.canvas`, using dirty-rect incremental overlay updates
    /// when only camera/hover/pins changed and full static redraws on view/point changes.
    pub fn render_radar(&mut self) {
        if !self.base_dirty && !self.overlay_dirty {
            return;
        }
        let view = self.radar_view();
        if self.base_dirty {
            self.render_static_base(view);
            self.last_overlay_bbox = None;
            self.base_dirty = false;
            self.overlay_dirty = true;
        } else if let Some((x0, y0, x1, y1)) = self.last_overlay_bbox {
            // Restore only the previously painted dynamic overlay region for compact dirty-rect upload.
            self.canvas
                .restore_rect_from_layer(&self.base_layer, x0, y0, x1 - x0 + 1, y1 - y0 + 1);
        }

        let new_bbox = self.render_dynamic_overlay(view);
        self.last_overlay_bbox = new_bbox;
        self.overlay_dirty = false;
    }

    fn render_static_base(&mut self, view: RadarView) {
        let size = RADAR_SIZE as i32;
        self.canvas.clear(rgba(13, 17, 25, 255));

        // Scene bounds interior tint (pre-blended opaque tint for fast bulk-memory fill).
        let (min_b, max_b) = self.effective_bounds();
        let (bx0, by0) = view.world_to_pixel(self.plane, min_b, RADAR_SIZE);
        let (bx1, by1) = view.world_to_pixel(self.plane, max_b, RADAR_SIZE);
        let rx0 = bx0.min(bx1);
        let ry0 = by0.min(by1);
        let rw = bx0.max(bx1).saturating_sub(rx0).max(1);
        let rh = by0.max(by1).saturating_sub(ry0).max(1);
        self.canvas
            .fill_rect(rx0, ry0, rw, rh, rgba(16, 24, 36, 255));

        // 4x4 grid + slightly brighter center axes.
        let grid_col = rgba(28, 38, 54, 255);
        let axis_col = rgba(46, 62, 86, 255);
        for step in 1..4 {
            let p = (size * step) / 4;
            let col = if step == 2 { axis_col } else { grid_col };
            self.canvas.fill_rect(p, 0, 1, size, col);
            self.canvas.fill_rect(0, p, size, 1, col);
        }

        // Scene bounds frame outline projected onto the active radar plane.
        self.canvas
            .stroke_rect(rx0, ry0, rw, rh, 1, rgba(74, 152, 224, 180));

        // Sampled catalog points scatter.
        let dot_size = if self.sampled_points.len() > 1_000 {
            1
        } else {
            2
        };
        for pt in &self.sampled_points {
            let (px, py) = view.world_to_pixel(self.plane, pt.pos, RADAR_SIZE);
            if px < 1 || py < 1 || px >= size - 1 || py >= size - 1 {
                continue;
            }
            let color = score_color(pt.score);
            if dot_size == 1 {
                self.canvas.set_pixel(px, py, color);
            } else {
                self.canvas.fill_rect(px, py, 2, 2, color);
            }
        }

        // Crisp HUD legend pills (plane + zoom top-left, axis directions bottom-right).
        let header = format!("{} {:.2}X", self.plane.short_label(), self.zoom);
        let (hw, hh) = RgbaCanvas::measure_bitmap_text(&header, 1);
        self.canvas
            .fill_rect(5, 5, hw + 8, hh + 6, rgba(10, 14, 22, 235));
        self.canvas
            .stroke_rect(5, 5, hw + 8, hh + 6, 1, rgba(72, 104, 142, 200));
        self.canvas
            .draw_bitmap_text(9, 8, &header, rgba(214, 232, 250, 255), 1);

        let (ax_h, ax_v) = self.plane.axis_pair_labels();
        let axes = format!("{ax_h} {ax_v}");
        let (aw, ah) = RgbaCanvas::measure_bitmap_text(&axes, 1);
        let ax_x = size - aw - 13;
        let ax_y = size - ah - 11;
        self.canvas
            .fill_rect(ax_x, ax_y, aw + 8, ah + 6, rgba(10, 14, 22, 235));
        self.canvas
            .draw_bitmap_text(ax_x + 4, ax_y + 3, &axes, rgba(154, 186, 218, 255), 1);

        // Outer border.
        self.canvas
            .stroke_rect(0, 0, size, size, 1, rgba(64, 86, 114, 255));
        self.base_layer.copy_from_slice(self.canvas.pixels());
    }

    fn render_dynamic_overlay(&mut self, view: RadarView) -> Option<(i32, i32, i32, i32)> {
        let mut bbox: Option<(i32, i32, i32, i32)> = None;
        let size = RADAR_SIZE as i32;

        // 1. Breadcrumb trail segments.
        if self.breadcrumbs.len() >= 2 {
            let trail_col = rgba(246, 184, 72, 175);
            for pair in self.breadcrumbs.windows(2) {
                let (x0, y0) = view.world_to_pixel(self.plane, pair[0], RADAR_SIZE);
                let (x1, y1) = view.world_to_pixel(self.plane, pair[1], RADAR_SIZE);
                self.canvas.draw_line(x0, y0, x1, y1, trail_col);
                include_bbox(
                    &mut bbox,
                    x0.min(x1).saturating_sub(1),
                    y0.min(y1).saturating_sub(1),
                    x0.max(x1).saturating_add(1),
                    y0.max(y1).saturating_add(1),
                    size,
                );
            }
        }

        // 2. Selected catalog points.
        let sel_col = rgba(255, 218, 84, 240);
        for &pos in &self.selected_points {
            let (px, py) = view.world_to_pixel(self.plane, pos, RADAR_SIZE);
            self.canvas
                .fill_rect(px.saturating_sub(1), py.saturating_sub(1), 3, 3, sel_col);
            include_bbox(
                &mut bbox,
                px.saturating_sub(2),
                py.saturating_sub(2),
                px.saturating_add(2),
                py.saturating_add(2),
                size,
            );
        }

        // 3. Hovered catalog point highlight ring.
        if let Some(pos) = self.hovered_point {
            let (px, py) = view.world_to_pixel(self.plane, pos, RADAR_SIZE);
            self.canvas
                .stroke_circle(px, py, 4, rgba(255, 255, 255, 235));
            include_bbox(
                &mut bbox,
                px.saturating_sub(5),
                py.saturating_sub(5),
                px.saturating_add(5),
                py.saturating_add(5),
                size,
            );
        }

        // 4. User-dropped pins.
        for pin in &self.pins {
            let (px, py) = view.world_to_pixel(self.plane, pin.position_cube, RADAR_SIZE);
            self.canvas.fill_circle(px, py, 3, rgba(244, 96, 152, 255));
            self.canvas
                .stroke_circle(px, py, 4, rgba(255, 242, 248, 230));
            include_bbox(
                &mut bbox,
                px.saturating_sub(5),
                py.saturating_sub(5),
                px.saturating_add(5),
                py.saturating_add(5),
                size,
            );
        }

        // 5. Camera frustum cone + heading ray + center marker.
        let (cx, cy) = view.world_to_pixel(self.plane, self.camera_cube, RADAR_SIZE);
        let (fu, fv) = self.plane.project_2d(self.camera_forward);
        // Convert plane vector (u right, v up) to pixel vector (dx right, dy down).
        let (dx, dy) = (fu, -fv);
        let len = (dx * dx + dy * dy).sqrt();
        let (dir_x, dir_y) = if len > 1e-4 {
            (dx / len, dy / len)
        } else {
            (0.0, -1.0)
        };
        let perp_x = -dir_y;
        let perp_y = dir_x;
        let cone_len = 22.0_f32;
        let cone_half_w = 11.0_f32;
        let left_tip = (
            (cx as f32 + dir_x * cone_len + perp_x * cone_half_w).round() as i32,
            (cy as f32 + dir_y * cone_len + perp_y * cone_half_w).round() as i32,
        );
        let right_tip = (
            (cx as f32 + dir_x * cone_len - perp_x * cone_half_w).round() as i32,
            (cy as f32 + dir_y * cone_len - perp_y * cone_half_w).round() as i32,
        );
        let nose_tip = (
            (cx as f32 + dir_x * 14.0).round() as i32,
            (cy as f32 + dir_y * 14.0).round() as i32,
        );
        self.canvas
            .fill_triangle((cx, cy), left_tip, right_tip, rgba(82, 214, 255, 76));
        self.canvas
            .draw_line(cx, cy, nose_tip.0, nose_tip.1, rgba(164, 240, 255, 255));
        self.canvas.fill_circle(cx, cy, 3, rgba(255, 255, 255, 255));
        self.canvas
            .stroke_circle(cx, cy, 4, rgba(46, 198, 255, 255));

        let min_x = cx
            .min(left_tip.0)
            .min(right_tip.0)
            .min(nose_tip.0)
            .saturating_sub(5);
        let max_x = cx
            .max(left_tip.0)
            .max(right_tip.0)
            .max(nose_tip.0)
            .saturating_add(5);
        let min_y = cy
            .min(left_tip.1)
            .min(right_tip.1)
            .min(nose_tip.1)
            .saturating_sub(5);
        let max_y = cy
            .max(left_tip.1)
            .max(right_tip.1)
            .max(nose_tip.1)
            .saturating_add(5);
        include_bbox(&mut bbox, min_x, min_y, max_x, max_y, size);

        bbox
    }

    /// Builds the Surface A `PanelSpec` for this plugin.
    pub fn build_panel_spec(&self) -> PanelSpec {
        let anchor = if self.anchor_left {
            PanelAnchor::LeftStack
        } else {
            PanelAnchor::RightColumn
        };
        PanelSpecBuilder::new("Spatial Minimap", anchor)
            .width_px(288.0)
            .max_height_px(560.0)
            .collapsible(true)
            .expanded(true)
            .visible(true)
            .build()
    }

    /// Builds the retained Surface A HUD widget tree.
    pub fn build_ui(&self) -> UiBuilder {
        let mut ui = UiBuilder::new();
        ui.column(NODE_ROOT, None, layout_box(6.0, 6.0, false))
            .card(
                NODE_RADAR_CARD,
                Some(NODE_ROOT),
                UiSurfaceStyle::Sunken,
                layout_box(0.0, 4.0, false),
            )
            .pixel_canvas(
                NODE_RADAR_CANVAS,
                Some(NODE_RADAR_CARD),
                RADAR_SURFACE_ID,
                RADAR_SIZE as f32,
                RADAR_SIZE as f32,
                true,
            )
            .row(NODE_STATS_ROW, Some(NODE_ROOT), layout_box(8.0, 0.0, true))
            .stat(
                NODE_STAT_POINTS,
                Some(NODE_STATS_ROW),
                "Points",
                format!("{} / {}", self.sampled_points.len(), self.total_points),
                UiTone::Readout,
            )
            .stat(
                NODE_STAT_PINS,
                Some(NODE_STATS_ROW),
                "Pins",
                self.pins.len().to_string(),
                UiTone::Badge,
            )
            .stat(
                NODE_STAT_CAM,
                Some(NODE_ROOT),
                "Cam",
                format!(
                    "{:.1}, {:.1}, {:.1}",
                    self.camera_cube.x, self.camera_cube.y, self.camera_cube.z
                ),
                UiTone::Secondary,
            )
            .divider(NODE_DIVIDER_1, Some(NODE_ROOT))
            .select(
                NODE_PLANE_SELECT,
                Some(NODE_ROOT),
                "Plane",
                vec![
                    "XZ (Top)".to_owned(),
                    "XY (Front)".to_owned(),
                    "ZY (Side)".to_owned(),
                ],
                self.plane.index(),
                true,
            )
            .slider(
                NODE_ZOOM_SLIDER,
                Some(NODE_ROOT),
                "Zoom",
                self.zoom,
                ZOOM_MIN,
                ZOOM_MAX,
                ZOOM_STEP,
                Some("x".to_owned()),
                true,
            )
            .toggle(
                NODE_TOGGLE_BOUNDS,
                Some(NODE_ROOT),
                "3D Bounds",
                self.show_bounds_3d,
                true,
            )
            .toggle(
                NODE_TOGGLE_BREADCRUMBS,
                Some(NODE_ROOT),
                "Breadcrumbs",
                self.show_breadcrumbs_3d,
                true,
            )
            .toggle(
                NODE_TOGGLE_WORLD_QUAD,
                Some(NODE_ROOT),
                "In-World Radar",
                self.show_world_quad,
                true,
            )
            .toggle(
                NODE_TOGGLE_ANCHOR,
                Some(NODE_ROOT),
                "Left Stack",
                self.anchor_left,
                true,
            )
            .row(NODE_PIN_ROW, Some(NODE_ROOT), layout_box(6.0, 0.0, false))
            .button(
                NODE_BTN_DROP_PIN,
                Some(NODE_PIN_ROW),
                "Drop Pin",
                UiTone::AccentSearch,
                true,
                false,
            )
            .button(
                NODE_BTN_CLEAR_PINS,
                Some(NODE_PIN_ROW),
                "Clear Pins",
                UiTone::Secondary,
                !self.pins.is_empty(),
                false,
            );
        ui
    }

    /// Builds Surface A 3D scene primitives (bounds frame, breadcrumb trail, landmark pins,
    /// and optional in-world radar quad referencing the live Surface B texture).
    pub fn build_scene_3d(&self) -> SceneBuilder {
        let mut scene = SceneBuilder::new();
        let (min_b, max_b) = self.effective_bounds();

        if self.show_bounds_3d {
            let center = vec3(
                min_b.x + 0.5 * (max_b.x - min_b.x),
                min_b.y + 0.5 * (max_b.y - min_b.y),
                min_b.z + 0.5 * (max_b.z - min_b.z),
            );
            let half = vec3(
                (0.5 * (max_b.x - min_b.x)).clamp(0.25, 45.0),
                (0.5 * (max_b.y - min_b.y)).clamp(0.25, 45.0),
                (0.5 * (max_b.z - min_b.z)).clamp(0.25, 45.0),
            );
            scene.box_frame(
                PRIM_BOUNDS,
                transform_cube(center),
                half,
                color_rgba(0.29, 0.65, 0.94, 0.85),
                0.03,
                0.025,
                false,
            );
        }

        if self.show_breadcrumbs_3d && self.breadcrumbs.len() >= 2 {
            scene.polyline(
                PRIM_BREADCRUMBS,
                transform_cube(vec3(0.0, 0.0, 0.0)),
                self.breadcrumbs.clone(),
                0.022,
                color_rgba(0.96, 0.72, 0.28, 0.9),
                false,
            );
        }

        if self.show_world_quad {
            let quad_pos = vec3(max_b.x + 1.25, max_b.y + 0.75, min_b.z);
            scene.quad(
                PRIM_RADAR_QUAD,
                PrimTransform {
                    billboard: BillboardMode::FaceCameraY,
                    ..transform_cube(quad_pos)
                },
                vec2(1.8, 1.8),
                color_rgba(1.0, 1.0, 1.0, 0.96),
                Some(RADAR_SURFACE_ID),
                true,
                true,
                true,
                false,
            );
        }

        for (idx, pin) in self.pins.iter().enumerate() {
            let marker_id = PRIM_PIN_MARKER_BASE + idx as u32;
            let label_id = PRIM_PIN_LABEL_BASE + idx as u32;
            scene.marker(
                marker_id,
                transform_cube(pin.position_cube),
                MarkerShape::Diamond,
                0.18,
                color_rgba(0.96, 0.38, 0.6, 1.0),
                true,
            );
            let label_pos = vec3(
                pin.position_cube.x,
                pin.position_cube.y + 0.38,
                pin.position_cube.z,
            );
            scene.label(
                label_id,
                PrimTransform {
                    billboard: BillboardMode::FaceCamera,
                    ..transform_cube(label_pos)
                },
                pin.label.clone(),
                Some("PIN".to_owned()),
                UiTone::AccentSearch,
                0.28,
                true,
            );
        }

        scene
    }
}

fn score_color(score: Option<f32>) -> Rgba {
    match score {
        Some(s) if s.is_finite() => {
            let t = s.clamp(0.0, 1.0);
            let r = (72.0 + t * 180.0).round() as u8;
            let g = (176.0 + t * 44.0).round() as u8;
            let b = (232.0 - t * 140.0).round() as u8;
            rgba(r, g, b, 255)
        }
        _ => rgba(88, 192, 240, 255),
    }
}

fn include_bbox(
    bbox: &mut Option<(i32, i32, i32, i32)>,
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    size: i32,
) {
    if size <= 0 || x0 > x1 || y0 > y1 || x1 < 0 || y1 < 0 || x0 >= size || y0 >= size {
        return;
    }
    let cx0 = x0.clamp(0, size - 1);
    let cy0 = y0.clamp(0, size - 1);
    let cx1 = x1.clamp(0, size - 1);
    let cy1 = y1.clamp(0, size - 1);
    match bbox {
        Some((bx0, by0, bx1, by1)) => {
            *bx0 = (*bx0).min(cx0);
            *by0 = (*by0).min(cy0);
            *bx1 = (*bx1).max(cx1);
            *by1 = (*by1).max(cy1);
        }
        None => *bbox = Some((cx0, cy0, cx1, cy1)),
    }
}

fn normalize_bounds(a: Vec3, b: Vec3) -> Option<(Vec3, Vec3)> {
    if !is_finite_vec3(a) || !is_finite_vec3(b) {
        return None;
    }
    let min_v = vec3(a.x.min(b.x), a.y.min(b.y), a.z.min(b.z));
    let max_v = vec3(a.x.max(b.x), a.y.max(b.y), a.z.max(b.z));
    let span_x = max_v.x - min_v.x;
    let span_y = max_v.y - min_v.y;
    let span_z = max_v.z - min_v.z;
    if !(span_x.is_finite() && span_y.is_finite() && span_z.is_finite()) {
        return None;
    }
    let center = vec3(
        min_v.x + 0.5 * span_x,
        min_v.y + 0.5 * span_y,
        min_v.z + 0.5 * span_z,
    );
    is_finite_vec3(center).then_some((min_v, max_v))
}

fn is_finite_vec3(v: Vec3) -> bool {
    v.x.is_finite() && v.y.is_finite() && v.z.is_finite()
}

fn dist_sq(a: Vec3, b: Vec3) -> f32 {
    let dx = a.x - b.x;
    let dy = a.y - b.y;
    let dz = a.z - b.z;
    dx * dx + dy * dy + dz * dz
}

fn vec3_diff_gt(a: Vec3, b: Vec3, eps: f32) -> bool {
    (a.x - b.x).abs() > eps || (a.y - b.y).abs() > eps || (a.z - b.z).abs() > eps
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_viewer_sdk::types::CameraPose;
    use std::collections::BTreeSet;

    fn sample_scene_context(cam_pos: Vec3, rev: u64) -> SceneContext {
        SceneContext {
            camera: CameraPose {
                position_world: cam_pos,
                position_cube: cam_pos,
                forward: vec3(0.0, 0.0, -1.0),
                up: vec3(0.0, 1.0, 0.0),
                fov_y_radians: 1.0,
                viewport_px: vec2(1280.0, 720.0),
            },
            billboard_world_size: 1.0,
            coord_revision: rev,
            scene_revision: rev,
            bounds_cube: Some((vec3(-4.0, -2.0, -4.0), vec3(4.0, 2.0, 4.0))),
            total_points: 512,
            visible_points: 400,
            axis_labels: vec![Some("X".into()), Some("Y".into()), Some("Z".into())],
            score_label: None,
            hovered_point: None,
            selected_points: vec![],
            selected_count: 0,
            hud_hidden: false,
        }
    }

    #[test]
    fn projection_and_inverse_unprojection_round_trip_across_all_planes() {
        let state = MinimapState {
            bounds_cube: Some((vec3(-4.0, -3.0, -4.0), vec3(4.0, 3.0, 4.0))),
            camera_cube: vec3(1.0, 0.5, -2.0),
            zoom: 1.5,
            ..Default::default()
        };

        for plane in [
            ProjectionPlane::Xz,
            ProjectionPlane::Xy,
            ProjectionPlane::Zy,
        ] {
            let mut s = MinimapState {
                plane,
                bounds_cube: state.bounds_cube,
                camera_cube: state.camera_cube,
                zoom: 1.0,
                ..Default::default()
            };
            let view = s.radar_view();
            let orig = vec3(1.5, -0.75, 2.25);
            let (px, py) = view.world_to_pixel(plane, orig, RADAR_SIZE);
            let norm = vec2(
                px as f32 / (RADAR_SIZE - 1) as f32,
                py as f32 / (RADAR_SIZE - 1) as f32,
            );
            let restored = view.norm_to_cube(plane, norm, orig).expect("finite target");
            assert!(
                (restored.x - orig.x).abs() < 0.08
                    && (restored.y - orig.y).abs() < 0.08
                    && (restored.z - orig.z).abs() < 0.08,
                "plane {plane:?}: orig={orig:?}, restored={restored:?}"
            );
            s.set_zoom(2.0);
            assert!((s.zoom - 2.0).abs() < 1e-6);
        }
    }

    #[test]
    fn incremental_camera_movement_emits_compact_dirty_rect() {
        let mut state = MinimapState::default();
        let rev_changed = state.apply_scene_context(&sample_scene_context(vec3(0.0, 1.0, 0.0), 1));
        assert!(rev_changed);
        state.set_sampled_points(vec![
            SampledPoint {
                pos: vec3(-2.0, 0.0, -1.0),
                score: Some(0.9),
            },
            SampledPoint {
                pos: vec3(2.0, 0.5, 1.5),
                score: None,
            },
        ]);

        // First render paints full 256x256 base + overlay.
        state.render_radar();
        let (first_rect, first_bytes) = state.canvas.take_dirty_rect().expect("initial frame");
        assert_eq!(
            (first_rect.width, first_rect.height),
            (RADAR_SIZE, RADAR_SIZE)
        );
        assert_eq!(first_bytes.len(), (RADAR_SIZE * RADAR_SIZE * 4) as usize);

        // Small camera nudge at zoom 1.0x updates ONLY dynamic overlay via compact dirty rect!
        let rev_changed = state.apply_scene_context(&sample_scene_context(vec3(0.2, 1.0, -0.2), 1));
        assert!(!rev_changed);
        assert!(!state.base_dirty);
        assert!(state.overlay_dirty);

        state.render_radar();
        let (inc_rect, inc_bytes) = state.canvas.take_dirty_rect().expect("incremental update");
        assert!(
            inc_rect.width < RADAR_SIZE / 2 && inc_rect.height < RADAR_SIZE / 2,
            "expected compact dirty rect, got {}x{}",
            inc_rect.width,
            inc_rect.height
        );
        assert_eq!(
            inc_bytes.len(),
            (inc_rect.width * inc_rect.height * 4) as usize
        );
    }

    #[test]
    fn pins_breadcrumbs_ui_and_3d_primitives_stay_bounded_and_valid() {
        let mut state = MinimapState::default();
        state.apply_scene_context(&sample_scene_context(vec3(0.0, 1.0, 0.0), 1));

        // Breadcrumbs enforce min step and cap at MAX_BREADCRUMBS.
        assert!(!state.record_breadcrumb(vec3(0.05, 1.0, 0.05)));
        for i in 1..=(MAX_BREADCRUMBS + 20) {
            state.record_breadcrumb(vec3(i as f32, 1.0, 0.0));
        }
        assert_eq!(state.breadcrumbs.len(), MAX_BREADCRUMBS);

        // Drop more than MAX_PINS pins; list stays capped.
        for i in 0..(MAX_PINS + 5) {
            state.camera_cube = vec3(i as f32 * 0.5, 1.0, -1.0);
            state.drop_pin_at_camera();
        }
        assert_eq!(state.pins.len(), MAX_PINS);
        assert!(state.pin_for_prim_id(PRIM_PIN_MARKER_BASE).is_some());
        assert!(state.pin_for_prim_id(PRIM_PIN_LABEL_BASE).is_some());

        // Toggle in-world radar quad and verify 3D primitives.
        state.show_world_quad = true;
        let scene = state.build_scene_3d();
        let prims = scene.into_prims();
        assert_eq!(prims.len(), 3 + MAX_PINS * 2);
        let prim_ids: BTreeSet<PrimId> = prims.iter().map(|p| p.id).collect();
        assert_eq!(prim_ids.len(), prims.len());

        // Verify UI node IDs are unique and parent links refer to earlier containers.
        let ui = state.build_ui();
        let nodes = ui.into_nodes();
        let mut seen = BTreeSet::new();
        for node in &nodes {
            assert!(seen.insert(node.id), "duplicate UI node id {}", node.id);
            if let Some(parent) = node.parent {
                assert!(seen.contains(&parent), "missing parent {parent}");
            }
        }

        // Clear pins updates state cleanly.
        state.clear_pins();
        assert!(state.pins.is_empty());
    }

    #[test]
    fn filters_non_finite_normalizes_inverted_bounds_and_keeps_off_canvas_bbox_compact() {
        use spatial_viewer_sdk::types::PointSummary;

        let mut state = MinimapState::default();
        // Empty scene renders cleanly.
        state.render_radar();
        assert!(state.canvas.take_dirty_rect().is_some());

        // Non-finite radar click returns None instead of NaN focus target.
        assert!(state
            .focus_target_from_radar_click(vec2(f32::NAN, 0.5))
            .is_none());
        assert!(state
            .focus_target_from_radar_click(vec2(0.5, f32::INFINITY))
            .is_none());

        // Inverted bounds are normalized to componentwise (min, max).
        let mut ctx = sample_scene_context(vec3(0.0, 0.0, 0.0), 2);
        ctx.bounds_cube = Some((vec3(4.0, 3.0, 2.0), vec3(-4.0, -3.0, -2.0)));
        state.apply_scene_context(&ctx);
        let (min_b, max_b) = state.effective_bounds();
        assert_eq!((min_b.x, min_b.y, min_b.z), (-4.0, -3.0, -2.0));
        assert_eq!((max_b.x, max_b.y, max_b.z), (4.0, 3.0, 2.0));

        // Non-finite points/hover/selection/camera/bounds are filtered cleanly without panic.
        state.set_sampled_points(vec![
            SampledPoint {
                pos: vec3(f32::NAN, 0.0, 0.0),
                score: None,
            },
            SampledPoint {
                pos: vec3(f32::INFINITY, -f32::INFINITY, 1.0),
                score: None,
            },
            SampledPoint {
                pos: vec3(1e30, -1e30, 0.0),
                score: Some(0.5),
            },
        ]);
        assert_eq!(state.sampled_points.len(), 1);

        ctx.scene_revision = 3;
        ctx.bounds_cube = Some((vec3(f32::NAN, 0.0, 0.0), vec3(1.0, 1.0, 1.0)));
        ctx.camera.position_cube = vec3(f32::INFINITY, 0.0, 0.0);
        let mk_summary = |key: &str, pos: Vec3| PointSummary {
            point_key: key.to_owned(),
            label: key.to_owned(),
            media_type: "image".to_owned(),
            position_cube: pos,
            position_world: pos,
            width: None,
            height: None,
            score: None,
            group_key: None,
            coordinate_labels: Vec::new(),
        };
        ctx.hovered_point = Some(mk_summary("pt:1", vec3(f32::NAN, 1.0, 1.0)));
        ctx.selected_points = vec![
            mk_summary("pt:2", vec3(f32::NEG_INFINITY, 0.0, 0.0)),
            mk_summary("pt:3", vec3(1e30, 1e30, 1e30)),
        ];
        state.apply_scene_context(&ctx);
        assert!(state.hovered_point.is_none());
        assert_eq!(state.selected_points.len(), 1);
        assert!(is_finite_vec3(state.camera_cube));
        state.render_radar();
        let _ = state.build_scene_3d();

        // Completely off-canvas items must NOT inflate `include_bbox` to the canvas edge.
        let mut bbox = None;
        include_bbox(&mut bbox, -50, -40, -10, -5, 256);
        include_bbox(&mut bbox, 300, 300, 320, 320, 256);
        assert_eq!(bbox, None);
        include_bbox(&mut bbox, 10, 12, 20, 22, 256);
        assert_eq!(bbox, Some((10, 12, 20, 22)));
    }
}
