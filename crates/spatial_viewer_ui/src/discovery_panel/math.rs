//! Pure math, projection, full-sphere aiming, slider rescaling, honest neighbor
//! placement, overlay label layout, and review commit/undo/summary rules for
//! the Discover modal.
//!
//! Every rule in §§5–8 and §14 of the Discover UX specification lives here as
//! deterministic pure functions (no ECS, no renderer, no wall clock) so the
//! entire numeric property suite runs directly under `cargo test`.

use std::collections::BTreeSet;
use std::f64::consts::{FRAC_PI_2, PI};

/// Fixed half field of view on the smaller viewport side (`17.5°`).
pub const ALPHA_RAD: f64 = 17.5 * PI / 180.0;
pub const ZOOM_MIN: f64 = 0.6;
pub const FRAME_MIN: f64 = 1.45;
pub const FRAME_CAP_REGULAR: f64 = 2.60;
pub const FRAME_CAP_COMPACT: f64 = 1.90;
pub const COMPACT_VIEWPORT_THRESHOLD: f64 = 400.0;
pub const SAFE_TOP: f64 = 40.0;
pub const SAFE_BOTTOM: f64 = 34.0;
pub const SAFE_SIDE: f64 = 12.0;
pub const SAFE_LABEL_SIDE: f64 = 8.0;
pub const GRAB_MAX_PX: f64 = 18.0;
pub const LIMB_EPS: f64 = 1e-6;
pub const OVERSHOOT_REACH_FRACTION: f64 = 0.48;
pub const OVERSHOOT_MIN_MARGIN_PX: f64 = 36.0;
pub const SILHOUETTE_MAX_FRACTION: f64 = 0.40;
pub const DEFAULT_NEIGHBOR_CAP: usize = 32;
pub const PITCH_LIMIT_RAD: f64 = 1.45;
pub const DEFAULT_YAW_RAD: f64 = 0.55;
pub const DEFAULT_PITCH_RAD: f64 = 0.30;
pub const DEFAULT_FORCE: f64 = 1.0;
pub const MAX_FORCE: f64 = 5.0;
pub const MAX_DIRECTIONS: usize = 64;
pub const ORBIT_RAD_PER_PX: f64 = 0.008;
pub const CLICK_DRAG_THRESHOLD_PX: f64 = 4.0;
pub const SEED_LONG_SIDE: f64 = 1.15;
pub const NEIGHBOR_LONG_SIDE: f64 = 0.44;
pub const POLE_ANCHOR_RADIUS: f64 = 1.48;

/// 2D point in viewport-local logical pixels (origin top-left, +Y downward).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Point2 {
    pub x: f64,
    pub y: f64,
}

impl Point2 {
    pub const fn new(x: f64, y: f64) -> Self {
        Self { x, y }
    }

    pub fn dist(self, other: Self) -> f64 {
        (self.x - other.x).hypot(self.y - other.y)
    }
}

/// 2D rectangle in viewport-local logical pixels.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Box2 {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Box2 {
    pub const fn new(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self { x, y, w, h }
    }

    pub fn from_center(cx: f64, cy: f64, w: f64, h: f64) -> Self {
        Self {
            x: cx - w * 0.5,
            y: cy - h * 0.5,
            w,
            h,
        }
    }

    pub fn max_x(self) -> f64 {
        self.x + self.w
    }

    pub fn max_y(self) -> f64 {
        self.y + self.h
    }

    pub fn grow(self, pad: f64) -> Self {
        Self {
            x: self.x - pad,
            y: self.y - pad,
            w: self.w + 2.0 * pad,
            h: self.h + 2.0 * pad,
        }
    }

    pub fn hits(self, other: Self) -> bool {
        self.x < other.x + other.w
            && other.x < self.x + self.w
            && self.y < other.y + other.h
            && other.y < self.y + self.h
    }

    pub fn contains_point(self, p: Point2) -> bool {
        p.x >= self.x && p.x <= self.x + self.w && p.y >= self.y && p.y <= self.y + self.h
    }
}

/// Safe overlay area inside a viewport.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SafeBounds {
    pub x0: f64,
    pub y0: f64,
    pub x1: f64,
    pub y1: f64,
}

pub fn safe_rect(w: f64, h: f64) -> SafeBounds {
    SafeBounds {
        x0: SAFE_LABEL_SIDE,
        y0: SAFE_TOP,
        x1: (w - SAFE_LABEL_SIDE).max(SAFE_LABEL_SIDE),
        y1: (h - SAFE_BOTTOM).max(SAFE_TOP),
    }
}

/// Exact aspect-preserving contain dimensions `(fit_w, fit_h)` fitting an image
/// with natural aspect ratio `aspect = width / height` inside `(box_w, box_h)`.
/// Rounded to integer logical pixels so Taffy centering never stretches a
/// fractional extent by an extra pixel (`ceil` vs `round`), and falling back to
/// `1.0` when `aspect` is non-positive or non-finite.
pub fn contain_fit(box_w: f32, box_h: f32, aspect: f32) -> (f32, f32) {
    let bw = box_w.floor().max(0.0);
    let bh = box_h.floor().max(0.0);
    if bw <= 0.0 || bh <= 0.0 {
        return (0.0, 0.0);
    }
    let a = if aspect.is_finite() && aspect > 1e-4 {
        aspect
    } else {
        1.0
    };
    if bw / bh >= a {
        let h = bh.max(1.0);
        let w = (h * a).round().clamp(1.0, bw.max(1.0));
        (w, h)
    } else {
        let w = bw.max(1.0);
        let h = (w / a).round().clamp(1.0, bh.max(1.0));
        (w, h)
    }
}

// ---------------------------------------------------------------------------
// 3D vector helpers (`[f64; 3]`)
// ---------------------------------------------------------------------------

#[inline]
pub fn v_add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

#[inline]
pub fn v_sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

#[inline]
pub fn v_mul(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

#[inline]
pub fn v_dot(a: [f64; 3], b: [f64; 3]) -> f64 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}

#[inline]
pub fn v_cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[inline]
pub fn v_len(a: [f64; 3]) -> f64 {
    (a[0] * a[0] + a[1] * a[1] + a[2] * a[2]).sqrt()
}

#[inline]
pub fn v_norm(a: [f64; 3]) -> [f64; 3] {
    let l = v_len(a);
    if l == 0.0 || !l.is_finite() {
        a
    } else {
        [a[0] / l, a[1] / l, a[2] / l]
    }
}

#[inline]
pub fn v_angle(a: [f64; 3], b: [f64; 3]) -> f64 {
    v_len(v_cross(a, b)).atan2(v_dot(a, b))
}

/// Rodrigues rotation of unit vector `v` around unit axis `axis` by `angle_rad`.
pub fn v_rotate(v: [f64; 3], axis: [f64; 3], angle_rad: f64) -> [f64; 3] {
    let k = v_norm(axis);
    let c = angle_rad.cos();
    let s = angle_rad.sin();
    let term1 = v_mul(v, c);
    let term2 = v_mul(v_cross(k, v), s);
    let term3 = v_mul(k, v_dot(k, v) * (1.0 - c));
    v_norm(v_add(v_add(term1, term2), term3))
}

// ---------------------------------------------------------------------------
// Camera and projection (§6.1, §6.6)
// ---------------------------------------------------------------------------

/// Framing radius cap for viewport smaller side `m`.
pub fn frame_cap(m: f64) -> f64 {
    if m < COMPACT_VIEWPORT_THRESHOLD {
        FRAME_CAP_COMPACT
    } else {
        FRAME_CAP_REGULAR
    }
}

/// Target framing radius before easing (§6.1).
pub fn want_frame(
    effective_force: f64,
    show_neighbors: bool,
    neighbor_frame: f64,
    min_side: f64,
) -> f64 {
    let cap = frame_cap(min_side);
    let force_frame = (effective_force.max(0.0) + 0.30).min(cap);
    let nb_frame = if show_neighbors {
        neighbor_frame.clamp(FRAME_MIN, cap)
    } else {
        0.0
    };
    FRAME_MIN.max(force_frame).max(nb_frame)
}

/// Safe-area factor `fit` keeping framed content between the top and bottom
/// chip bands with a centered symmetric projection.
pub fn fit_scale(w: f64, h: f64) -> f64 {
    let m = w.min(h).max(1.0);
    ((w * 0.5 - SAFE_SIDE).min(h * 0.5 - SAFE_TOP) / (m * 0.5)).clamp(0.5, 1.0)
}

/// Focal length in logical pixels: `(min(w, h) / 2) / tan(17.5°)`.
pub fn focal(w: f64, h: f64) -> f64 {
    (w.min(h).max(1.0) * 0.5) / ALPHA_RAD.tan()
}

/// Maximum allowed silhouette radius on screen:
/// `min(0.40 * m, 0.48 * m - 36)`.
pub fn r_cap(m: f64) -> f64 {
    (SILHOUETTE_MAX_FRACTION * m)
        .min(OVERSHOOT_REACH_FRACTION * m - OVERSHOOT_MIN_MARGIN_PX)
        .max(1.0)
}

/// Closest allowed camera distance guaranteeing `R_px <= r_cap(m)` and `M_px >= 36`.
pub fn d_min(w: f64, h: f64) -> f64 {
    let m = w.min(h).max(1.0);
    1.0_f64.hypot(focal(w, h) / r_cap(m))
}

/// Camera distance for framing radius `frame` and `zoom` using `sin(17.5°)`.
pub fn d_for(frame: f64, zoom: f64, w: f64, h: f64) -> f64 {
    let z = zoom.max(1e-6);
    frame * 1.06 / (fit_scale(w, h) * z * ALPHA_RAD.sin())
}

/// Maximum zoom governed strictly by `d_min` (no arbitrary 1.8 ceiling, §6.1 & §6.6).
pub fn zoom_max(w: f64, h: f64, frame: f64) -> f64 {
    (d_for(frame, 1.0, w, h) / d_min(w, h)).max(ZOOM_MIN)
}

/// Vertical FOV passed to Bevy's `PerspectiveProjection` so
/// `(h / 2) / tan(fov_y / 2) == F` at every aspect ratio.
pub fn fov_y(w: f64, h: f64) -> f64 {
    let w = w.max(1.0);
    let h = h.max(1.0);
    if w >= h {
        2.0 * ALPHA_RAD
    } else {
        2.0 * (ALPHA_RAD.tan() * h / w).atan()
    }
}

/// Mutable turntable camera parameters.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraPose {
    pub yaw: f64,
    pub pitch: f64,
    pub zoom: f64,
    pub frame: f64,
}

impl Default for CameraPose {
    fn default() -> Self {
        Self {
            yaw: DEFAULT_YAW_RAD,
            pitch: DEFAULT_PITCH_RAD,
            zoom: 1.0,
            frame: FRAME_MIN,
        }
    }
}

/// Immutable perspective camera snapshot for projection and frozen aim drags.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct CameraSnapshot {
    pub pos: [f64; 3],
    /// Unit vector from origin toward camera (`normalize(pos)`).
    pub v: [f64; 3],
    /// Unit forward vector (`-v`).
    pub f: [f64; 3],
    /// Camera right vector.
    pub r: [f64; 3],
    /// Camera up vector.
    pub u: [f64; 3],
    /// Focal length in logical pixels.
    pub focal: f64,
    /// Distance from origin to camera.
    pub d: f64,
    pub w: f64,
    pub h: f64,
    pub m: f64,
    pub zoom: f64,
    pub frame: f64,
    pub cx: f64,
    pub cy: f64,
    /// Silhouette circle radius on screen in logical pixels.
    pub r_px: f64,
    /// In-viewport overshoot margin `0.48 * m - r_px` (always `>= 36 px`).
    pub m_px: f64,
    /// Limb polar angle `acos(1 / d)`.
    pub theta_limb: f64,
}

/// Projected point in viewport-local logical pixels plus view depth `z` and
/// pixels-per-world-unit scale `s = F / z`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ProjectedPoint {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub s: f64,
}

impl CameraSnapshot {
    pub fn build(pose: CameraPose, w: f64, h: f64) -> Self {
        let w = w.max(1.0);
        let h = h.max(1.0);
        let m = w.min(h);
        let frame = pose.frame.max(FRAME_MIN);
        let zmax = zoom_max(w, h, frame);
        let zoom = pose.zoom.clamp(ZOOM_MIN, zmax);
        let d = d_for(frame, zoom, w, h);
        let pitch = pose.pitch.clamp(-PITCH_LIMIT_RAD, PITCH_LIMIT_RAD);
        let cp = pitch.cos();
        let pos = [
            d * cp * pose.yaw.sin(),
            d * pitch.sin(),
            d * cp * pose.yaw.cos(),
        ];
        let v = v_norm(pos);
        let f = v_mul(v, -1.0);
        let r = v_norm(v_cross(f, [0.0, 1.0, 0.0]));
        let u = v_cross(r, f);
        let f_len = focal(w, h);
        let r_px = f_len / (d * d - 1.0).max(1e-12).sqrt();
        Self {
            pos,
            v,
            f,
            r,
            u,
            focal: f_len,
            d,
            w,
            h,
            m,
            zoom,
            frame,
            cx: w * 0.5,
            cy: h * 0.5,
            r_px,
            m_px: OVERSHOOT_REACH_FRACTION * m - r_px,
            theta_limb: (1.0 / d).clamp(-1.0, 1.0).acos(),
        }
    }

    /// Projects a 3D world point to viewport-local logical pixels.
    pub fn project(&self, p: [f64; 3]) -> ProjectedPoint {
        let q = v_sub(p, self.pos);
        let z = v_dot(q, self.f);
        let s = self.focal / z;
        ProjectedPoint {
            x: self.cx + v_dot(q, self.r) * s,
            y: self.cy - v_dot(q, self.u) * s,
            z,
            s,
        }
    }

    /// Screen rectangle of the camera-facing seed quad (long side `1.15`,
    /// aspect `aspect = width / height`).
    pub fn seed_rect(&self, aspect: f64) -> Box2 {
        let aspect = if aspect.is_finite() && aspect > 0.01 {
            aspect
        } else {
            1.5
        };
        let s0 = self.focal / self.d;
        let (world_w, world_h) = if aspect >= 1.0 {
            (SEED_LONG_SIDE, SEED_LONG_SIDE / aspect)
        } else {
            (SEED_LONG_SIDE * aspect, SEED_LONG_SIDE)
        };
        let px_w = world_w * s0;
        let px_h = world_h * s0;
        Box2::from_center(self.cx, self.cy, px_w, px_h)
    }

    /// Screen radius of the live handle sphere (`clamp(9 * hp.s / s0, 6, 13)`).
    pub fn handle_screen_radius(&self, hp: ProjectedPoint) -> f64 {
        let s0 = self.focal / self.d;
        (9.0 * hp.s / s0).clamp(6.0, 13.0)
    }

    /// Hit radius for grabbing the live handle (`clamp(r_handle + 5, 14, 18)`).
    pub fn handle_hit_radius(&self, r_handle: f64) -> f64 {
        (r_handle + 5.0).clamp(14.0, GRAB_MAX_PX)
    }
}

// ---------------------------------------------------------------------------
// Full-sphere aiming (§6.5, §6.6)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AimMode {
    Front,
    Back,
}

/// Frozen snapshot created when a handle or sphere aim drag starts.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct AimDrag {
    pub mode: AimMode,
    /// Exact `handle_px - pointer_px` captured at grab (zero for sphere click).
    pub ox: f64,
    pub oy: f64,
    /// Length of grab offset `hypot(ox, oy)`.
    pub g: f64,
    pub snap: CameraSnapshot,
}

/// Stable limb classification: only a handle clearly past the limb latches `Back`.
pub fn mode_at_grab(dir: [f64; 3], cam: &CameraSnapshot) -> AimMode {
    if v_dot(dir, cam.v) < 1.0 / cam.d - LIMB_EPS {
        AimMode::Back
    } else {
        AimMode::Front
    }
}

/// Maps viewport-local pointer `p` onto a unit direction on the aim sphere.
///
/// Inside the silhouette: exact ray-sphere intersection on the latched side.
/// Past the limb: radial overshoot scaled into `M_px - g`, reaching the
/// antipode (front) or near pole (back) inside `0.48 * m`.
pub fn aim(p: Point2, cam: &CameraSnapshot, mode: AimMode, grab_offset_len: f64) -> [f64; 3] {
    let px = p.x - cam.cx;
    let py = p.y - cam.cy;
    let rd = v_norm(v_add(
        v_add(v_mul(cam.r, px / cam.focal), v_mul(cam.u, -py / cam.focal)),
        cam.f,
    ));
    let b = v_dot(cam.pos, rd);
    let disc = b * b - (cam.d * cam.d - 1.0);
    if disc >= 0.0 {
        let root = disc.sqrt();
        let t = match mode {
            AimMode::Front => -b - root,
            AimMode::Back => -b + root,
        };
        return v_norm(v_add(cam.pos, v_mul(rd, t)));
    }
    let denom = (cam.m_px - grab_offset_len).max(8.0);
    let over = ((px.hypot(py) - cam.r_px) / denom).clamp(0.0, 1.0);
    let phi = (-py).atan2(px);
    let theta = match mode {
        AimMode::Front => cam.theta_limb + over * (PI - cam.theta_limb),
        AimMode::Back => cam.theta_limb * (1.0 - over),
    };
    let lat = v_add(v_mul(cam.r, phi.cos()), v_mul(cam.u, phi.sin()));
    v_norm(v_add(v_mul(cam.v, theta.cos()), v_mul(lat, theta.sin())))
}

/// Begins a handle drag without modifying `dir`. Captures exact `grab_offset`
/// and freezes the camera snapshot.
pub fn begin_aim_drag(dir: [f64; 3], cam: CameraSnapshot, pointer: Point2) -> AimDrag {
    let hp = cam.project(dir);
    let ox = hp.x - pointer.x;
    let oy = hp.y - pointer.y;
    AimDrag {
        mode: mode_at_grab(dir, &cam),
        ox,
        oy,
        g: ox.hypot(oy),
        snap: cam,
    }
}

/// Begins a drag from clicking on the sphere away from the handle (front mode, zero offset).
pub fn begin_sphere_drag(cam: CameraSnapshot) -> AimDrag {
    AimDrag {
        mode: AimMode::Front,
        ox: 0.0,
        oy: 0.0,
        g: 0.0,
        snap: cam,
    }
}

/// Evaluates an active aim drag strictly against its frozen camera snapshot.
pub fn drag_aim(drag: &AimDrag, pointer: Point2) -> [f64; 3] {
    aim(
        Point2::new(pointer.x + drag.ox, pointer.y + drag.oy),
        &drag.snap,
        drag.mode,
        drag.g,
    )
}

/// Exact inverse of `aim(..., Front, 0.0)`: returns the in-viewport pointer
/// that aims at unit direction `dir` in front mode.
pub fn pointer_for(dir: [f64; 3], cam: &CameraSnapshot) -> Point2 {
    let cos_t = v_dot(dir, cam.v).clamp(-1.0, 1.0);
    let theta = cos_t.acos();
    if theta <= cam.theta_limb {
        let q = cam.project(dir);
        return Point2::new(q.x, q.y);
    }
    let lx = v_dot(dir, cam.r);
    let ly = v_dot(dir, cam.u);
    let phi = ly.atan2(lx);
    let rho = cam.r_px + cam.m_px * (theta - cam.theta_limb) / (PI - cam.theta_limb);
    Point2::new(cam.cx + phi.cos() * rho, cam.cy - phi.sin() * rho)
}

// ---------------------------------------------------------------------------
// Direction sliders with transverse pair cache (§5.2)
// ---------------------------------------------------------------------------

/// Records the current transverse unit pair for each axis where `rest > 1e-6`.
pub fn note_transverse_pairs(dir: [f64; 3], pairs: &mut [Option<[f64; 2]>; 3]) {
    for (i, slot) in pairs.iter_mut().enumerate() {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let rest = dir[j].hypot(dir[k]);
        if rest > 1e-6 {
            *slot = Some([dir[j] / rest, dir[k] / rest]);
        }
    }
}

/// Sets component `axis` of `current` (or `None` when unaimed) to `value` in
/// `-1..=1`, keeping unit length and the transverse pair ratio (with fixed-axis
/// fallback X->Y, Y->Z, Z->X when no pair is cached).
pub fn set_direction_component(
    current: Option<[f64; 3]>,
    axis: usize,
    value: f64,
    pairs: &mut [Option<[f64; 2]>; 3],
) -> [f64; 3] {
    let v = value.clamp(-1.0, 1.0);
    let j = (axis + 1) % 3;
    let k = (axis + 2) % 3;
    let want = (1.0 - v * v).max(0.0).sqrt();
    if let Some(d) = current {
        note_transverse_pairs(d, pairs);
    }
    let [uj, uk] = pairs[axis].unwrap_or([1.0, 0.0]);
    let mut out = [0.0; 3];
    out[axis] = v;
    out[j] = uj * want;
    out[k] = uk * want;
    v_norm(out)
}

// ---------------------------------------------------------------------------
// Honest neighbors and effective force (§5.3, §5.5, §6.3, §6.4)
// ---------------------------------------------------------------------------

/// Neighbor placement in the 3D target viewport: 3D layout direction with true
/// ND geodesic distance scaled by `mean_neighbor_angle`.
#[derive(Clone, Debug, PartialEq)]
pub struct PlacedNeighbor {
    pub key: String,
    pub distance: f64,
    pub dir: [f64; 3],
    pub radius: f64,
}

/// Selects up to `cap` (default 32) nearest valid neighbors by ND `distance`
/// (ties by `key`), skips degenerate layout positions `||position|| < 1e-6`,
/// and assigns `radius = clamp(distance / mean_neighbor_angle, 0.35, 3.0)`.
pub fn place_neighbors<'a>(
    list: impl IntoIterator<Item = (&'a str, f64, [f64; 3])>,
    mean_neighbor_angle: f64,
    cap: usize,
) -> Vec<PlacedNeighbor> {
    if !mean_neighbor_angle.is_finite() || mean_neighbor_angle <= 0.0 {
        return Vec::new();
    }
    let mut valid: Vec<(&'a str, f64, [f64; 3])> = list
        .into_iter()
        .filter(|(_, dist, pos)| *dist > 0.0 && dist.is_finite() && v_len(*pos) >= 1e-6)
        .collect();
    valid.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(b.0)));
    valid
        .into_iter()
        .take(cap)
        .map(|(key, distance, pos)| PlacedNeighbor {
            key: key.to_owned(),
            distance,
            dir: v_norm(pos),
            radius: (distance / mean_neighbor_angle).clamp(0.35, 3.0),
        })
        .collect()
}

/// 90th-percentile neighbor framing radius `clamp(p90 + 0.30, 1.45, frame_cap)`.
pub fn neighbor_framing_radius(neighbors: &[PlacedNeighbor], min_side: f64) -> f64 {
    if neighbors.is_empty() {
        return FRAME_MIN;
    }
    let mut radii: Vec<f64> = neighbors.iter().map(|n| n.radius).collect();
    radii.sort_by(f64::total_cmp);
    let idx = ((radii.len() as f64 * 0.9).floor() as usize).saturating_sub(1);
    let p90 = radii[idx.min(radii.len() - 1)];
    (p90 + 0.30).clamp(FRAME_MIN, frame_cap(min_side))
}

/// Host effective push formula: `angle = min(force * mean * min(|r|, 1), pi/2)`.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct EffectivePush {
    pub angle_rad: f64,
    pub force: f64,
}

pub fn effective_push(force: f64, mean_neighbor_angle: f64, resultant_len: f64) -> EffectivePush {
    if !force.is_finite()
        || force <= 0.0
        || !mean_neighbor_angle.is_finite()
        || mean_neighbor_angle <= 0.0
        || !resultant_len.is_finite()
        || resultant_len < 1e-8
    {
        return EffectivePush::default();
    }
    let angle_rad =
        (force.min(MAX_FORCE) * mean_neighbor_angle * resultant_len.min(1.0)).min(FRAC_PI_2);
    EffectivePush {
        angle_rad,
        force: angle_rad / mean_neighbor_angle,
    }
}

/// Distinct semantic status kinds for the Target viewport readout (§5.5).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TargetReadoutKind {
    Ready,
    NotAimed,
    ZeroForce,
    ZeroMean,
    DirectionsCancel,
    DegenerateDirection,
}

/// Classifies the target push state so each zero/no-push cause gets its own message (§5.5).
pub fn classify_target_readout(
    aimed_positive_count: usize,
    force: f64,
    mean_neighbor_angle: f64,
    effective_angle_rad: f64,
    resultant: spatial_api::DisplayCoord,
) -> TargetReadoutKind {
    if aimed_positive_count == 0 {
        return TargetReadoutKind::NotAimed;
    }
    if !mean_neighbor_angle.is_finite() || mean_neighbor_angle <= 0.0 {
        return TargetReadoutKind::ZeroMean;
    }
    if force <= 0.005 {
        return TargetReadoutKind::ZeroForce;
    }
    if effective_angle_rad > 1e-9 {
        return TargetReadoutKind::Ready;
    }
    match resultant {
        spatial_api::DisplayCoord::Degenerate => TargetReadoutKind::DegenerateDirection,
        spatial_api::DisplayCoord::Zero => {
            if aimed_positive_count >= 2 {
                TargetReadoutKind::DirectionsCancel
            } else {
                TargetReadoutKind::NotAimed
            }
        }
        _ => {
            if aimed_positive_count >= 2 {
                TargetReadoutKind::DirectionsCancel
            } else {
                TargetReadoutKind::DegenerateDirection
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Overlay layout: pole labels & TARGET tag (§6.2)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PoleLabelWanted {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
    pub back: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum PlacedOverlay {
    Hidden,
    Visible(Box2),
}

impl PlacedOverlay {
    pub fn rect(self) -> Option<Box2> {
        match self {
            Self::Hidden => None,
            Self::Visible(r) => Some(r),
        }
    }
}

/// Environment for `layout_pole_labels` and `place_target_tag`.
#[derive(Clone, Debug)]
pub struct OverlayEnv {
    pub safe: SafeBounds,
    pub seed: Option<Box2>,
    /// Soft obstacles (reticle, locked-direction numbered discs): avoided when
    /// possible within 192 px, relaxed before hiding a label (§6.2).
    pub soft_avoid: Vec<Box2>,
    pub cx: f64,
    pub cy: f64,
    pub gap: f64,
}

/// Places the 6 pole labels inside `env.safe`, clear of the seed rect, each
/// other, and soft obstacles (reticle + locked discs). Front-facing labels are
/// placed first (§6.2).
pub fn layout_pole_labels(labels: &[PoleLabelWanted], env: &OverlayEnv) -> Vec<PlacedOverlay> {
    let gap = env.gap;
    let s = env.safe;
    let mut order: Vec<usize> = (0..labels.len()).collect();
    order.sort_by_key(|&i| (labels[i].back, i));

    let seed_g = env.seed.map(|r| r.grow(gap));
    let soft_g: Vec<Box2> = env.soft_avoid.iter().map(|r| r.grow(gap)).collect();
    let mut placed: Vec<Box2> = Vec::with_capacity(labels.len());
    let mut out = vec![PlacedOverlay::Hidden; labels.len()];

    for i in order {
        let l = labels[i];
        let hw = l.w * 0.5;
        let hh = l.h * 0.5;
        if l.w > s.x1 - s.x0 || l.h > s.y1 - s.y0 {
            out[i] = PlacedOverlay::Hidden;
            continue;
        }
        let clamp_pt = |x: f64, y: f64| -> (f64, f64) {
            (x.clamp(s.x0 + hw, s.x1 - hw), y.clamp(s.y0 + hh, s.y1 - hh))
        };
        let rect_at = |x: f64, y: f64| Box2::new(x - hw, y - hh, l.w, l.h);
        let hard_ok = |x: f64, y: f64, placed: &[Box2]| -> bool {
            let r = rect_at(x, y);
            !seed_g.is_some_and(|sg| r.hits(sg)) && !placed.iter().any(|q| r.hits(q.grow(gap)))
        };
        let full_ok = |x: f64, y: f64, placed: &[Box2]| -> bool {
            if !hard_ok(x, y, placed) {
                return false;
            }
            let r = rect_at(x, y);
            !soft_g.iter().any(|a| r.hits(*a))
        };

        let (mut x, mut y) = clamp_pt(l.x, l.y);
        if let Some(sg) = seed_g {
            if rect_at(x, y).hits(sg) {
                let mut dx = x - env.cx;
                let mut dy = y - env.cy;
                if dx.hypot(dy) < 1e-6 {
                    dx = 0.0;
                    dy = -1.0;
                }
                let n = dx.hypot(dy);
                dx /= n;
                dy /= n;
                let tx = if dx.abs() > 1e-9 {
                    (sg.w * 0.5 + hw) / dx.abs()
                } else {
                    f64::INFINITY
                };
                let ty = if dy.abs() > 1e-9 {
                    (sg.h * 0.5 + hh) / dy.abs()
                } else {
                    f64::INFINITY
                };
                let t = tx.min(ty) + 0.01;
                (x, y) = clamp_pt(sg.x + sg.w * 0.5 + dx * t, sg.y + sg.h * 0.5 + dy * t);
            }
        }

        if !full_ok(x, y, &placed) {
            let base = (y - env.cy).atan2(x - env.cx);
            let search = |allow_soft: bool| -> Option<(f64, f64)> {
                for k in 1..=48 {
                    let dist = (k * 4) as f64;
                    for j in 0..16 {
                        let sign = if j % 2 == 1 { -1.0 } else { 1.0 };
                        let step = ((j + 1) / 2) as f64;
                        let angle = base + sign * step * (PI / 8.0);
                        let (nx, ny) = clamp_pt(x + angle.cos() * dist, y + angle.sin() * dist);
                        let ok = if allow_soft {
                            hard_ok(nx, ny, &placed)
                        } else {
                            full_ok(nx, ny, &placed)
                        };
                        if ok {
                            return Some((nx, ny));
                        }
                    }
                }
                None
            };
            let found = search(false).or_else(|| {
                if !soft_g.is_empty() {
                    if hard_ok(x, y, &placed) {
                        Some((x, y))
                    } else {
                        search(true)
                    }
                } else {
                    None
                }
            });
            let Some((fx, fy)) = found else {
                out[i] = PlacedOverlay::Hidden;
                continue;
            };
            x = fx;
            y = fy;
        }
        let r = rect_at(x, y);
        placed.push(r);
        out[i] = PlacedOverlay::Visible(r);
    }
    out
}

/// Tries right, left, below, above of the target reticle; returns `None` if no
/// spot clears safe area, seed, handle, and placed pole labels (§6.2).
pub fn place_target_tag(
    reticle_center: Point2,
    reticle_radius: f64,
    tag_w: f64,
    tag_h: f64,
    env: &OverlayEnv,
    taken: &[Box2],
) -> Option<Box2> {
    let s = env.safe;
    let gap = env.gap;
    let seed_g = env.seed.map(|r| r.grow(gap));
    for [dx, dy] in [[1.0, 0.0], [-1.0, 0.0], [0.0, 1.0], [0.0, -1.0]] {
        let r = Box2::new(
            reticle_center.x + dx * (reticle_radius + 8.0 + tag_w * 0.5) - tag_w * 0.5,
            reticle_center.y + dy * (reticle_radius + 8.0 + tag_h * 0.5) - tag_h * 0.5,
            tag_w,
            tag_h,
        );
        if r.x < s.x0 || r.y < s.y0 || r.max_x() > s.x1 || r.max_y() > s.y1 {
            continue;
        }
        if seed_g.is_some_and(|sg| r.hits(sg)) || taken.iter().any(|q| r.hits(q.grow(gap))) {
            continue;
        }
        return Some(r);
    }
    None
}

/// Pins an off-screen or behind-near-plane target point along its ray from the
/// viewport center to the safe-area edge (§6.1).
pub fn project_or_pin_target(
    cam: &CameraSnapshot,
    resultant_dir: [f64; 3],
    effective_force: f64,
    safe: SafeBounds,
) -> Option<(Point2, f64, bool)> {
    let t = cam.project(v_mul(resultant_dir, effective_force));
    if t.z > 0.05 && t.x >= safe.x0 && t.x <= safe.x1 && t.y >= safe.y0 && t.y <= safe.y1 {
        return Some((Point2::new(t.x, t.y), t.s, false));
    }
    let q = cam.project(v_mul(resultant_dir, 0.5));
    let mut dx = q.x - cam.cx;
    let mut dy = q.y - cam.cy;
    let n = dx.hypot(dy);
    if n < 1e-6 {
        return None;
    }
    dx /= n;
    dy /= n;
    let tx = if dx > 0.0 {
        (safe.x1 - 8.0 - cam.cx) / dx
    } else if dx < 0.0 {
        (safe.x0 + 8.0 - cam.cx) / dx
    } else {
        f64::INFINITY
    };
    let ty = if dy > 0.0 {
        (safe.y1 - 8.0 - cam.cy) / dy
    } else if dy < 0.0 {
        (safe.y0 + 8.0 - cam.cy) / dy
    } else {
        f64::INFINITY
    };
    let step = tx.min(ty);
    if !step.is_finite() || step < 0.0 {
        return None;
    }
    let s0 = cam.focal / cam.d;
    Some((
        Point2::new(cam.cx + dx * step, cam.cy + dy * step),
        s0,
        true,
    ))
}

// ---------------------------------------------------------------------------
// Axis & direction text formatting (§5.1, §5.4)
// ---------------------------------------------------------------------------

/// Formats a signed 2-decimal axis value using true minus `−` (`U+2212`).
pub fn format_signed_component(v: f64) -> String {
    if v < 0.0 {
        format!("\u{2212}{:.2}", v.abs())
    } else {
        format!("+{:.2}", v.abs())
    }
}

/// Computes the display title for axis `axis` given the accepted poles and
/// sampler-provided fallback title (§5.1).
pub fn axis_title(neg: &str, pos: &str, sampler_title: &str) -> String {
    let n = neg.trim();
    let p = pos.trim();
    match (n.is_empty(), p.is_empty()) {
        (true, true) => sampler_title.to_owned(),
        (false, false) => format!("{n} \u{2192} {p}"),
        (true, false) => format!("less {p} \u{2192} {p}"),
        (false, true) => format!("{n} \u{2192} less {n}"),
    }
}

/// Computes the viewport pole label text for axis end (`positive = true` for `+`,
/// `false` for `−`, §5.1).
pub fn pole_label_text(neg: &str, pos: &str, sampler_title: &str, positive: bool) -> String {
    let n = neg.trim();
    let p = pos.trim();
    let (own, other) = if positive { (p, n) } else { (n, p) };
    let prefix = if positive { "+ " } else { "\u{2212} " };
    if !own.is_empty() {
        format!("{prefix}{own}")
    } else if !other.is_empty() {
        format!("{prefix}less {other}")
    } else {
        format!("{prefix}{sampler_title}")
    }
}

/// Summarizes a direction's components with `|v| >= 0.15`, largest first (§5.4).
pub fn summarize_direction(xyz: [f64; 3], axis_titles: &[String; 3]) -> String {
    let mut parts: Vec<(usize, f64)> = xyz
        .into_iter()
        .enumerate()
        .filter(|&(_, v)| v.abs() >= 0.15)
        .collect();
    parts.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)));
    parts
        .into_iter()
        .map(|(i, v)| format!("{} {}", axis_titles[i], format_signed_component(v)))
        .collect::<Vec<_>>()
        .join(" \u{00b7} ")
}

// ---------------------------------------------------------------------------
// Review: commit payload, undo merge, count summary, captions (§8.2, §8.4–§8.6)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CommitLists {
    pub approve: Vec<String>,
    pub reject: Vec<String>,
}

/// Computes `(approve, reject)` strictly over the `listed` digests.
/// Unlisted arrivals (even if somehow in `selected`) are never included (§8.5).
pub fn commit_payload(
    listed: &[String],
    selected: &BTreeSet<String>,
    save_selected: bool,
) -> CommitLists {
    let approve: Vec<String> = if save_selected {
        listed
            .iter()
            .filter(|id| selected.contains(*id))
            .cloned()
            .collect()
    } else {
        Vec::new()
    };
    let approve_set: BTreeSet<&str> = approve.iter().map(String::as_str).collect();
    let reject: Vec<String> = listed
        .iter()
        .filter(|id| !approve_set.contains(id.as_str()))
        .cloned()
        .collect();
    CommitLists { approve, reject }
}

/// Merges restored items into `current` by key without overwriting or
/// duplicating items already present in `current` (§8.5).
pub fn merge_restored_by_key<T, K: Ord>(
    mut current: Vec<T>,
    restored: impl IntoIterator<Item = T>,
    key_of: impl Fn(&T) -> K,
) -> Vec<T> {
    let mut have: BTreeSet<K> = current.iter().map(&key_of).collect();
    for item in restored {
        let k = key_of(&item);
        if have.insert(k) {
            current.push(item);
        }
    }
    current
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ReviewCounts {
    pub total: usize,
    pub selected: usize,
    pub selected_hidden: usize,
    pub discard_hidden: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ReviewSummary {
    Hint(String),
    Counts { selected: String, discard: String },
}

impl ReviewSummary {
    pub fn full_text(&self) -> String {
        match self {
            Self::Hint(text) => text.clone(),
            Self::Counts { selected, discard } => format!("{selected} \u{00b7} {discard}"),
        }
    }
}

/// Action-bar count summary (§8.4): never claims discard at 0 selected, and
/// shows hidden counts on both sides whenever above zero.
pub fn review_summary(counts: ReviewCounts) -> ReviewSummary {
    if counts.total == 0 {
        return ReviewSummary::Hint("Closing keeps everything for later.".to_owned());
    }
    if counts.selected == 0 {
        return ReviewSummary::Hint(
            "Click images to keep them. Nothing is discarded until you save.".to_owned(),
        );
    }
    let hid = |n: usize| {
        if n > 0 {
            format!(" ({n} hidden)")
        } else {
            String::new()
        }
    };
    let discard_count = counts.total.saturating_sub(counts.selected);
    ReviewSummary::Counts {
        selected: format!(
            "{} selected{}",
            counts.selected,
            hid(counts.selected_hidden)
        ),
        discard: format!("{discard_count} to discard{}", hid(counts.discard_hidden)),
    }
}

/// Formats tile Line 1 (`W × H · FMT · size MiB` or short form `< 190 px`, §8.2).
/// Returns `(display_line, full_tooltip)`.
pub fn format_tile_dims(
    width: u32,
    height: u32,
    format: &str,
    bytes: u64,
    cell_width: f32,
) -> (String, String) {
    let fmt = format.to_ascii_uppercase();
    let mib = bytes as f64 / 1_048_576.0;
    let full = format!("{width} \u{00d7} {height} \u{00b7} {fmt} \u{00b7} {mib:.2} MiB");
    if cell_width < 190.0 {
        let size_str = if mib < 10.0 {
            format!("{mib:.1}MiB")
        } else {
            format!("{}MiB", mib.round() as u64)
        };
        let short = format!("{width}\u{00d7}{height} {fmt} {size_str}");
        (short, full)
    } else {
        (full.clone(), full)
    }
}

/// Formats tile Line 2 (`Match 92%` / `+17.5 vs seed`, or short form `< 170 px`, §8.2).
pub fn format_tile_match(match_score: f64, delta_raw: f64, cell_width: f32) -> (String, String) {
    let (pct, delta) = format_match_score(match_score, delta_raw);
    if cell_width < 170.0 {
        (pct, delta)
    } else {
        (format!("Match {pct}"), format!("{delta} vs seed"))
    }
}

/// The match score and its change from the seed in the units every Review
/// surface shows: `92%` and `+17.5` (percentage points, signed).
pub fn format_match_score(match_score: f64, delta_raw: f64) -> (String, String) {
    let pct = (match_score * 100.0).round() as i64;
    let delta_pp = delta_raw * 100.0;
    let sign = if delta_pp < 0.0 { "\u{2212}" } else { "+" };
    (format!("{pct}%"), format!("{sign}{:.1}", delta_pp.abs()))
}

/// Chooses the thumbnail bucket (`512`, `1024`, `1536`, `2048`) for a cell
/// width in logical pixels at `scale_factor`, floored at `1024` with a 2×
/// supersampling margin so Review tiles serve unmodified originals whenever
/// possible and render razor-sharp mipmapped textures up close in 3D.
pub fn thumbnail_bucket(cell_width_logical: f32, scale_factor: f32) -> u32 {
    let want = ((cell_width_logical * scale_factor.max(1.0) * 2.0).ceil() as u32).max(1024);
    for &bucket in &spatial_api::THUMBNAIL_BUCKETS {
        if want <= bucket {
            return bucket;
        }
    }
    *spatial_api::THUMBNAIL_BUCKETS
        .last()
        .unwrap_or(&spatial_api::MAX_THUMBNAIL_SIDE)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::DisplayCoord;

    struct Mulberry32(u32);
    impl Mulberry32 {
        fn next_f64(&mut self) -> f64 {
            self.0 = self.0.wrapping_add(0x6D2B_79F5);
            let mut t = (self.0 ^ (self.0 >> 15)).wrapping_mul(1 | self.0);
            t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
            ((t ^ (t >> 14)) as f64) / 4_294_967_296.0
        }

        fn unit_vec(&mut self) -> [f64; 3] {
            let u = self.next_f64() * 2.0 - 1.0;
            let a = self.next_f64() * 2.0 * PI;
            let s = (1.0 - u * u).max(0.0).sqrt();
            [s * a.cos(), u, s * a.sin()]
        }
    }

    fn test_cameras() -> Vec<(CameraSnapshot, f64, f64, f64, &'static str)> {
        const VPS: [(f64, f64); 4] = [
            (1136.0, 782.0),
            (948.0, 652.0),
            (298.0, 298.0),
            (320.0, 800.0),
        ];
        const POSES: [(f64, f64); 6] = [
            (0.0, 0.0),
            (0.55, 0.30),
            (2.1, -0.4),
            (4.4, 1.2),
            (1.1, -1.45),
            (5.9, 1.45),
        ];
        let mut out = Vec::new();
        for (w, h) in VPS {
            for frame in [1.45, 2.3, 5.3] {
                for zk in ["min", "one", "max"] {
                    let zoom = match zk {
                        "min" => ZOOM_MIN,
                        "one" => 1.0,
                        _ => zoom_max(w, h, frame),
                    };
                    for (yaw, pitch) in POSES {
                        out.push((
                            CameraSnapshot::build(
                                CameraPose {
                                    yaw,
                                    pitch,
                                    zoom,
                                    frame,
                                },
                                w,
                                h,
                            ),
                            w,
                            h,
                            frame,
                            zk,
                        ));
                    }
                }
            }
        }
        out
    }

    fn inside(p: Point2, w: f64, h: f64) -> bool {
        p.x > 0.0 && p.x < w && p.y > 0.0 && p.y < h
    }

    #[test]
    fn camera_distance_focal_zoom_cap_and_tall_aspect() {
        let cams = test_cameras();
        let mut max_r_ratio = 0.0_f64;
        let mut min_m = f64::INFINITY;
        let mut max_f_err = 0.0_f64;

        for (c, w, h, _, _) in &cams {
            assert!(
                c.d >= d_min(*w, *h) - 1e-9 && c.d > 1.0,
                "d={} below floor {} at {w}x{h}",
                c.d,
                d_min(*w, *h)
            );
            max_r_ratio = max_r_ratio.max(c.r_px / r_cap(c.m));
            min_m = min_m.min(c.m_px);
            let f_from_fovy = (*h * 0.5) / (fov_y(*w, *h) * 0.5).tan();
            max_f_err = max_f_err.max((c.focal - f_from_fovy).abs());
        }
        assert!(max_f_err < 1e-9, "F mismatch {max_f_err}");
        assert!(max_r_ratio <= 1.0 + 1e-9, "R_px/cap = {max_r_ratio}");
        assert!(min_m >= 36.0 - 1e-9, "min M_px = {min_m}");

        // Tall aspect 0.4 stays well outside unit sphere (round 1 gave 0.993).
        let tall = CameraSnapshot::build(
            CameraPose {
                yaw: 0.55,
                pitch: 0.30,
                zoom: 1.0,
                frame: 1.45,
            },
            320.0,
            800.0,
        );
        assert!(tall.d > 5.0, "tall d={}", tall.d);

        // Verify zoom_max is governed strictly by d_min (no arbitrary 1.8 ceiling).
        let zmax_high_frame = zoom_max(1136.0, 782.0, 2.60);
        assert!(
            zmax_high_frame > 1.8,
            "expected zoom_max > 1.8 at frame 2.60, got {zmax_high_frame}"
        );
    }

    #[test]
    fn inside_silhouette_reprojection_and_latched_side() {
        let mut rng = Mulberry32(20261214);
        let cams = test_cameras();
        let mut max_err = 0.0_f64;

        for (c, ..) in &cams {
            for _ in 0..40 {
                let rho = rng.next_f64().sqrt() * c.r_px * 0.9995;
                let a = rng.next_f64() * 2.0 * PI;
                let p = Point2::new(c.cx + a.cos() * rho, c.cy + a.sin() * rho);
                for mode in [AimMode::Front, AimMode::Back] {
                    let d = aim(p, c, mode, 0.0);
                    let q = c.project(d);
                    let err = (q.x - p.x).hypot(q.y - p.y);
                    max_err = max_err.max(err);
                    let side = v_dot(d, c.v) - 1.0 / c.d;
                    match mode {
                        AimMode::Front => assert!(side >= -1e-9, "front hit on far side: {side}"),
                        AimMode::Back => assert!(side <= 1e-9, "back hit on near side: {side}"),
                    }
                }
            }
        }
        assert!(max_err < 1e-6, "reprojection error {max_err}");
    }

    #[test]
    fn limb_continuity_in_both_modes() {
        let cams = test_cameras();
        let deg = 180.0 / PI;
        let mut gap9 = 0.0_f64;
        let mut gap5 = 0.0_f64;
        for (c, ..) in &cams {
            for i in 0..16 {
                let a = (i as f64) / 16.0 * 2.0 * PI;
                let at =
                    |s: f64| Point2::new(c.cx + a.cos() * c.r_px * s, c.cy + a.sin() * c.r_px * s);
                for mode in [AimMode::Front, AimMode::Back] {
                    let g9 = v_angle(
                        aim(at(1.0 - 1e-9), c, mode, 0.0),
                        aim(at(1.0 + 1e-9), c, mode, 0.0),
                    ) * deg;
                    let g5 = v_angle(
                        aim(at(1.0 - 1e-5), c, mode, 0.0),
                        aim(at(1.0 + 1e-5), c, mode, 0.0),
                    ) * deg;
                    gap9 = gap9.max(g9);
                    gap5 = gap5.max(g5);
                }
            }
        }
        assert!(gap9 < 0.02 && gap9 < gap5, "gap9={gap9}, gap5={gap5}");
    }

    #[test]
    fn full_sphere_reachability_monotonicity_and_max_grab_offset() {
        let mut rng = Mulberry32(20261214);
        let cams = test_cameras();
        let deg = 180.0 / PI;
        let mut worst_front = 0.0_f64;
        let mut worst_back = 0.0_f64;
        let mut compact_rows = 0usize;

        for (c, w, h, frame, _zk) in &cams {
            for i in 0..64 {
                let phi = (i as f64) / 64.0 * 2.0 * PI;
                let p = Point2::new(c.cx + phi.cos() * 0.48 * c.m, c.cy + phi.sin() * 0.48 * c.m);
                assert!(inside(p, *w, *h), "reach ring outside viewport {w}x{h}");
                worst_front = worst_front
                    .max(v_angle(aim(p, c, AimMode::Front, 0.0), v_mul(c.v, -1.0)) * deg);
                worst_back = worst_back.max(v_angle(aim(p, c, AimMode::Back, 0.0), c.v) * deg);
                let mut prev = -1.0_f64;
                for k in 0..=40 {
                    let rho = c.r_px + (0.48 * c.m - c.r_px) * (k as f64) / 40.0;
                    let pk = Point2::new(c.cx + phi.cos() * rho, c.cy + phi.sin() * rho);
                    let th = v_angle(aim(pk, c, AimMode::Front, 0.0), c.v);
                    assert!(th >= prev - 1e-12, "non-monotonic overshoot: {th} < {prev}");
                    prev = th;
                }
            }
            if (*w - 298.0).abs() < 1e-9
                && (*frame - 1.45).abs() < 1e-9
                && c.pos[1] > 0.0
                && ((c.pos[1] / c.d).asin() - 0.30).abs() < 1e-9
            {
                assert!(c.r_px + c.m_px < c.m * 0.5);
                compact_rows += 1;
            }
        }
        assert!(worst_front < 1e-6, "front antipode miss {worst_front}");
        assert!(worst_back < 1e-6, "back near-pole miss {worst_back}");
        assert_eq!(compact_rows, 3);

        // Every unit direction has an in-viewport pointer in front mode.
        for (c, w, h, ..) in &cams {
            for _ in 0..60 {
                let d = rng.unit_vec();
                let p = pointer_for(d, c);
                assert!(inside(p, *w, *h), "pointer_for outside viewport");
                let miss = v_angle(aim(p, c, AimMode::Front, 0.0), d) * deg;
                assert!(miss < 1e-5, "pointer_for miss {miss}");
            }
            // Still inside with largest grab offset (18 px).
            for _ in 0..12 {
                let a = rng.next_f64() * 2.0 * PI;
                let phi = rng.next_f64() * 2.0 * PI;
                let off_x = a.cos() * GRAB_MAX_PX;
                let off_y = a.sin() * GRAB_MAX_PX;
                let rho = 0.48 * c.m - GRAB_MAX_PX;
                let virt = Point2::new(c.cx + phi.cos() * rho, c.cy + phi.sin() * rho);
                let ptr = Point2::new(virt.x - off_x, virt.y - off_y);
                assert!(inside(ptr, *w, *h), "ptr outside with max grab offset");
                let miss =
                    v_angle(aim(virt, c, AimMode::Front, GRAB_MAX_PX), v_mul(c.v, -1.0)) * deg;
                assert!(miss < 1e-6, "max grab offset miss {miss}");
            }
        }
    }

    #[test]
    fn grab_zero_press_jump_reversal_and_mid_drag_invariance() {
        let mut rng = Mulberry32(20261214);
        let cams = test_cameras();
        let deg = 180.0 / PI;
        let mut max_jump_px = 0.0_f64;
        let mut max_jump_deg = 0.0_f64;
        let mut max_move_px = 0.0_f64;

        for (c, ..) in &cams {
            for _ in 0..30 {
                let d = rng.unit_vec();
                let hp = c.project(d);
                let a = rng.next_f64() * 2.0 * PI;
                let g = rng.next_f64() * GRAB_MAX_PX;
                let p = Point2::new(hp.x - a.cos() * g, hp.y - a.sin() * g);
                let drag = begin_aim_drag(d, *c, p);
                let side = v_dot(d, c.v) - 1.0 / c.d;
                if side.abs() > 1e-4 {
                    let expected = if side < 0.0 {
                        AimMode::Back
                    } else {
                        AimMode::Front
                    };
                    assert_eq!(drag.mode, expected);
                }
                let d0 = drag_aim(&drag, p);
                let q0 = c.project(d0);
                max_jump_px = max_jump_px.max((q0.x - hp.x).hypot(q0.y - hp.y));
                if side.abs() > 1e-3 {
                    max_jump_deg = max_jump_deg.max(v_angle(d0, d) * deg);
                }
                let q = Point2::new(hp.x + 3.0, hp.y - 2.0);
                if (q.x - c.cx).hypot(q.y - c.cy) < c.r_px * 0.999 {
                    let d1 = drag_aim(&drag, Point2::new(p.x + 3.0, p.y - 2.0));
                    let q1 = c.project(d1);
                    max_move_px = max_move_px.max((q1.x - q.x).hypot(q1.y - q.y));
                }
            }
        }
        assert!(max_jump_px < 1e-6 && max_jump_deg < 1e-6);
        assert!(max_move_px < 1e-6);

        // Bit-identical reversal.
        for (idx, (c, ..)) in cams.iter().enumerate() {
            if idx % 9 != 0 {
                continue;
            }
            let d = rng.unit_vec();
            let hp = c.project(d);
            let drag = begin_aim_drag(d, *c, Point2::new(hp.x + 5.0, hp.y - 4.0));
            let path: Vec<Point2> = (0..60)
                .map(|_| {
                    Point2::new(
                        hp.x + 5.0 + (rng.next_f64() - 0.5) * c.m * 1.4,
                        hp.y - 4.0 + (rng.next_f64() - 0.5) * c.m * 1.4,
                    )
                })
                .collect();
            let fwd: Vec<[f64; 3]> = path.iter().map(|&p| drag_aim(&drag, p)).collect();
            let mut rev: Vec<[f64; 3]> = path.iter().rev().map(|&p| drag_aim(&drag, p)).collect();
            rev.reverse();
            for (f, r) in fwd.iter().zip(rev.iter()) {
                assert_eq!(f[0].to_bits(), r[0].to_bits());
                assert_eq!(f[1].to_bits(), r[1].to_bits());
                assert_eq!(f[2].to_bits(), r[2].to_bits());
            }
        }

        // Mid-drag zoom/framing/orbit invariance (exactly 0.0 deg).
        for (w, h) in [
            (1136.0, 782.0),
            (948.0, 652.0),
            (298.0, 298.0),
            (320.0, 800.0),
        ] {
            let mut pose = CameraPose::default();
            let c = CameraSnapshot::build(pose, w, h);
            for _ in 0..40 {
                let d = rng.unit_vec();
                let hp = c.project(d);
                let drag = begin_aim_drag(d, c, Point2::new(hp.x - 6.0, hp.y + 3.0));
                let p = Point2::new(
                    c.cx + (rng.next_f64() - 0.5) * w,
                    c.cy + (rng.next_f64() - 0.5) * h,
                );
                let before = drag_aim(&drag, p);
                pose.zoom = ZOOM_MIN + rng.next_f64() * (zoom_max(w, h, pose.frame) - ZOOM_MIN);
                pose.frame = 1.45 + rng.next_f64() * 3.0;
                pose.yaw += 1.0;
                let _live_changed = CameraSnapshot::build(pose, w, h);
                let after = drag_aim(&drag, p);
                assert_eq!(v_angle(before, after), 0.0);
                pose = CameraPose::default();
            }
        }
    }

    #[test]
    fn direction_sliders_transverse_pair_cache_and_fallback() {
        let mut rng = Mulberry32(20261214);
        for i in 0..400 {
            let d = rng.unit_vec();
            let ax = i % 3;
            let v = rng.next_f64() * 2.0 - 1.0;
            let mut pairs = [None; 3];
            let o = set_direction_component(Some(d), ax, v, &mut pairs);
            let j = (ax + 1) % 3;
            let k = (ax + 2) % 3;
            assert!((v_len(o) - 1.0).abs() < 1e-12);
            assert!((o[ax] - v).abs() < 1e-12);
            if d[j].hypot(d[k]) > 1e-3 && v.abs() < 0.999 {
                assert!((o[j] * d[k] - o[k] * d[j]).abs() < 1e-9);
            }
        }
        // Pass through +1 restores cached transverse pair.
        let mut pairs = [None; 3];
        let d0 = v_norm([0.62, 0.35, 0.70]);
        let a = set_direction_component(Some(d0), 0, 1.0, &mut pairs);
        let b = set_direction_component(Some(a), 0, d0[0], &mut pairs);
        assert_eq!(a[0], 1.0);
        assert!(v_angle(b, d0) < 1e-12);

        // Unaimed fallback: Y -> Z.
        let mut empty_pairs = [None; 3];
        let f = set_direction_component(None, 1, 0.5, &mut empty_pairs);
        assert!((f[1] - 0.5).abs() < 1e-12);
        assert!((f[2] - 0.75_f64.sqrt()).abs() < 1e-12);
        assert_eq!(f[0], 0.0);
    }

    #[test]
    fn honest_neighbors_effective_force_and_distinct_zero_states() {
        let list = [
            ("b", 0.2, [0.0, 2.0, 0.0]),
            ("a", 0.2, [3.0, 0.0, 0.0]),
            ("c", 0.05, [0.0, 0.0, 9.0]),
            ("d", 0.9, [1.0, 1.0, 0.0]),
            ("z", 0.1, [0.0, 0.0, 1e-9]),
            ("n", f64::NAN, [1.0, 0.0, 0.0]),
        ];
        let p = place_neighbors(list, 0.2, 3);
        let keys: Vec<&str> = p.iter().map(|x| x.key.as_str()).collect();
        assert_eq!(keys, ["c", "a", "b"]);
        assert_eq!(p[0].radius, 0.35);
        assert_eq!(p[1].radius, 1.0);
        assert!((v_len(p[1].dir) - 1.0).abs() < 1e-12);
        let all = place_neighbors(list, 0.2, 32);
        assert_eq!(all[3].radius, 3.0);

        let fifty: Vec<(String, f64, [f64; 3])> = (0..50)
            .map(|i| {
                (
                    format!("k{i:02}"),
                    0.1 + i as f64 * 0.01,
                    [1.0, i as f64, 0.0],
                )
            })
            .collect();
        let big = place_neighbors(
            fifty.iter().map(|(k, d, pos)| (k.as_str(), *d, *pos)),
            0.2,
            DEFAULT_NEIGHBOR_CAP,
        );
        assert_eq!(big.len(), 32);
        assert_eq!(big[0].key, "k00");
        assert!(place_neighbors(list, 0.0, 32).is_empty());

        let e = effective_push(1.4, 0.22, 1.0);
        let half = effective_push(1.4, 0.22, 0.5);
        let capped = effective_push(5.0, 0.5, 1.0);
        assert!((e.force - 1.4).abs() < 1e-12);
        assert!((half.force - 0.7).abs() < 1e-12);
        assert!((capped.angle_rad - FRAC_PI_2).abs() < 1e-12);

        assert_eq!(effective_push(0.0, 0.2, 1.0).force, 0.0);
        assert_eq!(effective_push(1.0, 0.0, 1.0).force, 0.0);
        assert_eq!(effective_push(1.0, 0.2, 0.0).force, 0.0);

        // Five distinct zero/no-push states (§5.5).
        assert_eq!(
            classify_target_readout(0, 1.0, 0.2, 0.0, DisplayCoord::Zero),
            TargetReadoutKind::NotAimed
        );
        assert_eq!(
            classify_target_readout(1, 0.0, 0.2, 0.0, DisplayCoord::Zero),
            TargetReadoutKind::ZeroForce
        );
        assert_eq!(
            classify_target_readout(1, 1.0, 0.0, 0.0, DisplayCoord::Zero),
            TargetReadoutKind::ZeroMean
        );
        assert_eq!(
            classify_target_readout(2, 1.0, 0.2, 0.0, DisplayCoord::Zero),
            TargetReadoutKind::DirectionsCancel
        );
        assert_eq!(
            classify_target_readout(1, 1.0, 0.2, 0.0, DisplayCoord::Degenerate),
            TargetReadoutKind::DegenerateDirection
        );
    }

    #[test]
    fn commit_payload_undo_merge_and_review_summary() {
        let listed: Vec<String> = ["1", "2", "3", "4", "5"]
            .into_iter()
            .map(String::from)
            .collect();
        let selected: BTreeSet<String> = ["2", "4", "99"].into_iter().map(String::from).collect();
        let save = commit_payload(&listed, &selected, true);
        assert_eq!(save.approve, ["2", "4"]);
        assert_eq!(save.reject, ["1", "3", "5"]);
        let discard_all = commit_payload(&listed, &selected, false);
        assert!(discard_all.approve.is_empty());
        assert_eq!(discard_all.reject, listed);

        #[derive(Clone, Debug, PartialEq, Eq)]
        struct Row {
            id: &'static str,
            tag: &'static str,
        }
        let current = vec![
            Row {
                id: "7",
                tag: "arrival",
            },
            Row {
                id: "3",
                tag: "arrived again",
            },
        ];
        let restored = vec![
            Row {
                id: "1",
                tag: "old",
            },
            Row {
                id: "3",
                tag: "old",
            },
            Row {
                id: "5",
                tag: "old",
            },
        ];
        let merged = merge_restored_by_key(current, restored, |r| r.id);
        assert_eq!(merged.len(), 4);
        assert_eq!(merged[0].tag, "arrival");
        assert_eq!(merged[1].tag, "arrived again");
        let ids: Vec<&str> = merged.iter().map(|r| r.id).collect();
        assert_eq!(ids, ["7", "3", "1", "5"]);

        let s0 = review_summary(ReviewCounts {
            total: 128,
            selected: 0,
            selected_hidden: 0,
            discard_hidden: 12,
        });
        assert_eq!(
            s0,
            ReviewSummary::Hint(
                "Click images to keep them. Nothing is discarded until you save.".to_owned()
            )
        );
        let s1 = review_summary(ReviewCounts {
            total: 128,
            selected: 2,
            selected_hidden: 1,
            discard_hidden: 11,
        });
        assert_eq!(
            s1,
            ReviewSummary::Counts {
                selected: "2 selected (1 hidden)".to_owned(),
                discard: "126 to discard (11 hidden)".to_owned(),
            }
        );
        let s2 = review_summary(ReviewCounts {
            total: 128,
            selected: 5,
            selected_hidden: 0,
            discard_hidden: 0,
        });
        assert_eq!(
            s2,
            ReviewSummary::Counts {
                selected: "5 selected".to_owned(),
                discard: "123 to discard".to_owned(),
            }
        );
    }

    #[test]
    fn pole_label_layout_sweep_has_zero_collisions_and_respects_soft_obstacles() {
        let cams = test_cameras();
        for (idx, (c, w, h, ..)) in cams.iter().enumerate() {
            let seed = c.seed_rect(1.5);
            let safe = safe_rect(*w, *h);
            let mut labels = Vec::with_capacity(6);
            for a in 0..3 {
                for sd in [-1.0, 1.0] {
                    let mut e = [0.0; 3];
                    e[a] = sd * POLE_ANCHOR_RADIUS;
                    let q = c.project(e);
                    let lw = [58.0, 96.0, 150.0][(a + idx) % 3];
                    labels.push(PoleLabelWanted {
                        x: q.x,
                        y: q.y,
                        w: lw,
                        h: 18.0,
                        back: q.z > c.d,
                    });
                }
            }
            // Include a soft obstacle (target reticle) and verify zero hard collisions.
            let ret = c.project(v_mul(v_norm([0.62, 0.35, 0.70]), 1.4));
            let env = OverlayEnv {
                safe,
                seed: Some(seed),
                soft_avoid: vec![Box2::from_center(ret.x, ret.y, 18.0, 18.0)],
                cx: c.cx,
                cy: c.cy,
                gap: 4.0,
            };
            let out = layout_pole_labels(&labels, &env);
            for i in 0..6 {
                let Some(p) = out[i].rect() else { continue };
                assert!(
                    p.x >= safe.x0 - 1e-9
                        && p.y >= safe.y0 - 1e-9
                        && p.max_x() <= safe.x1 + 1e-9
                        && p.max_y() <= safe.y1 + 1e-9,
                    "label {i} outside safe area: {p:?} vs {safe:?}"
                );
                assert!(!p.hits(seed), "label {i} overlaps seed: {p:?} vs {seed:?}");
                for (j, prev) in out.iter().enumerate().take(i) {
                    if let Some(q) = prev.rect() {
                        assert!(!p.hits(q), "label {i} overlaps label {j}: {p:?} vs {q:?}");
                    }
                }
            }
        }
    }

    #[test]
    fn pole_label_avoids_soft_obstacle_when_room_exists() {
        let safe = safe_rect(948.0, 652.0);
        let soft = Box2::from_center(200.0, 200.0, 20.0, 20.0);
        let env = OverlayEnv {
            safe,
            seed: None,
            soft_avoid: vec![soft],
            cx: 474.0,
            cy: 326.0,
            gap: 4.0,
        };
        let out = layout_pole_labels(
            &[PoleLabelWanted {
                x: 200.0,
                y: 200.0,
                w: 80.0,
                h: 18.0,
                back: false,
            }],
            &env,
        );
        let placed = out[0].rect().expect("label should be placed");
        assert!(
            !placed.hits(soft),
            "label should avoid reticle soft obstacle"
        );
    }

    #[test]
    fn vector_placement_ergonomics_zero_jump_continuous_arc_and_full_sphere_reach() {
        let cam = CameraSnapshot::build(CameraPose::default(), 948.0, 652.0);
        // 1. Grabbing the arrow tip off-center produces exact 0.000 deg jump on initial press.
        let initial = v_norm([0.62, 0.35, 0.70]);
        let tip_proj = cam.project(initial);
        let off_center_press = Point2::new(tip_proj.x + 8.0, tip_proj.y - 6.0);
        let drag = begin_aim_drag(initial, cam, off_center_press);
        let at_press = drag_aim(&drag, off_center_press);
        assert!(
            v_angle(initial, at_press).to_degrees() < 1e-6,
            "off-center handle grab jumped by {:.4} deg",
            v_angle(initial, at_press).to_degrees()
        );

        // 2. Smooth 30-step drag from center across front limb to overshoot reaches
        //    the antipodal back pole (-v) monotonically with small per-step angular deltas.
        let m = 652.0_f64;
        let reach_px = OVERSHOOT_REACH_FRACTION * m;
        let start_pt = Point2::new(cam.cx, cam.cy);
        let drag2 = begin_sphere_drag(cam);
        let mut prev_dir = drag_aim(&drag2, start_pt);
        let mut prev_from_cam = v_angle(prev_dir, cam.v);
        let mut max_step_deg = 0.0_f64;
        for step in 1..=30 {
            let t = step as f64 / 30.0;
            let pt = Point2::new(cam.cx + reach_px * t, cam.cy);
            let dir = drag_aim(&drag2, pt);
            let step_deg = v_angle(prev_dir, dir).to_degrees();
            max_step_deg = max_step_deg.max(step_deg);
            let from_cam = v_angle(dir, cam.v);
            assert!(
                from_cam + 1e-6 >= prev_from_cam,
                "non-monotonic back-hemisphere sweep at step {step}: {from_cam} < {prev_from_cam}"
            );
            prev_dir = dir;
            prev_from_cam = from_cam;
        }
        assert!(
            prev_from_cam.to_degrees() > 175.0,
            "overshoot drag failed to reach antipodal back pole: {:.1} deg",
            prev_from_cam.to_degrees()
        );
        assert!(
            max_step_deg < 16.0,
            "drag angular jump too coarse: {max_step_deg:.2} deg/step"
        );
    }
}
