//! Host-owned reactive dwell gate and dynamic local source approval manager.

use std::collections::{BTreeMap, VecDeque};
use std::fs;
use std::path::{Component, Path, PathBuf};
use std::time::{Duration, Instant};

use serde::{Deserialize, Serialize};
use spatial_api::{
    CatalogStreamEvent, SourceApprovalDecision, SourceApprovalSubmit, ViewportRequest,
    ViewportTrigger,
};
use spatial_plugin_protocol::{
    EnsureLocalSourceParams, LayoutUnprojectResult, ReactiveDecl, ReactivePanelState, RpcError,
    UnprojectHint, ViewportEventKind, DEFAULT_DEDUP_RADIUS_MILLICUBES, DEFAULT_DWELL_MS,
    DEFAULT_LOOK_AHEAD_MILLICUBES, DEFAULT_UNPROJECT_K, MAX_DEDUP_RADIUS_MILLICUBES, MAX_DWELL_MS,
    MAX_LOOK_AHEAD_MILLICUBES, MAX_UNPROJECT_K, MIN_DEDUP_RADIUS_MILLICUBES, MIN_DWELL_MS,
};

use crate::fs_watch::{dir_identity, open_approved_dir, DirIdentity};

/// Maximum tracked recent triggers per session before oldest entries evict.
pub const MAX_RECENT_TRIGGERS: usize = 4_096;

/// Default spatial cooldown before auto-dwell may re-trigger near the same spot.
pub const DEFAULT_DWELL_COOLDOWN: Duration = Duration::from_secs(30);

/// Anti-key-repeat debounce for `Manual` (`G`) triggers per plugin.
pub const DEFAULT_MANUAL_DEBOUNCE: Duration = Duration::from_millis(250);

/// Maximum concurrent in-flight `reactive.viewport_event` RPCs per plugin.
pub const MAX_IN_FLIGHT_VIEWPORT_EVENTS: usize = 2;

/// Maximum camera speed (cubes/s) still considered stationary for dwell timing.
pub const STATIONARY_SPEED_THRESHOLD: f32 = 0.15;

/// Camera displacement (cubes) that resets the stationary dwell anchor.
pub const STATIONARY_MOVE_EPS: f32 = 0.25;

/// Valid inclusive range for viewer-supplied `slot_hint` coordinates.
pub const MAX_ABS_SLOT_HINT: i64 = 1_000_000;

/// Default timeout for user response to a dynamic source approval modal.
pub const DEFAULT_APPROVAL_TIMEOUT: Duration = Duration::from_secs(60);

/// Number of denials/timeouts before a plugin is auto-denied for the session.
pub const MAX_DENIAL_STRIKES: u32 = 3;

/// Maximum simultaneous pending approval modals per plugin.
pub const MAX_PENDING_APPROVALS_PER_PLUGIN: usize = 1;

/// Maximum simultaneous pending approval modals per session.
pub const MAX_PENDING_APPROVALS_PER_SESSION: usize = 4;

const MIN_DEDUP_RADIUS_CUBE: f32 = MIN_DEDUP_RADIUS_MILLICUBES as f32 / 1000.0;
const MAX_DEDUP_RADIUS_CUBE: f32 = MAX_DEDUP_RADIUS_MILLICUBES as f32 / 1000.0;
const MAX_LOOK_AHEAD_CUBES: f32 = MAX_LOOK_AHEAD_MILLICUBES as f32 / 1000.0;

// ---------------------------------------------------------------------------
// Host-owned DwellGate
// ---------------------------------------------------------------------------

/// Effective per-plugin reactive viewport dispatch settings (manifest defaults
/// overridden by live [`ReactivePanelState`]).
#[derive(Debug, Clone, PartialEq)]
pub struct ReactiveDwellConfig {
    pub supports_dwell: bool,
    pub supports_manual: bool,
    pub dwell_armed: bool,
    pub dwell_ms: u32,
    pub dedup_radius_cube: f32,
    pub look_ahead_cubes: f32,
    pub attach_unproject: bool,
    pub unproject_k: u32,
    pub include_embedding: bool,
    pub include_facets: bool,
    pub trigger_on_occupied: bool,
}

impl Default for ReactiveDwellConfig {
    fn default() -> Self {
        Self {
            supports_dwell: true,
            supports_manual: true,
            dwell_armed: false,
            dwell_ms: DEFAULT_DWELL_MS,
            dedup_radius_cube: DEFAULT_DEDUP_RADIUS_MILLICUBES as f32 / 1000.0,
            look_ahead_cubes: DEFAULT_LOOK_AHEAD_MILLICUBES as f32 / 1000.0,
            attach_unproject: true,
            unproject_k: DEFAULT_UNPROJECT_K,
            include_embedding: false,
            include_facets: false,
            trigger_on_occupied: false,
        }
    }
}

impl ReactiveDwellConfig {
    /// Builds initial configuration from a plugin's `[reactive]` manifest block.
    pub fn from_decl(decl: &ReactiveDecl) -> Self {
        Self {
            supports_dwell: decl.viewport_events.contains(&ViewportEventKind::Dwell),
            supports_manual: decl.viewport_events.contains(&ViewportEventKind::Manual),
            dwell_armed: false,
            dwell_ms: decl.effective_dwell_ms(),
            dedup_radius_cube: decl.effective_dedup_radius_cube(),
            look_ahead_cubes: decl.effective_look_ahead_cubes(),
            attach_unproject: decl.attach_unproject,
            unproject_k: decl.effective_unproject_k(),
            include_embedding: decl.include_embedding,
            include_facets: decl.include_facets,
            trigger_on_occupied: false,
        }
    }

    /// Clamps every numeric configuration field into safe bounds.
    pub fn clamp_in_place(&mut self) {
        self.dwell_ms = self.dwell_ms.clamp(MIN_DWELL_MS, MAX_DWELL_MS);
        self.dedup_radius_cube = if self.dedup_radius_cube.is_finite() {
            self.dedup_radius_cube
                .clamp(MIN_DEDUP_RADIUS_CUBE, MAX_DEDUP_RADIUS_CUBE)
        } else {
            DEFAULT_DEDUP_RADIUS_MILLICUBES as f32 / 1000.0
        };
        self.look_ahead_cubes = if self.look_ahead_cubes.is_finite() {
            self.look_ahead_cubes.clamp(0.0, MAX_LOOK_AHEAD_CUBES)
        } else {
            DEFAULT_LOOK_AHEAD_MILLICUBES as f32 / 1000.0
        };
        self.unproject_k = self.unproject_k.min(MAX_UNPROJECT_K);
    }

    /// Applies runtime overrides from `reactive.session_open`, `reactive.controls`,
    /// or `host.reactive_panel_update`, clamping every parameter into safe bounds.
    pub fn apply_panel_state(&mut self, state: &ReactivePanelState) {
        if let Some(armed) = state.dwell_armed {
            self.dwell_armed = armed;
        }
        if let Some(ms) = state.dwell_ms {
            self.dwell_ms = ms.clamp(MIN_DWELL_MS, MAX_DWELL_MS);
        }
        if let Some(radius) = state.dedup_radius_cube.filter(|v| v.is_finite()) {
            self.dedup_radius_cube = radius.clamp(MIN_DEDUP_RADIUS_CUBE, MAX_DEDUP_RADIUS_CUBE);
        }
        if let Some(look_ahead) = state.look_ahead_cubes.filter(|v| v.is_finite()) {
            self.look_ahead_cubes = look_ahead.clamp(0.0, MAX_LOOK_AHEAD_CUBES);
        }
    }
}

/// Active or ready reactive point footprint used for spatial deduplication.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ReactiveOccupancyPoint {
    pub position_cube: [f32; 3],
    pub slot: Option<[i64; 3]>,
}

/// One accepted dispatch emitted by [`DwellGate::evaluate`] for asynchronous
/// `layout.unproject` -> `reactive.viewport_event` execution.
#[derive(Debug, Clone, PartialEq)]
pub struct DwellDispatch {
    pub plugin_id: String,
    pub trigger: ViewportTrigger,
    pub position_cube: [f32; 3],
    pub forward: [f32; 3],
    pub target_cube: [f32; 3],
    pub dwell_ms: u32,
    pub hint: Option<UnprojectHint>,
    pub attach_unproject: bool,
    pub unproject_k: u32,
    pub include_embedding: bool,
    pub include_facets: bool,
}

#[derive(Debug, Clone)]
struct RecentTrigger {
    target_cube: [f32; 3],
    slot: Option<[i64; 3]>,
    fired_at: Instant,
}

#[derive(Debug, Clone)]
struct PluginGateState {
    config: ReactiveDwellConfig,
    recent_triggers: VecDeque<RecentTrigger>,
    /// Target of the last auto-dwell stop; prevents repeat firing while parked
    /// in the same spot even after cooldown until the camera moves away.
    last_dwell_stop: Option<([f32; 3], Option<[i64; 3]>)>,
    last_manual_at: Option<Instant>,
    in_flight: usize,
}

impl PluginGateState {
    fn new(config: ReactiveDwellConfig) -> Self {
        Self {
            config,
            recent_triggers: VecDeque::new(),
            last_dwell_stop: None,
            last_manual_at: None,
            in_flight: 0,
        }
    }

    fn prune_expired(&mut self, now: Instant, cooldown: Duration) {
        while let Some(front) = self.recent_triggers.front() {
            if now.duration_since(front.fired_at) >= cooldown {
                self.recent_triggers.pop_front();
            } else {
                break;
            }
        }
    }

    fn record_trigger(&mut self, target_cube: [f32; 3], slot: Option<[i64; 3]>, now: Instant) {
        if self.recent_triggers.len() >= MAX_RECENT_TRIGGERS {
            self.recent_triggers.pop_front();
        }
        self.recent_triggers.push_back(RecentTrigger {
            target_cube,
            slot,
            fired_at: now,
        });
    }
}

/// Computes `position_cube + normalize(forward) * look_ahead_cubes`.
///
/// Falls back to `position_cube` when `forward` is zero/degenerate or
/// `look_ahead_cubes <= 0.0`.
pub fn compute_target_cube(
    position_cube: [f32; 3],
    forward: [f32; 3],
    look_ahead_cubes: f32,
) -> [f32; 3] {
    let look_ahead = if look_ahead_cubes.is_finite() {
        look_ahead_cubes.clamp(0.0, MAX_LOOK_AHEAD_CUBES)
    } else {
        0.0
    };
    if look_ahead <= 0.0 {
        return position_cube;
    }
    let len_sq = forward[0] * forward[0] + forward[1] * forward[1] + forward[2] * forward[2];
    if !len_sq.is_finite() || len_sq <= 1e-12 {
        return position_cube;
    }
    let inv_len = 1.0 / len_sq.sqrt();
    let target = [
        position_cube[0] + forward[0] * inv_len * look_ahead,
        position_cube[1] + forward[1] * inv_len * look_ahead,
        position_cube[2] + forward[2] * inv_len * look_ahead,
    ];
    if all_finite_3(target) {
        target
    } else {
        position_cube
    }
}

fn distance_cube(a: [f32; 3], b: [f32; 3]) -> f32 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    let dz = a[2] - b[2];
    (dx * dx + dy * dy + dz * dz).sqrt()
}

fn all_finite_3(v: [f32; 3]) -> bool {
    v.iter().all(|c| c.is_finite())
}

fn valid_slot_hint(slot: [i64; 3]) -> bool {
    slot.iter()
        .all(|&r| (-MAX_ABS_SLOT_HINT..=MAX_ABS_SLOT_HINT).contains(&r))
}

/// Host-owned single dwell timer, spatial deduplicator, and trigger router for
/// one active catalog session. Imposes zero per-session generation cap.
#[derive(Debug)]
pub struct DwellGate {
    coord_revision: u64,
    stream_epoch: u64,
    cooldown: Duration,
    manual_debounce: Duration,
    stationary_anchor: Option<([f32; 3], Option<[i64; 3]>, Instant)>,
    plugins: BTreeMap<String, PluginGateState>,
}

impl Default for DwellGate {
    fn default() -> Self {
        Self::new(1, 0)
    }
}

impl DwellGate {
    pub fn new(coord_revision: u64, stream_epoch: u64) -> Self {
        Self {
            coord_revision,
            stream_epoch,
            cooldown: DEFAULT_DWELL_COOLDOWN,
            manual_debounce: DEFAULT_MANUAL_DEBOUNCE,
            stationary_anchor: None,
            plugins: BTreeMap::new(),
        }
    }

    pub fn with_timings(mut self, cooldown: Duration, manual_debounce: Duration) -> Self {
        self.cooldown = cooldown;
        self.manual_debounce = manual_debounce;
        self
    }

    pub fn coord_revision(&self) -> u64 {
        self.coord_revision
    }

    pub fn stream_epoch(&self) -> u64 {
        self.stream_epoch
    }

    /// Updates session epoch without dropping spatial state when coord_revision is unchanged.
    pub fn set_stream_epoch(&mut self, stream_epoch: u64) {
        self.stream_epoch = stream_epoch;
    }

    /// Resets spatial dedup and stationary anchor when the coordinate frame changes.
    pub fn on_coord_revision_change(&mut self, new_coord_revision: u64) {
        if self.coord_revision != new_coord_revision {
            self.coord_revision = new_coord_revision;
            self.stationary_anchor = None;
            for plugin in self.plugins.values_mut() {
                plugin.recent_triggers.clear();
                plugin.last_dwell_stop = None;
            }
        }
    }

    /// Registers or replaces a reactive subscriber's configuration.
    pub fn configure_plugin(
        &mut self,
        plugin_id: impl Into<String>,
        mut config: ReactiveDwellConfig,
    ) {
        config.clamp_in_place();
        let plugin_id = plugin_id.into();
        if let Some(existing) = self.plugins.get_mut(&plugin_id) {
            let was_armed = existing.config.dwell_armed;
            existing.config = config;
            if !was_armed && existing.config.dwell_armed {
                existing.last_dwell_stop = None;
            }
        } else {
            self.plugins.insert(plugin_id, PluginGateState::new(config));
        }
    }

    /// Applies [`ReactivePanelState`] overrides (`dwell_armed`, `dwell_ms`,
    /// `dedup_radius_cube`, `look_ahead_cubes`) to a registered plugin.
    pub fn apply_panel_state(&mut self, plugin_id: &str, state: &ReactivePanelState) -> bool {
        let Some(plugin) = self.plugins.get_mut(plugin_id) else {
            return false;
        };
        let was_armed = plugin.config.dwell_armed;
        plugin.config.apply_panel_state(state);
        // Re-arming allows immediate evaluation at the current camera pose.
        if !was_armed && plugin.config.dwell_armed {
            plugin.last_dwell_stop = None;
        }
        true
    }

    pub fn plugin_config(&self, plugin_id: &str) -> Option<&ReactiveDwellConfig> {
        self.plugins.get(plugin_id).map(|p| &p.config)
    }

    pub fn remove_plugin(&mut self, plugin_id: &str) {
        self.plugins.remove(plugin_id);
    }

    pub fn mark_dispatched(&mut self, plugin_id: &str) {
        if let Some(plugin) = self.plugins.get_mut(plugin_id) {
            plugin.in_flight = plugin.in_flight.saturating_add(1);
        }
    }

    pub fn mark_completed(&mut self, plugin_id: &str) {
        if let Some(plugin) = self.plugins.get_mut(plugin_id) {
            plugin.in_flight = plugin.in_flight.saturating_sub(1);
        }
    }

    /// Evaluates one incoming [`ViewportRequest`] against all subscribed reactive
    /// plugins, returning every plugin that should receive a `reactive.viewport_event`.
    ///
    /// - Enforces strict `(coord_revision, stream_epoch)` fencing and finite geometry.
    /// - Computes `target_cube = pos + norm(fwd) * look_ahead_cubes` per subscriber.
    /// - `Manual` triggers bypass `dwell_armed`, `auto_reactive`, dwell time, and
    ///   spatial dedup (subject only to `manual_debounce` and `in_flight` cap).
    /// - `Dwell` triggers require `dwell_armed`, viewer opt-in (`auto_reactive` or
    ///   `trigger == Some(Dwell)`), elapsed dwell `>= dwell_ms`, and clearance from
    ///   both recent triggers AND `occupied_points` (active + ready reactive items).
    pub fn evaluate(
        &mut self,
        now: Instant,
        request: &ViewportRequest,
        occupied_points: &[ReactiveOccupancyPoint],
    ) -> Vec<DwellDispatch> {
        if request.coord_revision != self.coord_revision
            || request.stream_epoch != self.stream_epoch
            || !all_finite_3(request.position_cube)
            || !all_finite_3(request.forward)
            || !request.speed.is_finite()
        {
            return Vec::new();
        }
        if let Some(slot) = request.slot_hint {
            if !valid_slot_hint(slot) {
                return Vec::new();
            }
        }
        if let Some(frac) = request.slot_fraction {
            if !all_finite_3(frac) {
                return Vec::new();
            }
        }

        let is_manual = request.trigger == Some(ViewportTrigger::Manual);

        // Update host-owned stationary clock.
        let effective_dwell_ms = if request.speed >= STATIONARY_SPEED_THRESHOLD {
            self.stationary_anchor = None;
            0
        } else {
            let moved = match self.stationary_anchor {
                Some((anchor_pos, anchor_slot, _)) => {
                    distance_cube(request.position_cube, anchor_pos) >= STATIONARY_MOVE_EPS
                        || anchor_slot != request.slot_hint
                }
                None => true,
            };
            if moved {
                self.stationary_anchor = Some((request.position_cube, request.slot_hint, now));
                // Still honor viewer-measured dwell_ms if this is the first report after
                // a stationary stop (e.g. direct tests or throttled viewport reports).
                request.dwell_ms
            } else if let Some((_, _, since)) = self.stationary_anchor {
                let host_ms = now
                    .saturating_duration_since(since)
                    .as_millis()
                    .min(u128::from(u32::MAX)) as u32;
                host_ms.max(request.dwell_ms)
            } else {
                request.dwell_ms
            }
        };

        let hint = (request.slot_hint.is_some()
            || request.slot_fraction.is_some()
            || request.nearest_point_key.is_some())
        .then(|| UnprojectHint {
            slot: request.slot_hint,
            slot_fraction: request.slot_fraction,
            anchor_point_key: request.nearest_point_key.clone(),
            anchor_group_key: None,
        });

        let mut dispatches = Vec::new();
        for (plugin_id, state) in &mut self.plugins {
            state.prune_expired(now, self.cooldown);
            if state.in_flight >= MAX_IN_FLIGHT_VIEWPORT_EVENTS {
                continue;
            }

            let target_cube = compute_target_cube(
                request.position_cube,
                request.forward,
                state.config.look_ahead_cubes,
            );

            // Re-arm parked dwell stop once target moves strictly outside dedup radius.
            if let Some((stop_target, _)) = state.last_dwell_stop {
                if distance_cube(target_cube, stop_target) >= state.config.dedup_radius_cube {
                    state.last_dwell_stop = None;
                }
            }

            if is_manual {
                if !state.config.supports_manual {
                    continue;
                }
                if state
                    .last_manual_at
                    .is_some_and(|prev| now.saturating_duration_since(prev) < self.manual_debounce)
                {
                    continue;
                }
                state.last_manual_at = Some(now);
                // Record manual target so auto-dwell does not double-fire immediately on top.
                state.record_trigger(target_cube, request.slot_hint, now);
                dispatches.push(DwellDispatch {
                    plugin_id: plugin_id.clone(),
                    trigger: ViewportTrigger::Manual,
                    position_cube: request.position_cube,
                    forward: request.forward,
                    target_cube,
                    dwell_ms: effective_dwell_ms,
                    hint: hint.clone(),
                    attach_unproject: state.config.attach_unproject,
                    unproject_k: state.config.unproject_k,
                    include_embedding: state.config.include_embedding,
                    include_facets: state.config.include_facets,
                });
                continue;
            }

            // Auto-dwell path.
            if !state.config.supports_dwell || !state.config.dwell_armed {
                continue;
            }
            if !(request.auto_reactive || request.trigger == Some(ViewportTrigger::Dwell)) {
                continue;
            }
            if effective_dwell_ms < state.config.dwell_ms {
                continue;
            }

            let radius = state.config.dedup_radius_cube;

            // Parked-stop suppression: do not re-fire in the same spot until moved away.
            if let Some((stop_target, stop_slot)) = state.last_dwell_stop {
                let same_slot = request.slot_hint.is_some() && request.slot_hint == stop_slot;
                if same_slot || distance_cube(target_cube, stop_target) < radius {
                    continue;
                }
            }

            // Deduplicate against recent triggers within `dedup_radius_cube` or same slot.
            let hits_recent = state.recent_triggers.iter().any(|recent| {
                let same_slot = request.slot_hint.is_some() && request.slot_hint == recent.slot;
                same_slot || distance_cube(target_cube, recent.target_cube) < radius
            });
            if hits_recent {
                continue;
            }

            // Deduplicate against active AND ready reactive points within `dedup_radius_cube`.
            let hits_reactive_point = occupied_points.iter().any(|pt| {
                let same_slot = request.slot_hint.is_some() && request.slot_hint == pt.slot;
                same_slot || distance_cube(target_cube, pt.position_cube) < radius
            });
            if hits_reactive_point {
                continue;
            }

            state.record_trigger(target_cube, request.slot_hint, now);
            state.last_dwell_stop = Some((target_cube, request.slot_hint));
            dispatches.push(DwellDispatch {
                plugin_id: plugin_id.clone(),
                trigger: ViewportTrigger::Dwell,
                position_cube: request.position_cube,
                forward: request.forward,
                target_cube,
                dwell_ms: effective_dwell_ms,
                hint: hint.clone(),
                attach_unproject: state.config.attach_unproject,
                unproject_k: state.config.unproject_k,
                include_embedding: state.config.include_embedding,
                include_facets: state.config.include_facets,
            });
        }
        dispatches
    }

    /// Post-unproject delivery gate: fences `coord_revision`, `stream_epoch`,
    /// active plugin membership, trigger capabilities, `dwell_armed`, and
    /// `cell_occupied` before sending `reactive.viewport_event`.
    pub fn should_deliver_after_unproject(
        &self,
        plugin_id: &str,
        trigger: ViewportTrigger,
        stream_epoch: u64,
        unproject: &LayoutUnprojectResult,
    ) -> bool {
        if unproject.coord_revision != self.coord_revision || stream_epoch != self.stream_epoch {
            return false;
        }
        let Some(plugin) = self.plugins.get(plugin_id) else {
            return false;
        };
        match trigger {
            ViewportTrigger::Manual => plugin.config.supports_manual,
            ViewportTrigger::Dwell => {
                plugin.config.supports_dwell
                    && plugin.config.dwell_armed
                    && (plugin.config.trigger_on_occupied || !unproject.cell_occupied)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Dynamic Local Source Approval Manager
// ---------------------------------------------------------------------------

/// Existing active `core.local_fs` root in the session.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExistingLocalRoot {
    pub canonical_path: PathBuf,
    pub recursive: bool,
}

/// Errors returned by [`SourceApprovalManager`] mapped to canonical JSON-RPC codes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalError {
    InvalidPath(String),
    PermissionDenied(String),
    AutoDenied { plugin_id: String, strikes: u32 },
    TooManyPending(String),
    IdentityChanged(String),
    NotFound(String),
}

impl ApprovalError {
    pub fn rpc_code(&self) -> i64 {
        match self {
            Self::InvalidPath(_) | Self::IdentityChanged(_) => RpcError::INVALID_SOURCE_PATH,
            Self::PermissionDenied(_) | Self::AutoDenied { .. } => RpcError::PERMISSION_DENIED,
            Self::TooManyPending(_) => RpcError::APPROVAL_REQUIRED,
            Self::NotFound(_) => RpcError::INVALID_PARAMS,
        }
    }

    pub fn message(&self) -> String {
        match self {
            Self::InvalidPath(msg)
            | Self::PermissionDenied(msg)
            | Self::TooManyPending(msg)
            | Self::IdentityChanged(msg)
            | Self::NotFound(msg) => msg.clone(),
            Self::AutoDenied { plugin_id, strikes } => {
                format!("plugin {plugin_id} auto-denied after {strikes} denials")
            }
        }
    }
}

/// Result of evaluating a plugin's `host.ensure_local_source` request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalCheck {
    /// Already covered by an active recursive local root; no modal needed.
    AlreadyCovered { canonical_path: PathBuf },
    /// Previously persisted `AllowAlways` matched pinned `(dev, ino)` and digest.
    PreApproved {
        canonical_path: PathBuf,
        recursive: bool,
        watch: bool,
        persist: bool,
    },
    /// Brand-new root requiring user confirmation via `SourceApprovalRequest`.
    NeedsPrompt(Box<PendingSourceApproval>),
}

/// Tracked in-flight approval waiting on `POST /sources/approval` or timeout.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PendingSourceApproval {
    pub request_id: String,
    pub session_id: String,
    pub stream_epoch: u64,
    pub plugin_id: String,
    pub plugin_label: String,
    pub os_trusted: bool,
    pub permissions_digest: String,
    pub canonical_path: PathBuf,
    pub pinned_identity: DirIdentity,
    pub label: Option<String>,
    pub recursive: bool,
    pub watch: bool,
    pub requested_persist: bool,
    pub created_at: Instant,
    pub expires_at: Instant,
}

impl PendingSourceApproval {
    /// Builds the viewer stream event for this pending approval prompt.
    pub fn to_stream_event(&self) -> CatalogStreamEvent {
        CatalogStreamEvent::SourceApprovalRequest {
            session_id: self.session_id.clone(),
            request_id: self.request_id.clone(),
            plugin_id: self.plugin_id.clone(),
            plugin_label: self.plugin_label.clone(),
            canonical_path: self.canonical_path.to_string_lossy().into_owned(),
            recursive: self.recursive,
            os_trusted: self.os_trusted,
        }
    }
}

/// Outcome of resolving a pending approval via `POST /sources/approval`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalResolution {
    Approved {
        plugin_id: String,
        canonical_path: PathBuf,
        label: Option<String>,
        recursive: bool,
        watch: bool,
        /// Always `false` for `AllowOnce` and for untrusted plugins.
        persist: bool,
    },
    Denied {
        plugin_id: String,
        canonical_path: PathBuf,
        strikes: u32,
    },
    TimedOut {
        plugin_id: String,
        canonical_path: PathBuf,
        strikes: u32,
    },
    RejectedIdentityChanged {
        plugin_id: String,
        canonical_path: PathBuf,
        reason: String,
    },
}

/// Expired approval emitted by [`SourceApprovalManager::expire_timeouts`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpiredApproval {
    pub request_id: String,
    pub session_id: String,
    pub plugin_id: String,
    pub canonical_path: PathBuf,
    pub strikes: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
struct PersistedDynamicRoot {
    plugin_id: String,
    canonical_path: String,
    dev: u64,
    ino: u64,
    permissions_digest: String,
    #[serde(default)]
    recursive: bool,
}

/// Context identifying the plugin requesting a dynamic local source.
#[derive(Debug, Clone)]
pub struct ApprovalCaller<'a> {
    pub session_id: &'a str,
    pub stream_epoch: u64,
    pub plugin_id: &'a str,
    pub plugin_label: &'a str,
    pub os_trusted: bool,
    pub permissions_digest: &'a str,
    pub has_manage_local_sources_perm: bool,
}

fn is_bidi_formatting_char(c: char) -> bool {
    matches!(
        c,
        '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{061C}'
    )
}

/// Sanitizes attacker-controlled plugin labels before rendering in confirmation
/// UI (strips ASCII control chars and Unicode bidi override/embedding chars).
pub fn sanitize_plugin_label(raw: &str) -> String {
    let cleaned: String = raw
        .chars()
        .filter(|&c| !c.is_control() && !is_bidi_formatting_char(c))
        .take(128)
        .collect();
    cleaned.trim().to_owned()
}

/// Validates and approves dynamic local source mounts with canonical OS
/// deny-list enforcement, `(dev, ino)` TOCTOU pinning, `AllowOnce` non-persistence,
/// 3-strike auto-deny, and clean timeout/cancellation lifecycle.
#[derive(Debug)]
pub struct SourceApprovalManager {
    state_dir: PathBuf,
    home_dir: Option<PathBuf>,
    denied_prefixes: Vec<PathBuf>,
    approval_timeout: Duration,
    pending: BTreeMap<String, PendingSourceApproval>,
    approved_always: BTreeMap<(String, PathBuf), PersistedDynamicRoot>,
    denials_by_plugin: BTreeMap<String, u32>,
    denials_by_plugin_path: BTreeMap<(String, PathBuf), u32>,
}

impl SourceApprovalManager {
    /// Creates a new approval manager anchored at `state_dir`, canonicalizing
    /// OS system deny-list prefixes at startup.
    pub fn new(state_dir: PathBuf, home_dir: Option<PathBuf>) -> Self {
        let canonical_state = state_dir.canonicalize().unwrap_or(state_dir);
        let canonical_home = home_dir.map(|h| h.canonicalize().unwrap_or(h));
        let denied_prefixes = build_denied_prefixes(canonical_home.as_deref());
        Self {
            state_dir: canonical_state,
            home_dir: canonical_home,
            denied_prefixes,
            approval_timeout: DEFAULT_APPROVAL_TIMEOUT,
            pending: BTreeMap::new(),
            approved_always: BTreeMap::new(),
            denials_by_plugin: BTreeMap::new(),
            denials_by_plugin_path: BTreeMap::new(),
        }
    }

    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.approval_timeout = timeout;
        self
    }

    /// Loads persisted `AllowAlways` entries from `state_dir/approved_dynamic_roots.json`.
    pub fn load_persisted(&mut self) {
        let path = self.state_dir.join("approved_dynamic_roots.json");
        let Ok(bytes) = fs::read(&path) else {
            return;
        };
        let Ok(entries) = serde_json::from_slice::<Vec<PersistedDynamicRoot>>(&bytes) else {
            return;
        };
        self.approved_always.clear();
        for entry in entries {
            let key = (
                entry.plugin_id.clone(),
                PathBuf::from(&entry.canonical_path),
            );
            self.approved_always.insert(key, entry);
        }
    }

    fn save_persisted(&self) {
        use std::io::Write;

        let path = self.state_dir.join("approved_dynamic_roots.json");
        let entries: Vec<&PersistedDynamicRoot> = self.approved_always.values().collect();
        let Ok(json) = serde_json::to_vec_pretty(&entries) else {
            return;
        };
        if fs::create_dir_all(&self.state_dir).is_err() {
            return;
        }
        let Ok(mut tmp) = tempfile::NamedTempFile::new_in(&self.state_dir) else {
            return;
        };
        if tmp.write_all(&json).is_ok() && tmp.as_file().sync_all().is_ok() {
            let _ = tmp.persist(&path);
        }
    }

    /// Validates a raw plugin-supplied path against path-hygiene rules, symlink
    /// refusal, OS/home/state deny-lists, and returns `(canonical_path, DirIdentity)`.
    pub fn validate_path(&self, raw: &str) -> Result<(PathBuf, DirIdentity), ApprovalError> {
        validate_raw_path_syntax(raw)?;

        let input = Path::new(raw);
        let sym_meta = fs::symlink_metadata(input)
            .map_err(|err| ApprovalError::InvalidPath(format!("path is not accessible: {err}")))?;
        if sym_meta.file_type().is_symlink() {
            return Err(ApprovalError::InvalidPath(
                "symlinked source directories are forbidden".into(),
            ));
        }
        if !sym_meta.is_dir() {
            return Err(ApprovalError::InvalidPath(
                "source path must be an existing directory".into(),
            ));
        }

        let canonical = fs::canonicalize(input).map_err(|err| {
            ApprovalError::InvalidPath(format!("could not canonicalize source path: {err}"))
        })?;
        let Some(canon_str) = canonical.to_str() else {
            return Err(ApprovalError::InvalidPath(
                "source path must be valid UTF-8".into(),
            ));
        };
        if canon_str
            .chars()
            .any(|c| c.is_control() || is_bidi_formatting_char(c))
        {
            return Err(ApprovalError::InvalidPath(
                "canonical source path contains forbidden control or bidi characters".into(),
            ));
        }

        // Reject forbidden roots, OS dirs, home/ancestors, sensitive subdirs, and state_dir.
        self.check_deny_list(&canonical)?;

        // Open step-by-step with O_DIRECTORY | O_NOFOLLOW and extract pinned (dev, ino).
        let dir_file = open_approved_dir(&canonical).map_err(|err| {
            ApprovalError::InvalidPath(format!(
                "source directory failed symlink-safe verification: {err}"
            ))
        })?;
        let identity = crate::fs_watch::file_identity(&dir_file).map_err(|err| {
            ApprovalError::InvalidPath(format!("could not stat source directory: {err}"))
        })?;
        Ok((canonical, identity))
    }

    fn check_deny_list(&self, canonical: &Path) -> Result<(), ApprovalError> {
        // 1. Filesystem / drive root (no parent).
        if canonical.parent().is_none() {
            return Err(ApprovalError::InvalidPath(
                "filesystem root cannot be mounted as a dynamic source".into(),
            ));
        }

        // 2. Host state_dir itself, anything inside state_dir, or any ancestor containing state_dir.
        if canonical.starts_with(&self.state_dir) || self.state_dir.starts_with(canonical) {
            return Err(ApprovalError::InvalidPath(
                "host state directory and its ancestors are forbidden".into(),
            ));
        }

        // 3. $HOME itself or any ancestor of $HOME (e.g. /home, /Users, C:\Users).
        if let Some(home) = &self.home_dir {
            if canonical == home || home.starts_with(canonical) {
                return Err(ApprovalError::InvalidPath(
                    "home directory and its ancestors are forbidden".into(),
                ));
            }
        }

        // 4. Explicit /home or /Users roots (even if $HOME is overridden).
        for bare_users in ["/home", "/Users"] {
            let p = Path::new(bare_users);
            if canonical == p {
                return Err(ApprovalError::InvalidPath(format!(
                    "{bare_users} cannot be mounted as a dynamic source"
                )));
            }
        }

        // 5. Canonicalized OS system prefixes, sensitive user subdirectories, and their ancestors.
        for denied in &self.denied_prefixes {
            if canonical.starts_with(denied) || denied.starts_with(canonical) {
                return Err(ApprovalError::InvalidPath(format!(
                    "protected path or its ancestor cannot be mounted: {}",
                    denied.display()
                )));
            }
        }

        // 6. Sensitive credential/config path components anywhere in the path.
        for component in canonical.components() {
            if let Component::Normal(part) = component {
                if let Some(name) = part.to_str() {
                    if matches!(name, ".ssh" | ".gnupg" | ".aws" | ".kube" | ".config") {
                        return Err(ApprovalError::InvalidPath(format!(
                            "sensitive directory component '{name}' is forbidden"
                        )));
                    }
                }
            }
        }

        // 7. Case-insensitive Windows system path guard (also protects cross-platform tests).
        if let Some(text) = canonical.to_str() {
            if is_denied_windows_path(text) {
                return Err(ApprovalError::InvalidPath(
                    "protected Windows system directory is forbidden".into(),
                ));
            }
        }

        Ok(())
    }

    /// Evaluates a `host.ensure_local_source` request, returning whether it is
    /// already covered, pre-approved, or requires user confirmation.
    pub fn request_approval(
        &mut self,
        now: Instant,
        caller: &ApprovalCaller<'_>,
        params: &EnsureLocalSourceParams,
        existing_roots: &[ExistingLocalRoot],
    ) -> Result<ApprovalCheck, ApprovalError> {
        if !caller.has_manage_local_sources_perm {
            return Err(ApprovalError::PermissionDenied(
                "plugin lacks `manage_local_sources` permission".into(),
            ));
        }

        let (canonical_path, pinned_identity) = self.validate_path(&params.path)?;

        // 3-strike auto-deny check (per plugin or per (plugin, path)).
        let plugin_strikes = self.plugin_denials(caller.plugin_id);
        if plugin_strikes >= MAX_DENIAL_STRIKES {
            return Err(ApprovalError::AutoDenied {
                plugin_id: caller.plugin_id.to_owned(),
                strikes: plugin_strikes,
            });
        }
        let path_strikes = self.path_denials(caller.plugin_id, &canonical_path);
        if path_strikes >= MAX_DENIAL_STRIKES {
            return Err(ApprovalError::AutoDenied {
                plugin_id: caller.plugin_id.to_owned(),
                strikes: path_strikes,
            });
        }

        // Check active session roots without allowing non-recursive -> recursive escalation.
        let already_covered = existing_roots.iter().any(|existing| {
            if !existing.canonical_path.is_dir() {
                return false;
            }
            if params.recursive {
                existing.recursive && canonical_path.starts_with(&existing.canonical_path)
            } else {
                canonical_path == existing.canonical_path
                    || (existing.recursive && canonical_path.starts_with(&existing.canonical_path))
            }
        });
        if already_covered {
            return Ok(ApprovalCheck::AlreadyCovered { canonical_path });
        }

        // Check persisted AllowAlways store (only for os_trusted plugins, pinned (dev, ino), matching digest, and non-escalating recursion).
        let key = (caller.plugin_id.to_owned(), canonical_path.clone());
        if let Some(saved) = self.approved_always.get(&key).cloned() {
            if caller.os_trusted && saved.permissions_digest == caller.permissions_digest {
                if saved.dev == pinned_identity.dev && saved.ino == pinned_identity.ino {
                    if !params.recursive || saved.recursive {
                        return Ok(ApprovalCheck::PreApproved {
                            canonical_path,
                            recursive: params.recursive,
                            watch: params.watch,
                            persist: params.persist,
                        });
                    }
                    // Saved grant was non-recursive; fall through to require explicit user confirmation for recursive escalation.
                } else {
                    // Directory was replaced or swapped since AllowAlways was granted!
                    self.approved_always.remove(&key);
                    self.save_persisted();
                    return Err(ApprovalError::IdentityChanged(
                        "persisted dynamic source directory identity (dev, ino) changed".into(),
                    ));
                }
            } else {
                // Permissions digest changed or plugin no longer trusted: revoke saved grant.
                self.approved_always.remove(&key);
                self.save_persisted();
            }
        }

        // Enforce per-plugin and per-session pending approval caps.
        let plugin_pending = self
            .pending
            .values()
            .filter(|p| p.plugin_id == caller.plugin_id)
            .count();
        if plugin_pending >= MAX_PENDING_APPROVALS_PER_PLUGIN {
            return Err(ApprovalError::TooManyPending(
                "plugin already has a pending source approval request".into(),
            ));
        }
        let session_pending = self
            .pending
            .values()
            .filter(|p| p.session_id == caller.session_id)
            .count();
        if session_pending >= MAX_PENDING_APPROVALS_PER_SESSION {
            return Err(ApprovalError::TooManyPending(
                "session has too many pending source approval requests".into(),
            ));
        }

        let request_id = crate::token()
            .map_err(|err| ApprovalError::InvalidPath(format!("token generation failed: {err}")))?;
        let pending = PendingSourceApproval {
            request_id: request_id.clone(),
            session_id: caller.session_id.to_owned(),
            stream_epoch: caller.stream_epoch,
            plugin_id: caller.plugin_id.to_owned(),
            plugin_label: sanitize_plugin_label(caller.plugin_label),
            os_trusted: caller.os_trusted,
            permissions_digest: caller.permissions_digest.to_owned(),
            canonical_path,
            pinned_identity,
            label: params.label.clone(),
            recursive: params.recursive,
            watch: params.watch,
            requested_persist: params.persist,
            created_at: now,
            expires_at: now + self.approval_timeout,
        };
        self.pending.insert(request_id, pending.clone());
        Ok(ApprovalCheck::NeedsPrompt(Box::new(pending)))
    }

    /// Resolves a pending approval from `POST /sources/approval`.
    ///
    /// Re-verifies `(dev, ino)` via `open_approved_dir` before mounting and
    /// strictly forces `persist = false` on [`SourceApprovalDecision::AllowOnce`].
    pub fn resolve_approval(
        &mut self,
        now: Instant,
        submit: &SourceApprovalSubmit,
    ) -> Result<ApprovalResolution, ApprovalError> {
        let Some(pending) = self.pending.remove(&submit.request_id) else {
            return Err(ApprovalError::NotFound(format!(
                "unknown or already resolved approval request {}",
                submit.request_id
            )));
        };
        if pending.session_id != submit.session_id {
            // Put back only if mismatched session? No, reject foreign session without consuming.
            let request_id = pending.request_id.clone();
            self.pending.insert(request_id, pending);
            return Err(ApprovalError::PermissionDenied(
                "approval request belongs to a different session".into(),
            ));
        }

        if now >= pending.expires_at {
            let strikes = self.record_denial(&pending.plugin_id, &pending.canonical_path);
            return Ok(ApprovalResolution::TimedOut {
                plugin_id: pending.plugin_id,
                canonical_path: pending.canonical_path,
                strikes,
            });
        }

        match submit.decision {
            SourceApprovalDecision::Deny => {
                let strikes = self.record_denial(&pending.plugin_id, &pending.canonical_path);
                Ok(ApprovalResolution::Denied {
                    plugin_id: pending.plugin_id,
                    canonical_path: pending.canonical_path,
                    strikes,
                })
            }
            SourceApprovalDecision::AllowOnce | SourceApprovalDecision::AllowAlways => {
                // Re-verify symlink-free path AND exact pinned (dev, ino) BEFORE mounting!
                let current_identity = match verify_pinned_dir(&pending.canonical_path) {
                    Ok(id) => id,
                    Err(reason) => {
                        return Ok(ApprovalResolution::RejectedIdentityChanged {
                            plugin_id: pending.plugin_id,
                            canonical_path: pending.canonical_path,
                            reason,
                        });
                    }
                };
                if current_identity != pending.pinned_identity {
                    return Ok(ApprovalResolution::RejectedIdentityChanged {
                        plugin_id: pending.plugin_id,
                        canonical_path: pending.canonical_path,
                        reason: format!(
                            "directory identity changed during approval ({:?} -> {:?})",
                            pending.pinned_identity, current_identity
                        ),
                    });
                }

                // Re-verify deny-list in case environment/symlinks changed.
                if let Err(err) = self.check_deny_list(&pending.canonical_path) {
                    return Ok(ApprovalResolution::RejectedIdentityChanged {
                        plugin_id: pending.plugin_id,
                        canonical_path: pending.canonical_path,
                        reason: err.message(),
                    });
                }

                let persist = match submit.decision {
                    SourceApprovalDecision::AllowOnce => {
                        // CRITICAL: AllowOnce ALWAYS forces persist = false!
                        false
                    }
                    SourceApprovalDecision::AllowAlways => {
                        if pending.os_trusted {
                            let entry = PersistedDynamicRoot {
                                plugin_id: pending.plugin_id.clone(),
                                canonical_path: pending
                                    .canonical_path
                                    .to_string_lossy()
                                    .into_owned(),
                                dev: current_identity.dev,
                                ino: current_identity.ino,
                                permissions_digest: pending.permissions_digest.clone(),
                                recursive: pending.recursive,
                            };
                            self.approved_always.insert(
                                (pending.plugin_id.clone(), pending.canonical_path.clone()),
                                entry,
                            );
                            self.save_persisted();
                            pending.requested_persist
                        } else {
                            // Untrusted plugins cannot persist AllowAlways.
                            false
                        }
                    }
                    SourceApprovalDecision::Deny => unreachable!(),
                };

                Ok(ApprovalResolution::Approved {
                    plugin_id: pending.plugin_id,
                    canonical_path: pending.canonical_path,
                    label: pending.label,
                    recursive: pending.recursive,
                    watch: pending.watch,
                    persist,
                })
            }
        }
    }

    /// Expires all pending requests whose deadline has passed, incrementing
    /// denial strikes and returning the expired list so callers can fail the RPCs.
    pub fn expire_timeouts(&mut self, now: Instant) -> Vec<ExpiredApproval> {
        let expired_ids: Vec<String> = self
            .pending
            .iter()
            .filter(|&(_, p)| now >= p.expires_at)
            .map(|(id, _)| id.clone())
            .collect();
        let mut out = Vec::with_capacity(expired_ids.len());
        for id in expired_ids {
            if let Some(pending) = self.pending.remove(&id) {
                let strikes = self.record_denial(&pending.plugin_id, &pending.canonical_path);
                out.push(ExpiredApproval {
                    request_id: pending.request_id,
                    session_id: pending.session_id,
                    plugin_id: pending.plugin_id,
                    canonical_path: pending.canonical_path,
                    strikes,
                });
            }
        }
        out
    }

    /// Expires pending requests belonging to `session_id` whose deadline has passed.
    pub fn expire_timeouts_for_session(
        &mut self,
        session_id: &str,
        now: Instant,
    ) -> Vec<ExpiredApproval> {
        let expired_ids: Vec<String> = self
            .pending
            .iter()
            .filter(|&(_, p)| p.session_id == session_id && now >= p.expires_at)
            .map(|(id, _)| id.clone())
            .collect();
        let mut out = Vec::with_capacity(expired_ids.len());
        for id in expired_ids {
            if let Some(pending) = self.pending.remove(&id) {
                let strikes = self.record_denial(&pending.plugin_id, &pending.canonical_path);
                out.push(ExpiredApproval {
                    request_id: pending.request_id,
                    session_id: pending.session_id,
                    plugin_id: pending.plugin_id,
                    canonical_path: pending.canonical_path,
                    strikes,
                });
            }
        }
        out
    }

    /// Cancels a single pending approval (e.g. plugin cancelled RPC) without
    /// adding a user-denial strike.
    pub fn cancel_request(&mut self, request_id: &str) -> Option<PendingSourceApproval> {
        self.pending.remove(request_id)
    }

    /// Cancels all pending approvals belonging to `session_id` (e.g. on session close).
    pub fn cancel_session(&mut self, session_id: &str) -> Vec<PendingSourceApproval> {
        let ids: Vec<String> = self
            .pending
            .iter()
            .filter(|&(_, p)| p.session_id == session_id)
            .map(|(id, _)| id.clone())
            .collect();
        ids.into_iter()
            .filter_map(|id| self.pending.remove(&id))
            .collect()
    }

    /// Cancels all pending approvals belonging to `plugin_id` (e.g. plugin crash/reset).
    pub fn cancel_plugin(&mut self, plugin_id: &str) -> Vec<PendingSourceApproval> {
        let ids: Vec<String> = self
            .pending
            .iter()
            .filter(|&(_, p)| p.plugin_id == plugin_id)
            .map(|(id, _)| id.clone())
            .collect();
        ids.into_iter()
            .filter_map(|id| self.pending.remove(&id))
            .collect()
    }

    /// Cancels all pending approvals belonging to `plugin_id` in `session_id`.
    pub fn cancel_plugin_for_session(
        &mut self,
        session_id: &str,
        plugin_id: &str,
    ) -> Vec<PendingSourceApproval> {
        let ids: Vec<String> = self
            .pending
            .iter()
            .filter(|&(_, p)| p.session_id == session_id && p.plugin_id == plugin_id)
            .map(|(id, _)| id.clone())
            .collect();
        ids.into_iter()
            .filter_map(|id| self.pending.remove(&id))
            .collect()
    }

    /// Revokes persisted `AllowAlways` grants for `plugin_id` (on uninstall or digest change).
    pub fn invalidate_plugin_approvals(&mut self, plugin_id: &str) {
        let before = self.approved_always.len();
        self.approved_always.retain(|(pid, _), _| pid != plugin_id);
        if self.approved_always.len() != before {
            self.save_persisted();
        }
    }

    /// Returns all currently pending approvals for `session_id` (for stream resync).
    pub fn pending_for_session(&self, session_id: &str) -> Vec<&PendingSourceApproval> {
        self.pending
            .values()
            .filter(|p| p.session_id == session_id)
            .collect()
    }

    pub fn plugin_denials(&self, plugin_id: &str) -> u32 {
        self.denials_by_plugin.get(plugin_id).copied().unwrap_or(0)
    }

    pub fn path_denials(&self, plugin_id: &str, canonical_path: &Path) -> u32 {
        self.denials_by_plugin_path
            .get(&(plugin_id.to_owned(), canonical_path.to_path_buf()))
            .copied()
            .unwrap_or(0)
    }

    fn record_denial(&mut self, plugin_id: &str, canonical_path: &Path) -> u32 {
        let plugin_count = self
            .denials_by_plugin
            .entry(plugin_id.to_owned())
            .or_insert(0);
        *plugin_count = plugin_count.saturating_add(1);
        let path_count = self
            .denials_by_plugin_path
            .entry((plugin_id.to_owned(), canonical_path.to_path_buf()))
            .or_insert(0);
        *path_count = path_count.saturating_add(1);
        (*plugin_count).max(*path_count)
    }
}

fn verify_pinned_dir(canonical_path: &Path) -> Result<DirIdentity, String> {
    let meta = fs::symlink_metadata(canonical_path)
        .map_err(|err| format!("directory no longer accessible: {err}"))?;
    if meta.file_type().is_symlink() || !meta.is_dir() {
        return Err("directory was replaced with a symlink or non-directory".into());
    }
    dir_identity(canonical_path)
        .map_err(|err| format!("failed symlink-safe re-verification: {err}"))
}

fn validate_raw_path_syntax(raw: &str) -> Result<(), ApprovalError> {
    if raw.is_empty() {
        return Err(ApprovalError::InvalidPath(
            "source path must not be empty".into(),
        ));
    }
    if raw.contains('\0')
        || raw
            .chars()
            .any(|c| c.is_control() || is_bidi_formatting_char(c))
    {
        return Err(ApprovalError::InvalidPath(
            "source path contains NUL, control, or bidi formatting characters".into(),
        ));
    }
    // Reject Windows UNC (`\\server\share`), device (`\\.\...`, `\\?\...`), and `//host/share`.
    if raw.starts_with(r"\\") || raw.starts_with("//") {
        return Err(ApprovalError::InvalidPath(
            "UNC and device paths are forbidden".into(),
        ));
    }
    let path = Path::new(raw);
    if !path.is_absolute() {
        return Err(ApprovalError::InvalidPath(
            "source path must be absolute".into(),
        ));
    }
    for component in path.components() {
        if matches!(component, Component::ParentDir) {
            return Err(ApprovalError::InvalidPath(
                "parent traversal (`..`) is forbidden in source paths".into(),
            ));
        }
    }
    // Also reject literal `..` segments when Windows-style backslashes are supplied on Unix.
    if raw.split(['/', '\\']).any(|seg| seg == "..") {
        return Err(ApprovalError::InvalidPath(
            "parent traversal (`..`) is forbidden in source paths".into(),
        ));
    }
    Ok(())
}

fn is_denied_windows_path(raw: &str) -> bool {
    let norm = raw.replace('/', "\\").to_ascii_lowercase();
    // Strip a leading verbatim prefix `\\?\` ONLY when followed by an ASCII drive root `x:\`.
    // `\\?\UNC\...`, `\\?\Volume{...}`, `\\.\...`, and `\\server\share` remain denied below.
    let effective = if let Some(after_verbatim) = norm.strip_prefix(r"\\?\") {
        let bytes = after_verbatim.as_bytes();
        if bytes.len() >= 3
            && bytes[0].is_ascii_alphabetic()
            && bytes[1] == b':'
            && bytes[2] == b'\\'
        {
            after_verbatim
        } else {
            return true;
        }
    } else if norm.starts_with(r"\\") {
        return true;
    } else {
        norm.as_str()
    };

    // Strip leading drive letter like `c:` if present.
    let bytes = effective.as_bytes();
    let rest = if bytes.len() >= 2 && bytes[0].is_ascii_alphabetic() && bytes[1] == b':' {
        &effective[2..]
    } else {
        return false;
    };
    let rest = rest.trim_end_matches('\\');
    if rest.is_empty() {
        // Drive root `C:\`
        return true;
    }
    const WIN_DENIED: &[&str] = &[
        r"\windows",
        r"\program files",
        r"\program files (x86)",
        r"\programdata",
        r"\users",
    ];
    for prefix in WIN_DENIED {
        if rest == *prefix {
            return true;
        }
        // Under C:\Users itself we deny the bare C:\Users (handled above), whereas
        // system dirs deny the entire subtree.
        if *prefix != r"\users" && rest.starts_with(&format!("{prefix}\\")) {
            return true;
        }
    }
    false
}

fn build_denied_prefixes(home_dir: Option<&Path>) -> Vec<PathBuf> {
    let mut denied = Vec::new();
    let mut push_canon = |path: PathBuf| {
        if let Ok(canon) = path.canonicalize() {
            denied.push(canon);
        }
        denied.push(path);
    };

    #[cfg(unix)]
    {
        for dir in [
            "/etc",
            "/private/etc",
            "/proc",
            "/sys",
            "/dev",
            "/boot",
            "/root",
            "/usr",
            "/bin",
            "/sbin",
            "/lib",
            "/lib64",
            "/run",
            "/System",
            "/Library",
            "/Volumes",
        ] {
            push_canon(PathBuf::from(dir));
        }
        // Deny /var on Linux; on macOS, /var/folders backs std::env::temp_dir().
        if !cfg!(target_os = "macos") {
            push_canon(PathBuf::from("/var"));
        } else {
            for dir in [
                "/private/var/db",
                "/private/var/log",
                "/private/var/root",
                "/private/var/run",
            ] {
                push_canon(PathBuf::from(dir));
            }
        }
    }

    if let Some(home) = home_dir {
        for rel in [
            ".ssh",
            ".gnupg",
            ".aws",
            ".kube",
            ".config",
            ".local/share",
            ".local/state",
            "AppData",
            "Library",
        ] {
            push_canon(home.join(rel));
        }
    }

    denied.sort();
    denied.dedup();
    denied
}

#[cfg(test)]
mod tests {
    use super::*;

    fn viewport_req(pos: [f32; 3], fwd: [f32; 3], dwell_ms: u32) -> ViewportRequest {
        ViewportRequest {
            session_id: "s1".into(),
            stream_epoch: 1,
            coord_revision: 1,
            position_cube: pos,
            forward: fwd,
            speed: 0.0,
            active: true,
            auto_reactive: true,
            dwell_ms,
            ..Default::default()
        }
    }

    #[test]
    fn dwell_gate_computes_look_ahead_timing_dedup_and_rearming() {
        let mut gate =
            DwellGate::new(1, 1).with_timings(Duration::from_secs(30), Duration::from_millis(200));
        let mut config = ReactiveDwellConfig::default();
        config.apply_panel_state(&ReactivePanelState {
            dwell_armed: Some(true),
            dwell_ms: Some(1_000),
            dedup_radius_cube: Some(1.5),
            look_ahead_cubes: Some(3.0),
            ..Default::default()
        });
        gate.configure_plugin("plugin:live", config);

        let t0 = Instant::now();
        // Before dwell_ms elapses -> no dispatch.
        let req0 = viewport_req([1.0, 2.0, 3.0], [0.0, 0.0, -2.0], 0);
        assert!(gate.evaluate(t0, &req0, &[]).is_empty());

        // Host clock reaches 1000ms -> dispatches with normalized look-ahead (3.0 along -Z).
        let dispatches = gate.evaluate(t0 + Duration::from_millis(1_050), &req0, &[]);
        assert_eq!(dispatches.len(), 1);
        assert_eq!(dispatches[0].trigger, ViewportTrigger::Dwell);
        assert!((dispatches[0].target_cube[0] - 1.0).abs() < 1e-5);
        assert!((dispatches[0].target_cube[1] - 2.0).abs() < 1e-5);
        assert!((dispatches[0].target_cube[2] - 0.0).abs() < 1e-5);

        // Staying in the same spot or nudging within dedup_radius_cube -> deduplicated!
        let req_near = viewport_req([1.5, 2.0, 3.0], [0.0, 0.0, -1.0], 2_000);
        assert!(gate
            .evaluate(t0 + Duration::from_millis(2_500), &req_near, &[])
            .is_empty());

        // Moving past dedup_radius_cube -> re-arms and fires cleanly!
        let req_far = viewport_req([5.0, 2.0, 3.0], [0.0, 0.0, -1.0], 1_200);
        let far_dispatches = gate.evaluate(t0 + Duration::from_millis(4_000), &req_far, &[]);
        assert_eq!(far_dispatches.len(), 1);
        assert!((far_dispatches[0].target_cube[0] - 5.0).abs() < 1e-5);

        // Active/ready reactive point near target suppresses auto-dwell!
        let req_occupied = viewport_req([10.0, 0.0, 3.0], [0.0, 0.0, -1.0], 1_500);
        let occupied = [ReactiveOccupancyPoint {
            position_cube: [10.5, 0.0, 0.0], // 0.5 cubes from target [10, 0, 0] < 1.5
            slot: None,
        }];
        assert!(gate
            .evaluate(t0 + Duration::from_millis(6_000), &req_occupied, &occupied)
            .is_empty());

        // Manual trigger bypasses dwell_armed, spatial dedup, AND occupied points!
        gate.apply_panel_state(
            "plugin:live",
            &ReactivePanelState {
                dwell_armed: Some(false),
                ..Default::default()
            },
        );
        let mut req_manual = req_occupied.clone();
        req_manual.trigger = Some(ViewportTrigger::Manual);
        req_manual.dwell_ms = 0;
        let manual = gate.evaluate(t0 + Duration::from_millis(7_000), &req_manual, &occupied);
        assert_eq!(manual.len(), 1);
        assert_eq!(manual[0].trigger, ViewportTrigger::Manual);

        // Stale coord_revision is strictly fenced.
        let mut stale = req_manual.clone();
        stale.coord_revision = 99;
        assert!(gate
            .evaluate(t0 + Duration::from_millis(8_000), &stale, &[])
            .is_empty());
    }

    #[test]
    fn dwell_gate_has_no_per_session_cap_and_resets_on_coord_revision() {
        let mut gate =
            DwellGate::new(1, 1).with_timings(Duration::from_secs(30), Duration::from_millis(1));
        gate.configure_plugin(
            "plugin:live",
            ReactiveDwellConfig {
                dwell_armed: true,
                dwell_ms: 300,
                dedup_radius_cube: 0.5,
                look_ahead_cubes: 0.0,
                ..Default::default()
            },
        );
        let t0 = Instant::now();
        for idx in 0..500 {
            let req = viewport_req([idx as f32 * 2.0, 0.0, 0.0], [0.0, 0.0, -1.0], 500);
            let dispatches = gate.evaluate(t0 + Duration::from_millis(idx * 10), &req, &[]);
            assert_eq!(dispatches.len(), 1, "dispatch #{idx} must not be capped");
        }

        // Bumping coord_revision clears dedup history so old spot can fire immediately.
        gate.on_coord_revision_change(2);
        let mut req = viewport_req([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 500);
        req.coord_revision = 2;
        assert_eq!(
            gate.evaluate(t0 + Duration::from_secs(10), &req, &[]).len(),
            1
        );
    }

    fn test_caller<'a>(plugin_id: &'a str, os_trusted: bool) -> ApprovalCaller<'a> {
        ApprovalCaller {
            session_id: "sess-1",
            stream_epoch: 1,
            plugin_id,
            plugin_label: "Live Generator",
            os_trusted,
            permissions_digest: "digest-v1",
            has_manage_local_sources_perm: true,
        }
    }

    fn ensure_params(path: &Path, persist: bool) -> EnsureLocalSourceParams {
        EnsureLocalSourceParams {
            session_id: "sess-1".into(),
            path: path.to_string_lossy().into_owned(),
            label: Some("Outputs".into()),
            recursive: true,
            watch: true,
            persist,
        }
    }

    #[test]
    fn source_approval_denylist_rejects_sensitive_system_home_state_and_unc_paths() {
        let scratch = tempfile::tempdir().unwrap();
        let fake_home = scratch.path().join("home").join("alice");
        let ssh_dir = fake_home.join(".ssh");
        let config_dir = fake_home.join(".config").join("app");
        let state_dir = scratch.path().join("host_state");
        let allowed_out = fake_home.join("outputs");
        fs::create_dir_all(&ssh_dir).unwrap();
        fs::create_dir_all(&config_dir).unwrap();
        fs::create_dir_all(&state_dir).unwrap();
        fs::create_dir_all(&allowed_out).unwrap();

        let mgr = SourceApprovalManager::new(state_dir.clone(), Some(fake_home.clone()));

        // Forbidden paths: /, /etc, /home, $HOME, parent of $HOME, .ssh, .config, state_dir, ancestor of state_dir, UNC, device, traversal.
        for bad in [
            "/",
            "/etc",
            "/home",
            r"\\server\share\out",
            r"\\.\PhysicalDrive0",
            r"\\?\C:\Windows",
            "//server/share",
            "relative/path",
            "/tmp/../etc",
        ] {
            assert!(
                mgr.validate_path(bad).is_err(),
                "expected deny-list rejection for `{bad}`"
            );
        }
        assert!(mgr.validate_path(fake_home.to_str().unwrap()).is_err());
        assert!(mgr
            .validate_path(fake_home.parent().unwrap().to_str().unwrap())
            .is_err());
        assert!(mgr.validate_path(ssh_dir.to_str().unwrap()).is_err());
        assert!(mgr.validate_path(config_dir.to_str().unwrap()).is_err());
        assert!(mgr.validate_path(state_dir.to_str().unwrap()).is_err());
        assert!(mgr.validate_path(scratch.path().to_str().unwrap()).is_err());
        assert!(is_denied_windows_path(r"C:\Windows\System32"));
        assert!(is_denied_windows_path(r"c:\program files\app"));
        assert!(is_denied_windows_path(r"C:\Users"));
        assert!(is_denied_windows_path(r"C:\"));
        assert!(!is_denied_windows_path(r"C:\Users\alice\outputs"));

        // Legitimate output folder under $HOME passes validation!
        assert!(mgr.validate_path(allowed_out.to_str().unwrap()).is_ok());
    }

    #[cfg(unix)]
    #[test]
    fn source_approval_detects_dev_ino_swap_across_async_prompt() {
        use std::os::unix::fs::symlink;

        let scratch = tempfile::tempdir().unwrap();
        let state_dir = scratch.path().join("state");
        let fake_home = scratch.path().join("home").join("alice");
        let target = fake_home.join("gen_out");
        let secret = fake_home.join("private_dir");
        fs::create_dir_all(&state_dir).unwrap();
        fs::create_dir_all(&target).unwrap();
        fs::create_dir_all(&secret).unwrap();

        let mut mgr = SourceApprovalManager::new(state_dir, Some(fake_home));
        let caller = test_caller("plugin:gen", true);
        let now = Instant::now();
        let ApprovalCheck::NeedsPrompt(prompt) = mgr
            .request_approval(now, &caller, &ensure_params(&target, true), &[])
            .unwrap()
        else {
            panic!("expected NeedsPrompt");
        };

        // Attacker swaps target -> symlink(secret) while modal is open!
        fs::remove_dir(&target).unwrap();
        symlink(&secret, &target).unwrap();

        let resolution = mgr
            .resolve_approval(
                now + Duration::from_secs(1),
                &SourceApprovalSubmit {
                    session_id: "sess-1".into(),
                    request_id: prompt.request_id,
                    decision: SourceApprovalDecision::AllowOnce,
                },
            )
            .unwrap();
        assert!(matches!(
            resolution,
            ApprovalResolution::RejectedIdentityChanged { .. }
        ));

        // Also detect same-name replacement with a fresh directory (different inode)!
        fs::remove_file(&target).unwrap();
        fs::create_dir_all(&target).unwrap();
        let ApprovalCheck::NeedsPrompt(prompt2) = mgr
            .request_approval(
                now + Duration::from_secs(2),
                &caller,
                &ensure_params(&target, true),
                &[],
            )
            .unwrap()
        else {
            panic!("expected NeedsPrompt");
        };
        let moved = scratch.path().join("old_target");
        fs::rename(&target, &moved).unwrap();
        fs::create_dir_all(&target).unwrap(); // brand new inode!

        let resolution2 = mgr
            .resolve_approval(
                now + Duration::from_secs(3),
                &SourceApprovalSubmit {
                    session_id: "sess-1".into(),
                    request_id: prompt2.request_id,
                    decision: SourceApprovalDecision::AllowOnce,
                },
            )
            .unwrap();
        assert!(matches!(
            resolution2,
            ApprovalResolution::RejectedIdentityChanged { .. }
        ));
    }

    #[test]
    fn allow_once_forces_persist_false_and_three_strikes_auto_deny() {
        let scratch = tempfile::tempdir().unwrap();
        let state_dir = scratch.path().join("state");
        let fake_home = scratch.path().join("home").join("alice");
        let out_dir = fake_home.join("outputs");
        fs::create_dir_all(&state_dir).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        let mut mgr = SourceApprovalManager::new(state_dir, Some(fake_home))
            .with_timeout(Duration::from_secs(10));
        let caller = test_caller("plugin:gen", true);
        let now = Instant::now();

        // AllowOnce MUST force persist = false even when plugin requested persist = true.
        let ApprovalCheck::NeedsPrompt(prompt) = mgr
            .request_approval(now, &caller, &ensure_params(&out_dir, true), &[])
            .unwrap()
        else {
            panic!("expected NeedsPrompt");
        };
        let resolved = mgr
            .resolve_approval(
                now + Duration::from_secs(1),
                &SourceApprovalSubmit {
                    session_id: "sess-1".into(),
                    request_id: prompt.request_id,
                    decision: SourceApprovalDecision::AllowOnce,
                },
            )
            .unwrap();
        assert!(matches!(
            resolved,
            ApprovalResolution::Approved { persist: false, .. }
        ));

        // 3 denials trigger auto-deny circuit breaker for that plugin.
        for strike in 1..=3 {
            let ApprovalCheck::NeedsPrompt(p) = mgr
                .request_approval(
                    now + Duration::from_secs(strike as u64 * 2),
                    &caller,
                    &ensure_params(&out_dir, true),
                    &[],
                )
                .unwrap()
            else {
                panic!("expected NeedsPrompt for strike {strike}");
            };
            let res = mgr
                .resolve_approval(
                    now + Duration::from_secs(strike as u64 * 2 + 1),
                    &SourceApprovalSubmit {
                        session_id: "sess-1".into(),
                        request_id: p.request_id,
                        decision: SourceApprovalDecision::Deny,
                    },
                )
                .unwrap();
            assert!(matches!(res, ApprovalResolution::Denied { strikes, .. } if strikes == strike));
        }

        // 4th attempt is immediately auto-denied without creating a modal.
        let err = mgr
            .request_approval(
                now + Duration::from_secs(20),
                &caller,
                &ensure_params(&out_dir, true),
                &[],
            )
            .unwrap_err();
        assert!(matches!(err, ApprovalError::AutoDenied { strikes: 3, .. }));
        assert_eq!(err.rpc_code(), RpcError::PERMISSION_DENIED);

        // Other plugins remain unaffected, and timeout/cancel behave cleanly.
        let other = test_caller("plugin:other", true);
        let ApprovalCheck::NeedsPrompt(p_cancel) = mgr
            .request_approval(
                now + Duration::from_secs(21),
                &other,
                &ensure_params(&out_dir, false),
                &[],
            )
            .unwrap()
        else {
            panic!("expected NeedsPrompt");
        };
        assert!(mgr.cancel_request(&p_cancel.request_id).is_some());
        assert_eq!(mgr.plugin_denials("plugin:other"), 0);

        let ApprovalCheck::NeedsPrompt(p_expire) = mgr
            .request_approval(
                now + Duration::from_secs(22),
                &other,
                &ensure_params(&out_dir, false),
                &[],
            )
            .unwrap()
        else {
            panic!("expected NeedsPrompt");
        };
        let expired = mgr.expire_timeouts(now + Duration::from_secs(40));
        assert_eq!(expired.len(), 1);
        assert_eq!(expired[0].request_id, p_expire.request_id);
        assert_eq!(mgr.plugin_denials("plugin:other"), 1);
    }

    #[test]
    fn windows_verbatim_drive_paths_allowed_while_system_and_unc_verbatim_denied() {
        assert!(!is_denied_windows_path(r"\\?\C:\Users\alice\outputs"));
        assert!(!is_denied_windows_path(r"\\?\d:\media\gen"));
        assert!(is_denied_windows_path(r"\\?\C:\Windows\System32"));
        assert!(is_denied_windows_path(r"\\?\C:\"));
        assert!(is_denied_windows_path(r"\\?\C:\Users"));
        assert!(is_denied_windows_path(r"\\?\C:"));
        assert!(is_denied_windows_path(r"\\?\UNC\server\share"));
        assert!(is_denied_windows_path(
            r"\\?\Volume{01234567-89ab-cdef-0123-456789abcdef}\out"
        ));
        assert!(is_denied_windows_path(r"\\.\PhysicalDrive0"));
        assert!(is_denied_windows_path(r"\\server\share\out"));
    }

    #[test]
    fn dwell_gate_should_deliver_after_unproject_enforces_fencing_and_capabilities() {
        let mut gate = DwellGate::new(5, 9);
        gate.configure_plugin(
            "plugin:live",
            ReactiveDwellConfig {
                supports_dwell: true,
                supports_manual: true,
                dwell_armed: true,
                trigger_on_occupied: false,
                dwell_ms: 1,                 // clamped to MIN_DWELL_MS
                dedup_radius_cube: f32::NAN, // clamped to default
                look_ahead_cubes: 9_999.0,   // clamped to MAX_LOOK_AHEAD_CUBES
                unproject_k: 999,            // clamped to MAX_UNPROJECT_K
                ..Default::default()
            },
        );
        let cfg = gate.plugin_config("plugin:live").unwrap();
        assert_eq!(cfg.dwell_ms, MIN_DWELL_MS);
        assert!(
            cfg.dedup_radius_cube.is_finite() && cfg.dedup_radius_cube >= MIN_DEDUP_RADIUS_CUBE
        );
        assert_eq!(cfg.look_ahead_cubes, MAX_LOOK_AHEAD_CUBES);
        assert_eq!(cfg.unproject_k, MAX_UNPROJECT_K);
        // Overflow guard in compute_target_cube falls back to position_cube.
        let extreme = [f32::MAX, 0.0, 0.0];
        assert_eq!(compute_target_cube(extreme, [1.0, 0.0, 0.0], 10.0), extreme);

        let mut unproj = LayoutUnprojectResult {
            frame_id: "f1".into(),
            coord_revision: 5,
            layout_id: "dimensions".into(),
            dimensions: None,
            embedding: None,
            neighbors: Vec::new(),
            suggested_group: None,
            coordinate_labels: [None, None, None],
            in_bounds: true,
            cell_occupied: false,
            cell_item_count: 0,
        };

        assert!(gate.should_deliver_after_unproject(
            "plugin:live",
            ViewportTrigger::Dwell,
            9,
            &unproj
        ));
        assert!(gate.should_deliver_after_unproject(
            "plugin:live",
            ViewportTrigger::Manual,
            9,
            &unproj
        ));
        // Wrong coord_revision or stream_epoch fenced.
        unproj.coord_revision = 4;
        assert!(!gate.should_deliver_after_unproject(
            "plugin:live",
            ViewportTrigger::Manual,
            9,
            &unproj
        ));
        unproj.coord_revision = 5;
        assert!(!gate.should_deliver_after_unproject(
            "plugin:live",
            ViewportTrigger::Dwell,
            8,
            &unproj
        ));
        // Occupied cell blocks Dwell unless trigger_on_occupied, but Manual still passes.
        unproj.cell_occupied = true;
        assert!(!gate.should_deliver_after_unproject(
            "plugin:live",
            ViewportTrigger::Dwell,
            9,
            &unproj
        ));
        assert!(gate.should_deliver_after_unproject(
            "plugin:live",
            ViewportTrigger::Manual,
            9,
            &unproj
        ));
        // Disarmed plugin blocks Dwell.
        unproj.cell_occupied = false;
        gate.apply_panel_state(
            "plugin:live",
            &ReactivePanelState {
                dwell_armed: Some(false),
                ..Default::default()
            },
        );
        assert!(!gate.should_deliver_after_unproject(
            "plugin:live",
            ViewportTrigger::Dwell,
            9,
            &unproj
        ));
        // Disabled manual capability blocks Manual.
        gate.configure_plugin(
            "plugin:dwell_only",
            ReactiveDwellConfig {
                supports_dwell: true,
                supports_manual: false,
                dwell_armed: true,
                ..Default::default()
            },
        );
        assert!(!gate.should_deliver_after_unproject(
            "plugin:dwell_only",
            ViewportTrigger::Manual,
            9,
            &unproj
        ));
        // Removed plugin always returns false.
        gate.remove_plugin("plugin:live");
        assert!(!gate.should_deliver_after_unproject(
            "plugin:live",
            ViewportTrigger::Manual,
            9,
            &unproj
        ));
    }

    #[test]
    fn source_approval_blocks_ancestor_bypass_bidi_spoofing_and_recursive_escalation() {
        let scratch = tempfile::tempdir().unwrap();
        let state_dir = scratch.path().join("state");
        let fake_home = scratch.path().join("home").join("alice");
        let local_parent = fake_home.join(".local");
        let local_share = local_parent.join("share");
        let out_dir = fake_home.join("outputs");
        fs::create_dir_all(&state_dir).unwrap();
        fs::create_dir_all(&local_share).unwrap();
        fs::create_dir_all(&out_dir).unwrap();

        let mut mgr = SourceApprovalManager::new(state_dir.clone(), Some(fake_home.clone()));

        // Ancestor of denied `$HOME/.local/share` (`$HOME/.local`) MUST be rejected!
        assert!(mgr.validate_path(local_parent.to_str().unwrap()).is_err());

        // Bidi spoofing characters (including U+202E, U+2066, U+061C) rejected in paths and stripped in labels.
        assert_eq!(
            sanitize_plugin_label("Gen\u{202E}Plugin\u{2066}\u{061C}\x07"),
            "GenPlugin"
        );
        let bidi_path = fake_home.join("out\u{202E}put");
        let _ = fs::create_dir_all(&bidi_path);
        assert!(mgr.validate_path(bidi_path.to_str().unwrap()).is_err());
        assert!(mgr
            .validate_path(&format!("{}/out\u{061C}put", fake_home.display()))
            .is_err());

        // AllowAlways granted for non-recursive MUST NOT pre-approve a recursive escalation!
        let caller = test_caller("plugin:gen", true);
        let now = Instant::now();
        let mut non_recursive = ensure_params(&out_dir, true);
        non_recursive.recursive = false;
        let ApprovalCheck::NeedsPrompt(prompt) = mgr
            .request_approval(now, &caller, &non_recursive, &[])
            .unwrap()
        else {
            panic!("expected NeedsPrompt");
        };
        let resolved = mgr
            .resolve_approval(
                now + Duration::from_secs(1),
                &SourceApprovalSubmit {
                    session_id: "sess-1".into(),
                    request_id: prompt.request_id,
                    decision: SourceApprovalDecision::AllowAlways,
                },
            )
            .unwrap();
        assert!(matches!(
            resolved,
            ApprovalResolution::Approved {
                recursive: false,
                persist: true,
                ..
            }
        ));

        // Reload from atomic persisted JSON and verify non-recursive hits PreApproved,
        // while recursive=true requires a fresh NeedsPrompt!
        let mut reloaded = SourceApprovalManager::new(state_dir, Some(fake_home));
        reloaded.load_persisted();
        assert!(matches!(
            reloaded
                .request_approval(now + Duration::from_secs(2), &caller, &non_recursive, &[])
                .unwrap(),
            ApprovalCheck::PreApproved {
                recursive: false,
                ..
            }
        ));
        let recursive_req = ensure_params(&out_dir, true);
        assert!(matches!(
            reloaded
                .request_approval(now + Duration::from_secs(3), &caller, &recursive_req, &[])
                .unwrap(),
            ApprovalCheck::NeedsPrompt(_)
        ));
    }
}
