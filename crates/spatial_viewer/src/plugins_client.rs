//! Runs the plugins screen's requests against the host.
//!
//! Every call goes out on a thread of its own and its answer is read on a
//! later frame, so a slow or stuck host never stalls the window. One request
//! runs at a time, in the order the screen queued them; a log refresh runs
//! alongside nothing else but never makes the screen wait on it.

use std::{
    collections::{BTreeMap, HashMap, HashSet, VecDeque},
    time::{Duration, Instant},
};

use bevy::{
    prelude::*,
    winit::{EventLoopProxyWrapper, WinitUserEvent},
};
use crossbeam_channel::{unbounded, Receiver, TryRecvError};
use spatial_api::{
    ControlValue, ControlValues, PluginInstallEvent, PluginInstallRequest, PluginPreviewOp,
    PluginPreviewRequest, PluginPreviewResponse, PluginResolveRequest, PluginResolveResponse,
    PluginsListResponse, SourceApprovalSubmit, SpatialApiClient, ViewerModuleDescriptor,
    ViewerModuleLoadError, ViewerModulesListResponse, MAX_VIEWER_ARTIFACT_BYTES,
};
use spatial_viewer_ui::{PluginsPanel, PluginsRequest, SourcesForm};

/// Interval between conditional `GET /viewer-plugins` ETag polls while connected.
pub(crate) const VIEWER_MODULE_POLL_INTERVAL: Duration = Duration::from_secs(5);
/// Maximum total bytes held in the in-memory verified viewer-artifact cache.
pub(crate) const VIEWER_ARTIFACT_CACHE_MAX_BYTES: usize = 64 * 1024 * 1024;
/// Upper bound on concurrent background `.wasm` artifact downloads.
const MAX_CONCURRENT_ARTIFACT_FETCHES: usize = 4;

use crate::{
    arrangement_store::ArrangementStore, item_actions::ItemActions,
    session_stream::SessionStreamTask, ExplorerScene,
};

/// What a finished request brings back.
enum Outcome {
    List(Result<PluginsListResponse, String>),
    Preview {
        plugin_id: String,
        op: PluginPreviewOp,
        result: Result<PluginPreviewResponse, String>,
    },
    PlanPreview {
        plan_id: String,
        result: Result<PluginPreviewResponse, String>,
    },
    RollbackPreview(Result<PluginPreviewResponse, String>),
    Resolved(Result<PluginResolveResponse, String>),
    /// One event of a streamed install.
    Install(PluginInstallEvent),
    /// The install stream ended, with how.
    InstallEnded(Result<(), String>),
    Changed {
        message: String,
        result: Result<PluginsListResponse, String>,
    },
    Configured {
        plugin_id: String,
        result: Result<PluginsListResponse, String>,
    },
    Logs {
        plugin_id: String,
        result: Result<Vec<String>, String>,
    },
}

struct InFlight {
    outcome: Receiver<Outcome>,
    /// A log refresh, which the screen does not wait on.
    quiet: bool,
}

/// Thin client helper for viewer-side plugin endpoints, verified `.wasm`
/// artifact downloads, scoped HTTP proxy calls, and dynamic-source approvals.
#[derive(Clone, Debug)]
pub(crate) struct PluginsClient {
    api: SpatialApiClient,
}

#[allow(dead_code)]
impl PluginsClient {
    pub(crate) fn new(api: SpatialApiClient) -> Self {
        Self { api }
    }

    pub(crate) fn api(&self) -> &SpatialApiClient {
        &self.api
    }

    /// Polls `GET /viewer-plugins` with optional `If-None-Match` revision ETag.
    /// Returns `Ok(None)` when the host answers `304 Not Modified`.
    pub(crate) fn list_viewer_modules(
        &self,
        if_none_match: Option<u64>,
    ) -> Result<Option<ViewerModulesListResponse>, String> {
        self.api.list_viewer_modules(if_none_match)
    }

    /// Downloads `GET /viewer-plugins/artifacts/<sha256>`, enforces the 16 MiB
    /// byte ceiling, and verifies the payload's SHA-256 digest before returning
    /// the bytes to the sandbox worker.
    pub(crate) fn fetch_viewer_artifact(&self, expected_sha256: &str) -> Result<Vec<u8>, String> {
        if !is_valid_sha256_hex(expected_sha256) {
            return Err(format!(
                "invalid viewer artifact sha256 digest: {expected_sha256:?}"
            ));
        }
        let bytes = self
            .api
            .fetch_viewer_artifact(expected_sha256, MAX_VIEWER_ARTIFACT_BYTES)?;
        if bytes.is_empty() {
            return Err("viewer artifact response was empty".to_owned());
        }
        if bytes.len() > MAX_VIEWER_ARTIFACT_BYTES {
            return Err(format!(
                "viewer artifact size {} exceeds {} byte limit",
                bytes.len(),
                MAX_VIEWER_ARTIFACT_BYTES
            ));
        }
        let actual_sha256 = sha256_hex(&bytes);
        if actual_sha256 != expected_sha256 {
            return Err(format!(
                "viewer artifact SHA-256 mismatch: expected {expected_sha256}, got {actual_sha256}"
            ));
        }
        Ok(bytes)
    }

    /// Calls `GET`/`POST /viewer-plugins/proxy/<plugin_alias><path>` through
    /// the host's allowlisted backend HTTP proxy.
    pub(crate) fn viewer_plugin_http_proxy(
        &self,
        plugin_alias: &str,
        method: &str,
        path: &str,
        body: Option<&serde_json::Value>,
        max_response_bytes: usize,
    ) -> Result<(u16, String), String> {
        self.api
            .viewer_plugin_http_proxy(plugin_alias, method, path, body, max_response_bytes)
    }

    /// Runs [`Self::viewer_plugin_http_proxy`] on a background thread and wakes
    /// the viewer event loop when the response arrives.
    pub(crate) fn spawn_viewer_plugin_http_proxy(
        &self,
        plugin_alias: String,
        method: String,
        path: String,
        body: Option<serde_json::Value>,
        max_response_bytes: usize,
        proxy: Option<&EventLoopProxyWrapper>,
    ) -> Receiver<Result<(u16, String), String>> {
        let client = self.clone();
        let wake = proxy.map(|proxy| (**proxy).clone());
        let (send, recv) = unbounded();
        std::thread::spawn(move || {
            let result = client.viewer_plugin_http_proxy(
                &plugin_alias,
                &method,
                &path,
                body.as_ref(),
                max_response_bytes,
            );
            let _ = send.send(result);
            if let Some(wake) = wake {
                let _ = wake.send_event(WinitUserEvent::WakeUp);
            }
        });
        recv
    }

    /// Submits a dynamic local source approval decision to `POST /sources/approval`.
    pub(crate) fn submit_source_approval(
        &self,
        request: &SourceApprovalSubmit,
    ) -> Result<(), String> {
        self.api.submit_source_approval(request)
    }

    /// Runs [`Self::submit_source_approval`] on a background thread and wakes
    /// the viewer event loop when complete.
    pub(crate) fn spawn_submit_source_approval(
        &self,
        request: SourceApprovalSubmit,
        proxy: Option<&EventLoopProxyWrapper>,
    ) -> Receiver<Result<(), String>> {
        let client = self.clone();
        let wake = proxy.map(|proxy| (**proxy).clone());
        let (send, recv) = unbounded();
        std::thread::spawn(move || {
            let result = client.submit_source_approval(&request);
            let _ = send.send(result);
            if let Some(wake) = wake {
                let _ = wake.send_event(WinitUserEvent::WakeUp);
            }
        });
        recv
    }
}

struct InFlightViewerList {
    generation: u64,
    receiver: Receiver<Result<Option<ViewerModulesListResponse>, String>>,
}

struct InFlightArtifact {
    generation: u64,
    receiver: Receiver<Result<Vec<u8>, String>>,
}

#[derive(Default)]
struct ViewerModulesState {
    supported: bool,
    generation: u64,
    cached_rev: Option<u64>,
    last_poll: Option<Instant>,
    force_poll: bool,
    in_flight_list: Option<InFlightViewerList>,
    descriptors: Vec<ViewerModuleDescriptor>,
    host_errors: Vec<ViewerModuleLoadError>,
    last_poll_error: Option<String>,
    /// Tracks `(sha256, config_rev)` already emitted into `ready_artifacts`
    /// per `qualified_id`.
    delivered_versions: HashMap<String, (String, u64)>,
    /// Verified content-addressed `.wasm` bytes cached by lowercase SHA-256.
    artifact_cache: HashMap<String, Vec<u8>>,
    artifact_cache_order: VecDeque<String>,
    artifact_cache_bytes: usize,
    in_flight_artifacts: HashMap<String, InFlightArtifact>,
    failed_artifacts: HashMap<String, String>,
    /// Deduplicated by `qualified_id` so repeated reloads never queue duplicate
    /// multi-megabyte `.wasm` buffers before the consumer drains them.
    ready_artifacts: BTreeMap<String, (ViewerModuleDescriptor, Vec<u8>)>,
}

impl ViewerModulesState {
    fn reset(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.cached_rev = None;
        self.last_poll = None;
        self.force_poll = false;
        self.in_flight_list = None;
        self.descriptors.clear();
        self.host_errors.clear();
        self.last_poll_error = None;
        self.delivered_versions.clear();
        self.in_flight_artifacts.clear();
        self.failed_artifacts.clear();
        self.ready_artifacts.clear();
    }

    fn invalidate(&mut self) {
        self.generation = self.generation.wrapping_add(1);
        self.cached_rev = None;
        self.force_poll = true;
        self.in_flight_list = None;
        self.in_flight_artifacts.clear();
        self.failed_artifacts.clear();
    }

    fn request_reload(&mut self, plugin_id: &str, module_id: &str) {
        let mut removed_sha256s = Vec::new();
        for descriptor in &self.descriptors {
            if descriptor.plugin_id == plugin_id && descriptor.module_id == module_id {
                self.delivered_versions.remove(&descriptor.qualified_id);
                removed_sha256s.push(descriptor.sha256.clone());
            }
        }
        // Also clear by qualified_id convention `<plugin_id>/<module_id>` in
        // case the reload was requested before the list arrived.
        let fallback_key = format!("{plugin_id}/{module_id}");
        self.delivered_versions.remove(&fallback_key);
        for sha256 in removed_sha256s {
            self.failed_artifacts.remove(&sha256);
        }
        self.force_poll = true;
    }

    fn poll(&mut self, client: &PluginsClient, proxy: Option<&EventLoopProxyWrapper>) {
        self.drain_list_result();
        self.drain_artifact_results();
        self.schedule_missing_artifacts(client, proxy);

        let due = self.force_poll
            || self
                .last_poll
                .is_none_or(|last| last.elapsed() >= VIEWER_MODULE_POLL_INTERVAL);
        if due && self.in_flight_list.is_none() {
            self.force_poll = false;
            let generation = self.generation;
            let if_none_match = self.cached_rev;
            let client = client.clone();
            let wake = proxy.map(|proxy| (**proxy).clone());
            let (send, receiver) = unbounded();
            std::thread::spawn(move || {
                let result = client.list_viewer_modules(if_none_match);
                let _ = send.send(result);
                if let Some(wake) = wake {
                    let _ = wake.send_event(WinitUserEvent::WakeUp);
                }
            });
            self.in_flight_list = Some(InFlightViewerList {
                generation,
                receiver,
            });
        }
    }

    fn drain_list_result(&mut self) {
        let Some(flight) = &self.in_flight_list else {
            return;
        };
        let outcome = match flight.receiver.try_recv() {
            Ok(result) => Some(result),
            Err(TryRecvError::Empty) => None,
            Err(TryRecvError::Disconnected) => {
                Some(Err("viewer plugin poll worker disconnected".to_owned()))
            }
        };
        let Some(result) = outcome else {
            return;
        };
        let generation = flight.generation;
        self.in_flight_list = None;
        if generation != self.generation {
            return;
        }
        self.last_poll = Some(Instant::now());
        match result {
            Ok(Some(response)) => {
                self.cached_rev = Some(response.rev);
                self.last_poll_error = None;
                self.descriptors = response.modules;
                self.host_errors = response.errors;
                self.failed_artifacts.clear();

                let live_ids: HashSet<&str> = self
                    .descriptors
                    .iter()
                    .map(|descriptor| descriptor.qualified_id.as_str())
                    .collect();
                self.delivered_versions
                    .retain(|qualified_id, _| live_ids.contains(qualified_id.as_str()));
                self.ready_artifacts
                    .retain(|qualified_id, _| live_ids.contains(qualified_id.as_str()));
                self.emit_cached_deliveries();
            }
            Ok(None) => {
                // 304 Not Modified: keep current descriptors, and re-emit any
                // cached modules whose delivery state was cleared by a manual reload.
                self.last_poll_error = None;
                self.emit_cached_deliveries();
            }
            Err(error) => {
                self.last_poll_error = Some(error);
            }
        }
    }

    fn drain_artifact_results(&mut self) {
        let mut completed = Vec::new();
        for (sha256, flight) in &self.in_flight_artifacts {
            match flight.receiver.try_recv() {
                Ok(result) => completed.push((sha256.clone(), flight.generation, result)),
                Err(TryRecvError::Empty) => {}
                Err(TryRecvError::Disconnected) => completed.push((
                    sha256.clone(),
                    flight.generation,
                    Err("viewer artifact download worker disconnected".to_owned()),
                )),
            }
        }
        for (sha256, generation, result) in completed {
            self.in_flight_artifacts.remove(&sha256);
            if generation != self.generation {
                continue;
            }
            match result {
                Ok(bytes) => {
                    self.failed_artifacts.remove(&sha256);
                    self.cache_artifact(sha256.clone(), bytes.clone());
                    self.emit_for_sha256(&sha256, &bytes);
                }
                Err(error) => {
                    self.failed_artifacts.insert(sha256, error);
                }
            }
        }
    }

    fn schedule_missing_artifacts(
        &mut self,
        client: &PluginsClient,
        proxy: Option<&EventLoopProxyWrapper>,
    ) {
        let needed: Vec<(String, u64)> = self
            .descriptors
            .iter()
            .filter(|descriptor| self.needs_delivery(descriptor))
            .map(|descriptor| (descriptor.sha256.clone(), descriptor.byte_len))
            .collect();

        for (sha256, declared_len) in needed {
            if self.artifact_cache.contains_key(&sha256)
                || self.in_flight_artifacts.contains_key(&sha256)
                || self.failed_artifacts.contains_key(&sha256)
            {
                continue;
            }
            if !is_valid_sha256_hex(&sha256) {
                self.failed_artifacts.insert(
                    sha256.clone(),
                    format!("invalid viewer artifact sha256 digest: {sha256:?}"),
                );
                continue;
            }
            if declared_len > MAX_VIEWER_ARTIFACT_BYTES as u64 {
                self.failed_artifacts.insert(
                    sha256,
                    format!(
                        "viewer artifact declared size {declared_len} exceeds {} byte limit",
                        MAX_VIEWER_ARTIFACT_BYTES
                    ),
                );
                continue;
            }
            if self.in_flight_artifacts.len() >= MAX_CONCURRENT_ARTIFACT_FETCHES {
                break;
            }
            let generation = self.generation;
            let client = client.clone();
            let digest = sha256.clone();
            let wake = proxy.map(|proxy| (**proxy).clone());
            let (send, receiver) = unbounded();
            std::thread::spawn(move || {
                let result = client.fetch_viewer_artifact(&digest);
                let _ = send.send(result);
                if let Some(wake) = wake {
                    let _ = wake.send_event(WinitUserEvent::WakeUp);
                }
            });
            self.in_flight_artifacts.insert(
                sha256,
                InFlightArtifact {
                    generation,
                    receiver,
                },
            );
        }
    }

    fn needs_delivery(&self, descriptor: &ViewerModuleDescriptor) -> bool {
        self.delivered_versions
            .get(&descriptor.qualified_id)
            .is_none_or(|(sha, config_rev)| {
                *sha != descriptor.sha256 || *config_rev != descriptor.config_rev
            })
    }

    fn emit_cached_deliveries(&mut self) {
        let mut ready = Vec::new();
        for descriptor in &self.descriptors {
            if !self.needs_delivery(descriptor) {
                continue;
            }
            if let Some(bytes) = self.artifact_cache.get(&descriptor.sha256) {
                ready.push((descriptor.clone(), bytes.clone()));
            }
        }
        for (descriptor, bytes) in ready {
            self.delivered_versions.insert(
                descriptor.qualified_id.clone(),
                (descriptor.sha256.clone(), descriptor.config_rev),
            );
            self.ready_artifacts
                .insert(descriptor.qualified_id.clone(), (descriptor, bytes));
        }
    }

    fn emit_for_sha256(&mut self, sha256: &str, bytes: &[u8]) {
        let matching: Vec<ViewerModuleDescriptor> = self
            .descriptors
            .iter()
            .filter(|descriptor| descriptor.sha256 == sha256 && self.needs_delivery(descriptor))
            .cloned()
            .collect();
        for descriptor in matching {
            self.delivered_versions.insert(
                descriptor.qualified_id.clone(),
                (descriptor.sha256.clone(), descriptor.config_rev),
            );
            self.ready_artifacts.insert(
                descriptor.qualified_id.clone(),
                (descriptor, bytes.to_vec()),
            );
        }
    }

    fn cache_artifact(&mut self, sha256: String, bytes: Vec<u8>) {
        if self.artifact_cache.contains_key(&sha256) {
            return;
        }
        let incoming_len = bytes.len();
        if incoming_len > VIEWER_ARTIFACT_CACHE_MAX_BYTES {
            return;
        }
        let active_digests: HashSet<String> = self
            .descriptors
            .iter()
            .map(|descriptor| descriptor.sha256.clone())
            .collect();
        // First evict oldest digests no longer referenced by active descriptors.
        let mut scan = self.artifact_cache_order.len();
        while self.artifact_cache_bytes.saturating_add(incoming_len)
            > VIEWER_ARTIFACT_CACHE_MAX_BYTES
            && scan > 0
        {
            scan -= 1;
            let Some(oldest) = self.artifact_cache_order.pop_front() else {
                break;
            };
            if active_digests.contains(&oldest) {
                self.artifact_cache_order.push_back(oldest);
            } else if let Some(removed) = self.artifact_cache.remove(&oldest) {
                self.artifact_cache_bytes = self.artifact_cache_bytes.saturating_sub(removed.len());
            }
        }
        // If still over budget, evict oldest entries unconditionally.
        while self.artifact_cache_bytes.saturating_add(incoming_len)
            > VIEWER_ARTIFACT_CACHE_MAX_BYTES
        {
            let Some(oldest) = self.artifact_cache_order.pop_front() else {
                break;
            };
            if let Some(removed) = self.artifact_cache.remove(&oldest) {
                self.artifact_cache_bytes = self.artifact_cache_bytes.saturating_sub(removed.len());
            }
        }
        self.artifact_cache_bytes = self.artifact_cache_bytes.saturating_add(incoming_len);
        self.artifact_cache.insert(sha256.clone(), bytes);
        self.artifact_cache_order.push_back(sha256);
    }

    fn artifact_errors_by_module(&self) -> HashMap<String, String> {
        let mut out = HashMap::new();
        for descriptor in &self.descriptors {
            if let Some(error) = self.failed_artifacts.get(&descriptor.sha256) {
                out.insert(descriptor.qualified_id.clone(), error.clone());
            }
        }
        out
    }
}

#[derive(Resource, Default)]
pub(crate) struct PluginsClientTask {
    queue: VecDeque<PluginsRequest>,
    in_flight: Option<InFlight>,
    viewer_modules: ViewerModulesState,
}

#[allow(dead_code)]
impl PluginsClientTask {
    /// Enables or disables background `GET /viewer-plugins` polling.
    pub(crate) fn set_viewer_plugins_supported(&mut self, supported: bool) {
        if self.viewer_modules.supported == supported {
            return;
        }
        self.viewer_modules.supported = supported;
        if supported {
            self.viewer_modules.force_poll = true;
        } else {
            self.viewer_modules.reset();
        }
    }

    pub(crate) fn viewer_plugins_supported(&self) -> bool {
        self.viewer_modules.supported
    }

    /// Forces an immediate fresh `GET /viewer-plugins` check (bypassing the
    /// cached ETag) after plugin enable/disable/config/install changes.
    pub(crate) fn invalidate_viewer_modules(&mut self) {
        self.viewer_modules.invalidate();
    }

    /// Marks one viewer module for reload so its verified bytes will be
    /// re-emitted (or re-fetched if the host serves a newer digest).
    pub(crate) fn request_viewer_module_reload(&mut self, plugin_id: &str, module_id: &str) {
        self.viewer_modules.request_reload(plugin_id, module_id);
    }

    /// Advances background viewer-module listing and artifact downloads.
    pub(crate) fn poll_viewer_modules(
        &mut self,
        client: &PluginsClient,
        proxy: Option<&EventLoopProxyWrapper>,
    ) {
        if self.viewer_modules.supported {
            self.viewer_modules.poll(client, proxy);
        }
    }

    /// Drains newly verified `(ViewerModuleDescriptor, wasm_bytes)` pairs ready
    /// to be loaded into the viewer Wasm sandbox.
    pub(crate) fn take_ready_viewer_artifacts(&mut self) -> Vec<(ViewerModuleDescriptor, Vec<u8>)> {
        std::mem::take(&mut self.viewer_modules.ready_artifacts)
            .into_values()
            .collect()
    }

    /// Latest validated viewer-module descriptors advertised by the host.
    pub(crate) fn viewer_module_descriptors(&self) -> &[ViewerModuleDescriptor] {
        &self.viewer_modules.descriptors
    }

    /// Host-side validation failures reported alongside `GET /viewer-plugins`.
    pub(crate) fn viewer_module_errors(&self) -> &[ViewerModuleLoadError] {
        &self.viewer_modules.host_errors
    }

    /// Per-module artifact download or digest verification errors keyed by
    /// `qualified_id`.
    pub(crate) fn viewer_artifact_errors(&self) -> HashMap<String, String> {
        self.viewer_modules.artifact_errors_by_module()
    }

    /// Latest revision returned by `GET /viewer-plugins`, if any.
    pub(crate) fn viewer_modules_rev(&self) -> Option<u64> {
        self.viewer_modules.cached_rev
    }

    /// Most recent `GET /viewer-plugins` transport/HTTP error, if any.
    pub(crate) fn viewer_modules_poll_error(&self) -> Option<&str> {
        self.viewer_modules.last_poll_error.as_deref()
    }
}

fn is_valid_sha256_hex(raw: &str) -> bool {
    raw.len() == 64
        && raw
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Computes the lowercase 64-character hex SHA-256 digest (FIPS 180-4) of `data`.
pub(crate) fn sha256_hex(data: &[u8]) -> String {
    let digest = sha256_digest(data);
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(64);
    for byte in digest {
        out.push(char::from(HEX[usize::from(byte >> 4)]));
        out.push(char::from(HEX[usize::from(byte & 0x0f)]));
    }
    out
}

fn sha256_digest(data: &[u8]) -> [u8; 32] {
    const H0: [u32; 8] = [
        0x6a09_e667,
        0xbb67_ae85,
        0x3c6e_f372,
        0xa54f_f53a,
        0x510e_527f,
        0x9b05_688c,
        0x1f83_d9ab,
        0x5be0_cd19,
    ];
    let mut state = H0;
    let (chunks, remainder) = data.as_chunks::<64>();
    for block in chunks {
        sha256_compress(&mut state, block);
    }
    let mut block = [0u8; 64];
    block[..remainder.len()].copy_from_slice(remainder);
    block[remainder.len()] = 0x80;
    if remainder.len() >= 56 {
        sha256_compress(&mut state, &block);
        block = [0u8; 64];
    }
    let bit_len = (data.len() as u64).wrapping_mul(8);
    block[56..64].copy_from_slice(&bit_len.to_be_bytes());
    sha256_compress(&mut state, &block);

    let mut out = [0u8; 32];
    for (index, word) in state.into_iter().enumerate() {
        out[index * 4..index * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

fn sha256_compress(state: &mut [u32; 8], block: &[u8; 64]) {
    const K: [u32; 64] = [
        0x428a_2f98,
        0x7137_4491,
        0xb5c0_fbcf,
        0xe9b5_dba5,
        0x3956_c25b,
        0x59f1_11f1,
        0x923f_82a4,
        0xab1c_5ed5,
        0xd807_aa98,
        0x1283_5b01,
        0x2431_85be,
        0x550c_7dc3,
        0x72be_5d74,
        0x80de_b1fe,
        0x9bdc_06a7,
        0xc19b_f174,
        0xe49b_69c1,
        0xefbe_4786,
        0x0fc1_9dc6,
        0x240c_a1cc,
        0x2de9_2c6f,
        0x4a74_84aa,
        0x5cb0_a9dc,
        0x76f9_88da,
        0x983e_5152,
        0xa831_c66d,
        0xb003_27c8,
        0xbf59_7fc7,
        0xc6e0_0bf3,
        0xd5a7_9147,
        0x06ca_6351,
        0x1429_2967,
        0x27b7_0a85,
        0x2e1b_2138,
        0x4d2c_6dfc,
        0x5338_0d13,
        0x650a_7354,
        0x766a_0abb,
        0x81c2_c92e,
        0x9272_2c85,
        0xa2bf_e8a1,
        0xa81a_664b,
        0xc24b_8b70,
        0xc76c_51a3,
        0xd192_e819,
        0xd699_0624,
        0xf40e_3585,
        0x106a_a070,
        0x19a4_c116,
        0x1e37_6c08,
        0x2748_774c,
        0x34b0_bcb5,
        0x391c_0cb3,
        0x4ed8_aa4a,
        0x5b9c_ca4f,
        0x682e_6ff3,
        0x748f_82ee,
        0x78a5_636f,
        0x84c8_7814,
        0x8cc7_0208,
        0x90be_fffa,
        0xa450_6ceb,
        0xbef9_a3f7,
        0xc671_78f2,
    ];
    let mut w = [0u32; 64];
    for (i, &chunk) in block.as_chunks::<4>().0.iter().enumerate() {
        w[i] = u32::from_be_bytes(chunk);
    }
    for i in 16..64 {
        let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
        let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16]
            .wrapping_add(s0)
            .wrapping_add(w[i - 7])
            .wrapping_add(s1);
    }
    let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = *state;
    for i in 0..64 {
        let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
        let ch = (e & f) ^ ((!e) & g);
        let temp1 = h
            .wrapping_add(s1)
            .wrapping_add(ch)
            .wrapping_add(K[i])
            .wrapping_add(w[i]);
        let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
        let maj = (a & b) ^ (a & c) ^ (b & c);
        let temp2 = s0.wrapping_add(maj);

        h = g;
        g = f;
        f = e;
        e = d.wrapping_add(temp1);
        d = c;
        c = b;
        b = a;
        a = temp1.wrapping_add(temp2);
    }
    state[0] = state[0].wrapping_add(a);
    state[1] = state[1].wrapping_add(b);
    state[2] = state[2].wrapping_add(c);
    state[3] = state[3].wrapping_add(d);
    state[4] = state[4].wrapping_add(e);
    state[5] = state[5].wrapping_add(f);
    state[6] = state[6].wrapping_add(g);
    state[7] = state[7].wrapping_add(h);
}

/// The union of the plugins a change reaches and the ones that block it.
fn reached_plugins(preview: &PluginPreviewResponse) -> Vec<String> {
    let mut reached = preview.affected_dependents.clone();
    for blocker in &preview.blocked_by_dependents {
        if !reached.contains(blocker) {
            reached.push(blocker.clone());
        }
    }
    reached
}

/// Runs `request` against the host, handing each outcome to `emit`; a request
/// gives one outcome, an install gives one per event and then its end.
/// `emit` returning `false` stops an install.
fn run(client: SpatialApiClient, request: PluginsRequest, emit: &mut dyn FnMut(Outcome) -> bool) {
    let outcome = match request {
        PluginsRequest::List => Outcome::List(client.list_plugins()),
        PluginsRequest::Preview { plugin_id, op } => {
            let result = client.preview_plugins(&PluginPreviewRequest {
                op,
                plugin_ids: vec![plugin_id.clone()],
                plan_id: None,
            });
            Outcome::Preview {
                plugin_id,
                op,
                result,
            }
        }
        PluginsRequest::PreviewPlan {
            plan_id,
            plugin_ids,
        } => Outcome::PlanPreview {
            result: client.preview_plugins(&PluginPreviewRequest {
                op: PluginPreviewOp::Update,
                plugin_ids,
                plan_id: Some(plan_id.clone()),
            }),
            plan_id,
        },
        PluginsRequest::PreviewRollback => {
            Outcome::RollbackPreview(client.preview_plugins(&PluginPreviewRequest {
                op: PluginPreviewOp::Rollback,
                plugin_ids: Vec::new(),
                plan_id: None,
            }))
        }
        PluginsRequest::Resolve { spec, update_all } => {
            Outcome::Resolved(client.resolve_plugin(&PluginResolveRequest { spec, update_all }))
        }
        PluginsRequest::Install { plan_id } => {
            let result = client.install_plugin_stream(&PluginInstallRequest { plan_id }, |event| {
                emit(Outcome::Install(event))
            });
            Outcome::InstallEnded(result)
        }
        PluginsRequest::Uninstall { plugin_id } => Outcome::Changed {
            message: format!("Uninstalled {plugin_id}."),
            result: client.uninstall_plugin(&plugin_id, false),
        },
        PluginsRequest::Rollback => Outcome::Changed {
            message: "Rolled back to the previous plugin set.".to_owned(),
            result: client.rollback_plugins(),
        },
        PluginsRequest::Enable { plugin_id } => Outcome::Changed {
            message: format!("Enabled {plugin_id}."),
            result: client.enable_plugin(&plugin_id),
        },
        PluginsRequest::Disable { plugin_id, cascade } => Outcome::Changed {
            message: format!("Disabled {plugin_id}."),
            result: client.disable_plugin(&plugin_id, cascade),
        },
        PluginsRequest::Restart { plugin_id } => Outcome::Changed {
            message: format!("Restarted {plugin_id}."),
            result: client.restart_plugin(&plugin_id),
        },
        PluginsRequest::Configure { plugin_id, values } => Outcome::Configured {
            result: client.configure_plugin(&plugin_id, values),
            plugin_id,
        },
        PluginsRequest::Logs { plugin_id } => Outcome::Logs {
            result: client.plugin_logs(&plugin_id).map(|logs| logs.lines),
            plugin_id,
        },
    };
    emit(outcome);
}

/// Sets one setting of a plugin and says what it replaced. The host takes all
/// that the plugin's page shows at once, so the others are sent as they are.
pub(crate) fn fill_setting(
    client: &SpatialApiClient,
    plugin_id: &str,
    setting: &str,
    value: String,
) -> Result<Option<String>, String> {
    let plugins = client.list_plugins()?.plugins;
    let mut values: ControlValues = plugins
        .iter()
        .find(|plugin| plugin.id == plugin_id)
        .and_then(|plugin| plugin.config_panel.as_ref())
        .ok_or_else(|| format!("{plugin_id} has no settings to change"))?
        .walk()
        .into_iter()
        .filter_map(|(widget, _)| Some((widget.id().to_owned(), widget.value()?)))
        .collect();
    let current = values
        .get_mut(setting)
        .ok_or_else(|| format!("{plugin_id} has no setting {setting}"))?;
    let previous = std::mem::replace(current, ControlValue::Text(value));
    if previous == *current {
        return Ok(None);
    }
    client.configure_plugin(plugin_id, values)?;
    Ok(Some(previous.as_text()).filter(|previous| !previous.trim().is_empty()))
}

fn is_quiet(request: &PluginsRequest) -> bool {
    matches!(request, PluginsRequest::Logs { .. })
}

/// Hands the screen's requests to the host and its answers back.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_plugins(
    mut panel: ResMut<PluginsPanel>,
    mut task: ResMut<PluginsClientTask>,
    scene: Res<ExplorerScene>,
    arrangements: Res<ArrangementStore>,
    mut sources: ResMut<SourcesForm>,
    mut item_actions: ResMut<ItemActions>,
    mut session: Option<ResMut<SessionStreamTask>>,
    proxy: Option<Res<EventLoopProxyWrapper>>,
) {
    let connected = session.as_deref().is_some_and(SessionStreamTask::connected);
    if panel.connected() != connected {
        panel.set_connected(connected);
    }
    let requests = panel.take_requests();
    if !connected {
        // Nothing can answer; the screen says it is not connected.
        task.queue.clear();
        task.viewer_modules.reset();
    } else {
        for request in requests {
            if !task.queue.contains(&request) {
                task.queue.push_back(request);
            }
        }
    }

    let mut outcomes = Vec::new();
    let mut ended = false;
    let mut disconnected = false;
    if let Some(flight) = &task.in_flight {
        loop {
            match flight.outcome.try_recv() {
                Ok(outcome) => {
                    // Install events stream in; anything else is the answer.
                    let last = !matches!(outcome, Outcome::Install(_));
                    outcomes.push(outcome);
                    if last {
                        ended = true;
                        break;
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    ended = true;
                    disconnected = true;
                    break;
                }
            }
        }
    }
    if ended {
        task.in_flight = None;
    }
    for outcome in outcomes {
        if apply_outcome(&mut panel, &arrangements, session.as_deref_mut(), outcome) {
            invalidate_catalogs(&mut sources, &mut item_actions);
            task.invalidate_viewer_modules();
        }
    }
    if disconnected {
        panel.fail("The plugin request ended unexpectedly.");
        panel.install_interrupted("The plugin request ended unexpectedly.");
    }

    if task.in_flight.is_none() {
        if let Some(request) = task.queue.pop_front() {
            let quiet = is_quiet(&request);
            let client = scene.client.clone();
            let wake = proxy.as_deref().map(|proxy| (**proxy).clone());
            let (send, outcome) = unbounded();
            std::thread::spawn(move || {
                let tell = |outcome| {
                    let delivered = send.send(outcome).is_ok();
                    if let Some(wake) = &wake {
                        let _ = wake.send_event(WinitUserEvent::WakeUp);
                    }
                    delivered
                };
                run(client, request, &mut { tell });
            });
            task.in_flight = Some(InFlight { outcome, quiet });
        }
    }
    if connected && task.viewer_plugins_supported() {
        let plugins_client = PluginsClient::new(scene.client.clone());
        task.poll_viewer_modules(&plugins_client, proxy.as_deref());
    }
    let busy = task.in_flight.as_ref().is_some_and(|flight| !flight.quiet);
    panel.set_busy(busy);
}

/// What the host serves for adding sources and for item menus comes from its
/// plugins, so both are asked for again after a plugin change.
fn invalidate_catalogs(sources: &mut SourcesForm, item_actions: &mut ItemActions) {
    sources.refresh_schemas();
    item_actions.invalidate();
}

/// Shows `outcome` on the screen. Returns whether it was a change that
/// reached the host, after which the session and the catalogs it serves are
/// stale.
fn apply_outcome(
    panel: &mut PluginsPanel,
    arrangements: &ArrangementStore,
    session: Option<&mut SessionStreamTask>,
    outcome: Outcome,
) -> bool {
    match outcome {
        Outcome::List(Ok(list)) => panel.show_list(list),
        Outcome::List(Err(error)) => panel.fail(error),
        Outcome::Preview {
            plugin_id,
            op: PluginPreviewOp::Uninstall,
            result: Ok(preview),
        } => {
            let loss = arrangements.arrangement_loss(&preview);
            panel.resolve_uninstall(&plugin_id, preview.blocked_by_dependents, loss.message());
        }
        Outcome::Preview {
            plugin_id,
            op,
            result: Ok(preview),
        } => {
            let loss = arrangements.arrangement_loss(&preview);
            panel.resolve_preview(
                &plugin_id,
                op == PluginPreviewOp::Enable,
                reached_plugins(&preview),
                loss.message(),
            );
        }
        Outcome::PlanPreview {
            plan_id,
            result: Ok(preview),
        } => {
            let loss = arrangements.arrangement_loss(&preview);
            panel.resolve_plan_preview(&plan_id, loss.message());
        }
        Outcome::PlanPreview {
            plan_id,
            result: Err(error),
        } => panel.resolve_plan_preview(
            &plan_id,
            Some(format!("Could not check saved arrangements ({error})")),
        ),
        Outcome::RollbackPreview(Ok(preview)) => {
            let loss = arrangements.arrangement_loss(&preview);
            panel.resolve_rollback_preview(loss.message());
        }
        Outcome::RollbackPreview(Err(error)) => {
            panel.fail(format!("Could not check the rollback: {error}"));
        }
        Outcome::Resolved(Ok(plan)) => panel.show_plan(plan),
        Outcome::Resolved(Err(error)) => panel.fail(error),
        Outcome::Install(event) => panel.install_event(event),
        Outcome::InstallEnded(Ok(())) => {}
        Outcome::InstallEnded(Err(error)) => {
            panel.install_interrupted(error.clone());
            panel.fail(error);
        }
        Outcome::Preview {
            plugin_id,
            result: Err(error),
            ..
        } => panel.fail(format!("Could not check {plugin_id}: {error}")),
        Outcome::Changed {
            message,
            result: Ok(list),
        } => panel.changed(list, message),
        Outcome::Changed {
            result: Err(error), ..
        } => panel.fail(error),
        Outcome::Configured {
            plugin_id,
            result: Ok(list),
        } => panel.config_saved(&plugin_id, list),
        Outcome::Configured {
            result: Err(error), ..
        } => panel.fail(error),
        Outcome::Logs {
            plugin_id,
            result: Ok(lines),
        } => panel.set_logs(&plugin_id, lines),
        Outcome::Logs {
            plugin_id,
            result: Err(error),
        } => panel.fail(format!("Could not read the log of {plugin_id}: {error}")),
    }
    let changed = panel.take_projection_refresh();
    if changed {
        if let Some(session) = session {
            session.request_refresh();
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::{
        ControlValue, ControlValues, PluginRole, PluginRuntimeKind, PluginStatus, PluginSummary,
        SourceEntry, ViewKeyInput,
    };
    use spatial_viewer_ui::SourcesRequest;
    use std::{
        io::{BufRead, BufReader, Write},
        net::TcpListener,
        time::{Duration, Instant},
    };

    fn summary(id: &str, enabled: bool) -> PluginSummary {
        PluginSummary {
            id: id.to_owned(),
            alias: id.to_owned(),
            name: id.to_owned(),
            version: "1".to_owned(),
            description: String::new(),
            runtime: PluginRuntimeKind::Rust,
            roles: vec![PluginRole::Layout],
            enabled,
            builtin: true,
            status: if enabled {
                PluginStatus::Running
            } else {
                PluginStatus::Disabled
            },
            status_message: None,
            not_responding: false,
            dependencies: Vec::new(),
            dependents: Vec::new(),
            permissions: Vec::new(),
            os_trusted: false,
            config_panel: None,
            can_rollback: false,
            updatable: false,
            bundled_override: false,
            viewer_modules: Vec::new(),
        }
    }

    fn ready_panel(plugins: Vec<PluginSummary>) -> PluginsPanel {
        let mut panel = PluginsPanel::default();
        panel.set_supported(true);
        panel.set_connected(true);
        panel.show_list(PluginsListResponse {
            plugins,
            rollback_available: false,
        });
        panel
    }

    #[test]
    fn a_preview_that_strands_saved_arrangements_waits_for_confirmation() {
        let mut arrangements = ArrangementStore::in_memory();
        let stranded = ViewKeyInput {
            sources: vec![SourceEntry {
                plugin_id: "core.local_fs".to_owned(),
                entry_id: String::new(),
                config: ControlValues::from([("p".to_owned(), ControlValue::Bool(true))]),
            }],
            layout_id: "embeddings".to_owned(),
            view_values: ControlValues::new(),
        }
        .canonical_json();
        arrangements.insert_test_view(stranded);
        let mut panel = ready_panel(vec![summary("embeddings", true)]);
        panel.begin_toggle(0, false);
        panel.take_requests();
        let preview = PluginPreviewResponse {
            proposed_layout_ids: vec!["shapes".to_owned()],
            affected_dependents: vec!["viewer-tools".to_owned()],
            blocked_by_dependents: vec!["viewer-tools".to_owned(), "extra".to_owned()],
            ..Default::default()
        };
        assert_eq!(reached_plugins(&preview), ["viewer-tools", "extra"]);
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Preview {
                plugin_id: "embeddings".to_owned(),
                op: PluginPreviewOp::Disable,
                result: Ok(preview),
            },
        );
        let pending = panel.confirmation().expect("asks first");
        assert_eq!(pending.dependents, ["viewer-tools", "extra"]);
        assert_eq!(
            pending.arrangement_loss.as_deref(),
            Some("1 saved arrangements (0 cameras) won't carry over")
        );
        assert!(panel.take_requests().is_empty());
    }

    #[test]
    fn an_update_plan_warns_about_layouts_whose_new_controls_are_unknown() {
        let mut arrangements = ArrangementStore::in_memory();
        arrangements.insert_test_view(
            ViewKeyInput {
                sources: Vec::new(),
                layout_id: "embeddings".to_owned(),
                view_values: ControlValues::from([("seed".to_owned(), ControlValue::Number(1.0))]),
            }
            .canonical_json(),
        );
        let mut panel = ready_panel(vec![summary("embeddings", true)]);
        panel.show_plan(PluginResolveResponse {
            plan_id: "plan-1".to_owned(),
            lockfile_generation: 1,
            nodes: Vec::new(),
            disclosure: String::new(),
            preflight_errors: vec!["pending".to_owned()],
        });
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::PlanPreview {
                plan_id: "plan-1".to_owned(),
                result: Ok(PluginPreviewResponse {
                    proposed_layout_ids: vec!["embeddings".to_owned()],
                    changed_layout_ids: vec!["embeddings".to_owned()],
                    ..Default::default()
                }),
            },
        );
        assert_eq!(
            panel
                .plan()
                .and_then(|plan| plan.arrangement_loss.as_deref()),
            Some("1 saved arrangements (0 cameras) may not carry over")
        );
    }

    #[test]
    fn only_a_changing_layout_with_unlisted_controls_warns_on_update_and_rollback() {
        let mut arrangements = ArrangementStore::in_memory();
        arrangements.insert_test_view(
            ViewKeyInput {
                sources: Vec::new(),
                layout_id: "embeddings".to_owned(),
                view_values: ControlValues::from([("seed".to_owned(), ControlValue::Number(1.0))]),
            }
            .canonical_json(),
        );
        for (changed, expected) in [
            (Vec::new(), None),
            (vec!["other".to_owned()], None),
            (
                vec!["embeddings".to_owned()],
                Some("1 saved arrangements (0 cameras) may not carry over"),
            ),
        ] {
            let preview = PluginPreviewResponse {
                proposed_layout_ids: vec!["embeddings".to_owned()],
                changed_layout_ids: changed,
                ..Default::default()
            };
            let mut panel = ready_panel(Vec::new());
            panel.show_list(PluginsListResponse {
                plugins: vec![summary("embeddings", true)],
                rollback_available: true,
            });
            panel.begin_rollback();
            apply_outcome(
                &mut panel,
                &arrangements,
                None,
                Outcome::RollbackPreview(Ok(preview.clone())),
            );
            let rollback = panel.pending_rollback().expect("asks first");
            assert_eq!(rollback.arrangement_loss.as_deref(), expected);

            panel.cancel_rollback();
            panel.show_plan(PluginResolveResponse {
                plan_id: "plan-1".to_owned(),
                lockfile_generation: 1,
                nodes: Vec::new(),
                disclosure: String::new(),
                preflight_errors: vec!["pending".to_owned()],
            });
            apply_outcome(
                &mut panel,
                &arrangements,
                None,
                Outcome::PlanPreview {
                    plan_id: "plan-1".to_owned(),
                    result: Ok(preview),
                },
            );
            let plan = panel.plan().expect("under review");
            assert_eq!(plan.arrangement_loss.as_deref(), expected);
        }
    }

    #[test]
    fn a_preview_with_nothing_lost_enables_straight_away_and_changes_ask_for_a_refresh() {
        let arrangements = ArrangementStore::in_memory();
        let mut panel = ready_panel(vec![summary("a", false)]);
        panel.begin_toggle(0, true);
        panel.take_requests();
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Preview {
                plugin_id: "a".to_owned(),
                op: PluginPreviewOp::Enable,
                result: Ok(PluginPreviewResponse::default()),
            },
        );
        assert_eq!(
            panel.take_requests(),
            vec![PluginsRequest::Enable {
                plugin_id: "a".to_owned()
            }]
        );
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Changed {
                message: "Enabled a.".to_owned(),
                result: Ok(PluginsListResponse {
                    plugins: vec![summary("a", true)],
                    rollback_available: false,
                }),
            },
        );
        assert!(panel.plugins()[0].enabled);
        // The refresh request was spent on the (absent) session.
        assert!(!panel.take_projection_refresh());
    }

    #[test]
    fn a_plugin_change_asks_for_the_source_schemas_and_the_action_catalog_again() {
        let arrangements = ArrangementStore::in_memory();
        let list = || PluginsListResponse {
            plugins: vec![summary("a", true)],
            rollback_available: false,
        };
        let outcomes = [
            Outcome::Changed {
                message: "Enabled a.".to_owned(),
                result: Ok(list()),
            },
            Outcome::Configured {
                plugin_id: "a".to_owned(),
                result: Ok(list()),
            },
        ];
        for outcome in outcomes {
            let mut panel = ready_panel(vec![summary("a", false)]);
            let mut sources = SourcesForm::default();
            sources.set_connected(true);
            sources.request_schemas();
            sources.take_requests();
            sources.show_schemas(Vec::new());
            let mut actions = ItemActions::default();
            actions.mark_fresh();
            assert!(!actions.is_stale());

            if apply_outcome(&mut panel, &arrangements, None, outcome) {
                invalidate_catalogs(&mut sources, &mut actions);
            }
            assert_eq!(sources.take_requests(), vec![SourcesRequest::Schemas]);
            assert!(actions.is_stale());
        }
    }

    #[test]
    fn a_failed_plugin_change_leaves_both_catalogs_alone() {
        let arrangements = ArrangementStore::in_memory();
        let mut panel = ready_panel(vec![summary("a", true)]);
        let changed = apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Changed {
                message: "Disabled a.".to_owned(),
                result: Err("refused".to_owned()),
            },
        );
        assert!(!changed);
    }

    #[test]
    fn requests_run_in_the_background_and_carry_the_token() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()))
            .with_token("launch-token");
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut head = String::new();
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
                head.push_str(&line);
            }
            assert!(head.starts_with("GET /plugins "), "{head}");
            assert!(
                head.to_ascii_lowercase()
                    .contains("x-spatial-token: launch-token"),
                "{head}"
            );
            let body = r#"{"plugins":[],"rollback_available":false}"#;
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        let (send, outcome) = unbounded();
        std::thread::spawn(move || {
            run(client, PluginsRequest::List, &mut |outcome| {
                send.send(outcome).is_ok()
            });
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        let outcome = loop {
            match outcome.try_recv() {
                Ok(outcome) => break outcome,
                Err(_) => {
                    assert!(Instant::now() < deadline);
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        };
        assert!(matches!(outcome, Outcome::List(Ok(list)) if list.plugins.is_empty()));
        server.join().unwrap();
    }

    fn github_summary(id: &str) -> PluginSummary {
        PluginSummary {
            builtin: false,
            ..summary(id, true)
        }
    }

    #[test]
    fn a_resolved_plan_waits_for_approval_and_an_update_preview_gates_it() {
        let arrangements = ArrangementStore::in_memory();
        let mut panel = ready_panel(vec![github_summary("github.com/o/app")]);
        let node = spatial_api::PluginInstallPlanNode {
            id: "github.com/o/app".to_owned(),
            alias: "app".to_owned(),
            name: "App".to_owned(),
            version: "1.1.0".to_owned(),
            commit_sha: "a".repeat(40),
            runtime: PluginRuntimeKind::Rust,
            manifest_sha256: "b".repeat(64),
            asset_url: None,
            asset_sha256: None,
            build_recipe: "cargo build --release --locked".to_owned(),
            permissions: vec!["network:example.com".to_owned()],
            added_permissions: vec!["network:example.com".to_owned()],
            os_trusted: true,
            digest_verified: true,
            is_update: true,
            previous_version: Some("1.0.0".to_owned()),
            viewer_module_count: 0,
            viewer_modules: Vec::new(),
        };
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Resolved(Ok(spatial_api::PluginResolveResponse {
                plan_id: "plan-1".to_owned(),
                lockfile_generation: 1,
                nodes: vec![node],
                disclosure: String::new(),
                preflight_errors: Vec::new(),
            })),
        );
        assert!(!panel.plan().unwrap().approvable());
        assert_eq!(
            panel.take_requests(),
            vec![PluginsRequest::PreviewPlan {
                plan_id: "plan-1".to_owned(),
                plugin_ids: vec!["github.com/o/app".to_owned()],
            }]
        );
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::PlanPreview {
                plan_id: "plan-1".to_owned(),
                result: Ok(PluginPreviewResponse::default()),
            },
        );
        assert!(panel.plan().unwrap().approvable());
        // A preview that cannot be had still lets the user decide, informed.
        let mut other = ready_panel(vec![]);
        other.set_spec("o/app".to_owned());
        other.begin_resolve();
        assert!(matches!(
            other.take_requests().as_slice(),
            [PluginsRequest::Resolve {
                update_all: false,
                ..
            }]
        ));
        apply_outcome(
            &mut other,
            &arrangements,
            None,
            Outcome::Resolved(Err("repository not found".to_owned())),
        );
        assert!(other.status_line().ends_with("repository not found"));
    }

    #[test]
    fn an_uninstall_preview_with_dependents_blocks_and_one_without_asks() {
        let arrangements = ArrangementStore::in_memory();
        let mut panel = ready_panel(vec![github_summary("github.com/o/dep")]);
        panel.begin_uninstall(0);
        panel.take_requests();
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Preview {
                plugin_id: "github.com/o/dep".to_owned(),
                op: PluginPreviewOp::Uninstall,
                result: Ok(PluginPreviewResponse {
                    blocked_by_dependents: vec!["github.com/o/app".to_owned()],
                    ..Default::default()
                }),
            },
        );
        assert!(panel.pending_uninstall().unwrap().blocked());
        panel.cancel_pending();
        panel.begin_uninstall(0);
        panel.take_requests();
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Preview {
                plugin_id: "github.com/o/dep".to_owned(),
                op: PluginPreviewOp::Uninstall,
                result: Ok(PluginPreviewResponse::default()),
            },
        );
        assert!(!panel.pending_uninstall().unwrap().blocked());
        panel.confirm_pending();
        assert_eq!(
            panel.take_requests(),
            vec![PluginsRequest::Uninstall {
                plugin_id: "github.com/o/dep".to_owned()
            }]
        );
    }

    #[test]
    fn filling_one_setting_sends_the_others_as_they_are() {
        let fill = |command: &str| {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let client =
                SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()));
            let mut plugin = summary("tool", true);
            plugin.config_panel = serde_json::from_value(serde_json::json!({
                "revision": 1, "title": "Tool", "widgets": [
                    {"kind": "text", "id": "command", "label": "Command", "value": command},
                    {"kind": "text", "id": "socket", "label": "Socket", "value": "/run/tool"}
                ]
            }))
            .unwrap();
            let list = serde_json::json!({"plugins": [plugin], "rollback_available": false});
            let server = std::thread::spawn(move || {
                let mut sent = None;
                while let Ok((mut socket, _)) = listener.accept() {
                    let (head, body) = read_http_request(&socket);
                    let body = String::from_utf8(body).unwrap();
                    if head.starts_with("GET /done ") {
                        break;
                    }
                    if head.starts_with("PUT /plugins/tool/config ") {
                        sent = Some(serde_json::from_str::<serde_json::Value>(&body).unwrap());
                    }
                    let answer = list.to_string();
                    write!(
                        socket,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{answer}",
                        answer.len()
                    )
                    .unwrap();
                }
                sent
            });
            let replaced = fill_setting(&client, "tool", "command", "/bin/tool".to_owned());
            assert!(fill_setting(&client, "tool", "gone", String::new()).is_err());
            let address = client.base_url().trim_start_matches("http://").to_owned();
            let mut stop = std::net::TcpStream::connect(address).unwrap();
            write!(stop, "GET /done HTTP/1.1\r\n\r\n").unwrap();
            (server.join().unwrap(), replaced.unwrap())
        };
        let sent = serde_json::json!({"values": {"command": "/bin/tool", "socket": "/run/tool"}});
        assert_eq!(fill(""), (Some(sent.clone()), None));
        assert_eq!(fill("/bin/tool"), (None, None));
        assert_eq!(fill("mine"), (Some(sent), Some("mine".to_owned())));
    }

    #[test]
    fn an_install_streams_its_events_to_the_screen_without_waiting_for_the_end() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()))
            .with_token("launch-token");
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
                if line == "\r\n" {
                    break;
                }
            }
            let mut body = vec![0; length];
            std::io::Read::read_exact(&mut reader, &mut body).unwrap();
            assert_eq!(String::from_utf8(body).unwrap(), r#"{"plan_id":"plan-1"}"#);
            let events = concat!(
                "{\"kind\":\"progress\",\"message\":\"Fetching\"}\n",
                "{\"kind\":\"heartbeat\"}\n",
                "{\"kind\":\"done\",\"plugins\":[]}\n",
            );
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\n\r\n{events}",
                events.len()
            )
            .unwrap();
        });
        let mut outcomes = Vec::new();
        run(
            client,
            PluginsRequest::Install {
                plan_id: "plan-1".to_owned(),
            },
            &mut |outcome| {
                outcomes.push(outcome);
                true
            },
        );
        server.join().unwrap();
        assert!(matches!(
            outcomes[0],
            Outcome::Install(PluginInstallEvent::Progress { .. })
        ));
        assert!(matches!(
            outcomes[1],
            Outcome::Install(PluginInstallEvent::Heartbeat)
        ));
        assert!(matches!(
            outcomes[2],
            Outcome::Install(PluginInstallEvent::Done { .. })
        ));
        assert!(matches!(
            outcomes.last(),
            Some(Outcome::InstallEnded(Ok(())))
        ));

        // The screen follows the same events.
        let arrangements = ArrangementStore::in_memory();
        let mut panel = ready_panel(vec![]);
        let node = spatial_api::PluginInstallPlanNode {
            id: "github.com/o/app".to_owned(),
            alias: "app".to_owned(),
            name: "App".to_owned(),
            version: "1.0.0".to_owned(),
            commit_sha: "a".repeat(40),
            runtime: PluginRuntimeKind::Luau,
            manifest_sha256: "b".repeat(64),
            asset_url: None,
            asset_sha256: None,
            build_recipe: "none".to_owned(),
            permissions: Vec::new(),
            added_permissions: Vec::new(),
            os_trusted: false,
            digest_verified: true,
            is_update: false,
            previous_version: None,
            viewer_module_count: 0,
            viewer_modules: Vec::new(),
        };
        panel.show_plan(spatial_api::PluginResolveResponse {
            plan_id: "plan-1".to_owned(),
            lockfile_generation: 0,
            nodes: vec![node],
            disclosure: String::new(),
            preflight_errors: Vec::new(),
        });
        panel.approve_plan();
        for outcome in outcomes {
            apply_outcome(&mut panel, &arrangements, None, outcome);
        }
        assert!(panel.install().unwrap().finished());
        assert!(panel.status_line().ends_with("Plugins installed."));
    }

    #[test]
    fn sha256_hex_matches_nist_vectors() {
        assert_eq!(
            sha256_hex(b""),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            sha256_hex(b"abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            sha256_hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
        // Exercises the >= 56-byte two-block padding branch.
        let sixty_four_a = vec![b'a'; 64];
        assert_eq!(
            sha256_hex(&sixty_four_a),
            "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb"
        );
    }

    fn read_http_request(socket: &std::net::TcpStream) -> (String, Vec<u8>) {
        let mut reader = BufReader::new(socket.try_clone().unwrap());
        let mut head = String::new();
        let mut content_length = 0usize;
        loop {
            let mut line = String::new();
            reader.read_line(&mut line).unwrap();
            if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                content_length = value.trim().parse().unwrap();
            }
            if line == "\r\n" || line.is_empty() {
                break;
            }
            head.push_str(&line);
        }
        let mut body = vec![0u8; content_length];
        if content_length > 0 {
            std::io::Read::read_exact(&mut reader, &mut body).unwrap();
        }
        (head, body)
    }

    fn sample_viewer_module_json(sha256: &str, byte_len: usize) -> serde_json::Value {
        serde_json::json!({
            "plugin_id": "github.com/o/demo",
            "plugin_alias": "demo",
            "plugin_name": "Demo",
            "plugin_version": "0.1.0",
            "plugin_runtime": "wasm",
            "module_id": "hud",
            "qualified_id": "github.com/o/demo/hud",
            "label": "Demo HUD",
            "description": "Overlay",
            "wit_world": "spatial:viewer/plugin@1.0.0",
            "sha256": sha256,
            "byte_len": byte_len,
            "surfaces": ["ui", "pixel_buffer"],
            "permissions": ["viewer:ui"],
            "limits": {},
            "default_visible": true,
            "config_rev": 1,
            "settings": {},
            "artifact_url": format!("/viewer-plugins/artifacts/{sha256}")
        })
    }

    #[test]
    fn viewer_module_polling_caches_etag_verifies_sha256_and_reloads() {
        let wasm_bytes = b"\x00asm\x01\x00\x00\x00demo-component-payload".to_vec();
        let digest = sha256_hex(&wasm_bytes);
        let list_body = serde_json::json!({
            "rev": 7,
            "modules": [sample_viewer_module_json(&digest, wasm_bytes.len())],
            "errors": []
        })
        .to_string();

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server_wasm = wasm_bytes.clone();
        let server_digest = digest.clone();
        let server = std::thread::spawn(move || {
            // 1. Initial GET /viewer-plugins (no If-None-Match) -> 200 OK
            let (mut s1, _) = listener.accept().unwrap();
            let (head1, _) = read_http_request(&s1);
            assert!(head1.starts_with("GET /viewer-plugins "), "{head1}");
            assert!(!head1.to_ascii_lowercase().contains("if-none-match:"));
            write!(
                s1,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nETag: \"7\"\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{list_body}",
                list_body.len()
            )
            .unwrap();

            // 2. Artifact GET /viewer-plugins/artifacts/<sha256> -> 200 OK
            let (mut s2, _) = listener.accept().unwrap();
            let (head2, _) = read_http_request(&s2);
            assert!(
                head2.starts_with(&format!("GET /viewer-plugins/artifacts/{server_digest} ")),
                "{head2}"
            );
            write!(
                s2,
                "HTTP/1.1 200 OK\r\nContent-Type: application/wasm\r\nX-Spatial-Sha256: {server_digest}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                server_wasm.len()
            )
            .unwrap();
            s2.write_all(&server_wasm).unwrap();

            // 3. Conditional re-poll after manual reload -> carries If-None-Match: "7" -> 304
            let (mut s3, _) = listener.accept().unwrap();
            let (head3, _) = read_http_request(&s3);
            assert!(head3.starts_with("GET /viewer-plugins "), "{head3}");
            assert!(
                head3.to_ascii_lowercase().contains("if-none-match: \"7\""),
                "{head3}"
            );
            write!(
                s3,
                "HTTP/1.1 304 Not Modified\r\nETag: \"7\"\r\nConnection: close\r\n\r\n"
            )
            .unwrap();
        });

        let client = PluginsClient::new(
            SpatialApiClient::new(format!("http://{addr}")).with_token("launch-token"),
        );
        let mut task = PluginsClientTask::default();
        task.set_viewer_plugins_supported(true);

        let deadline = Instant::now() + Duration::from_secs(5);
        let ready = loop {
            task.poll_viewer_modules(&client, None);
            let ready = task.take_ready_viewer_artifacts();
            if !ready.is_empty() {
                break ready;
            }
            assert!(Instant::now() < deadline, "timed out waiting for artifact");
            std::thread::sleep(Duration::from_millis(5));
        };
        assert_eq!(ready.len(), 1);
        assert_eq!(ready[0].0.qualified_id, "github.com/o/demo/hud");
        assert_eq!(ready[0].1, wasm_bytes);
        assert_eq!(task.viewer_modules_rev(), Some(7));

        // Manual reload forces a conditional poll and re-emits cached bytes on 304.
        task.request_viewer_module_reload("github.com/o/demo", "hud");
        let reloaded = loop {
            task.poll_viewer_modules(&client, None);
            let ready = task.take_ready_viewer_artifacts();
            if !ready.is_empty() {
                break ready;
            }
            assert!(Instant::now() < deadline, "timed out waiting for reload");
            std::thread::sleep(Duration::from_millis(5));
        };
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded[0].1, wasm_bytes);
        server.join().unwrap();
    }

    #[test]
    fn fetch_viewer_artifact_rejects_corrupted_sha256_and_oversized_payloads() {
        let good_bytes = b"\x00asm\x01\x00\x00\x00expected";
        let tampered_bytes = b"\x00asm\x01\x00\x00\x00tampered";
        let expected_sha = sha256_hex(good_bytes);

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let sha_for_server = expected_sha.clone();
        let server = std::thread::spawn(move || {
            // 1. Tampered payload with matching header -> caught by body SHA-256 check.
            let (mut s1, _) = listener.accept().unwrap();
            let _ = read_http_request(&s1);
            write!(
                s1,
                "HTTP/1.1 200 OK\r\nX-Spatial-Sha256: {sha_for_server}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                tampered_bytes.len()
            )
            .unwrap();
            s1.write_all(tampered_bytes).unwrap();

            // 2. Declared Content-Length above 16 MiB cap -> rejected before reading body.
            let (mut s2, _) = listener.accept().unwrap();
            let _ = read_http_request(&s2);
            let oversized = MAX_VIEWER_ARTIFACT_BYTES + 1;
            let _ = write!(
                s2,
                "HTTP/1.1 200 OK\r\nX-Spatial-Sha256: {sha_for_server}\r\nContent-Length: {oversized}\r\nConnection: close\r\n\r\n"
            );
        });

        let client = PluginsClient::new(SpatialApiClient::new(format!("http://{addr}")));
        let mismatch = client
            .fetch_viewer_artifact(&expected_sha)
            .expect_err("tampered payload must fail SHA-256 check");
        assert!(mismatch.contains("SHA-256 mismatch"), "{mismatch}");

        let too_big = client
            .fetch_viewer_artifact(&expected_sha)
            .expect_err("oversized artifact must be rejected");
        assert!(too_big.contains("exceeds maximum"), "{too_big}");

        server.join().unwrap();
    }

    #[test]
    fn plugins_client_proxy_and_source_approval_helpers_round_trip() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            // 1. Proxy POST
            let (mut s1, _) = listener.accept().unwrap();
            let (head1, body1) = read_http_request(&s1);
            assert!(
                head1.starts_with("POST /viewer-plugins/proxy/demo/v1/query "),
                "{head1}"
            );
            assert!(head1.to_ascii_lowercase().contains("x-spatial-token: tok"));
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&body1).unwrap(),
                serde_json::json!({"q": "sky"})
            );
            let reply = r#"{"ok":true}"#;
            write!(
                s1,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{reply}",
                reply.len()
            )
            .unwrap();

            // 2. Source approval POST
            let (mut s2, _) = listener.accept().unwrap();
            let (head2, body2) = read_http_request(&s2);
            assert!(head2.starts_with("POST /sources/approval "), "{head2}");
            assert_eq!(
                serde_json::from_slice::<serde_json::Value>(&body2).unwrap(),
                serde_json::json!({
                    "session_id": "sess-1",
                    "request_id": "req-9",
                    "decision": "allow_once"
                })
            );
            write!(
                s2,
                "HTTP/1.1 200 OK\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
            )
            .unwrap();
        });

        let client =
            PluginsClient::new(SpatialApiClient::new(format!("http://{addr}")).with_token("tok"));
        let (status, body) = client
            .viewer_plugin_http_proxy(
                "demo",
                "POST",
                "/v1/query",
                Some(&serde_json::json!({"q": "sky"})),
                4096,
            )
            .unwrap();
        assert_eq!(status, 200);
        assert_eq!(body, r#"{"ok":true}"#);

        client
            .submit_source_approval(&SourceApprovalSubmit {
                session_id: "sess-1".to_owned(),
                request_id: "req-9".to_owned(),
                decision: spatial_api::SourceApprovalDecision::AllowOnce,
            })
            .unwrap();

        server.join().unwrap();
    }

    #[test]
    fn stale_viewer_module_poll_completions_are_discarded_after_invalidation() {
        let mut task = PluginsClientTask::default();
        task.set_viewer_plugins_supported(true);
        let stale_gen = task.viewer_modules.generation;
        let (send, receiver) = unbounded();
        task.viewer_modules.in_flight_list = Some(InFlightViewerList {
            generation: stale_gen,
            receiver,
        });
        // Invalidate bumps generation and clears in-flight state; even if a
        // stale receiver is manually checked, its generation won't match.
        task.invalidate_viewer_modules();
        assert!(task.viewer_modules.in_flight_list.is_none());

        let (send2, receiver2) = unbounded();
        task.viewer_modules.in_flight_list = Some(InFlightViewerList {
            generation: stale_gen,
            receiver: receiver2,
        });
        let _ = send.send(Ok(None));
        send2
            .send(Ok(Some(ViewerModulesListResponse {
                rev: 99,
                modules: Vec::new(),
                errors: Vec::new(),
            })))
            .unwrap();
        task.viewer_modules.drain_list_result();
        assert_eq!(
            task.viewer_modules_rev(),
            None,
            "completion from an older generation must not overwrite state"
        );
    }

    #[test]
    fn ready_artifacts_deduplicates_repeated_reloads_by_qualified_id() {
        let bytes_v1 = b"\x00asm\x01\x00\x00\x00v1".to_vec();
        let bytes_v2 = b"\x00asm\x01\x00\x00\x00v2-newer".to_vec();
        let sha1 = sha256_hex(&bytes_v1);
        let sha2 = sha256_hex(&bytes_v2);
        let desc1: ViewerModuleDescriptor =
            serde_json::from_value(sample_viewer_module_json(&sha1, bytes_v1.len())).unwrap();
        let mut desc2: ViewerModuleDescriptor =
            serde_json::from_value(sample_viewer_module_json(&sha2, bytes_v2.len())).unwrap();
        desc2.config_rev = 2;

        let mut task = PluginsClientTask::default();
        task.viewer_modules.descriptors = vec![desc1];
        task.viewer_modules
            .cache_artifact(sha1.clone(), bytes_v1.clone());
        task.viewer_modules.emit_cached_deliveries();
        // Repeated reload before draining replaces the queued entry instead of appending.
        task.request_viewer_module_reload("github.com/o/demo", "hud");
        task.viewer_modules.emit_cached_deliveries();
        // Updated artifact/config_rev also replaces the pending entry cleanly.
        task.viewer_modules.descriptors = vec![desc2.clone()];
        task.viewer_modules
            .cache_artifact(sha2.clone(), bytes_v2.clone());
        task.viewer_modules.emit_cached_deliveries();

        let drained = task.take_ready_viewer_artifacts();
        assert_eq!(
            drained.len(),
            1,
            "ready_artifacts must keep only one entry per qualified_id"
        );
        assert_eq!(drained[0].0.config_rev, 2);
        assert_eq!(drained[0].0.sha256, sha2);
        assert_eq!(drained[0].1, bytes_v2);
    }
}
