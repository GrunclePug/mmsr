//! Viewer-side WebAssembly component validation, catalog indexing, artifact
//! serving, and plugin-scoped HTTP proxy validation.
//!
//! This module deliberately uses `wasmparser` only (no `wasmtime` / JIT inside
//! `spatial_host`) so host-side structural and supply-chain verification stays
//! lightweight and deterministic.

use std::collections::BTreeMap;
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::sync::{Arc, Mutex};

use anyhow::{anyhow, bail, Context, Result};
use sha2::{Digest, Sha256};
use spatial_api::{
    ViewerHttpRoute, ViewerModuleDescriptor, ViewerModuleLoadError, ViewerModuleSummary,
    ViewerModulesListResponse,
};
use spatial_plugin_protocol::manifest::SUPPORTED_VIEWER_WIT_WORLD;
use spatial_plugin_protocol::{CanonicalPluginId, HttpMethod, PluginManifest, ViewerModuleDecl};
use wasmparser::{
    ComponentExternalKind, ComponentTypeRef, Encoding, FuncValidatorAllocations, Parser, Payload,
    TypeBounds, ValidPayload, Validator, WasmFeatures,
};

use crate::pkgmgr::fetch::contained_path;
use crate::registry::Plugin;
use crate::transport::open_approved;

/// Hard size ceiling for a viewer-side Wasm component artifact (16 MiB).
pub const MAX_VIEWER_MODULE_BYTES: usize = spatial_api::MAX_VIEWER_ARTIFACT_BYTES;
/// Maximum total core functions permitted across all nested modules in a component.
pub const MAX_FUNCTIONS: u32 = 2_048;
/// Maximum locals permitted in any single core function.
pub const MAX_LOCALS_PER_FUNCTION: u32 = 4_096;
/// Maximum total data segments permitted across all nested modules in a component.
pub const MAX_DATA_SEGMENTS: u32 = 1_024;
/// Maximum total nested core modules and components permitted inside a component.
pub const MAX_NESTED_MODULES_AND_COMPONENTS: u32 = 16;
/// Maximum nesting depth permitted for nested core modules/components.
pub const MAX_NESTING_DEPTH: u32 = 8;
/// Maximum initial linear-memory pages permitted in any core module (64 MiB).
pub const MAX_INITIAL_MEMORY_PAGES: u64 = 1_024;
/// Maximum initial table elements permitted in any core module.
pub const MAX_INITIAL_TABLE_ELEMENTS: u64 = 16_384;
/// Maximum query-string length permitted on plugin-scoped HTTP proxy paths.
pub const MAX_PROXY_QUERY_BYTES: usize = 4_096;

/// HTTP route path for listing validated viewer modules (`GET /viewer-plugins`).
pub const VIEWER_PLUGINS_PATH: &str = "/viewer-plugins";
/// HTTP route prefix for immutable artifact downloads (`GET /viewer-plugins/artifacts/<sha256>`).
pub const VIEWER_ARTIFACTS_PREFIX: &str = "/viewer-plugins/artifacts/";
/// HTTP route prefix for plugin-scoped HTTP proxy calls (`GET|POST /viewer-plugins/proxy/<alias>/*`).
pub const VIEWER_PROXY_PREFIX: &str = "/viewer-plugins/proxy/";

/// Content-Type for served `.wasm` component artifacts.
pub const WASM_CONTENT_TYPE: &str = "application/wasm";
/// Response header carrying the verified 64-hex SHA-256 digest of a served artifact.
pub const ARTIFACT_SHA256_HEADER: &str = spatial_api::ARTIFACT_SHA256_HEADER;
/// Cache-Control header for immutable digest-addressed `.wasm` artifacts.
pub const ARTIFACT_CACHE_CONTROL: &str = "private, max-age=31536000, immutable";
/// Cache-Control header for the dynamic `/viewer-plugins` list endpoint.
pub const LIST_CACHE_CONTROL: &str = "no-store";

/// Top-level component interfaces permitted by `spatial:viewer/plugin@1.0.0`.
pub const ALLOWED_COMPONENT_IMPORTS: &[&str] = &[
    "spatial:viewer/types@1.0.0",
    "spatial:viewer/ui@1.0.0",
    "spatial:viewer/scene@1.0.0",
    "spatial:viewer/surface@1.0.0",
    "spatial:viewer/host@1.0.0",
    "spatial:viewer/morph@1.0.0",
    "spatial:viewer/scenery@1.0.0",
];

/// Type-equality imports emitted by `wit-component` for `use types.{init-info, viewer-event}`
/// in `world plugin` (`spatial-viewer.wit`). These carry zero runtime authority.
pub const ALLOWED_COMPONENT_TYPE_IMPORTS: &[&str] = &["init-info", "viewer-event"];

/// Shared WebAssembly feature allowlist enforced by host pre-validation,
/// the component packer, and the viewer sandbox:
/// `(WASM2 | SIMD | BULK_MEMORY | COMPONENT_MODEL) - GC_TYPES`.
///
/// Explicitly excludes `THREADS`, `SHARED_EVERYTHING_THREADS`, `MULTI_MEMORY`,
/// `MEMORY64`, `TAIL_CALL`, `RELAXED_SIMD`, `EXTENDED_CONST`, exceptions, GC,
/// `GC_TYPES`, and component-model async.
pub const VIEWER_WASM_FEATURES: WasmFeatures = WasmFeatures::WASM2
    .union(WasmFeatures::SIMD)
    .union(WasmFeatures::BULK_MEMORY)
    .union(WasmFeatures::COMPONENT_MODEL)
    .difference(WasmFeatures::GC_TYPES);

/// Structural summary produced by [`validate_wasm_component_bytes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedWasmComponent {
    pub byte_len: usize,
    pub function_count: u32,
    pub data_segment_count: u32,
    pub nested_count: u32,
    pub imports: Vec<String>,
    pub exports: Vec<String>,
}

/// Verified on-disk `.wasm` artifact bytes and computed SHA-256 digest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedArtifact {
    pub sha256: String,
    pub bytes: Vec<u8>,
    pub summary: ValidatedWasmComponent,
}

/// Typed artifact loading and verification error with HTTP status mapping.
#[derive(Debug)]
pub enum ViewerArtifactError {
    InvalidDigest(String),
    NotFound(String),
    TooLarge { max_bytes: usize },
    DigestMismatch { expected: String, actual: String },
    InvalidPath(String),
    NotRegularFile(String),
    SymlinkRejected(String),
    InvalidComponent(String),
    Io(std::io::Error),
}

impl ViewerArtifactError {
    /// Maps this error to the canonical HTTP status code for artifact routes.
    pub fn http_status(&self) -> u16 {
        match self {
            Self::InvalidDigest(_) => 400,
            Self::NotFound(_) => 404,
            Self::TooLarge { .. } => 413,
            Self::DigestMismatch { .. }
            | Self::InvalidPath(_)
            | Self::NotRegularFile(_)
            | Self::SymlinkRejected(_)
            | Self::InvalidComponent(_)
            | Self::Io(_) => 500,
        }
    }
}

impl std::fmt::Display for ViewerArtifactError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidDigest(msg)
            | Self::NotFound(msg)
            | Self::InvalidPath(msg)
            | Self::NotRegularFile(msg)
            | Self::SymlinkRejected(msg)
            | Self::InvalidComponent(msg) => f.write_str(msg),
            Self::TooLarge { max_bytes } => {
                write!(f, "viewer module exceeds maximum size of {max_bytes} bytes")
            }
            Self::DigestMismatch { expected, actual } => write!(
                f,
                "viewer module SHA-256 mismatch: expected {expected}, actual {actual}"
            ),
            Self::Io(error) => write!(f, "viewer module I/O error: {error}"),
        }
    }
}

impl std::error::Error for ViewerArtifactError {}

/// Typed error for plugin-scoped HTTP proxy validation with HTTP status mapping.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProxyRouteError {
    InvalidAlias(String),
    InvalidRoute(String),
    PluginNotFound(String),
    Forbidden(String),
}

impl ProxyRouteError {
    pub fn http_status(&self) -> u16 {
        match self {
            Self::InvalidAlias(_) | Self::InvalidRoute(_) => 400,
            Self::Forbidden(_) => 403,
            Self::PluginNotFound(_) => 404,
        }
    }
}

impl std::fmt::Display for ProxyRouteError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidAlias(msg)
            | Self::InvalidRoute(msg)
            | Self::PluginNotFound(msg)
            | Self::Forbidden(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for ProxyRouteError {}

/// Validated route path and optional query string for a scoped plugin HTTP proxy request.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedProxyPath {
    pub route_path: String,
    pub query: Option<String>,
}

/// Parsed components of `/viewer-plugins/proxy/<alias>/<route_path>[?<query>]`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParsedProxyRoute<'a> {
    pub alias: &'a str,
    pub route_path: &'a str,
    pub query: Option<&'a str>,
    pub path_and_query: &'a str,
}

/// Validated metadata for a single `[[viewer_modules]]` entry of a plugin.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedViewerModule {
    pub module_id: String,
    pub path: String,
    pub sha256: String,
    pub byte_len: u64,
    pub summary: ValidatedWasmComponent,
}

/// Full per-plugin viewer module validation report.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginViewerValidation {
    pub validated: Vec<ValidatedViewerModule>,
    pub errors: Vec<ViewerModuleLoadError>,
    pub summaries: Vec<ViewerModuleSummary>,
}

/// Live artifact index entry used by [`ViewerModuleCatalog::read_artifact_bytes`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactEntry {
    pub plugin_id: String,
    pub plugin_alias: String,
    pub module_id: String,
    pub plugin_dir: PathBuf,
    pub rel_path: String,
    pub expected_sha256: String,
}

/// Returns `true` when `raw` is a canonical 64-character lowercase SHA-256 hex digest.
pub fn is_sha256_hex(raw: &str) -> bool {
    raw.len() == 64
        && raw
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// Returns `true` when `id` requires pinned `sha256` digests on every
/// `[[viewer_modules]]` entry (`Builtin` and `GitHub`; optional only on `LocalPath`).
pub fn requires_pinned_sha256(id: &CanonicalPluginId) -> bool {
    !matches!(id, CanonicalPluginId::LocalPath(_))
}

/// Returns `true` when a top-level component import name is in the frozen
/// `spatial:viewer/*@1.0.0` allowlist.
pub fn is_allowed_component_import(name: &str) -> bool {
    ALLOWED_COMPONENT_IMPORTS.contains(&name)
}

/// Streaming `wasmparser` pre-gate and full structural validation for a
/// viewer-side WebAssembly Component Model binary.
///
/// Enforces:
/// - `1..=16 MiB` binary size
/// - WebAssembly Component Model header (rejects core modules)
/// - Exact [`VIEWER_WASM_FEATURES`] bitmask
/// - `<= 2048` functions, `<= 4096` locals/fn, `<= 1024` data segments,
///   `<= 16` nested modules/components (`depth <= 8`)
/// - Zero core `start` sections and zero component `start` sections
/// - Zero WASI or non-`spatial:viewer/*@1.0.0` top-level imports
/// - Required `world plugin` top-level function exports (`init` and `on-event`)
pub fn validate_wasm_component_bytes(bytes: &[u8]) -> Result<ValidatedWasmComponent> {
    if bytes.is_empty() {
        bail!("viewer module artifact is empty");
    }
    if bytes.len() > MAX_VIEWER_MODULE_BYTES {
        bail!(
            "viewer module size {} exceeds hard limit of {} bytes",
            bytes.len(),
            MAX_VIEWER_MODULE_BYTES
        );
    }
    if !Parser::is_component(bytes) {
        bail!("viewer module must be a WebAssembly Component Model binary (core modules are rejected)");
    }

    let mut parser = Parser::new(0);
    parser.set_features(VIEWER_WASM_FEATURES);
    let mut validator = Validator::new_with_features(VIEWER_WASM_FEATURES);
    let mut func_allocs = FuncValidatorAllocations::default();

    let mut depth: u32 = 0;
    let mut nested_count: u32 = 0;
    let mut declared_functions: u32 = 0;
    let mut code_section_functions: u32 = 0;
    let mut seen_code_entries: u32 = 0;
    let mut data_count_segments: u32 = 0;
    let mut data_section_segments: u32 = 0;
    let mut seen_top_level_component = false;
    let mut imports = Vec::new();
    let mut exports = Vec::new();
    let mut has_init_export = false;
    let mut has_on_event_export = false;

    for payload in parser.parse_all(bytes) {
        let payload = payload.context("failed to parse WebAssembly component")?;
        match &payload {
            Payload::Version { encoding, .. } => {
                if depth == 0 {
                    if *encoding != Encoding::Component {
                        bail!("viewer module must be a WebAssembly Component Model binary");
                    }
                    seen_top_level_component = true;
                }
            }
            Payload::ModuleSection { .. } | Payload::ComponentSection { .. } => {
                nested_count = nested_count
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("nested module/component count overflow"))?;
                if nested_count > MAX_NESTED_MODULES_AND_COMPONENTS {
                    bail!(
                        "viewer module declares {nested_count} nested modules/components (max {MAX_NESTED_MODULES_AND_COMPONENTS})"
                    );
                }
                depth = depth
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("component nesting depth overflow"))?;
                if depth > MAX_NESTING_DEPTH {
                    bail!(
                        "viewer module nesting depth {depth} exceeds limit of {MAX_NESTING_DEPTH}"
                    );
                }
            }
            Payload::StartSection { .. } => {
                bail!("core `start` sections are forbidden in viewer modules");
            }
            Payload::ComponentStartSection { .. } => {
                bail!("component `start` sections are forbidden in viewer modules");
            }
            Payload::FunctionSection(reader) => {
                declared_functions = declared_functions
                    .checked_add(reader.count())
                    .ok_or_else(|| anyhow!("function count overflow"))?;
                if declared_functions > MAX_FUNCTIONS {
                    bail!(
                        "viewer module declares {declared_functions} functions (max {MAX_FUNCTIONS})"
                    );
                }
            }
            Payload::CodeSectionStart { count, .. } => {
                code_section_functions = code_section_functions
                    .checked_add(*count)
                    .ok_or_else(|| anyhow!("code section function count overflow"))?;
                if code_section_functions > MAX_FUNCTIONS {
                    bail!(
                        "viewer module code section declares {code_section_functions} functions (max {MAX_FUNCTIONS})"
                    );
                }
            }
            Payload::CodeSectionEntry(body) => {
                seen_code_entries = seen_code_entries
                    .checked_add(1)
                    .ok_or_else(|| anyhow!("code entry count overflow"))?;
                if seen_code_entries > MAX_FUNCTIONS {
                    bail!("viewer module has more than {MAX_FUNCTIONS} function bodies");
                }
                let locals_reader = body
                    .get_locals_reader()
                    .context("failed to read function locals")?;
                let mut total_locals: u32 = 0;
                for local in locals_reader {
                    let (count, _ty) = local.context("failed to decode function local")?;
                    total_locals = total_locals
                        .checked_add(count)
                        .ok_or_else(|| anyhow!("function local count overflow"))?;
                    if total_locals > MAX_LOCALS_PER_FUNCTION {
                        bail!(
                            "viewer module function declares {total_locals} locals (max {MAX_LOCALS_PER_FUNCTION})"
                        );
                    }
                }
            }
            Payload::DataCountSection { count, .. } => {
                data_count_segments = data_count_segments
                    .checked_add(*count)
                    .ok_or_else(|| anyhow!("data count overflow"))?;
                if data_count_segments > MAX_DATA_SEGMENTS {
                    bail!(
                        "viewer module declares {data_count_segments} data segments (max {MAX_DATA_SEGMENTS})"
                    );
                }
            }
            Payload::DataSection(reader) => {
                data_section_segments = data_section_segments
                    .checked_add(reader.count())
                    .ok_or_else(|| anyhow!("data segment count overflow"))?;
                if data_section_segments > MAX_DATA_SEGMENTS {
                    bail!(
                        "viewer module declares {data_section_segments} data segments (max {MAX_DATA_SEGMENTS})"
                    );
                }
            }
            Payload::MemorySection(reader) => {
                for memory in reader.clone() {
                    let memory = memory.context("failed to decode memory section")?;
                    if memory.memory64 {
                        bail!("memory64 is forbidden in viewer modules");
                    }
                    if memory.shared {
                        bail!("shared/threads memory is forbidden in viewer modules");
                    }
                    if memory.initial > MAX_INITIAL_MEMORY_PAGES {
                        bail!(
                            "viewer module initial memory {} pages exceeds limit of {MAX_INITIAL_MEMORY_PAGES} pages",
                            memory.initial
                        );
                    }
                }
            }
            Payload::TableSection(reader) => {
                for table in reader.clone() {
                    let table = table.context("failed to decode table section")?;
                    if table.ty.initial > MAX_INITIAL_TABLE_ELEMENTS {
                        bail!(
                            "viewer module initial table size {} exceeds limit of {MAX_INITIAL_TABLE_ELEMENTS}",
                            table.ty.initial
                        );
                    }
                }
            }
            Payload::ComponentImportSection(reader) if depth == 0 => {
                for import in reader.clone() {
                    let import = import.context("failed to decode component import")?;
                    let name = import.name.0;
                    if name.starts_with("wasi:") {
                        bail!("viewer module imports forbidden WASI interface `{name}`");
                    }
                    match import.ty {
                        ComponentTypeRef::Instance(_) => {
                            if !is_allowed_component_import(name) {
                                bail!(
                                    "viewer module imports unsupported interface `{name}` (only `spatial:viewer/*@1.0.0` imports are permitted)"
                                );
                            }
                            imports.push(name.to_owned());
                        }
                        ComponentTypeRef::Type(TypeBounds::Eq(_)) => {
                            if !ALLOWED_COMPONENT_TYPE_IMPORTS.contains(&name) {
                                bail!(
                                    "viewer module imports unsupported type `{name}` for `{SUPPORTED_VIEWER_WIT_WORLD}`"
                                );
                            }
                        }
                        other => {
                            bail!(
                                "viewer module imports unsupported item `{name}` with kind `{other:?}`"
                            );
                        }
                    }
                }
            }
            Payload::ComponentExportSection(reader) if depth == 0 => {
                for export in reader.clone() {
                    let export = export.context("failed to decode component export")?;
                    let name = export.name.0;
                    match (name, export.kind) {
                        ("init", ComponentExternalKind::Func) => has_init_export = true,
                        ("on-event", ComponentExternalKind::Func) => has_on_event_export = true,
                        _ => {}
                    }
                    exports.push(name.to_owned());
                }
            }
            Payload::End(_) => {
                depth = depth.saturating_sub(1);
            }
            _ => {}
        }

        if let ValidPayload::Func(func_to_validate, body) = validator
            .payload(&payload)
            .context("WebAssembly component validation failed")?
        {
            let mut func_validator = func_to_validate.into_validator(func_allocs);
            func_validator
                .validate(&body)
                .context("WebAssembly function body validation failed")?;
            func_allocs = func_validator.into_allocations();
        }
    }

    if !seen_top_level_component {
        bail!("viewer module is missing a WebAssembly component header");
    }
    if !(has_init_export && has_on_event_export) {
        bail!("viewer module must export both `init` and `on-event` functions");
    }

    Ok(ValidatedWasmComponent {
        byte_len: bytes.len(),
        function_count: declared_functions.max(seen_code_entries),
        data_segment_count: data_section_segments.max(data_count_segments),
        nested_count,
        imports,
        exports,
    })
}

/// Validates that `rel_path` is a clean, relative, ASCII `.wasm` path with no
/// traversal, drive prefix, or control characters.
fn validate_rel_wasm_path(rel_path: &str) -> std::result::Result<&Path, ViewerArtifactError> {
    if rel_path.is_empty()
        || !rel_path.is_ascii()
        || rel_path.starts_with('/')
        || rel_path.ends_with('/')
        || rel_path.contains('\\')
        || rel_path.contains(':')
        || !rel_path.ends_with(".wasm")
    {
        return Err(ViewerArtifactError::InvalidPath(format!(
            "invalid viewer module relative path `{rel_path}`"
        )));
    }
    for segment in rel_path.split('/') {
        if segment.is_empty()
            || matches!(segment, "." | "..")
            || segment.bytes().any(|b| b.is_ascii_control())
        {
            return Err(ViewerArtifactError::InvalidPath(format!(
                "invalid viewer module path segment in `{rel_path}`"
            )));
        }
    }
    let path = Path::new(rel_path);
    if !path
        .components()
        .all(|component| matches!(component, Component::Normal(_)))
    {
        return Err(ViewerArtifactError::InvalidPath(format!(
            "viewer module path `{rel_path}` must contain only normal components"
        )));
    }
    Ok(path)
}

/// Opens a viewer module `.wasm` file inside `plugin_dir` using symlink-safe
/// `open_approved`, verifies it is a regular file (`metadata().is_file()`),
/// enforces a streaming `<= 16 MiB` read, computes its SHA-256 digest, verifies
/// `expected_sha256` when supplied, and validates the bytes via
/// [`validate_wasm_component_bytes`].
pub fn open_and_verify_artifact(
    plugin_dir: &Path,
    rel_path: &str,
    expected_sha256: Option<&str>,
) -> std::result::Result<VerifiedArtifact, ViewerArtifactError> {
    let rel = validate_rel_wasm_path(rel_path)?;
    if let Some(expected) = expected_sha256 {
        if !is_sha256_hex(expected) {
            return Err(ViewerArtifactError::InvalidDigest(format!(
                "invalid expected sha256 digest `{expected}`"
            )));
        }
    }

    let root = plugin_dir.canonicalize().map_err(ViewerArtifactError::Io)?;
    if !root.is_dir() {
        return Err(ViewerArtifactError::InvalidPath(format!(
            "plugin directory `{}` is not a directory",
            root.display()
        )));
    }

    // Reject symlinks and non-regular targets on every component under `root`
    // before opening (defends Windows junctions as well as Unix symlinks).
    let mut current = root.clone();
    let mut components = rel.components().peekable();
    while let Some(Component::Normal(part)) = components.next() {
        current.push(part);
        let meta = match fs::symlink_metadata(&current) {
            Ok(meta) => meta,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
                return Err(ViewerArtifactError::NotFound(format!(
                    "viewer module file `{rel_path}` not found"
                )));
            }
            Err(error) => return Err(ViewerArtifactError::Io(error)),
        };
        if meta.file_type().is_symlink() {
            return Err(ViewerArtifactError::SymlinkRejected(format!(
                "viewer module path `{rel_path}` traverses a symbolic link"
            )));
        }
        if components.peek().is_some() {
            if !meta.is_dir() {
                return Err(ViewerArtifactError::InvalidPath(format!(
                    "viewer module parent `{}` is not a directory",
                    current.display()
                )));
            }
        } else if !meta.is_file() {
            return Err(ViewerArtifactError::NotRegularFile(format!(
                "viewer module `{rel_path}` is not a regular file"
            )));
        }
    }

    let contained = contained_path(&root, rel, false)
        .map_err(|error| ViewerArtifactError::InvalidPath(error.to_string()))?;
    let canonical_target = contained.canonicalize().map_err(ViewerArtifactError::Io)?;
    if !canonical_target.starts_with(&root) || canonical_target != contained {
        return Err(ViewerArtifactError::SymlinkRejected(format!(
            "viewer module `{rel_path}` traverses a symbolic link or escapes plugin directory"
        )));
    }
    if !contained.components().all(|component| {
        matches!(
            component,
            Component::Prefix(_) | Component::RootDir | Component::Normal(_)
        )
    }) {
        return Err(ViewerArtifactError::InvalidPath(format!(
            "viewer module path `{}` contains disallowed components",
            contained.display()
        )));
    }

    let mut file = match open_approved(&contained) {
        Ok(file) => file,
        Err(error) => {
            #[cfg(unix)]
            if error.raw_os_error() == Some(libc::ELOOP) {
                return Err(ViewerArtifactError::SymlinkRejected(format!(
                    "viewer module `{rel_path}` resolved through a symbolic link"
                )));
            }
            if error.kind() == std::io::ErrorKind::NotFound {
                return Err(ViewerArtifactError::NotFound(format!(
                    "viewer module file `{rel_path}` not found"
                )));
            }
            return Err(ViewerArtifactError::Io(error));
        }
    };

    let opened_meta = file.metadata().map_err(ViewerArtifactError::Io)?;
    if !opened_meta.is_file() {
        return Err(ViewerArtifactError::NotRegularFile(format!(
            "opened viewer module `{rel_path}` is not a regular file"
        )));
    }
    if opened_meta.len() > MAX_VIEWER_MODULE_BYTES as u64 {
        return Err(ViewerArtifactError::TooLarge {
            max_bytes: MAX_VIEWER_MODULE_BYTES,
        });
    }

    let capacity = usize::try_from(opened_meta.len())
        .unwrap_or(MAX_VIEWER_MODULE_BYTES)
        .min(MAX_VIEWER_MODULE_BYTES);
    let mut bytes = Vec::with_capacity(capacity);
    let mut hasher = Sha256::new();
    let mut limited = (&mut file).take((MAX_VIEWER_MODULE_BYTES as u64).saturating_add(1));
    let mut buf = [0_u8; 64 * 1024];
    loop {
        let count = limited.read(&mut buf).map_err(ViewerArtifactError::Io)?;
        if count == 0 {
            break;
        }
        if bytes.len().saturating_add(count) > MAX_VIEWER_MODULE_BYTES {
            return Err(ViewerArtifactError::TooLarge {
                max_bytes: MAX_VIEWER_MODULE_BYTES,
            });
        }
        hasher.update(&buf[..count]);
        bytes.extend_from_slice(&buf[..count]);
    }

    let actual_sha256 = hex::encode(hasher.finalize());
    if let Some(expected) = expected_sha256 {
        if actual_sha256 != expected {
            return Err(ViewerArtifactError::DigestMismatch {
                expected: expected.to_owned(),
                actual: actual_sha256,
            });
        }
    }

    let summary = validate_wasm_component_bytes(&bytes)
        .map_err(|error| ViewerArtifactError::InvalidComponent(format!("{error:#}")))?;

    Ok(VerifiedArtifact {
        sha256: actual_sha256,
        bytes,
        summary,
    })
}

fn effective_module_label(decl: &ViewerModuleDecl) -> String {
    if decl.label.trim().is_empty() {
        decl.id.clone()
    } else {
        decl.label.clone()
    }
}

/// Validates every `[[viewer_modules]]` entry declared by `plugin` and returns
/// a complete report of validated modules, errors, and UI summaries.
pub fn validate_plugin_modules(plugin: &Plugin) -> PluginViewerValidation {
    let mut validated = Vec::new();
    let mut errors = Vec::new();
    let mut summaries = Vec::new();

    for decl in &plugin.manifest.viewer_modules {
        let label = effective_module_label(decl);
        if decl.wit_world != SUPPORTED_VIEWER_WIT_WORLD {
            let message = format!(
                "unsupported wit_world `{}` (expected `{SUPPORTED_VIEWER_WIT_WORLD}`)",
                decl.wit_world
            );
            errors.push(ViewerModuleLoadError {
                plugin_id: plugin.id.to_string(),
                plugin_alias: plugin.alias.to_string(),
                module_id: decl.id.clone(),
                message: message.clone(),
            });
            summaries.push(ViewerModuleSummary {
                id: decl.id.clone(),
                label,
                surfaces: decl.surfaces.clone(),
                error: Some(message),
            });
            continue;
        }
        if requires_pinned_sha256(&plugin.id) && decl.sha256.is_none() {
            let message = format!(
                "viewer module `{}` of {} requires a pinned sha256 digest",
                decl.id, plugin.id
            );
            errors.push(ViewerModuleLoadError {
                plugin_id: plugin.id.to_string(),
                plugin_alias: plugin.alias.to_string(),
                module_id: decl.id.clone(),
                message: message.clone(),
            });
            summaries.push(ViewerModuleSummary {
                id: decl.id.clone(),
                label,
                surfaces: decl.surfaces.clone(),
                error: Some(message),
            });
            continue;
        }
        match open_and_verify_artifact(&plugin.dir, &decl.path, decl.sha256.as_deref()) {
            Ok(artifact) => {
                validated.push(ValidatedViewerModule {
                    module_id: decl.id.clone(),
                    path: decl.path.clone(),
                    sha256: artifact.sha256,
                    byte_len: artifact.bytes.len() as u64,
                    summary: artifact.summary,
                });
                summaries.push(ViewerModuleSummary {
                    id: decl.id.clone(),
                    label,
                    surfaces: decl.surfaces.clone(),
                    error: None,
                });
            }
            Err(error) => {
                let message = error.to_string();
                errors.push(ViewerModuleLoadError {
                    plugin_id: plugin.id.to_string(),
                    plugin_alias: plugin.alias.to_string(),
                    module_id: decl.id.clone(),
                    message: message.clone(),
                });
                summaries.push(ViewerModuleSummary {
                    id: decl.id.clone(),
                    label,
                    surfaces: decl.surfaces.clone(),
                    error: Some(message),
                });
            }
        }
    }

    PluginViewerValidation {
        validated,
        errors,
        summaries,
    }
}

/// Strictly validates all `[[viewer_modules]]` of `plugin`, failing if any
/// module is unpinned (for `Builtin`/`GitHub`), missing, tampered, or invalid.
pub fn validate_plugin(plugin: &Plugin) -> Result<Vec<ValidatedViewerModule>> {
    let report = validate_plugin_modules(plugin);
    if !report.errors.is_empty() {
        let joined = report
            .errors
            .iter()
            .map(|err| format!("{}: {}", err.module_id, err.message))
            .collect::<Vec<_>>()
            .join("; ");
        bail!(
            "viewer module validation failed for {}: {joined}",
            plugin.id
        );
    }
    Ok(report.validated)
}

/// Verifies that every `[[viewer_modules]]` entry in `manifest` matches the
/// lockfile's pinned `locked_digests` map AND passes on-disk SHA-256 and
/// `wasmparser` validation.
pub fn verify_locked_viewer_modules(
    plugin_dir: &Path,
    id: &CanonicalPluginId,
    manifest: &PluginManifest,
    locked_digests: &BTreeMap<String, String>,
) -> Result<Vec<ValidatedViewerModule>> {
    if locked_digests.len() != manifest.viewer_modules.len() {
        bail!(
            "lockfile viewer_module_digests for {id} has {} entries, manifest declares {}",
            locked_digests.len(),
            manifest.viewer_modules.len()
        );
    }
    let mut validated = Vec::with_capacity(manifest.viewer_modules.len());
    for decl in &manifest.viewer_modules {
        let manifest_sha = decl.sha256.as_deref().ok_or_else(|| {
            anyhow!(
                "viewer module `{}` of {id} is missing a pinned sha256 in spatial-plugin.toml",
                decl.id
            )
        })?;
        let locked_sha = locked_digests.get(&decl.id).ok_or_else(|| {
            anyhow!(
                "viewer module `{}` of {id} is missing from plugins.lock.toml",
                decl.id
            )
        })?;
        if !is_sha256_hex(locked_sha) || locked_sha != manifest_sha {
            bail!(
                "viewer module `{}` of {id} digest in manifest ({manifest_sha}) does not match lockfile ({locked_sha})",
                decl.id
            );
        }
        let artifact = open_and_verify_artifact(plugin_dir, &decl.path, Some(locked_sha))
            .map_err(|error| anyhow!("viewer module `{}` of {id}: {error}", decl.id))?;
        validated.push(ValidatedViewerModule {
            module_id: decl.id.clone(),
            path: decl.path.clone(),
            sha256: artifact.sha256,
            byte_len: artifact.bytes.len() as u64,
            summary: artifact.summary,
        });
    }
    Ok(validated)
}

/// Formats the canonical strong ETag (`"<rev>"`) for `GET /viewer-plugins`.
pub fn list_etag(rev: u64) -> String {
    format!("\"{rev}\"")
}

/// Formats the canonical strong ETag (`"<sha256>"`) for an immutable artifact.
pub fn artifact_etag(sha256: &str) -> String {
    format!("\"{sha256}\"")
}

/// Evaluates an HTTP `If-None-Match` header against `etag` (supporting weak
/// `W/"..."`, comma-separated lists, and `*`).
pub fn etag_matches(if_none_match: Option<&str>, etag: &str) -> bool {
    let Some(header) = if_none_match else {
        return false;
    };
    fn normalize(tag: &str) -> &str {
        let trimmed = tag.trim();
        trimmed.strip_prefix("W/").unwrap_or(trimmed).trim()
    }
    let target = normalize(etag);
    header.split(',').any(|candidate| {
        let candidate = candidate.trim();
        candidate == "*" || normalize(candidate) == target
    })
}

/// Extracts `<sha256>` from `/viewer-plugins/artifacts/<sha256>`.
/// Returns `None` if `path` does not begin with [`VIEWER_ARTIFACTS_PREFIX`].
pub fn parse_artifact_route(path: &str) -> Option<&str> {
    path.strip_prefix(VIEWER_ARTIFACTS_PREFIX)
}

/// Parses a raw request URL targeting `/viewer-plugins/proxy/<alias>/<path>[?<query>]`.
///
/// Returns `Ok(None)` when the URL is not a viewer-plugin proxy path,
/// `Ok(Some(...))` when the prefix and alias syntax are valid, or `Err(...)`
/// when the URL starts with `/viewer-plugins/proxy` but is malformed.
pub fn parse_proxy_route(
    raw_url: &str,
) -> std::result::Result<Option<ParsedProxyRoute<'_>>, ProxyRouteError> {
    let (url_path, query) = match raw_url.split_once('?') {
        Some((left, right)) => (left, Some(right)),
        None => (raw_url, None),
    };
    if url_path == "/viewer-plugins/proxy" {
        return Err(ProxyRouteError::InvalidRoute(
            "viewer plugin proxy URL must include `<alias>/<path>`".to_owned(),
        ));
    }
    let Some(rest) = url_path.strip_prefix(VIEWER_PROXY_PREFIX) else {
        return Ok(None);
    };
    let Some(slash) = rest.find('/') else {
        return Err(ProxyRouteError::InvalidRoute(
            "viewer plugin proxy URL must include a route path after `<alias>`".to_owned(),
        ));
    };
    let alias = &rest[..slash];
    validate_proxy_alias(alias)?;
    let route_path = &rest[slash..];
    let raw_rest = raw_url
        .strip_prefix(VIEWER_PROXY_PREFIX)
        .unwrap_or(route_path);
    let path_and_query = &raw_rest[slash..];
    Ok(Some(ParsedProxyRoute {
        alias,
        route_path,
        query,
        path_and_query,
    }))
}

fn validate_proxy_alias(alias: &str) -> std::result::Result<(), ProxyRouteError> {
    if alias.is_empty()
        || alias.len() > 64
        || !alias.bytes().all(|byte| {
            byte.is_ascii_lowercase() || byte.is_ascii_digit() || matches!(byte, b'-' | b'_')
        })
    {
        return Err(ProxyRouteError::InvalidAlias(format!(
            "invalid viewer plugin alias `{alias}`"
        )));
    }
    Ok(())
}

/// Validates a viewer-plugin scoped HTTP proxy request `(method, path)` against
/// `manifest.permissions.viewer_plugin_http` (and `manifest.http_routes`).
///
/// Rejects path traversal (`..`, `.`), backslashes (`\`), percent-encoded
/// traversal (`%2e%2e`, `%2f`, `%5c`), double-encoding (`%25...`), ASCII/Unicode
/// control characters, fragments (`#`), whitespace, empty segments (`//`),
/// oversized queries, and any `(method, route_path)` outside the plugin's
/// explicit `permissions.viewer_plugin_http` allowlist subset.
pub fn validate_scoped_proxy_route(
    manifest: &PluginManifest,
    method: HttpMethod,
    path: &str,
) -> std::result::Result<ValidatedProxyPath, ProxyRouteError> {
    if !path.is_ascii()
        || path.contains('#')
        || path.contains('\\')
        || path
            .bytes()
            .any(|byte| byte.is_ascii_control() || byte.is_ascii_whitespace())
    {
        return Err(ProxyRouteError::InvalidRoute(
            "viewer plugin proxy path contains forbidden characters".to_owned(),
        ));
    }

    let (route_path, query) = match path.split_once('?') {
        Some((left, right)) => (left, Some(right)),
        None => (path, None),
    };
    if let Some(q) = query {
        if q.len() > MAX_PROXY_QUERY_BYTES {
            return Err(ProxyRouteError::InvalidRoute(format!(
                "viewer plugin proxy query exceeds {MAX_PROXY_QUERY_BYTES} bytes"
            )));
        }
    }

    let Some(tail) = route_path.strip_prefix('/') else {
        return Err(ProxyRouteError::InvalidRoute(
            "viewer plugin proxy path must start with '/'".to_owned(),
        ));
    };
    if tail.is_empty() {
        return Err(ProxyRouteError::InvalidRoute(
            "viewer plugin proxy path must include at least one segment".to_owned(),
        ));
    }
    for segment in tail.split('/') {
        if segment.is_empty() || matches!(segment, "." | "..") {
            return Err(ProxyRouteError::InvalidRoute(
                "viewer plugin proxy path contains empty or dot segment".to_owned(),
            ));
        }
        let decoded = strict_percent_decode(segment)?;
        if decoded.is_empty()
            || matches!(decoded.as_str(), "." | "..")
            || decoded.bytes().any(|byte| {
                matches!(byte, b'/' | b'\\' | b'%' | b'?' | b'#')
                    || byte.is_ascii_control()
                    || byte.is_ascii_whitespace()
            })
            || decoded.chars().any(char::is_control)
        {
            return Err(ProxyRouteError::InvalidRoute(
                "viewer plugin proxy path contains forbidden encoded segment".to_owned(),
            ));
        }
    }

    if !manifest.has_host_worker() || manifest.viewer_modules.is_empty() {
        return Err(ProxyRouteError::Forbidden(
            "plugin does not expose viewer-scoped backend HTTP routes".to_owned(),
        ));
    }

    let permitted = manifest
        .permissions
        .viewer_plugin_http
        .iter()
        .any(|route| route.matches(method, route_path));
    if !permitted {
        return Err(ProxyRouteError::Forbidden(format!(
            "route `{} {route_path}` is not allowed by permissions.viewer_plugin_http",
            method.as_str()
        )));
    }

    let declared = manifest
        .http_routes
        .iter()
        .any(|route| route.matches(method, route_path));
    if !declared {
        return Err(ProxyRouteError::Forbidden(format!(
            "route `{} {route_path}` is not declared in plugin http_routes",
            method.as_str()
        )));
    }

    Ok(ValidatedProxyPath {
        route_path: route_path.to_owned(),
        query: query.map(str::to_owned),
    })
}

/// Resolves an enabled plugin by `alias` and validates `(method, path_and_query)`
/// strictly against that plugin's own `permissions.viewer_plugin_http` subset.
pub fn resolve_scoped_proxy_target<'a>(
    plugins: &'a [Plugin],
    alias: &str,
    method: HttpMethod,
    path_and_query: &str,
) -> std::result::Result<(&'a Plugin, ValidatedProxyPath), ProxyRouteError> {
    validate_proxy_alias(alias)?;
    let plugin = plugins
        .iter()
        .find(|plugin| plugin.enabled && plugin.alias.as_str() == alias)
        .ok_or_else(|| {
            ProxyRouteError::PluginNotFound(format!("enabled plugin alias `{alias}` not found"))
        })?;
    let validated = validate_scoped_proxy_route(&plugin.manifest, method, path_and_query)?;
    Ok((plugin, validated))
}

fn strict_percent_decode(segment: &str) -> std::result::Result<String, ProxyRouteError> {
    let bytes = segment.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut idx = 0;
    while idx < bytes.len() {
        if bytes[idx] == b'%' {
            if idx + 2 >= bytes.len() {
                return Err(ProxyRouteError::InvalidRoute(
                    "malformed percent-encoding in viewer plugin proxy path".to_owned(),
                ));
            }
            let hi = hex_nibble(bytes[idx + 1]).ok_or_else(|| {
                ProxyRouteError::InvalidRoute(
                    "malformed percent-encoding in viewer plugin proxy path".to_owned(),
                )
            })?;
            let lo = hex_nibble(bytes[idx + 2]).ok_or_else(|| {
                ProxyRouteError::InvalidRoute(
                    "malformed percent-encoding in viewer plugin proxy path".to_owned(),
                )
            })?;
            out.push((hi << 4) | lo);
            idx += 3;
        } else {
            out.push(bytes[idx]);
            idx += 1;
        }
    }
    String::from_utf8(out).map_err(|_| {
        ProxyRouteError::InvalidRoute(
            "non-UTF-8 percent-encoded viewer plugin proxy segment".to_owned(),
        )
    })
}

fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

/// Snapshot of validated viewer-side Wasm modules and their digest-addressed
/// artifact index built from the host's live plugin set.
#[derive(Debug, Clone)]
pub struct ViewerModuleCatalog {
    revision: u64,
    etag: String,
    response: ViewerModulesListResponse,
    artifacts: BTreeMap<String, Vec<ArtifactEntry>>,
    plugin_summaries: BTreeMap<String, Vec<ViewerModuleSummary>>,
}

impl ViewerModuleCatalog {
    /// Builds a deterministic catalog snapshot from `plugins` at `revision`.
    ///
    /// Only **enabled** plugins are validated, listed in `ViewerModulesListResponse`,
    /// and indexed for `/viewer-plugins/artifacts/<sha256>`. Disabled plugins
    /// never expose artifacts.
    pub fn from_plugins<'a>(rev: u64, plugins: impl IntoIterator<Item = &'a Plugin>) -> Self {
        let mut sorted: Vec<&Plugin> = plugins.into_iter().collect();
        sorted.sort_by_key(|plugin| plugin.id.to_string());

        let mut modules = Vec::new();
        let mut errors = Vec::new();
        let mut artifacts: BTreeMap<String, Vec<ArtifactEntry>> = BTreeMap::new();
        let mut plugin_summaries: BTreeMap<String, Vec<ViewerModuleSummary>> = BTreeMap::new();

        for plugin in sorted {
            if plugin.manifest.viewer_modules.is_empty() {
                continue;
            }
            let plugin_id = plugin.id.to_string();
            let plugin_alias = plugin.alias.to_string();
            if !plugin.enabled {
                let summaries = plugin
                    .manifest
                    .viewer_modules
                    .iter()
                    .map(|decl| ViewerModuleSummary {
                        id: decl.id.clone(),
                        label: effective_module_label(decl),
                        surfaces: decl.surfaces.clone(),
                        error: None,
                    })
                    .collect();
                plugin_summaries.insert(plugin_id, summaries);
                continue;
            }

            let report = validate_plugin_modules(plugin);
            plugin_summaries.insert(plugin_id.clone(), report.summaries);
            errors.extend(report.errors);

            let permissions = plugin.manifest.permissions.display_lines();
            let backend_actions: Vec<String> = plugin
                .manifest
                .permissions
                .viewer_dispatch_actions
                .iter()
                .map(|action_id| format!("{plugin_alias}::{action_id}"))
                .collect();
            let backend_http_routes: Vec<ViewerHttpRoute> = plugin
                .manifest
                .permissions
                .viewer_plugin_http
                .iter()
                .map(|route| ViewerHttpRoute {
                    prefix: route.prefix.clone(),
                    methods: route
                        .methods
                        .iter()
                        .map(|method| method.as_str().to_owned())
                        .collect(),
                })
                .collect();

            for validated in report.validated {
                let Some(decl) = plugin
                    .manifest
                    .viewer_modules
                    .iter()
                    .find(|decl| decl.id == validated.module_id)
                else {
                    continue;
                };
                let descriptor = ViewerModuleDescriptor {
                    plugin_id: plugin_id.clone(),
                    plugin_alias: plugin_alias.clone(),
                    plugin_name: plugin.manifest.name.clone(),
                    plugin_version: plugin.manifest.version.to_string(),
                    plugin_runtime: plugin.manifest.runtime,
                    module_id: decl.id.clone(),
                    qualified_id: format!("{plugin_alias}::{}", decl.id),
                    label: effective_module_label(decl),
                    description: decl.description.clone(),
                    wit_world: decl.wit_world.clone(),
                    sha256: validated.sha256.clone(),
                    byte_len: validated.byte_len,
                    surfaces: decl.surfaces.clone(),
                    permissions: permissions.clone(),
                    limits: decl.limits.clamped(),
                    default_visible: decl.default_visible,
                    config_rev: plugin.config_rev,
                    settings: plugin.settings.clone(),
                    artifact_url: format!("{VIEWER_ARTIFACTS_PREFIX}{}", validated.sha256),
                    backend_actions: backend_actions.clone(),
                    backend_http_routes: backend_http_routes.clone(),
                };
                modules.push(descriptor);
                artifacts
                    .entry(validated.sha256.clone())
                    .or_default()
                    .push(ArtifactEntry {
                        plugin_id: plugin_id.clone(),
                        plugin_alias: plugin_alias.clone(),
                        module_id: decl.id.clone(),
                        plugin_dir: plugin.dir.clone(),
                        rel_path: decl.path.clone(),
                        expected_sha256: validated.sha256,
                    });
            }
        }

        let etag = list_etag(rev);
        Self {
            revision: rev,
            etag,
            response: ViewerModulesListResponse {
                rev,
                modules,
                errors,
            },
            artifacts,
            plugin_summaries,
        }
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    pub fn etag(&self) -> &str {
        &self.etag
    }

    pub fn list_response(&self) -> &ViewerModulesListResponse {
        &self.response
    }

    pub fn matches_if_none_match(&self, header: Option<&str>) -> bool {
        etag_matches(header, &self.etag)
    }

    pub fn artifact_entry(&self, sha256: &str) -> Option<&ArtifactEntry> {
        self.artifacts
            .get(sha256)
            .and_then(|entries| entries.first())
    }

    pub fn summaries_for_plugin(&self, plugin_id: &str) -> &[ViewerModuleSummary] {
        self.plugin_summaries
            .get(plugin_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }

    /// Reads and live-verifies the `.wasm` bytes for `sha256` from the indexed
    /// enabled plugin directories, defeating TOCTOU disk tampering and symlink swaps.
    /// When multiple enabled plugins provide the same digest, tries each candidate
    /// provider so tampering or deletion in one does not break an intact sibling.
    pub fn read_artifact_bytes(
        &self,
        sha256: &str,
    ) -> std::result::Result<Vec<u8>, ViewerArtifactError> {
        if !is_sha256_hex(sha256) {
            return Err(ViewerArtifactError::InvalidDigest(format!(
                "invalid viewer artifact sha256 `{sha256}`"
            )));
        }
        let entries = self.artifacts.get(sha256).ok_or_else(|| {
            ViewerArtifactError::NotFound(format!("viewer module artifact `{sha256}` not found"))
        })?;
        let mut last_err = None;
        for entry in entries {
            match open_and_verify_artifact(
                &entry.plugin_dir,
                &entry.rel_path,
                Some(&entry.expected_sha256),
            ) {
                Ok(verified) => return Ok(verified.bytes),
                Err(error) => last_err = Some(error),
            }
        }
        Err(last_err.unwrap_or_else(|| {
            ViewerArtifactError::NotFound(format!("viewer module artifact `{sha256}` not found"))
        }))
    }
}

#[derive(Default)]
struct ViewerModuleCacheState {
    epoch: u64,
    catalog: Option<Arc<ViewerModuleCatalog>>,
}

/// Thread-safe revision-keyed cache for [`ViewerModuleCatalog`] so `Host`
/// rebuilds the catalog only when `Supervisor::plugins_rev()` advances.
#[derive(Default)]
pub struct ViewerModuleCache {
    cached: Mutex<ViewerModuleCacheState>,
}

impl ViewerModuleCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns the cached catalog when `rev` matches, otherwise calls
    /// `load_plugins` outside the lock and rebuilds a fresh snapshot.
    pub fn snapshot(
        &self,
        rev: u64,
        load_plugins: impl FnOnce() -> Result<Vec<Plugin>>,
    ) -> Result<Arc<ViewerModuleCatalog>> {
        self.snapshot_atomic(rev, || load_plugins().map(|plugins| (rev, plugins)))
    }

    /// Returns the cached catalog when `fast_rev` matches; on cache miss, calls
    /// `load_plugins_with_rev` to obtain `(actual_rev, plugins)` atomically from
    /// the supervisor so the ETag revision and catalog contents can never skew.
    pub fn snapshot_atomic(
        &self,
        fast_rev: u64,
        load_plugins_with_rev: impl FnOnce() -> Result<(u64, Vec<Plugin>)>,
    ) -> Result<Arc<ViewerModuleCatalog>> {
        let captured_epoch = {
            let guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
            if let Some(existing) = guard
                .catalog
                .as_ref()
                .filter(|cat| cat.revision() == fast_rev)
            {
                return Ok(Arc::clone(existing));
            }
            guard.epoch
        };
        let (actual_rev, plugins) = load_plugins_with_rev()?;
        let fresh = Arc::new(ViewerModuleCatalog::from_plugins(
            actual_rev,
            plugins.iter(),
        ));
        let mut guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        if guard.epoch == captured_epoch
            && guard
                .catalog
                .as_ref()
                .is_none_or(|existing| existing.revision() < actual_rev)
        {
            guard.catalog = Some(Arc::clone(&fresh));
        }
        Ok(fresh)
    }

    /// Drops the cached snapshot and bumps the invalidation epoch so in-flight
    /// pre-invalidation rebuilds cannot re-populate stale state.
    pub fn invalidate(&self) {
        let mut guard = self.cached.lock().unwrap_or_else(|e| e.into_inner());
        guard.epoch = guard.epoch.wrapping_add(1);
        guard.catalog = None;
    }
}

/// Pure-Rust WebAssembly Component Model test binary builders used by
/// `viewer_modules` and `pkgmgr` unit tests without requiring external toolchains.
#[cfg(test)]
pub(crate) mod test_wasm {
    use super::*;

    fn push_uleb(out: &mut Vec<u8>, mut value: u32) {
        loop {
            let mut byte = (value & 0x7f) as u8;
            value >>= 7;
            if value != 0 {
                byte |= 0x80;
            }
            out.push(byte);
            if value == 0 {
                break;
            }
        }
    }

    fn push_section(out: &mut Vec<u8>, id: u8, payload: &[u8]) {
        out.push(id);
        push_uleb(out, payload.len() as u32);
        out.extend_from_slice(payload);
    }

    fn push_name(out: &mut Vec<u8>, name: &str) {
        push_uleb(out, name.len() as u32);
        out.extend_from_slice(name.as_bytes());
    }

    fn push_comp_extern_name(out: &mut Vec<u8>, name: &str) {
        out.push(0x00);
        push_name(out, name);
    }

    #[derive(Default)]
    pub(crate) struct CoreModuleSpec {
        pub func_count: u32,
        pub locals_in_first_fn: u32,
        pub data_segment_count: u32,
        pub has_start_section: bool,
        pub memory_count: u32,
        pub memory_initial_pages: u32,
        pub memory64: bool,
        pub shared_memory: bool,
        pub use_tail_call: bool,
        pub use_simd_and_bulk_memory: bool,
        pub use_relaxed_simd: bool,
        pub export_init_and_on_event: bool,
    }

    /// Builds a valid core WebAssembly module matching `spec`.
    pub(crate) fn build_core_module(spec: &CoreModuleSpec) -> Vec<u8> {
        let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
        let fn_count = spec.func_count.max(if spec.export_init_and_on_event {
            2
        } else if spec.has_start_section || spec.use_tail_call {
            1
        } else {
            0
        });

        // Section 1: Type section — 1 function type `() -> ()`.
        if fn_count > 0 {
            push_section(&mut out, 0x01, &[0x01, 0x60, 0x00, 0x00]);
        }

        // Section 3: Function section.
        if fn_count > 0 {
            let mut funcs = Vec::new();
            push_uleb(&mut funcs, fn_count);
            funcs.extend(std::iter::repeat_n(0x00, fn_count as usize));
            push_section(&mut out, 0x03, &funcs);
        }

        // Section 5: Memory section.
        let mem_count = if spec.data_segment_count > 0 || spec.use_simd_and_bulk_memory {
            spec.memory_count.max(1)
        } else {
            spec.memory_count
        };
        if mem_count > 0 {
            let mut mems = Vec::new();
            push_uleb(&mut mems, mem_count);
            for _ in 0..mem_count {
                let mut flags = 0x00_u8;
                if spec.shared_memory {
                    flags |= 0x03; // has_max + shared
                }
                if spec.memory64 {
                    flags |= 0x04;
                }
                mems.push(flags);
                let init = spec.memory_initial_pages.max(1);
                push_uleb(&mut mems, init);
                if spec.shared_memory {
                    push_uleb(&mut mems, init.max(2));
                }
            }
            push_section(&mut out, 0x05, &mems);
        }

        // Section 7: Export section.
        if spec.export_init_and_on_event {
            let mut exports = Vec::new();
            push_uleb(&mut exports, 2);
            push_name(&mut exports, "init");
            exports.push(0x00); // func
            push_uleb(&mut exports, 0);
            push_name(&mut exports, "on-event");
            exports.push(0x00); // func
            push_uleb(&mut exports, 1);
            push_section(&mut out, 0x07, &exports);
        }

        // Section 8: Start section.
        if spec.has_start_section {
            let mut start = Vec::new();
            push_uleb(&mut start, 0);
            push_section(&mut out, 0x08, &start);
        }

        // Section 10: Code section.
        if fn_count > 0 {
            let mut code = Vec::new();
            push_uleb(&mut code, fn_count);
            for idx in 0..fn_count {
                let mut body = Vec::new();
                if idx == 0 && spec.locals_in_first_fn > 0 {
                    push_uleb(&mut body, 1); // 1 local decl group
                    push_uleb(&mut body, spec.locals_in_first_fn);
                    body.push(0x7f); // i32
                } else {
                    push_uleb(&mut body, 0);
                }
                if idx == 0 && spec.use_tail_call {
                    body.push(0x12); // return_call
                    push_uleb(&mut body, 0);
                }
                if idx == 0 && spec.use_simd_and_bulk_memory {
                    // v128.const <16 zero bytes>; drop
                    body.push(0xfd);
                    push_uleb(&mut body, 0x0c);
                    body.extend_from_slice(&[0_u8; 16]);
                    body.push(0x1a); // drop
                                     // memory.fill 0 (i32.const 0, i32.const 0, i32.const 0, memory.fill 0)
                    body.extend_from_slice(&[0x41, 0x00, 0x41, 0x00, 0x41, 0x00, 0xfc, 0x0b, 0x00]);
                }
                if idx == 0 && spec.use_relaxed_simd {
                    // v128.const 0; v128.const 0; i8x16.relaxed_swizzle (0xfd 0x100); drop
                    for _ in 0..2 {
                        body.push(0xfd);
                        push_uleb(&mut body, 0x0c);
                        body.extend_from_slice(&[0_u8; 16]);
                    }
                    body.push(0xfd);
                    push_uleb(&mut body, 0x100);
                    body.push(0x1a); // drop
                }
                body.push(0x0b); // end
                push_uleb(&mut code, body.len() as u32);
                code.extend_from_slice(&body);
            }
            push_section(&mut out, 0x0a, &code);
        }

        // Section 11: Data section (active empty segments at offset 0).
        if spec.data_segment_count > 0 {
            let mut data = Vec::new();
            push_uleb(&mut data, spec.data_segment_count);
            for _ in 0..spec.data_segment_count {
                data.push(0x00); // active, memory 0
                data.push(0x41); // i32.const
                data.push(0x00); // 0
                data.push(0x0b); // end
                data.push(0x00); // 0 bytes
            }
            push_section(&mut out, 0x0b, &data);
        }

        out
    }

    pub(crate) struct ComponentSpec<'a> {
        pub imports: &'a [&'a str],
        pub core_modules: Vec<Vec<u8>>,
        pub nested_components: usize,
        pub export_world_funcs: bool,
        pub export_lifecycle_instance: bool,
    }

    /// Builds a valid WebAssembly Component Model binary matching `spec`.
    pub(crate) fn build_component(spec: &ComponentSpec<'_>) -> Vec<u8> {
        let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00];

        // Component type 0: empty instance type (used for imports/exports).
        // Component type 1: component func `() -> ()`.
        let mut types = Vec::new();
        push_uleb(&mut types, 2);
        types.push(0x42); // instance type
        types.push(0x00); // 0 declarations
        types.push(0x40); // func type
        types.push(0x00); // 0 params
        types.push(0x01); // resultlist: multi (0 results)
        types.push(0x00);
        push_section(&mut out, 0x07, &types);

        // Component import section (section 10).
        if !spec.imports.is_empty() {
            let mut imports = Vec::new();
            push_uleb(&mut imports, spec.imports.len() as u32);
            for name in spec.imports {
                push_comp_extern_name(&mut imports, name);
                imports.push(0x05); // instance extern kind
                push_uleb(&mut imports, 0); // type 0 (empty instance type)
            }
            push_section(&mut out, 0x0a, &imports);
        }

        // Core module sections (section 1).
        for module in &spec.core_modules {
            push_section(&mut out, 0x01, module);
        }

        // Nested empty components (section 4).
        let empty_nested = vec![0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00];
        for _ in 0..spec.nested_components {
            push_section(&mut out, 0x04, &empty_nested);
        }

        let mut exports = Vec::new();
        let mut export_entries: Vec<(String, u8, u32)> = Vec::new();

        if spec.export_world_funcs {
            // Instantiate core module 0 -> core instance 0.
            push_section(&mut out, 0x02, &[0x01, 0x00, 0x00, 0x00]);
            // Alias `init` (core func 0) and `on-event` (core func 1) from core instance 0.
            let mut aliases = Vec::new();
            push_uleb(&mut aliases, 2);
            for func_name in ["init", "on-event"] {
                aliases.push(0x00); // core sort prefix
                aliases.push(0x00); // core func
                aliases.push(0x01); // CoreInstanceExport
                push_uleb(&mut aliases, 0); // core instance 0
                push_name(&mut aliases, func_name);
            }
            push_section(&mut out, 0x06, &aliases);

            // Lift core funcs 0 and 1 using component type 1 (`() -> ()`).
            let mut canons = Vec::new();
            push_uleb(&mut canons, 2);
            for core_fn in [0_u32, 1_u32] {
                canons.push(0x00);
                canons.push(0x00); // Lift
                push_uleb(&mut canons, core_fn);
                canons.push(0x00); // 0 options
                push_uleb(&mut canons, 1); // type 1
            }
            push_section(&mut out, 0x08, &canons);

            export_entries.push(("init".to_owned(), 0x01, 0));
            export_entries.push(("on-event".to_owned(), 0x01, 1));
        }

        if spec.export_lifecycle_instance {
            // Component instance created from empty exports (instance index = spec.imports.len()).
            push_section(&mut out, 0x05, &[0x01, 0x01, 0x00]);
            export_entries.push((
                "spatial:viewer/lifecycle@1.0.0".to_owned(),
                0x05,
                spec.imports.len() as u32,
            ));
        }

        if !export_entries.is_empty() {
            push_uleb(&mut exports, export_entries.len() as u32);
            for (name, kind, idx) in export_entries {
                push_comp_extern_name(&mut exports, &name);
                exports.push(kind);
                push_uleb(&mut exports, idx);
                exports.push(0x00); // no type ascription
            }
            push_section(&mut out, 0x0b, &exports);
        }

        out
    }

    /// Builds a valid component exporting only the single named world function
    /// (`"init"` or `"on-event"`) to verify both exports are required together.
    pub(crate) fn single_export_component(export_name: &str) -> Vec<u8> {
        let core = build_core_module(&CoreModuleSpec {
            export_init_and_on_event: true,
            ..Default::default()
        });
        let mut out = vec![0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00];
        let mut types = Vec::new();
        push_uleb(&mut types, 2);
        types.push(0x42);
        types.push(0x00);
        types.push(0x40);
        types.push(0x00);
        types.push(0x01);
        types.push(0x00);
        push_section(&mut out, 0x07, &types);

        let mut imports = Vec::new();
        push_uleb(&mut imports, 1);
        push_comp_extern_name(&mut imports, "spatial:viewer/host@1.0.0");
        imports.push(0x05);
        push_uleb(&mut imports, 0);
        push_section(&mut out, 0x0a, &imports);

        push_section(&mut out, 0x01, &core);
        push_section(&mut out, 0x02, &[0x01, 0x00, 0x00, 0x00]);

        let mut aliases = Vec::new();
        push_uleb(&mut aliases, 1);
        aliases.push(0x00);
        aliases.push(0x00);
        aliases.push(0x01);
        push_uleb(&mut aliases, 0);
        push_name(&mut aliases, export_name);
        push_section(&mut out, 0x06, &aliases);

        let mut canons = Vec::new();
        push_uleb(&mut canons, 1);
        canons.push(0x00);
        canons.push(0x00);
        push_uleb(&mut canons, 0);
        canons.push(0x00);
        push_uleb(&mut canons, 1);
        push_section(&mut out, 0x08, &canons);

        let mut exports = Vec::new();
        push_uleb(&mut exports, 1);
        push_comp_extern_name(&mut exports, export_name);
        exports.push(0x01);
        push_uleb(&mut exports, 0);
        exports.push(0x00);
        push_section(&mut out, 0x0b, &exports);
        out
    }

    /// Minimal valid viewer plugin component exporting `init` + `on-event` and
    /// importing `spatial:viewer/host@1.0.0`.
    pub(crate) fn valid_viewer_component() -> Vec<u8> {
        let core = build_core_module(&CoreModuleSpec {
            export_init_and_on_event: true,
            ..Default::default()
        });
        build_component(&ComponentSpec {
            imports: &["spatial:viewer/host@1.0.0"],
            core_modules: vec![core],
            nested_components: 0,
            export_world_funcs: true,
            export_lifecycle_instance: false,
        })
    }

    /// Minimal valid viewer plugin component with distinct bytes (via custom section)
    /// for multi-version / rollback testing.
    pub(crate) fn valid_viewer_component_tagged(tag: &str) -> Vec<u8> {
        let mut bytes = valid_viewer_component();
        let mut custom = Vec::new();
        push_name(&mut custom, "spatial-test-tag");
        custom.extend_from_slice(tag.as_bytes());
        push_section(&mut bytes, 0x00, &custom);
        bytes
    }

    pub(crate) fn sha256_hex(bytes: &[u8]) -> String {
        hex::encode(Sha256::digest(bytes))
    }
}

#[cfg(test)]
mod tests {
    use super::test_wasm::*;
    use super::*;
    use spatial_api::{ControlValues, PluginStatus};
    use spatial_plugin_protocol::PluginAlias;

    fn make_wasm_plugin(
        dir: &Path,
        id: CanonicalPluginId,
        alias: &str,
        enabled: bool,
        rel_path: &str,
        sha256: Option<&str>,
    ) -> Plugin {
        let sha_line = sha256
            .map(|digest| format!("sha256 = \"{digest}\"\n"))
            .unwrap_or_default();
        let manifest = PluginManifest::parse_toml(&format!(
            "id = \"{alias}\"\nversion = \"0.1.0\"\nruntime = \"wasm\"\nhost_api = \"^1\"\n\
             [[viewer_modules]]\nid = \"main\"\nlabel = \"Main Module\"\npath = \"{rel_path}\"\n\
             {sha_line}surfaces = [\"ui\"]\n[permissions]\nviewer_ui = true\n"
        ))
        .unwrap();
        Plugin {
            id,
            alias: PluginAlias::new(alias).unwrap(),
            dir: dir.to_path_buf(),
            data_dir: dir.join("data"),
            manifest,
            enabled,
            settings: ControlValues::new(),
            config_rev: 1,
            worker_gen: 0,
            status: if enabled {
                PluginStatus::Running
            } else {
                PluginStatus::Disabled
            },
            message: None,
        }
    }

    fn hybrid_manifest() -> PluginManifest {
        let sha = "a".repeat(64);
        PluginManifest::parse_toml(&format!(
            "id = \"inspector\"\nversion = \"0.1.0\"\nruntime = \"rust\"\nentry = \"inspector\"\n\
             host_api = \"^1\"\n\
             [[http_routes]]\nprefix = \"/catalog/summary\"\nmethods = [\"GET\"]\n\
             [[http_routes]]\nprefix = \"/proxy\"\nmethods = [\"GET\", \"POST\"]\n\
             [[actions]]\nid = \"inspect\"\nlabel = \"Inspect\"\n\
             [[viewer_modules]]\nid = \"lens\"\npath = \"viewer/lens.wasm\"\nsha256 = \"{sha}\"\n\
             surfaces = [\"ui\"]\n\
             [permissions]\nviewer_ui = true\nviewer_dispatch_actions = [\"inspect\"]\n\
             viewer_plugin_http = [{{ prefix = \"/catalog/summary\", methods = [\"GET\"] }}]\n"
        ))
        .unwrap()
    }

    #[test]
    fn wasm_features_bitmask_enables_required_and_disables_forbidden_proposals() {
        let expected = (WasmFeatures::WASM2
            | WasmFeatures::SIMD
            | WasmFeatures::BULK_MEMORY
            | WasmFeatures::COMPONENT_MODEL)
            - WasmFeatures::GC_TYPES;
        assert_eq!(VIEWER_WASM_FEATURES, expected);
        assert!(VIEWER_WASM_FEATURES.contains(WasmFeatures::WASM2 - WasmFeatures::GC_TYPES));
        assert!(VIEWER_WASM_FEATURES.contains(WasmFeatures::SIMD));
        assert!(VIEWER_WASM_FEATURES.contains(WasmFeatures::BULK_MEMORY));
        assert!(VIEWER_WASM_FEATURES.contains(WasmFeatures::COMPONENT_MODEL));

        for forbidden in [
            WasmFeatures::THREADS,
            WasmFeatures::SHARED_EVERYTHING_THREADS,
            WasmFeatures::MULTI_MEMORY,
            WasmFeatures::MEMORY64,
            WasmFeatures::TAIL_CALL,
            WasmFeatures::RELAXED_SIMD,
            WasmFeatures::EXTENDED_CONST,
            WasmFeatures::EXCEPTIONS,
            WasmFeatures::GC,
            WasmFeatures::GC_TYPES,
        ] {
            assert!(
                !VIEWER_WASM_FEATURES.contains(forbidden),
                "feature {forbidden:?} must be disabled"
            );
        }
    }

    #[test]
    fn validate_wasm_component_requires_world_plugin_init_and_on_event_exports() {
        let bytes = valid_viewer_component();
        let summary = validate_wasm_component_bytes(&bytes).unwrap();
        assert_eq!(summary.imports, vec!["spatial:viewer/host@1.0.0"]);
        assert_eq!(summary.exports, vec!["init", "on-event"]);
        assert_eq!(summary.function_count, 2);
        assert_eq!(summary.nested_count, 1);

        // Component exporting only an unused `spatial:viewer/lifecycle@1.0.0` instance
        // (missing top-level `init` and `on-event` funcs) must be rejected!
        let bogus_lifecycle = build_component(&ComponentSpec {
            imports: &[
                "spatial:viewer/types@1.0.0",
                "spatial:viewer/ui@1.0.0",
                "spatial:viewer/scene@1.0.0",
                "spatial:viewer/surface@1.0.0",
                "spatial:viewer/host@1.0.0",
            ],
            core_modules: Vec::new(),
            nested_components: 0,
            export_world_funcs: false,
            export_lifecycle_instance: true,
        });
        let err = validate_wasm_component_bytes(&bogus_lifecycle)
            .unwrap_err()
            .to_string();
        assert!(err.contains("init") && err.contains("on-event"), "{err}");

        // Single-export components (`init`-only or `on-event`-only) must also be rejected.
        let init_only = single_export_component("init");
        let err = validate_wasm_component_bytes(&init_only)
            .unwrap_err()
            .to_string();
        assert!(err.contains("init") && err.contains("on-event"), "{err}");

        let on_event_only = single_export_component("on-event");
        let err = validate_wasm_component_bytes(&on_event_only)
            .unwrap_err()
            .to_string();
        assert!(err.contains("init") && err.contains("on-event"), "{err}");
    }

    #[test]
    fn validate_wasm_component_rejects_core_modules_garbage_and_oversized_blobs() {
        assert!(validate_wasm_component_bytes(&[]).is_err());
        assert!(validate_wasm_component_bytes(b"not wasm at all").is_err());

        let core_only = build_core_module(&CoreModuleSpec {
            export_init_and_on_event: true,
            ..Default::default()
        });
        let err = validate_wasm_component_bytes(&core_only)
            .unwrap_err()
            .to_string();
        assert!(err.contains("Component Model"), "{err}");

        let oversized = vec![0_u8; MAX_VIEWER_MODULE_BYTES + 1];
        let err = validate_wasm_component_bytes(&oversized)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds hard limit"), "{err}");
    }

    #[test]
    fn validate_wasm_component_rejects_wasi_unknown_imports_and_missing_exports() {
        let wasi = build_component(&ComponentSpec {
            imports: &["wasi:cli/environment@0.2.0"],
            core_modules: vec![build_core_module(&CoreModuleSpec {
                export_init_and_on_event: true,
                ..Default::default()
            })],
            nested_components: 0,
            export_world_funcs: true,
            export_lifecycle_instance: false,
        });
        let err = validate_wasm_component_bytes(&wasi)
            .unwrap_err()
            .to_string();
        assert!(err.contains("WASI"), "{err}");

        let foreign = build_component(&ComponentSpec {
            imports: &["evil:escape/shell@1.0.0"],
            core_modules: vec![build_core_module(&CoreModuleSpec {
                export_init_and_on_event: true,
                ..Default::default()
            })],
            nested_components: 0,
            export_world_funcs: true,
            export_lifecycle_instance: false,
        });
        let err = validate_wasm_component_bytes(&foreign)
            .unwrap_err()
            .to_string();
        assert!(err.contains("unsupported interface"), "{err}");

        let wrong_version = build_component(&ComponentSpec {
            imports: &["spatial:viewer/host@2.0.0"],
            core_modules: vec![build_core_module(&CoreModuleSpec {
                export_init_and_on_event: true,
                ..Default::default()
            })],
            nested_components: 0,
            export_world_funcs: true,
            export_lifecycle_instance: false,
        });
        assert!(validate_wasm_component_bytes(&wrong_version).is_err());

        let no_exports = build_component(&ComponentSpec {
            imports: &["spatial:viewer/host@1.0.0"],
            core_modules: vec![build_core_module(&CoreModuleSpec::default())],
            nested_components: 0,
            export_world_funcs: false,
            export_lifecycle_instance: false,
        });
        let err = validate_wasm_component_bytes(&no_exports)
            .unwrap_err()
            .to_string();
        assert!(err.contains("must export"), "{err}");
    }

    #[test]
    fn validate_wasm_component_rejects_complexity_bombs_start_and_disabled_features() {
        // Core start section -> rejected.
        let with_start = build_component(&ComponentSpec {
            imports: &[],
            core_modules: vec![build_core_module(&CoreModuleSpec {
                has_start_section: true,
                export_init_and_on_event: true,
                ..Default::default()
            })],
            nested_components: 0,
            export_world_funcs: true,
            export_lifecycle_instance: false,
        });
        let err = validate_wasm_component_bytes(&with_start)
            .unwrap_err()
            .to_string();
        assert!(err.contains("start"), "{err}");

        // > 2048 functions -> rejected.
        let too_many_fns = build_component(&ComponentSpec {
            imports: &[],
            core_modules: vec![build_core_module(&CoreModuleSpec {
                func_count: MAX_FUNCTIONS + 1,
                export_init_and_on_event: true,
                ..Default::default()
            })],
            nested_components: 0,
            export_world_funcs: true,
            export_lifecycle_instance: false,
        });
        let err = validate_wasm_component_bytes(&too_many_fns)
            .unwrap_err()
            .to_string();
        assert!(err.contains("functions"), "{err}");

        // > 4096 locals/fn -> rejected.
        let too_many_locals = build_component(&ComponentSpec {
            imports: &[],
            core_modules: vec![build_core_module(&CoreModuleSpec {
                locals_in_first_fn: MAX_LOCALS_PER_FUNCTION + 1,
                export_init_and_on_event: true,
                ..Default::default()
            })],
            nested_components: 0,
            export_world_funcs: true,
            export_lifecycle_instance: false,
        });
        let err = validate_wasm_component_bytes(&too_many_locals)
            .unwrap_err()
            .to_string();
        assert!(err.contains("locals"), "{err}");

        // > 1024 data segments -> rejected.
        let too_many_data = build_component(&ComponentSpec {
            imports: &[],
            core_modules: vec![build_core_module(&CoreModuleSpec {
                data_segment_count: MAX_DATA_SEGMENTS + 1,
                export_init_and_on_event: true,
                ..Default::default()
            })],
            nested_components: 0,
            export_world_funcs: true,
            export_lifecycle_instance: false,
        });
        let err = validate_wasm_component_bytes(&too_many_data)
            .unwrap_err()
            .to_string();
        assert!(err.contains("data segments"), "{err}");

        // > 16 nested modules/components -> rejected.
        let too_many_nested = build_component(&ComponentSpec {
            imports: &[],
            core_modules: vec![build_core_module(&CoreModuleSpec {
                export_init_and_on_event: true,
                ..Default::default()
            })],
            nested_components: MAX_NESTED_MODULES_AND_COMPONENTS as usize,
            export_world_funcs: true,
            export_lifecycle_instance: false,
        });
        let err = validate_wasm_component_bytes(&too_many_nested)
            .unwrap_err()
            .to_string();
        assert!(err.contains("nested"), "{err}");

        // Disabled features: MULTI_MEMORY, MEMORY64, THREADS, TAIL_CALL -> all rejected.
        for (label, spec) in [
            (
                "multi-memory",
                CoreModuleSpec {
                    memory_count: 2,
                    export_init_and_on_event: true,
                    ..Default::default()
                },
            ),
            (
                "memory64",
                CoreModuleSpec {
                    memory_count: 1,
                    memory64: true,
                    export_init_and_on_event: true,
                    ..Default::default()
                },
            ),
            (
                "threads",
                CoreModuleSpec {
                    memory_count: 1,
                    shared_memory: true,
                    export_init_and_on_event: true,
                    ..Default::default()
                },
            ),
            (
                "tail-call",
                CoreModuleSpec {
                    use_tail_call: true,
                    export_init_and_on_event: true,
                    ..Default::default()
                },
            ),
        ] {
            let component = build_component(&ComponentSpec {
                imports: &[],
                core_modules: vec![build_core_module(&spec)],
                nested_components: 0,
                export_world_funcs: true,
                export_lifecycle_instance: false,
            });
            assert!(
                validate_wasm_component_bytes(&component).is_err(),
                "expected disabled feature `{label}` to be rejected"
            );
        }
    }

    #[test]
    fn open_and_verify_artifact_checks_digests_symlinks_non_regular_files_and_toctou() {
        let dir = tempfile::tempdir().unwrap();
        let viewer_dir = dir.path().join("viewer");
        fs::create_dir_all(&viewer_dir).unwrap();
        let bytes = valid_viewer_component();
        let sha = sha256_hex(&bytes);
        let target = viewer_dir.join("mod.wasm");
        fs::write(&target, &bytes).unwrap();

        // Pinned digest matches -> ok.
        let verified = open_and_verify_artifact(dir.path(), "viewer/mod.wasm", Some(&sha)).unwrap();
        assert_eq!(verified.sha256, sha);
        assert_eq!(verified.bytes, bytes);

        // Live digest (LocalPath) without expected sha -> records live digest.
        let live = open_and_verify_artifact(dir.path(), "viewer/mod.wasm", None).unwrap();
        assert_eq!(live.sha256, sha);

        // Wrong digest -> DigestMismatch (HTTP 500).
        let wrong = "0".repeat(64);
        let err =
            open_and_verify_artifact(dir.path(), "viewer/mod.wasm", Some(&wrong)).unwrap_err();
        assert_eq!(err.http_status(), 500);
        assert!(matches!(err, ViewerArtifactError::DigestMismatch { .. }));

        // Directory masquerading as `.wasm` -> NotRegularFile.
        fs::create_dir_all(viewer_dir.join("dir.wasm")).unwrap();
        let err = open_and_verify_artifact(dir.path(), "viewer/dir.wasm", None).unwrap_err();
        assert!(matches!(err, ViewerArtifactError::NotRegularFile(_)));

        // Path traversal -> InvalidPath.
        let err = open_and_verify_artifact(dir.path(), "../escape.wasm", None).unwrap_err();
        assert!(matches!(err, ViewerArtifactError::InvalidPath(_)));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            // Symlink inside plugin dir -> SymlinkRejected.
            symlink(&target, viewer_dir.join("link.wasm")).unwrap();
            let err = open_and_verify_artifact(dir.path(), "viewer/link.wasm", None).unwrap_err();
            assert!(matches!(err, ViewerArtifactError::SymlinkRejected(_)));

            // FIFO masquerading as `.wasm` -> NotRegularFile (never blocks!).
            let fifo = viewer_dir.join("pipe.wasm");
            let c_fifo = std::ffi::CString::new(fifo.to_str().unwrap()).unwrap();
            let rc = unsafe { libc::mkfifo(c_fifo.as_ptr(), 0o600) };
            assert_eq!(rc, 0, "mkfifo failed");
            let err = open_and_verify_artifact(dir.path(), "viewer/pipe.wasm", None).unwrap_err();
            assert!(matches!(err, ViewerArtifactError::NotRegularFile(_)));
        }
    }

    #[test]
    fn catalog_indexes_enabled_modules_enforces_pinning_and_rechecks_toctou() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = valid_viewer_component();
        let sha = sha256_hex(&bytes);
        let wasm_path = dir.path().join("viewer/mod.wasm");
        fs::create_dir_all(wasm_path.parent().unwrap()).unwrap();
        fs::write(&wasm_path, &bytes).unwrap();

        // Enabled builtin with pinned sha -> listed & servable.
        let builtin = make_wasm_plugin(
            dir.path(),
            CanonicalPluginId::builtin("radar").unwrap(),
            "radar",
            true,
            "viewer/mod.wasm",
            Some(&sha),
        );
        // Disabled plugin -> never exposes artifacts.
        let disabled = make_wasm_plugin(
            dir.path(),
            CanonicalPluginId::builtin("off").unwrap(),
            "off",
            false,
            "viewer/mod.wasm",
            Some(&sha),
        );
        // Builtin missing pinned sha -> rejected with error!
        let unpinned_builtin = make_wasm_plugin(
            dir.path(),
            CanonicalPluginId::builtin("unpinned").unwrap(),
            "unpinned",
            true,
            "viewer/mod.wasm",
            None,
        );
        // LocalPath without pinned sha -> allowed (live digest recorded).
        let local_dev = make_wasm_plugin(
            dir.path(),
            CanonicalPluginId::local_path(dir.path()).unwrap(),
            "local_dev",
            true,
            "viewer/mod.wasm",
            None,
        );

        let catalog = ViewerModuleCatalog::from_plugins(
            7,
            [&builtin, &disabled, &unpinned_builtin, &local_dev],
        );
        assert_eq!(catalog.revision(), 7);
        assert_eq!(catalog.etag(), "\"7\"");
        assert!(catalog.matches_if_none_match(Some("\"7\"")));
        assert!(catalog.matches_if_none_match(Some("W/\"7\"")));
        assert!(catalog.matches_if_none_match(Some("\"5\", \"7\"")));
        assert!(!catalog.matches_if_none_match(Some("\"8\"")));

        assert_eq!(catalog.list_response().modules.len(), 2);
        assert_eq!(catalog.list_response().errors.len(), 1);
        assert!(catalog.list_response().errors[0]
            .message
            .contains("requires a pinned sha256"));
        assert_eq!(catalog.read_artifact_bytes(&sha).unwrap(), bytes);

        // Invalid digest -> 400; unknown digest -> 404.
        assert_eq!(
            catalog
                .read_artifact_bytes("not-a-sha")
                .unwrap_err()
                .http_status(),
            400
        );
        assert_eq!(
            catalog
                .read_artifact_bytes(&"f".repeat(64))
                .unwrap_err()
                .http_status(),
            404
        );

        // Disabled-only catalog returns 404 for the artifact.
        let disabled_catalog = ViewerModuleCatalog::from_plugins(8, [&disabled]);
        assert!(disabled_catalog.list_response().modules.is_empty());
        assert_eq!(
            disabled_catalog
                .read_artifact_bytes(&sha)
                .unwrap_err()
                .http_status(),
            404
        );

        // TOCTOU tamper on disk after catalog build -> live verification rejects with 500!
        fs::write(&wasm_path, valid_viewer_component_tagged("tampered")).unwrap();
        let err = catalog.read_artifact_bytes(&sha).unwrap_err();
        assert_eq!(err.http_status(), 500);
        assert!(matches!(err, ViewerArtifactError::DigestMismatch { .. }));
    }

    #[test]
    fn scoped_proxy_route_enforces_allowlist_and_blocks_traversal_and_smuggling() {
        let manifest = hybrid_manifest();

        // Exact allowlisted prefix and sub-path with query -> allowed.
        let exact =
            validate_scoped_proxy_route(&manifest, HttpMethod::Get, "/catalog/summary").unwrap();
        assert_eq!(exact.route_path, "/catalog/summary");
        assert_eq!(exact.query, None);

        let sub = validate_scoped_proxy_route(
            &manifest,
            HttpMethod::Get,
            "/catalog/summary/facets?limit=10",
        )
        .unwrap();
        assert_eq!(sub.route_path, "/catalog/summary/facets");
        assert_eq!(sub.query.as_deref(), Some("limit=10"));

        // Wrong method on allowlisted prefix -> 403 Forbidden.
        let err = validate_scoped_proxy_route(&manifest, HttpMethod::Post, "/catalog/summary")
            .unwrap_err();
        assert_eq!(err.http_status(), 403);

        // Route declared in http_routes (/proxy) but NOT in viewer_plugin_http -> 403 Forbidden!
        let err =
            validate_scoped_proxy_route(&manifest, HttpMethod::Get, "/proxy/upstream").unwrap_err();
        assert_eq!(err.http_status(), 403);

        // Segment-prefix confusion (/catalog/summary-evil) -> 403 Forbidden!
        let err = validate_scoped_proxy_route(&manifest, HttpMethod::Get, "/catalog/summary-evil")
            .unwrap_err();
        assert_eq!(err.http_status(), 403);

        // Traversal, backslash, percent-encoded traversal, double-encoding, control chars -> 400!
        for bad in [
            "/catalog/summary/../proxy",
            "/catalog/summary/.",
            "/catalog/summary/\\../proxy",
            "/catalog/summary/%2e%2e/proxy",
            "/catalog/summary/%2E%2E/proxy",
            "/catalog/summary/..%2fproxy",
            "/catalog/summary/%5c../proxy",
            "/catalog/summary/%252e%252e/proxy",
            "/catalog/summary/%252fproxy",
            "/catalog/summary/%00evil",
            "/catalog/summary/a\r\nb",
            "/catalog/summary/a b",
            "/catalog/summary#frag",
            "/catalog/summary//extra",
            "/catalog/summary/",
            "/catalog/summary/%ZZ",
            "catalog/summary",
            "/",
        ] {
            let err = validate_scoped_proxy_route(&manifest, HttpMethod::Get, bad).unwrap_err();
            assert_eq!(
                err.http_status(),
                400,
                "expected 400 InvalidRoute for `{bad}`, got {err:?}"
            );
        }

        // Parse proxy URL helper.
        assert!(parse_proxy_route("/health").unwrap().is_none());
        let parsed = parse_proxy_route("/viewer-plugins/proxy/inspector/catalog/summary?k=1")
            .unwrap()
            .unwrap();
        assert_eq!(parsed.alias, "inspector");
        assert_eq!(parsed.route_path, "/catalog/summary");
        assert_eq!(parsed.query, Some("k=1"));
        assert!(parse_proxy_route("/viewer-plugins/proxy/BAD_ALIAS/catalog/summary").is_err());
        assert!(parse_proxy_route("/viewer-plugins/proxy/inspector").is_err());
        assert!(parse_proxy_route("/viewer-plugins/proxy").is_err());

        // Oversized query, non-UTF-8 percent-encoding, and encoded `?`/`#` -> 400!
        let big_query = format!("/catalog/summary?{}", "a".repeat(MAX_PROXY_QUERY_BYTES + 1));
        assert_eq!(
            validate_scoped_proxy_route(&manifest, HttpMethod::Get, &big_query)
                .unwrap_err()
                .http_status(),
            400
        );
        for bad in [
            "/catalog/summary/%c0%af",
            "/catalog/summary/%3fadmin=1",
            "/catalog/summary/%23frag",
            "/catalog/summary?x=1#frag",
        ] {
            assert_eq!(
                validate_scoped_proxy_route(&manifest, HttpMethod::Get, bad)
                    .unwrap_err()
                    .http_status(),
                400,
                "expected 400 for `{bad}`"
            );
        }
    }

    #[test]
    fn simd_and_bulk_memory_pass_while_relaxed_simd_and_cumulative_bombs_fail() {
        let simd_bulk = build_component(&ComponentSpec {
            imports: &["spatial:viewer/surface@1.0.0"],
            core_modules: vec![build_core_module(&CoreModuleSpec {
                use_simd_and_bulk_memory: true,
                export_init_and_on_event: true,
                ..Default::default()
            })],
            nested_components: 0,
            export_world_funcs: true,
            export_lifecycle_instance: false,
        });
        validate_wasm_component_bytes(&simd_bulk).unwrap();

        let relaxed = build_component(&ComponentSpec {
            imports: &[],
            core_modules: vec![build_core_module(&CoreModuleSpec {
                use_relaxed_simd: true,
                export_init_and_on_event: true,
                ..Default::default()
            })],
            nested_components: 0,
            export_world_funcs: true,
            export_lifecycle_instance: false,
        });
        assert!(validate_wasm_component_bytes(&relaxed).is_err());

        // Cumulative function bomb spread across 4 core modules (4 * 600 = 2400 > 2048).
        let cumulative_fns = build_component(&ComponentSpec {
            imports: &[],
            core_modules: vec![
                build_core_module(&CoreModuleSpec {
                    func_count: 600,
                    export_init_and_on_event: true,
                    ..Default::default()
                }),
                build_core_module(&CoreModuleSpec {
                    func_count: 600,
                    ..Default::default()
                }),
                build_core_module(&CoreModuleSpec {
                    func_count: 600,
                    ..Default::default()
                }),
                build_core_module(&CoreModuleSpec {
                    func_count: 600,
                    ..Default::default()
                }),
            ],
            nested_components: 0,
            export_world_funcs: true,
            export_lifecycle_instance: false,
        });
        let err = validate_wasm_component_bytes(&cumulative_fns)
            .unwrap_err()
            .to_string();
        assert!(err.contains("functions"), "{err}");
    }

    #[test]
    fn hybrid_catalog_clamps_limits_qualifies_actions_and_caches_by_revision() {
        let dir = tempfile::tempdir().unwrap();
        let bytes = valid_viewer_component();
        let sha = sha256_hex(&bytes);
        let wasm_path = dir.path().join("viewer/lens.wasm");
        fs::create_dir_all(wasm_path.parent().unwrap()).unwrap();
        fs::write(&wasm_path, &bytes).unwrap();

        let manifest = PluginManifest::parse_toml(&format!(
            "id = \"inspector\"\nversion = \"0.2.0\"\nruntime = \"rust\"\nentry = \"inspector\"\n\
             host_api = \"^1\"\n\
             [[http_routes]]\nprefix = \"/catalog/summary\"\nmethods = [\"GET\"]\n\
             [[http_routes]]\nprefix = \"/proxy\"\nmethods = [\"GET\", \"POST\"]\n\
             [[actions]]\nid = \"inspect\"\nlabel = \"Inspect\"\n\
             [[viewer_modules]]\nid = \"lens\"\nlabel = \"Catalog Lens\"\npath = \"viewer/lens.wasm\"\n\
             sha256 = \"{sha}\"\nsurfaces = [\"ui\"]\n\
             [viewer_modules.limits]\nmax_memory_mib = 999\nmax_ui_nodes = 9999\nmax_tick_hz = 240\n\
             [permissions]\nviewer_ui = true\nviewer_dispatch_actions = [\"inspect\"]\n\
             viewer_plugin_http = [{{ prefix = \"/catalog/summary\", methods = [\"GET\"] }}]\n"
        ))
        .unwrap();
        let plugin = Plugin {
            id: CanonicalPluginId::builtin("inspector").unwrap(),
            alias: PluginAlias::new("inspector").unwrap(),
            dir: dir.path().to_path_buf(),
            data_dir: dir.path().join("data"),
            manifest,
            enabled: true,
            settings: ControlValues::new(),
            config_rev: 3,
            worker_gen: 1,
            status: PluginStatus::Running,
            message: None,
        };
        let wasm_only = make_wasm_plugin(
            dir.path(),
            CanonicalPluginId::builtin("radar").unwrap(),
            "radar",
            true,
            "viewer/lens.wasm",
            Some(&sha),
        );

        let cache = ViewerModuleCache::new();
        let mut loads = 0_u32;
        let first = cache
            .snapshot(10, || {
                loads += 1;
                Ok(vec![plugin.clone()])
            })
            .unwrap();
        let second = cache
            .snapshot(10, || {
                loads += 1;
                Ok(vec![plugin.clone()])
            })
            .unwrap();
        assert_eq!(loads, 1, "same revision must reuse cached catalog");
        assert!(Arc::ptr_eq(&first, &second));

        let desc = &first.list_response().modules[0];
        assert_eq!(desc.qualified_id, "inspector::lens");
        assert_eq!(desc.backend_actions, vec!["inspector::inspect"]);
        assert_eq!(desc.backend_http_routes.len(), 1);
        assert_eq!(desc.backend_http_routes[0].prefix, "/catalog/summary");
        assert_eq!(desc.backend_http_routes[0].methods, vec!["GET"]);
        assert_eq!(
            desc.limits.max_memory_mib,
            spatial_api::ViewerModuleLimits::HARD_MAX_MEMORY_MIB
        );
        assert_eq!(
            desc.limits.max_ui_nodes,
            spatial_api::ViewerModuleLimits::HARD_MAX_UI_NODES
        );
        assert_eq!(
            desc.limits.max_tick_hz,
            spatial_api::ViewerModuleLimits::HARD_MAX_TICK_HZ
        );

        // Revision advance or invalidate triggers fresh load.
        cache.invalidate();
        let third = cache
            .snapshot(10, || {
                loads += 1;
                Ok(vec![plugin.clone()])
            })
            .unwrap();
        assert_eq!(loads, 2);
        assert!(!Arc::ptr_eq(&first, &third));

        // Concurrent invalidate while `load_plugins` is in flight prevents committing the stale
        // rebuild into the cache, forcing the next `snapshot` at the same revision to reload.
        cache.invalidate();
        let inflight = cache
            .snapshot(11, || {
                loads += 1;
                cache.invalidate();
                Ok(vec![plugin.clone()])
            })
            .unwrap();
        assert_eq!(loads, 3);
        let after_inflight = cache
            .snapshot(11, || {
                loads += 1;
                Ok(vec![plugin.clone()])
            })
            .unwrap();
        assert_eq!(
            loads, 4,
            "in-flight invalidate must prevent stale snapshot caching"
        );
        assert!(!Arc::ptr_eq(&inflight, &after_inflight));

        // Scoped proxy target resolution enforces alias, enabled state, and host worker.
        let plugins = vec![plugin.clone(), wasm_only];
        let (target, validated) =
            resolve_scoped_proxy_target(&plugins, "inspector", HttpMethod::Get, "/catalog/summary")
                .unwrap();
        assert_eq!(target.id, plugin.id);
        assert_eq!(validated.route_path, "/catalog/summary");

        assert_eq!(
            resolve_scoped_proxy_target(&plugins, "radar", HttpMethod::Get, "/catalog/summary")
                .unwrap_err()
                .http_status(),
            403
        );
        assert_eq!(
            resolve_scoped_proxy_target(&plugins, "missing", HttpMethod::Get, "/catalog/summary")
                .unwrap_err()
                .http_status(),
            404
        );
        let mut disabled = plugin;
        disabled.enabled = false;
        assert_eq!(
            resolve_scoped_proxy_target(
                &[disabled],
                "inspector",
                HttpMethod::Get,
                "/catalog/summary"
            )
            .unwrap_err()
            .http_status(),
            404
        );
    }

    #[test]
    fn duplicate_digest_fallback_and_cross_plugin_overlapping_proxy_isolation() {
        let dir_a = tempfile::tempdir().unwrap();
        let dir_b = tempfile::tempdir().unwrap();
        let wasm = valid_viewer_component();
        let digest = sha256_hex(&wasm);
        fs::create_dir_all(dir_a.path().join("viewer")).unwrap();
        fs::create_dir_all(dir_b.path().join("viewer")).unwrap();
        fs::write(dir_a.path().join("viewer/shared.wasm"), &wasm).unwrap();
        fs::write(dir_b.path().join("viewer/shared.wasm"), &wasm).unwrap();

        let make_plugin = |id: &str,
                           alias: &str,
                           dir: &Path,
                           route: &str,
                           grant_viewer_http: bool| {
            let viewer_http = if grant_viewer_http {
                format!(
                    "[[permissions.viewer_plugin_http]]\nprefix = \"{route}\"\nmethods = [\"GET\", \"POST\"]\n"
                )
            } else {
                String::new()
            };
            let toml = format!(
                r#"
id = "{id}"
version = "0.1.0"
runtime = "rust"
entry = "bin/p"
host_api = "^1"
[[http_routes]]
prefix = "{route}"
methods = ["GET", "POST"]
[[viewer_modules]]
id = "mod"
path = "viewer/shared.wasm"
sha256 = "{digest}"
wit_world = "spatial:viewer/plugin@1.0.0"
surfaces = ["ui"]
[permissions]
viewer_ui = true
{viewer_http}
"#
            );
            let manifest = PluginManifest::parse_toml(&toml).unwrap();
            Plugin {
                id: CanonicalPluginId::Builtin(id.to_owned()),
                alias: spatial_plugin_protocol::PluginAlias::new(alias).unwrap(),
                dir: dir.to_path_buf(),
                data_dir: dir.join("data"),
                manifest,
                enabled: true,
                settings: Default::default(),
                config_rev: 1,
                worker_gen: 1,
                status: spatial_api::PluginStatus::Running,
                message: None,
            }
        };

        let plugin_a = make_plugin("alpha", "alpha", dir_a.path(), "/api", true);
        let plugin_b = make_plugin("beta", "beta", dir_b.path(), "/api/admin", false);

        // 1. Duplicate digest fallback: tamper alpha's copy on disk; catalog still serves beta's intact copy.
        let catalog = ViewerModuleCatalog::from_plugins(1, [&plugin_a, &plugin_b]);
        fs::write(dir_a.path().join("viewer/shared.wasm"), b"tampered").unwrap();
        let served = catalog.read_artifact_bytes(&digest).unwrap();
        assert_eq!(served, wasm);

        // 2. Overlapping prefix isolation: alpha's `/api` scope NEVER resolves to beta's `/api/admin`.
        let plugins = vec![plugin_a, plugin_b];
        let parsed = parse_proxy_route("/viewer-plugins/proxy/alpha/api/admin/x?k=1")
            .unwrap()
            .unwrap();
        assert_eq!(parsed.path_and_query, "/api/admin/x?k=1");
        let (target, validated) = resolve_scoped_proxy_target(
            &plugins,
            parsed.alias,
            HttpMethod::Post,
            parsed.path_and_query,
        )
        .unwrap();
        assert_eq!(target.alias.as_str(), "alpha");
        assert_eq!(validated.route_path, "/api/admin/x");
        assert_eq!(validated.query.as_deref(), Some("k=1"));

        // Targeting beta directly is denied (403) because beta granted no viewer_plugin_http.
        assert_eq!(
            resolve_scoped_proxy_target(&plugins, "beta", HttpMethod::Post, "/api/admin/x")
                .unwrap_err()
                .http_status(),
            403
        );
    }

    #[test]
    fn snapshot_atomic_uses_returned_revision_and_caches_without_skew() {
        let dir = tempfile::tempdir().unwrap();
        let wasm = valid_viewer_component();
        let sha = sha256_hex(&wasm);
        fs::create_dir_all(dir.path().join("viewer")).unwrap();
        fs::write(dir.path().join("viewer/mod.wasm"), &wasm).unwrap();
        let manifest = PluginManifest::parse_toml(&format!(
            r#"schema_version = 1
id = "radar"
name = "Radar"
version = "0.1.0"
host_api = "^1"
runtime = "wasm"

[[viewer_modules]]
id = "main"
label = "Main"
path = "viewer/mod.wasm"
sha256 = "{sha}"
wit_world = "spatial:viewer/plugin@1.0.0"
surfaces = ["ui"]

[permissions]
viewer_ui = true
"#
        ))
        .unwrap();
        let plugin = Plugin {
            id: CanonicalPluginId::parse("builtin:radar").unwrap(),
            alias: PluginAlias::new("radar").unwrap(),
            dir: dir.path().to_path_buf(),
            data_dir: dir.path().join("data"),
            manifest,
            enabled: true,
            settings: Default::default(),
            config_rev: 1,
            worker_gen: 1,
            status: spatial_api::PluginStatus::Running,
            message: None,
        };

        let cache = ViewerModuleCache::new();
        let mut calls = 0usize;
        // Caller passes stale fast_rev=1 while atomic snapshot returns actual_rev=5.
        let cat = cache
            .snapshot_atomic(1, || {
                calls += 1;
                Ok((5, vec![plugin.clone()]))
            })
            .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(cat.revision(), 5);
        assert_eq!(cat.etag(), "\"5\"");
        assert_eq!(cat.list_response().rev, 5);
        assert_eq!(cat.list_response().modules.len(), 1);

        // Subsequent call with fast_rev=5 hits cache without re-invoking loader.
        let cached = cache
            .snapshot_atomic(5, || {
                calls += 1;
                Ok((5, vec![plugin.clone()]))
            })
            .unwrap();
        assert_eq!(calls, 1);
        assert!(Arc::ptr_eq(&cat, &cached));
    }
}
