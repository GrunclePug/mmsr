//! WebAssembly Component validation, custom-section stripping, and private-path byte scanning.

use std::collections::BTreeSet;
use std::path::Path;

use anyhow::{anyhow, bail, Context, Result};
use sha2::{Digest, Sha256};
use wasm_encoder::{Component as EncodedComponent, Module as EncodedModule, RawSection};
use wasmparser::{
    BinaryReader, ComponentExternalKind, ComponentTypeRef, Encoding, Parser, Payload, TypeBounds,
    Validator, WasmFeatures,
};

/// Authoritative WIT world targeted by bundled viewer plugin components.
pub const SUPPORTED_WIT_WORLD: &str = "spatial:viewer/plugin@1.0.0";

/// Hard upper bound on a viewer-side `.wasm` artifact (16 MiB).
pub const MAX_VIEWER_MODULE_BYTES: usize = 16 * 1024 * 1024;

/// Shared Wasm feature allowlist matching the host/viewer sandbox engine
/// (`(WASM2 | SIMD | BULK_MEMORY | COMPONENT_MODEL) - GC_TYPES`).
/// Explicitly excludes threads, multi-memory, memory64, tail-call, relaxed SIMD,
/// exceptions, GC, GC types, extended-const, and function references.
pub const SANDBOX_WASM_FEATURES: WasmFeatures = WasmFeatures::WASM2
    .union(WasmFeatures::SIMD)
    .union(WasmFeatures::BULK_MEMORY)
    .union(WasmFeatures::COMPONENT_MODEL)
    .difference(WasmFeatures::GC_TYPES);

/// Complexity pre-gate caps matching the sandbox DoS policy.
pub const MAX_CORE_MODULES: usize = 4;
pub const MAX_NESTED_COMPONENTS: usize = 4;
pub const MAX_NESTED_UNITS: usize = 16;
pub const MAX_NESTING_DEPTH: usize = 4;
pub const MAX_CORE_INSTANCES: usize = 8;
pub const MAX_TOTAL_FUNCTIONS: usize = 2_048;
pub const MAX_LOCALS_PER_FUNCTION: u32 = 4_096;
pub const MAX_FUNCTION_BODY_BYTES: usize = 128 * 1024;
pub const MAX_DATA_SEGMENTS: usize = 1_024;
pub const MAX_DATA_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_ELEMENT_SEGMENTS: usize = 256;
pub const MAX_MEMORIES: usize = 2;
pub const MAX_INITIAL_MEMORY_PAGES: u64 = 1_024;
pub const MAX_TABLE_ELEMENTS: u64 = 16_384;

/// Only these top-level WIT interface imports are permitted on `spatial:viewer/plugin@1.0.0`.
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

/// Required top-level exports for `spatial:viewer/plugin@1.0.0`.
pub const REQUIRED_COMPONENT_EXPORTS: &[&str] = &["init", "on-event"];

/// Local filesystem path markers forbidden in published `.wasm` artifacts.
const FORBIDDEN_LOCAL_PATHS: &[&str] = &[
    "/home/",
    "/Users/",
    "C:\\",
    "c:\\",
    "\\Users\\",
    "/root/",
    "/var/home/",
];

const CORE_WASM_HEADER: [u8; 8] = [0x00, 0x61, 0x73, 0x6d, 0x01, 0x00, 0x00, 0x00];
const COMPONENT_WASM_HEADER: [u8; 8] = [0x00, 0x61, 0x73, 0x6d, 0x0d, 0x00, 0x01, 0x00];

/// Summary produced after a `.wasm` component passes all structural, security, and byte-scan checks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VerifiedComponent {
    pub sha256: String,
    pub byte_len: usize,
    pub imports: Vec<String>,
    pub exports: Vec<String>,
    pub function_count: usize,
    pub data_segment_count: usize,
    pub core_module_count: usize,
    pub nested_component_count: usize,
}

/// Computes lowercase 64-character hex SHA-256 of `bytes`.
pub fn sha256_hex(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hex::encode(hasher.finalize())
}

/// Returns `true` iff `raw` is a valid 64-character lowercase hexadecimal SHA-256 digest.
pub fn is_sha256_hex(raw: &str) -> bool {
    raw.len() == 64
        && raw
            .bytes()
            .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
}

/// Recursively strips all custom sections (`id == 0`: debug info, `name`, `producers`, etc.)
/// from a WebAssembly Component or Core Module using `wasmparser` and `wasm-encoder`.
pub fn strip_custom_sections(bytes: &[u8]) -> Result<Vec<u8>> {
    // Validate input framing before rewriting sections.
    Validator::new_with_features(SANDBOX_WASM_FEATURES)
        .validate_all(bytes)
        .context("cannot strip invalid WebAssembly binary")?;
    let stripped = strip_unit(bytes, 0)?;
    Validator::new_with_features(SANDBOX_WASM_FEATURES)
        .validate_all(&stripped)
        .context("stripped WebAssembly binary failed re-validation")?;
    Ok(stripped)
}

fn strip_unit(bytes: &[u8], depth: usize) -> Result<Vec<u8>> {
    if depth > MAX_NESTING_DEPTH {
        bail!("WebAssembly nesting depth exceeds {MAX_NESTING_DEPTH}");
    }
    if bytes.len() < 8 {
        bail!("truncated WebAssembly header ({} bytes)", bytes.len());
    }
    let header = &bytes[..8];
    let is_component = if header == COMPONENT_WASM_HEADER {
        true
    } else if header == CORE_WASM_HEADER {
        false
    } else {
        bail!("unsupported WebAssembly header: {:02x?}", header);
    };

    let mut reader = BinaryReader::new(&bytes[8..], 8);
    if is_component {
        let mut out = EncodedComponent::new();
        while !reader.eof() {
            let section_id = reader.read_u8().context("reading component section id")?;
            let section_len = reader
                .read_var_u32()
                .context("reading component section length")?
                as usize;
            let payload = reader
                .read_bytes(section_len)
                .context("reading component section payload")?;
            match section_id {
                // Custom section: drop all debug/name/producers/metadata custom sections.
                0 => {}
                // Embedded core module section: recursively strip its custom sections.
                1 => {
                    let stripped_core = strip_unit(payload, depth + 1)?;
                    out.section(&RawSection {
                        id: 1,
                        data: &stripped_core,
                    });
                }
                // Nested component section: recursively strip its custom sections.
                4 => {
                    let stripped_nested = strip_unit(payload, depth + 1)?;
                    out.section(&RawSection {
                        id: 4,
                        data: &stripped_nested,
                    });
                }
                id => {
                    out.section(&RawSection { id, data: payload });
                }
            }
        }
        Ok(out.finish())
    } else {
        let mut out = EncodedModule::new();
        while !reader.eof() {
            let section_id = reader.read_u8().context("reading core section id")?;
            let section_len = reader
                .read_var_u32()
                .context("reading core section length")? as usize;
            let payload = reader
                .read_bytes(section_len)
                .context("reading core section payload")?;
            if section_id == 0 {
                // Drop all core custom sections (name, producers, .debug_*, etc.).
                continue;
            }
            out.section(&RawSection {
                id: section_id,
                data: payload,
            });
        }
        Ok(out.finish())
    }
}

/// Scans raw binary bytes for forbidden local filesystem paths or caller-supplied deny terms.
///
/// Also honors the optional `SPATIAL_VIEWER_PACK_FORBID` comma-separated environment variable
/// for downstream repository-specific deny terms without hardcoding them in public crates.
pub fn scan_forbidden_bytes(bytes: &[u8], extra_forbidden: &[&str]) -> Result<()> {
    for &needle in FORBIDDEN_LOCAL_PATHS {
        if find_subslice(bytes, needle.as_bytes()).is_some() {
            bail!("forbidden local path marker `{needle}` found inside `.wasm` binary");
        }
    }
    for &raw_needle in extra_forbidden {
        let needle = raw_needle.trim();
        if needle.is_empty() {
            bail!("empty `--forbid` marker is not allowed");
        }
        if find_subslice_ascii_nocase(bytes, needle.as_bytes()).is_some() {
            bail!("forbidden marker `{needle}` found inside `.wasm` binary");
        }
    }
    if let Ok(env_list) = std::env::var("SPATIAL_VIEWER_PACK_FORBID") {
        for raw in env_list.split(',') {
            let needle = raw.trim();
            if !needle.is_empty() && find_subslice_ascii_nocase(bytes, needle.as_bytes()).is_some()
            {
                bail!("forbidden marker `{needle}` (from SPATIAL_VIEWER_PACK_FORBID) found inside `.wasm` binary");
            }
        }
    }
    Ok(())
}

fn find_subslice(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|win| win == needle)
}

fn find_subslice_ascii_nocase(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || needle.len() > haystack.len() {
        return None;
    }
    haystack
        .windows(needle.len())
        .position(|win| win.eq_ignore_ascii_case(needle))
}

/// Validates a WebAssembly Component binary against the sandbox security, complexity,
/// WIT interface, zero-WASI, and clean-byte-scan invariants.
pub fn verify_component_bytes(bytes: &[u8]) -> Result<VerifiedComponent> {
    verify_component_bytes_with_extra_scan(bytes, &[])
}

/// Same as [`verify_component_bytes`], plus additional caller-supplied forbidden path needles.
pub fn verify_component_bytes_with_extra_scan(
    bytes: &[u8],
    extra_forbidden: &[&str],
) -> Result<VerifiedComponent> {
    if bytes.is_empty() {
        bail!("`.wasm` artifact is empty");
    }
    if bytes.len() > MAX_VIEWER_MODULE_BYTES {
        bail!(
            "`.wasm` artifact is {} bytes, exceeding the {} byte limit",
            bytes.len(),
            MAX_VIEWER_MODULE_BYTES
        );
    }
    if !Parser::is_component(bytes) {
        bail!("expected a WebAssembly Component (`spatial:viewer/plugin@1.0.0`), not a raw core module or non-wasm file");
    }

    // Strict feature-gated full structural validation.
    Validator::new_with_features(SANDBOX_WASM_FEATURES)
        .validate_all(bytes)
        .context("WebAssembly Component failed strict sandbox feature validation")?;

    let mut stack: Vec<Encoding> = Vec::new();
    let mut core_module_count = 0_usize;
    let mut nested_component_count = 0_usize;
    let mut core_instance_count = 0_usize;
    let mut function_count = 0_usize;
    let mut data_segment_count = 0_usize;
    let mut total_data_bytes = 0_usize;
    let mut element_segment_count = 0_usize;
    let mut memory_count = 0_usize;

    let mut imports = BTreeSet::new();
    let mut exports = BTreeSet::new();
    let mut exported_funcs = BTreeSet::new();

    for payload in Parser::new(0).parse_all(bytes) {
        let payload = payload.context("failed while parsing WebAssembly Component")?;
        match payload {
            Payload::Version { encoding, .. } => {
                stack.push(encoding);
                if stack.len() > MAX_NESTING_DEPTH + 1 {
                    bail!(
                        "component nesting depth {} exceeds limit {}",
                        stack.len() - 1,
                        MAX_NESTING_DEPTH
                    );
                }
            }
            Payload::End(_) => {
                stack.pop();
            }
            Payload::ModuleSection { .. } => {
                core_module_count += 1;
                if core_module_count > MAX_CORE_MODULES {
                    bail!("core module count {core_module_count} exceeds limit {MAX_CORE_MODULES}");
                }
                if core_module_count + nested_component_count > MAX_NESTED_UNITS {
                    bail!("nested module/component count exceeds limit {MAX_NESTED_UNITS}");
                }
            }
            Payload::ComponentSection { .. } => {
                nested_component_count += 1;
                if nested_component_count > MAX_NESTED_COMPONENTS {
                    bail!(
                        "nested component count {nested_component_count} exceeds limit {MAX_NESTED_COMPONENTS}"
                    );
                }
                if core_module_count + nested_component_count > MAX_NESTED_UNITS {
                    bail!("nested module/component count exceeds limit {MAX_NESTED_UNITS}");
                }
            }
            Payload::InstanceSection(reader) => {
                core_instance_count += reader.count() as usize;
                if core_instance_count > MAX_CORE_INSTANCES {
                    bail!(
                        "core instance count {core_instance_count} exceeds limit {MAX_CORE_INSTANCES}"
                    );
                }
            }
            Payload::FunctionSection(reader) => {
                function_count += reader.count() as usize;
                if function_count > MAX_TOTAL_FUNCTIONS {
                    bail!("function count {function_count} exceeds limit {MAX_TOTAL_FUNCTIONS}");
                }
            }
            Payload::CodeSectionEntry(body) => {
                if body.range().len() > MAX_FUNCTION_BODY_BYTES {
                    bail!(
                        "function body size {} exceeds limit {MAX_FUNCTION_BODY_BYTES}",
                        body.range().len()
                    );
                }
                let mut locals_total = 0_u32;
                let locals = body
                    .get_locals_reader()
                    .context("reading function locals")?;
                for local in locals {
                    let (count, _) = local.context("reading local group")?;
                    locals_total = locals_total.saturating_add(count);
                    if locals_total > MAX_LOCALS_PER_FUNCTION {
                        bail!(
                            "function locals count {locals_total} exceeds limit {MAX_LOCALS_PER_FUNCTION}"
                        );
                    }
                }
            }
            Payload::DataSection(reader) => {
                for segment in reader {
                    let segment = segment.context("reading data segment")?;
                    data_segment_count += 1;
                    if data_segment_count > MAX_DATA_SEGMENTS {
                        bail!(
                            "data segment count {data_segment_count} exceeds limit {MAX_DATA_SEGMENTS}"
                        );
                    }
                    total_data_bytes = total_data_bytes.saturating_add(segment.data.len());
                    if total_data_bytes > MAX_DATA_BYTES {
                        bail!("total data bytes {total_data_bytes} exceeds limit {MAX_DATA_BYTES}");
                    }
                }
            }
            Payload::ElementSection(reader) => {
                element_segment_count += reader.count() as usize;
                if element_segment_count > MAX_ELEMENT_SEGMENTS {
                    bail!(
                        "element segment count {element_segment_count} exceeds limit {MAX_ELEMENT_SEGMENTS}"
                    );
                }
            }
            Payload::MemorySection(reader) => {
                for memory in reader {
                    let memory = memory.context("reading memory section")?;
                    memory_count += 1;
                    if memory_count > MAX_MEMORIES {
                        bail!("memory count {memory_count} exceeds limit {MAX_MEMORIES}");
                    }
                    if memory.initial > MAX_INITIAL_MEMORY_PAGES {
                        bail!(
                            "initial memory pages {} exceeds limit {MAX_INITIAL_MEMORY_PAGES}",
                            memory.initial
                        );
                    }
                }
            }
            Payload::TableSection(reader) => {
                for table in reader {
                    let table = table.context("reading table section")?;
                    if table.ty.initial > MAX_TABLE_ELEMENTS {
                        bail!(
                            "table initial size {} exceeds limit {MAX_TABLE_ELEMENTS}",
                            table.ty.initial
                        );
                    }
                }
            }
            Payload::StartSection { .. } => {
                bail!("core Wasm `start` sections are forbidden in viewer plugins");
            }
            Payload::ComponentStartSection { .. } => {
                bail!("component `start` sections are forbidden in viewer plugins");
            }
            Payload::ComponentImportSection(reader) if stack.len() == 1 => {
                for import in reader {
                    let import = import.context("reading component import")?;
                    let name = import.name.0;
                    if name.starts_with("wasi:") {
                        bail!("WASI import `{name}` is forbidden in sandboxed viewer plugins");
                    }
                    match import.ty {
                        ComponentTypeRef::Instance(_) => {
                            if !ALLOWED_COMPONENT_IMPORTS.contains(&name) {
                                bail!(
                                    "unauthorized component import `{name}` (only `spatial:viewer/*@1.0.0` is allowed)"
                                );
                            }
                            imports.insert(name.to_owned());
                        }
                        ComponentTypeRef::Type(TypeBounds::Eq(_)) => {
                            if !ALLOWED_COMPONENT_TYPE_IMPORTS.contains(&name) {
                                bail!(
                                    "unauthorized component type import `{name}` for `{SUPPORTED_WIT_WORLD}`"
                                );
                            }
                        }
                        other => {
                            bail!("unauthorized component import `{name}` with kind `{other:?}`");
                        }
                    }
                }
            }
            Payload::ComponentExportSection(reader) if stack.len() == 1 => {
                for export in reader {
                    let export = export.context("reading component export")?;
                    exports.insert(export.name.0.to_owned());
                    if export.kind == ComponentExternalKind::Func {
                        exported_funcs.insert(export.name.0.to_owned());
                    }
                }
            }
            Payload::CustomSection(reader) => {
                let name = reader.name();
                bail!("unstripped custom section `{name}` found in `.wasm` artifact");
            }
            _ => {}
        }
    }

    for &required_export in REQUIRED_COMPONENT_EXPORTS {
        if !exported_funcs.contains(required_export) {
            bail!(
                "component does not export required `{required_export}` function for `{SUPPORTED_WIT_WORLD}`"
            );
        }
    }

    scan_forbidden_bytes(bytes, extra_forbidden)?;

    Ok(VerifiedComponent {
        sha256: sha256_hex(bytes),
        byte_len: bytes.len(),
        imports: imports.into_iter().collect(),
        exports: exports.into_iter().collect(),
        function_count,
        data_segment_count,
        core_module_count,
        nested_component_count,
    })
}

/// Verifies a `.wasm` file on disk and optionally checks its exact 64-hex SHA-256 digest.
pub fn verify_file(path: &Path, expected_sha256: Option<&str>) -> Result<VerifiedComponent> {
    verify_file_with_forbid(path, expected_sha256, &[])
}

/// Same as [`verify_file`], plus additional caller-supplied forbidden byte markers.
pub fn verify_file_with_forbid(
    path: &Path,
    expected_sha256: Option<&str>,
    extra_forbidden: &[&str],
) -> Result<VerifiedComponent> {
    let meta =
        std::fs::metadata(path).with_context(|| format!("failed to stat `{}`", path.display()))?;
    if !meta.is_file() {
        bail!("`{}` is not a regular file", path.display());
    }
    if meta.len() > MAX_VIEWER_MODULE_BYTES as u64 {
        bail!(
            "`{}` is {} bytes, exceeding {} byte limit",
            path.display(),
            meta.len(),
            MAX_VIEWER_MODULE_BYTES
        );
    }
    let bytes =
        std::fs::read(path).with_context(|| format!("failed to read `{}`", path.display()))?;
    let verified = verify_component_bytes_with_extra_scan(&bytes, extra_forbidden)
        .with_context(|| format!("verification failed for `{}`", path.display()))?;
    if let Some(expected) = expected_sha256 {
        if !is_sha256_hex(expected) {
            return Err(anyhow!(
                "expected SHA-256 `{expected}` is not 64 lowercase hex characters"
            ));
        }
        if verified.sha256 != expected {
            bail!(
                "SHA-256 mismatch for `{}`: expected `{expected}`, got `{}`",
                path.display(),
                verified.sha256
            );
        }
    }
    Ok(verified)
}
