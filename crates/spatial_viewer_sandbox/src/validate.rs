//! Compile-time DoS pre-gate (`wasmparser`) and runtime ABI validators.
//!
//! [`sandbox_wasm_features`] and [`validate_component_bytes`] are shared by
//! both the host artifact gate and the viewer sandbox so no untrusted binary
//! reaches Cranelift before passing structural, complexity, import, and export
//! checks.

use std::collections::{BTreeMap, BTreeSet};

use sha2::{Digest, Sha256};
use thiserror::Error;
use wasmparser::{
    ComponentExternalKind, ComponentType, ComponentTypeDeclaration, ComponentTypeRef, CoreType,
    ElementItems, FuncValidatorAllocations, InstanceTypeDeclaration, Operator, Parser, Payload,
    TypeBounds, ValidPayload, Validator, WasmFeatures,
};

use crate::limits::{MAX_STORE_MEMORIES, MAX_STORE_TABLES, MAX_TABLE_ELEMENTS};
use crate::types::{
    BillboardMode, ColorRgba, CoordSpace, HttpMethod, HttpRouteDecl, LayoutBox, MarkerShape,
    PanelAnchor, PanelSpec, PrimTransform, ScenePrimEntry, ScenePrimitive, UiNode, UiSurfaceStyle,
    UiTextRole, UiTone, UiWidget,
};
use crate::wit::spatial::viewer::{scene as wit_scene, types as wit_types, ui as wit_ui};

/// Maximum accepted `.wasm` component size (`16 MiB`).
pub const MAX_COMPONENT_BYTES: usize = 16 * 1024 * 1024;

/// Maximum core functions summed across all nested modules inside one component.
pub const MAX_COMPONENT_FUNCTIONS: u32 = 2_048;

/// Maximum local variable declarations permitted inside a single function body.
pub const MAX_LOCALS_PER_FUNCTION: u32 = 4_096;

/// Maximum data segments summed across all nested modules inside one component.
pub const MAX_DATA_SEGMENTS: u32 = 1_024;

/// Maximum cumulative data segment payload bytes (`8 MiB`).
pub const MAX_TOTAL_DATA_BYTES: usize = 8 * 1024 * 1024;

/// Maximum nested core modules + nested components combined.
pub const MAX_NESTED_UNITS: u32 = 16;

/// Maximum nested WebAssembly components inside a component (bounds flattening blowup).
pub const MAX_NESTED_COMPONENTS: u32 = 2;

/// Maximum component/module nesting depth.
pub const MAX_NESTING_DEPTH: usize = 4;

/// Maximum core module instantiations (`Payload::InstanceSection`) summed across a component.
pub const MAX_CORE_INSTANCES: u32 = 16;

/// Maximum component instantiations (`Payload::ComponentInstanceSection`) summed across a component.
pub const MAX_COMPONENT_INSTANCES: u32 = 8;

/// Maximum Component Model canonical entries (`Payload::ComponentCanonicalSection`).
pub const MAX_CANONICALS: u32 = 256;

/// Maximum cumulative core + component type definitions across a component.
pub const MAX_TOTAL_TYPES: u32 = 4_096;

/// Maximum core globals summed across all nested modules.
pub const MAX_GLOBALS: u32 = 512;

/// Maximum element segments summed across all nested modules.
pub const MAX_ELEMENT_SEGMENTS: u32 = 256;

/// Maximum cumulative element items across all element segments in a component.
pub const MAX_TOTAL_ELEMENT_ITEMS: u32 = 65_536;

/// Maximum nesting depth for recursive component/instance type declarations.
const MAX_TYPE_NESTING_DEPTH: usize = 64;

/// Maximum single function body byte size (`128 KiB`).
pub const MAX_FUNCTION_BODY_BYTES: usize = 128 * 1024;

/// Maximum operators per single function body (`32_768`).
pub const MAX_OPERATORS_PER_FUNCTION: u32 = 32_768;

/// Maximum targets in a single `br_table` instruction.
pub const MAX_BR_TABLE_TARGETS: u32 = 1_024;

/// Maximum initial linear memory pages (`1_024` × `64 KiB` = `64 MiB`).
pub const MAX_INITIAL_MEMORY_PAGES: u64 = 1_024;

/// Maximum UI tree depth enforced at frame-end single-commit validation.
pub const MAX_UI_TREE_DEPTH: usize = 12;

/// Maximum vertices allowed in a single 3D polyline primitive.
pub const MAX_POLYLINE_VERTICES: usize = 256;

/// Maximum cumulative polyline vertices across all 3D primitives owned by one module.
pub const MAX_MODULE_POLYLINE_VERTICES: usize = 4_096;

/// Maximum options allowed in a UI `select` widget.
pub const MAX_SELECT_OPTIONS: usize = 64;

/// Maximum allowed plugin HTTP request path length (excluding query).
pub const MAX_HTTP_PATH_BYTES: usize = 1_024;

/// Maximum allowed plugin HTTP query string length.
pub const MAX_HTTP_QUERY_BYTES: usize = 4_096;

/// Maximum allowed plugin HTTP or action JSON body length (`256 KiB`).
pub const MAX_BACKEND_BODY_BYTES: usize = 256 * 1024;

/// Maximum point keys allowed in a single `dispatch-action` call.
pub const MAX_ACTION_POINT_KEYS: usize = 64;

/// Exact set of WIT interfaces a viewer component is allowed to import.
pub const ALLOWED_WIT_IMPORTS: &[&str] = &[
    "spatial:viewer/types@1.0.0",
    "spatial:viewer/ui@1.0.0",
    "spatial:viewer/scene@1.0.0",
    "spatial:viewer/surface@1.0.0",
    "spatial:viewer/host@1.0.0",
    "spatial:viewer/morph@1.0.0",
    "spatial:viewer/scenery@1.0.0",
];

/// Zero-authority type-equality imports emitted by `wit-component` for
/// `use types.{init-info, viewer-event};` at world scope in `spatial-viewer.wit`.
pub const ALLOWED_WIT_TYPE_IMPORTS: &[&str] = &["init-info", "viewer-event"];

/// Required top-level lifecycle exports defined by `spatial:viewer/plugin@1.0.0`.
pub const REQUIRED_LIFECYCLE_EXPORTS: &[&str] = &["init", "on-event"];

/// Authoritative shared [`WasmFeatures`] bitmask for both host validation and
/// Wasmtime compilation.
///
/// Enables `WASM2 | SIMD | BULK_MEMORY | COMPONENT_MODEL` minus `GC_TYPES`
/// (exact parity with Wasmtime built without the `gc` feature) and explicitly
/// disables `THREADS`, `MULTI_MEMORY`, `MEMORY64`, `TAIL_CALL`, `RELAXED_SIMD`,
/// `EXCEPTIONS`, `GC`, `GC_TYPES`, `FUNCTION_REFERENCES`, `EXTENDED_CONST`,
/// and component-model async.
pub fn sandbox_wasm_features() -> WasmFeatures {
    (WasmFeatures::WASM2
        | WasmFeatures::SIMD
        | WasmFeatures::BULK_MEMORY
        | WasmFeatures::COMPONENT_MODEL)
        - WasmFeatures::GC_TYPES
}

/// Metadata extracted by [`validate_component_bytes`] upon passing all gates.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ValidatedComponentMeta {
    pub byte_len: usize,
    pub sha256: String,
    pub function_count: u32,
    pub data_segment_count: u32,
    pub nested_unit_count: u32,
    pub imports: Vec<String>,
    pub exports: Vec<String>,
}

/// Errors returned by [`validate_component_bytes`].
#[derive(Debug, Error, Clone, PartialEq, Eq)]
pub enum ValidationError {
    #[error("component binary is empty")]
    EmptyBinary,
    #[error("component binary exceeds 16 MiB limit ({size} > {MAX_COMPONENT_BYTES} bytes)")]
    BinaryTooLarge { size: usize },
    #[error("binary is not a valid WebAssembly Component (raw core modules are rejected)")]
    NotAComponent,
    #[error("WebAssembly structural validation failed: {0}")]
    WasmValidation(String),
    #[error("nested modules/components limit exceeded ({count} > {MAX_NESTED_UNITS})")]
    TooManyNestedUnits { count: u32 },
    #[error("nested component count exceeded ({count} > {MAX_NESTED_COMPONENTS})")]
    TooManyNestedComponents { count: u32 },
    #[error("component nesting depth exceeded ({depth} > {MAX_NESTING_DEPTH})")]
    NestingTooDeep { depth: usize },
    #[error("core instance count exceeded ({count} > {MAX_CORE_INSTANCES})")]
    TooManyCoreInstances { count: u32 },
    #[error("component instance count exceeded ({count} > {MAX_COMPONENT_INSTANCES})")]
    TooManyComponentInstances { count: u32 },
    #[error("component canonical count exceeded ({count} > {MAX_CANONICALS})")]
    TooManyCanonicals { count: u32 },
    #[error("total type count exceeded ({count} > {MAX_TOTAL_TYPES})")]
    TooManyTypes { count: u32 },
    #[error("global count exceeded ({count} > {MAX_GLOBALS})")]
    TooManyGlobals { count: u32 },
    #[error("element segment count exceeded ({count} > {MAX_ELEMENT_SEGMENTS})")]
    TooManyElementSegments { count: u32 },
    #[error("total element item count exceeded ({count} > {MAX_TOTAL_ELEMENT_ITEMS})")]
    TooManyElementItems { count: u32 },
    #[error("core or component `start` sections are forbidden in viewer plugins")]
    StartSectionForbidden,
    #[error("WASI import `{0}` is forbidden (zero ambient authority)")]
    WasiImportForbidden(String),
    #[error("disallowed component import `{0}` (only `spatial:viewer/*@1.0.0` is permitted)")]
    DisallowedImport(String),
    #[error("component missing required `spatial:viewer/plugin@1.0.0` export `{0}`")]
    MissingRequiredExport(&'static str),
    #[error("function count exceeded ({count} > {MAX_COMPONENT_FUNCTIONS})")]
    TooManyFunctions { count: u32 },
    #[error("function body byte size exceeded ({size} > {MAX_FUNCTION_BODY_BYTES})")]
    FunctionBodyTooLarge { size: usize },
    #[error("function local count exceeded ({count} > {MAX_LOCALS_PER_FUNCTION})")]
    TooManyLocals { count: u32 },
    #[error("function operator count exceeded ({count} > {MAX_OPERATORS_PER_FUNCTION})")]
    TooManyOperators { count: u32 },
    #[error("br_table target count exceeded ({count} > {MAX_BR_TABLE_TARGETS})")]
    BrTableTooLarge { count: u32 },
    #[error("data segment count exceeded ({count} > {MAX_DATA_SEGMENTS})")]
    TooManyDataSegments { count: u32 },
    #[error("total data segment bytes exceeded ({bytes} > {MAX_TOTAL_DATA_BYTES})")]
    DataPayloadTooLarge { bytes: usize },
    #[error("declared memory count exceeded ({count} > {MAX_STORE_MEMORIES})")]
    TooManyMemories { count: usize },
    #[error("initial memory size ({pages} pages) exceeds 64 MiB limit")]
    InitialMemoryTooLarge { pages: u64 },
    #[error("declared table count exceeded ({count} > {MAX_STORE_TABLES})")]
    TooManyTables { count: usize },
    #[error("initial table size ({elements}) exceeds {MAX_TABLE_ELEMENTS} element limit")]
    InitialTableTooLarge { elements: u64 },
}

/// Streaming `wasmparser` pre-gate verifying structural validity, complexity
/// ceilings, zero core `start` sections, zero WASI/unknown imports, and
/// required `spatial:viewer/plugin@1.0.0` lifecycle exports.
pub fn validate_component_bytes(bytes: &[u8]) -> Result<ValidatedComponentMeta, ValidationError> {
    if bytes.is_empty() {
        return Err(ValidationError::EmptyBinary);
    }
    if bytes.len() > MAX_COMPONENT_BYTES {
        return Err(ValidationError::BinaryTooLarge { size: bytes.len() });
    }
    if !Parser::is_component(bytes) {
        return Err(ValidationError::NotAComponent);
    }

    let features = sandbox_wasm_features();
    let mut parser = Parser::new(0);
    parser.set_features(features);
    let mut validator = Validator::new_with_features(features);
    let mut func_allocs = FuncValidatorAllocations::default();

    let mut nesting_depth: usize = 0;
    let mut nested_units: u32 = 0;
    let mut nested_components: u32 = 0;
    let mut core_instance_count: u32 = 0;
    let mut component_instance_count: u32 = 0;
    let mut canonical_count: u32 = 0;
    let mut total_type_count: u32 = 0;
    let mut global_count: u32 = 0;
    let mut element_segment_count: u32 = 0;
    let mut total_element_items: u32 = 0;
    let mut function_count: u32 = 0;
    let mut data_segment_count: u32 = 0;
    let mut total_data_bytes: usize = 0;
    let mut memory_count: usize = 0;
    let mut table_count: usize = 0;
    let mut imports = Vec::new();
    let mut exports = Vec::new();
    let mut exported_funcs = BTreeSet::new();

    for payload_res in parser.parse_all(bytes) {
        let payload =
            payload_res.map_err(|err| ValidationError::WasmValidation(err.to_string()))?;

        // Run cheap structural and complexity pre-gate checks BEFORE invoking
        // wasmparser's full type-checker (`validator.payload` / `func_validator.validate`).
        match &payload {
            Payload::ModuleSection { .. } => {
                nested_units = nested_units.saturating_add(1);
                if nested_units > MAX_NESTED_UNITS {
                    return Err(ValidationError::TooManyNestedUnits {
                        count: nested_units,
                    });
                }
                nesting_depth += 1;
                if nesting_depth > MAX_NESTING_DEPTH {
                    return Err(ValidationError::NestingTooDeep {
                        depth: nesting_depth,
                    });
                }
            }
            Payload::ComponentSection { .. } => {
                nested_units = nested_units.saturating_add(1);
                if nested_units > MAX_NESTED_UNITS {
                    return Err(ValidationError::TooManyNestedUnits {
                        count: nested_units,
                    });
                }
                nested_components = nested_components.saturating_add(1);
                if nested_components > MAX_NESTED_COMPONENTS {
                    return Err(ValidationError::TooManyNestedComponents {
                        count: nested_components,
                    });
                }
                nesting_depth += 1;
                if nesting_depth > MAX_NESTING_DEPTH {
                    return Err(ValidationError::NestingTooDeep {
                        depth: nesting_depth,
                    });
                }
            }
            Payload::End(_) => {
                nesting_depth = nesting_depth.saturating_sub(1);
            }
            Payload::StartSection { .. } | Payload::ComponentStartSection { .. } => {
                return Err(ValidationError::StartSectionForbidden);
            }
            Payload::InstanceSection(reader) => {
                core_instance_count = core_instance_count.saturating_add(reader.count());
                if core_instance_count > MAX_CORE_INSTANCES {
                    return Err(ValidationError::TooManyCoreInstances {
                        count: core_instance_count,
                    });
                }
            }
            Payload::ComponentInstanceSection(reader) => {
                component_instance_count = component_instance_count.saturating_add(reader.count());
                if component_instance_count > MAX_COMPONENT_INSTANCES {
                    return Err(ValidationError::TooManyComponentInstances {
                        count: component_instance_count,
                    });
                }
            }
            Payload::ComponentCanonicalSection(reader) => {
                canonical_count = canonical_count.saturating_add(reader.count());
                if canonical_count > MAX_CANONICALS {
                    return Err(ValidationError::TooManyCanonicals {
                        count: canonical_count,
                    });
                }
            }
            Payload::TypeSection(reader) => {
                total_type_count = total_type_count.saturating_add(reader.count());
                if total_type_count > MAX_TOTAL_TYPES {
                    return Err(ValidationError::TooManyTypes {
                        count: total_type_count,
                    });
                }
            }
            Payload::CoreTypeSection(reader) => {
                if total_type_count.saturating_add(reader.count()) > MAX_TOTAL_TYPES {
                    return Err(ValidationError::TooManyTypes {
                        count: total_type_count.saturating_add(reader.count()),
                    });
                }
                for ty_res in reader.clone() {
                    let ty =
                        ty_res.map_err(|err| ValidationError::WasmValidation(err.to_string()))?;
                    account_core_type(&ty, &mut total_type_count)?;
                }
            }
            Payload::ComponentTypeSection(reader) => {
                if total_type_count.saturating_add(reader.count()) > MAX_TOTAL_TYPES {
                    return Err(ValidationError::TooManyTypes {
                        count: total_type_count.saturating_add(reader.count()),
                    });
                }
                for ty_res in reader.clone() {
                    let ty =
                        ty_res.map_err(|err| ValidationError::WasmValidation(err.to_string()))?;
                    account_component_type(&ty, &mut total_type_count, 0)?;
                }
            }
            Payload::GlobalSection(reader) => {
                global_count = global_count.saturating_add(reader.count());
                if global_count > MAX_GLOBALS {
                    return Err(ValidationError::TooManyGlobals {
                        count: global_count,
                    });
                }
            }
            Payload::ElementSection(reader) => {
                element_segment_count = element_segment_count.saturating_add(reader.count());
                if element_segment_count > MAX_ELEMENT_SEGMENTS {
                    return Err(ValidationError::TooManyElementSegments {
                        count: element_segment_count,
                    });
                }
                for elem_res in reader.clone() {
                    let elem =
                        elem_res.map_err(|err| ValidationError::WasmValidation(err.to_string()))?;
                    let item_count = match elem.items {
                        ElementItems::Functions(r) => r.count(),
                        ElementItems::Expressions(_, r) => r.count(),
                    };
                    total_element_items = total_element_items.saturating_add(item_count);
                    if total_element_items > MAX_TOTAL_ELEMENT_ITEMS {
                        return Err(ValidationError::TooManyElementItems {
                            count: total_element_items,
                        });
                    }
                }
            }
            Payload::ComponentImportSection(reader) if nesting_depth == 0 => {
                for import_res in reader.clone() {
                    let import = import_res
                        .map_err(|err| ValidationError::WasmValidation(err.to_string()))?;
                    let name = import.name.0;
                    if name.starts_with("wasi:") {
                        return Err(ValidationError::WasiImportForbidden(name.to_owned()));
                    }
                    match import.ty {
                        ComponentTypeRef::Instance(_) => {
                            if !ALLOWED_WIT_IMPORTS.contains(&name) {
                                return Err(ValidationError::DisallowedImport(name.to_owned()));
                            }
                            imports.push(name.to_owned());
                        }
                        ComponentTypeRef::Type(TypeBounds::Eq(_)) => {
                            if !ALLOWED_WIT_TYPE_IMPORTS.contains(&name) {
                                return Err(ValidationError::DisallowedImport(name.to_owned()));
                            }
                        }
                        _ => {
                            return Err(ValidationError::DisallowedImport(name.to_owned()));
                        }
                    }
                }
            }
            Payload::ComponentExportSection(reader) if nesting_depth == 0 => {
                for export_res in reader.clone() {
                    let export = export_res
                        .map_err(|err| ValidationError::WasmValidation(err.to_string()))?;
                    let name = export.name.0;
                    exports.push(name.to_owned());
                    if matches!(export.kind, ComponentExternalKind::Func) {
                        exported_funcs.insert(name.to_owned());
                    }
                }
            }
            Payload::FunctionSection(reader) => {
                function_count = function_count.saturating_add(reader.count());
                if function_count > MAX_COMPONENT_FUNCTIONS {
                    return Err(ValidationError::TooManyFunctions {
                        count: function_count,
                    });
                }
            }
            Payload::CodeSectionEntry(body) => {
                let body_len = body.range().len();
                if body_len > MAX_FUNCTION_BODY_BYTES {
                    return Err(ValidationError::FunctionBodyTooLarge { size: body_len });
                }
                let locals_reader = body
                    .get_locals_reader()
                    .map_err(|err| ValidationError::WasmValidation(err.to_string()))?;
                let mut locals_total: u32 = 0;
                for local_res in locals_reader {
                    let (count, _ty) = local_res
                        .map_err(|err| ValidationError::WasmValidation(err.to_string()))?;
                    locals_total = locals_total.saturating_add(count);
                    if locals_total > MAX_LOCALS_PER_FUNCTION {
                        return Err(ValidationError::TooManyLocals {
                            count: locals_total,
                        });
                    }
                }

                let ops_reader = body
                    .get_operators_reader()
                    .map_err(|err| ValidationError::WasmValidation(err.to_string()))?;
                let mut op_count: u32 = 0;
                for op_res in ops_reader {
                    let op =
                        op_res.map_err(|err| ValidationError::WasmValidation(err.to_string()))?;
                    op_count = op_count.saturating_add(1);
                    if op_count > MAX_OPERATORS_PER_FUNCTION {
                        return Err(ValidationError::TooManyOperators { count: op_count });
                    }
                    if let Operator::BrTable { targets } = op {
                        if targets.len() > MAX_BR_TABLE_TARGETS {
                            return Err(ValidationError::BrTableTooLarge {
                                count: targets.len(),
                            });
                        }
                    }
                }
            }
            Payload::DataSection(reader) => {
                data_segment_count = data_segment_count.saturating_add(reader.count());
                if data_segment_count > MAX_DATA_SEGMENTS {
                    return Err(ValidationError::TooManyDataSegments {
                        count: data_segment_count,
                    });
                }
                for seg_res in reader.clone() {
                    let seg =
                        seg_res.map_err(|err| ValidationError::WasmValidation(err.to_string()))?;
                    total_data_bytes = total_data_bytes.saturating_add(seg.data.len());
                    if total_data_bytes > MAX_TOTAL_DATA_BYTES {
                        return Err(ValidationError::DataPayloadTooLarge {
                            bytes: total_data_bytes,
                        });
                    }
                }
            }
            Payload::MemorySection(reader) => {
                for mem_res in reader.clone() {
                    let mem =
                        mem_res.map_err(|err| ValidationError::WasmValidation(err.to_string()))?;
                    memory_count += 1;
                    if memory_count > MAX_STORE_MEMORIES {
                        return Err(ValidationError::TooManyMemories {
                            count: memory_count,
                        });
                    }
                    if mem.initial > MAX_INITIAL_MEMORY_PAGES {
                        return Err(ValidationError::InitialMemoryTooLarge { pages: mem.initial });
                    }
                }
            }
            Payload::TableSection(reader) => {
                for tbl_res in reader.clone() {
                    let tbl =
                        tbl_res.map_err(|err| ValidationError::WasmValidation(err.to_string()))?;
                    table_count += 1;
                    if table_count > MAX_STORE_TABLES {
                        return Err(ValidationError::TooManyTables { count: table_count });
                    }
                    if tbl.ty.initial > MAX_TABLE_ELEMENTS as u64 {
                        return Err(ValidationError::InitialTableTooLarge {
                            elements: tbl.ty.initial,
                        });
                    }
                }
            }
            _ => {}
        }

        let valid_payload = validator
            .payload(&payload)
            .map_err(|err| ValidationError::WasmValidation(err.to_string()))?;

        if let ValidPayload::Func(to_validate, body) = valid_payload {
            let mut func_validator = to_validate.into_validator(func_allocs);
            func_validator
                .validate(&body)
                .map_err(|err| ValidationError::WasmValidation(err.to_string()))?;
            func_allocs = func_validator.into_allocations();
        }
    }

    for &required in REQUIRED_LIFECYCLE_EXPORTS {
        if !exported_funcs.contains(required) {
            return Err(ValidationError::MissingRequiredExport(required));
        }
    }

    let sha256 = hex::encode(Sha256::digest(bytes));

    Ok(ValidatedComponentMeta {
        byte_len: bytes.len(),
        sha256,
        function_count,
        data_segment_count,
        nested_unit_count: nested_units,
        imports,
        exports,
    })
}

fn charge_type_count(total: &mut u32, add: usize) -> Result<(), ValidationError> {
    let add_u32 = u32::try_from(add).unwrap_or(u32::MAX);
    *total = total.saturating_add(add_u32);
    if *total > MAX_TOTAL_TYPES {
        return Err(ValidationError::TooManyTypes { count: *total });
    }
    Ok(())
}

fn account_core_type(core_ty: &CoreType<'_>, total: &mut u32) -> Result<(), ValidationError> {
    charge_type_count(total, 1)?;
    match core_ty {
        CoreType::Rec(rec_group) => {
            let extra = rec_group.types().len().saturating_sub(1);
            if extra > 0 {
                charge_type_count(total, extra)?;
            }
        }
        CoreType::Module(decls) => {
            for decl in decls.iter() {
                match decl {
                    wasmparser::ModuleTypeDeclaration::Type(rec_group) => {
                        charge_type_count(total, rec_group.types().len().max(1))?;
                    }
                    _ => charge_type_count(total, 1)?,
                }
            }
        }
    }
    Ok(())
}

fn account_component_type(
    comp_ty: &ComponentType<'_>,
    total: &mut u32,
    depth: usize,
) -> Result<(), ValidationError> {
    if depth > MAX_TYPE_NESTING_DEPTH {
        return Err(ValidationError::NestingTooDeep { depth });
    }
    charge_type_count(total, 1)?;
    match comp_ty {
        ComponentType::Instance(decls) => {
            for decl in decls.iter() {
                match decl {
                    InstanceTypeDeclaration::CoreType(ct) => account_core_type(ct, total)?,
                    InstanceTypeDeclaration::Type(inner) => {
                        account_component_type(inner, total, depth + 1)?
                    }
                    InstanceTypeDeclaration::Alias(_) | InstanceTypeDeclaration::Export { .. } => {
                        charge_type_count(total, 1)?;
                    }
                }
            }
        }
        ComponentType::Component(decls) => {
            for decl in decls.iter() {
                match decl {
                    ComponentTypeDeclaration::CoreType(ct) => account_core_type(ct, total)?,
                    ComponentTypeDeclaration::Type(inner) => {
                        account_component_type(inner, total, depth + 1)?
                    }
                    ComponentTypeDeclaration::Alias(_)
                    | ComponentTypeDeclaration::Export { .. }
                    | ComponentTypeDeclaration::Import(_) => {
                        charge_type_count(total, 1)?;
                    }
                }
            }
        }
        ComponentType::Defined(_) | ComponentType::Func(_) | ComponentType::Resource { .. } => {}
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Runtime ABI Validation Helpers
// ---------------------------------------------------------------------------

/// Strips ASCII/Unicode control characters and BiDi override codepoints, then
/// truncates cleanly to at most `max_chars` Unicode scalar values.
pub fn sanitize_text(raw: &str, max_chars: usize) -> String {
    let mut out = String::with_capacity(raw.len().min(max_chars));
    let mut count = 0usize;
    let max_inspect = max_chars.saturating_mul(4).max(64);
    for ch in raw.chars().take(max_inspect) {
        if count >= max_chars {
            break;
        }
        if is_forbidden_control_or_bidi(ch) {
            if matches!(ch, '\n' | '\r' | '\t') && !out.ends_with(' ') && !out.is_empty() {
                out.push(' ');
                count += 1;
            }
            continue;
        }
        out.push(ch);
        count += 1;
    }
    out.trim().to_owned()
}

fn is_forbidden_control_or_bidi(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{061C}'
        )
}

/// Verifies that a point key is strictly an opaque per-session token `"pt:<u64>"`.
pub fn is_valid_opaque_point_token(token: &str) -> bool {
    let Some(digits) = token.strip_prefix("pt:") else {
        return false;
    };
    if digits.is_empty() || digits.len() > 20 || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return false;
    }
    digits.parse::<u64>().is_ok()
}

/// Ensures a point key crossing into Wasm never exposes raw OS paths.
pub(crate) fn ensure_opaque_point_key(raw: &str) -> String {
    if is_valid_opaque_point_token(raw) {
        return raw.to_owned();
    }
    let digest = Sha256::digest(raw.as_bytes());
    let mut id_bytes = [0u8; 8];
    id_bytes.copy_from_slice(&digest[..8]);
    let id = u64::from_le_bytes(id_bytes);
    format!("pt:{id}")
}

/// Sanitizes a point label so directory components never leak into Wasm.
pub(crate) fn sanitize_point_label(raw: &str) -> String {
    let trimmed = raw.trim_end_matches(['/', '\\']);
    let base = trimmed.rsplit(['/', '\\']).next().unwrap_or(trimmed);
    sanitize_text(base, 128)
}

pub fn validate_finite_range(value: f32, min: f32, max: f32, field: &str) -> Result<f32, String> {
    if !value.is_finite() {
        return Err(format!("{field} must be finite"));
    }
    if value < min || value > max {
        return Err(format!("{field} ({value}) must be within [{min}, {max}]"));
    }
    Ok(value)
}

pub fn validate_vec3(v: wit_types::Vec3, max_abs: f32, field: &str) -> Result<[f32; 3], String> {
    let arr = [v.x, v.y, v.z];
    for (idx, c) in arr.into_iter().enumerate() {
        if !c.is_finite() {
            return Err(format!("{field}[{idx}] must be finite"));
        }
        if c.abs() > max_abs {
            return Err(format!(
                "{field}[{idx}] ({c}) exceeds magnitude cap {max_abs}"
            ));
        }
    }
    Ok(arr)
}

pub fn validate_unit_quat(q: wit_types::Quat) -> Result<[f32; 4], String> {
    let arr = [q.x, q.y, q.z, q.w];
    if !arr.iter().all(|c| c.is_finite()) {
        return Err("rotation quaternion components must be finite".to_owned());
    }
    let norm_sq = arr[0] * arr[0] + arr[1] * arr[1] + arr[2] * arr[2] + arr[3] * arr[3];
    if !(0.96..=1.04).contains(&norm_sq) {
        return Err(format!(
            "rotation quaternion must be unit length (norm_sq={norm_sq})"
        ));
    }
    let inv = norm_sq.sqrt().recip();
    Ok([arr[0] * inv, arr[1] * inv, arr[2] * inv, arr[3] * inv])
}

pub fn validate_color_rgba(c: wit_types::ColorRgba, field: &str) -> Result<ColorRgba, String> {
    Ok(ColorRgba {
        r: validate_finite_range(c.r, 0.0, 1.0, &format!("{field}.r"))?,
        g: validate_finite_range(c.g, 0.0, 1.0, &format!("{field}.g"))?,
        b: validate_finite_range(c.b, 0.0, 1.0, &format!("{field}.b"))?,
        a: validate_finite_range(c.a, 0.0, 1.0, &format!("{field}.a"))?,
    })
}

pub(crate) fn validate_panel_spec(spec: wit_ui::PanelSpec) -> Result<PanelSpec, String> {
    if !spec.width_px.is_finite() || spec.width_px <= 0.0 {
        return Err("panel width_px must be finite and positive".to_owned());
    }
    if !spec.max_height_px.is_finite() || spec.max_height_px <= 0.0 {
        return Err("panel max_height_px must be finite and positive".to_owned());
    }
    let title = sanitize_text(&spec.title, 96);
    if title.is_empty() {
        return Err("panel title must not be empty".to_owned());
    }
    Ok(PanelSpec {
        title,
        anchor: PanelAnchor::from(spec.anchor),
        width_px: spec.width_px.clamp(120.0, 420.0),
        max_height_px: spec.max_height_px.clamp(80.0, 600.0),
        collapsible: spec.collapsible,
        expanded: spec.expanded,
        visible: spec.visible,
    })
}

fn validate_layout_box(lb: wit_ui::LayoutBox) -> Result<LayoutBox, String> {
    Ok(LayoutBox {
        gap_px: validate_finite_range(lb.gap_px, 0.0, 128.0, "layout.gap_px")?,
        padding_px: validate_finite_range(lb.padding_px, 0.0, 128.0, "layout.padding_px")?,
        wrap: lb.wrap,
    })
}

pub(crate) fn validate_ui_node(
    node: wit_ui::UiNode,
    has_pixel_buffer_perm: bool,
    owned_surfaces: &BTreeSet<u32>,
) -> Result<UiNode, String> {
    if node.parent == Some(node.id) {
        return Err(format!("ui node {} cannot be its own parent", node.id));
    }

    let widget = match node.widget {
        wit_ui::UiWidget::Column(lb) => UiWidget::Column(validate_layout_box(lb)?),
        wit_ui::UiWidget::Row(lb) => UiWidget::Row(validate_layout_box(lb)?),
        wit_ui::UiWidget::Card((style, lb)) => UiWidget::Card {
            style: UiSurfaceStyle::from(style),
            layout: validate_layout_box(lb)?,
        },
        wit_ui::UiWidget::Text(w) => UiWidget::Text {
            text: sanitize_text(&w.text, 512),
            role: UiTextRole::from(w.role),
            tone: UiTone::from(w.tone),
        },
        wit_ui::UiWidget::Badge(w) => UiWidget::Badge {
            text: sanitize_text(&w.text, 64),
            tone: UiTone::from(w.tone),
        },
        wit_ui::UiWidget::Stat(w) => UiWidget::Stat {
            label: sanitize_text(&w.label, 64),
            value: sanitize_text(&w.value, 128),
            tone: UiTone::from(w.tone),
        },
        wit_ui::UiWidget::Button(w) => UiWidget::Button {
            label: sanitize_text(&w.label, 64),
            tone: UiTone::from(w.tone),
            enabled: w.enabled,
            active: w.active,
        },
        wit_ui::UiWidget::Toggle(w) => UiWidget::Toggle {
            label: sanitize_text(&w.label, 64),
            checked: w.checked,
            enabled: w.enabled,
        },
        wit_ui::UiWidget::Slider(w) => {
            if !w.min.is_finite()
                || !w.max.is_finite()
                || !w.value.is_finite()
                || !w.step.is_finite()
                || !(w.max - w.min).is_finite()
            {
                return Err("slider numeric fields and span must be finite".to_owned());
            }
            if w.min >= w.max {
                return Err("slider min must be strictly less than max".to_owned());
            }
            if w.step < 0.0 {
                return Err("slider step must be non-negative".to_owned());
            }
            UiWidget::Slider {
                label: sanitize_text(&w.label, 64),
                value: w.value.clamp(w.min, w.max),
                min: w.min,
                max: w.max,
                step: w.step,
                unit: w
                    .unit
                    .map(|u| sanitize_text(&u, 16))
                    .filter(|u| !u.is_empty()),
                enabled: w.enabled,
            }
        }
        wit_ui::UiWidget::Select(w) => {
            if w.options.len() > MAX_SELECT_OPTIONS {
                return Err(format!(
                    "select widget exceeds {MAX_SELECT_OPTIONS} options limit"
                ));
            }
            if !w.options.is_empty() && (w.selected as usize) >= w.options.len() {
                return Err(format!(
                    "select index {} out of bounds for {} options",
                    w.selected,
                    w.options.len()
                ));
            }
            let selected = if w.options.is_empty() { 0 } else { w.selected };
            let options = w
                .options
                .into_iter()
                .map(|o| sanitize_text(&o, 64))
                .collect();
            UiWidget::Select {
                label: sanitize_text(&w.label, 64),
                options,
                selected,
                enabled: w.enabled,
            }
        }
        wit_ui::UiWidget::TextInput(w) => {
            let max_len = w.max_len.min(1_024);
            let value_cap = if max_len == 0 {
                1_024
            } else {
                max_len as usize
            };
            UiWidget::TextInput {
                placeholder: sanitize_text(&w.placeholder, 128),
                value: sanitize_text(&w.value, value_cap),
                max_len,
                enabled: w.enabled,
            }
        }
        wit_ui::UiWidget::Meter(w) => {
            if !w.fraction.is_finite() {
                return Err("meter fraction must be finite".to_owned());
            }
            UiWidget::Meter {
                fraction: w.fraction.clamp(0.0, 1.0),
                label: w
                    .label
                    .map(|l| sanitize_text(&l, 64))
                    .filter(|l| !l.is_empty()),
                tone: UiTone::from(w.tone),
            }
        }
        wit_ui::UiWidget::Divider => UiWidget::Divider,
        wit_ui::UiWidget::PixelCanvas(w) => {
            if !has_pixel_buffer_perm {
                return Err(
                    "permission denied: viewer_pixel_buffer required for pixel-canvas".to_owned(),
                );
            }
            if !owned_surfaces.contains(&w.surface) {
                return Err(format!(
                    "pixel-canvas references unknown surface {}",
                    w.surface
                ));
            }
            let display_width_px =
                validate_finite_range(w.display_width_px, 1.0, 1_024.0, "pixel_canvas.width")?;
            let display_height_px =
                validate_finite_range(w.display_height_px, 1.0, 1_024.0, "pixel_canvas.height")?;
            UiWidget::PixelCanvas {
                surface: w.surface,
                display_width_px,
                display_height_px,
                interactive: w.interactive,
            }
        }
    };

    Ok(UiNode {
        id: node.id,
        parent: node.parent,
        order: node.order,
        visible: node.visible,
        widget,
    })
}

/// Frame-end single-commit validation of a module's retained UI forest.
///
/// Runs O(N) cycle detection, verifies every parent exists and is a container
/// widget, ensures tree depth `<= MAX_UI_TREE_DEPTH` (12), and verifies any
/// referenced `PixelCanvas` surfaces are still live.
pub fn validate_ui_tree(
    nodes: &BTreeMap<u32, UiNode>,
    owned_surfaces: &BTreeSet<u32>,
    max_nodes: u32,
) -> Result<(), String> {
    if nodes.len() > max_nodes as usize {
        return Err(format!(
            "ui tree exceeds node limit ({} > {max_nodes})",
            nodes.len()
        ));
    }

    // 0 = unvisited, 1 = visiting (on current ancestor walk), 2 = verified + cached depth
    let mut state: BTreeMap<u32, u8> = BTreeMap::new();
    let mut depths: BTreeMap<u32, usize> = BTreeMap::new();

    for (&id, node) in nodes {
        if let UiWidget::PixelCanvas { surface, .. } = node.widget {
            if !owned_surfaces.contains(&surface) {
                return Err(format!(
                    "ui node {id} references destroyed surface {surface}"
                ));
            }
        }

        if state.get(&id).copied() == Some(2) {
            continue;
        }

        let mut chain = Vec::new();
        let mut cursor = Some(id);
        let base_depth = loop {
            let Some(curr_id) = cursor else {
                break 0usize;
            };
            if let Some(&cached) = depths.get(&curr_id) {
                break cached;
            }
            if state.get(&curr_id).copied() == Some(1) {
                return Err(format!(
                    "ui tree contains a parent cycle involving node {curr_id}"
                ));
            }
            let curr = nodes
                .get(&curr_id)
                .ok_or_else(|| format!("ui tree references missing parent node {curr_id}"))?;
            if let Some(parent_id) = curr.parent {
                let parent = nodes.get(&parent_id).ok_or_else(|| {
                    format!("ui node {curr_id} references missing parent node {parent_id}")
                })?;
                if !parent.widget.is_container() {
                    return Err(format!(
                        "ui node {curr_id} parent {parent_id} is not a container widget"
                    ));
                }
            }
            state.insert(curr_id, 1);
            chain.push(curr_id);
            cursor = curr.parent;
        };

        for (offset, node_id) in chain.into_iter().rev().enumerate() {
            let depth = base_depth + offset + 1;
            if depth > MAX_UI_TREE_DEPTH {
                return Err(format!(
                    "ui tree depth {depth} exceeds maximum {MAX_UI_TREE_DEPTH} at node {node_id}"
                ));
            }
            depths.insert(node_id, depth);
            state.insert(node_id, 2);
        }
    }

    Ok(())
}

pub(crate) fn validate_scene_prim(
    id: u32,
    transform: wit_scene::PrimTransform,
    prim: wit_scene::ScenePrimitive,
    visible: bool,
    has_pixel_buffer_perm: bool,
    owned_surfaces: &BTreeSet<u32>,
) -> Result<ScenePrimEntry, String> {
    let translation = validate_vec3(transform.translation, 100_000.0, "transform.translation")?;
    let rotation = validate_unit_quat(transform.rotation)?;
    let scale = [
        validate_finite_range(transform.scale.x, 0.001, 50.0, "transform.scale.x")?,
        validate_finite_range(transform.scale.y, 0.001, 50.0, "transform.scale.y")?,
        validate_finite_range(transform.scale.z, 0.001, 50.0, "transform.scale.z")?,
    ];
    let validated_transform = PrimTransform {
        space: CoordSpace::from(transform.space),
        translation,
        rotation,
        scale,
        billboard: BillboardMode::from(transform.billboard),
    };

    let validated_prim = match prim {
        wit_scene::ScenePrimitive::Quad(q) => {
            let size = [
                validate_finite_range(q.size.x, 0.001, 50.0, "quad.size.x")?,
                validate_finite_range(q.size.y, 0.001, 50.0, "quad.size.y")?,
            ];
            let color = validate_color_rgba(q.color, "quad.color")?;
            if let Some(sid) = q.surface {
                if !has_pixel_buffer_perm {
                    return Err(
                        "permission denied: viewer_pixel_buffer required to bind quad surface"
                            .to_owned(),
                    );
                }
                if !owned_surfaces.contains(&sid) {
                    return Err(format!("quad references unknown surface {sid}"));
                }
            }
            ScenePrimitive::Quad {
                size,
                color,
                surface: q.surface,
                double_sided: q.double_sided,
                unlit: q.unlit,
                interactive: q.interactive,
                draggable: q.draggable,
            }
        }
        wit_scene::ScenePrimitive::Polyline(p) => {
            if p.points.len() < 2 {
                return Err("polyline must contain at least 2 points".to_owned());
            }
            if p.points.len() > MAX_POLYLINE_VERTICES {
                return Err(format!(
                    "polyline vertex count {} exceeds limit {MAX_POLYLINE_VERTICES}",
                    p.points.len()
                ));
            }
            let mut points = Vec::with_capacity(p.points.len());
            for (i, pt) in p.points.into_iter().enumerate() {
                points.push(validate_vec3(
                    pt,
                    100_000.0,
                    &format!("polyline.points[{i}]"),
                )?);
            }
            let thickness = validate_finite_range(p.thickness, 0.0005, 2.0, "polyline.thickness")?;
            let color = validate_color_rgba(p.color, "polyline.color")?;
            ScenePrimitive::Polyline {
                points,
                thickness,
                color,
                closed: p.closed,
            }
        }
        wit_scene::ScenePrimitive::BoxFrame(b) => {
            let half_extents = [
                validate_finite_range(b.half_extents.x, 0.001, 50.0, "box_frame.half_extents.x")?,
                validate_finite_range(b.half_extents.y, 0.001, 50.0, "box_frame.half_extents.y")?,
                validate_finite_range(b.half_extents.z, 0.001, 50.0, "box_frame.half_extents.z")?,
            ];
            let color = validate_color_rgba(b.color, "box_frame.color")?;
            let fill_alpha = validate_finite_range(b.fill_alpha, 0.0, 1.0, "box_frame.fill_alpha")?;
            let line_thickness =
                validate_finite_range(b.line_thickness, 0.0005, 2.0, "box_frame.line_thickness")?;
            ScenePrimitive::BoxFrame {
                half_extents,
                color,
                fill_alpha,
                line_thickness,
                interactive: b.interactive,
            }
        }
        wit_scene::ScenePrimitive::Label(l) => {
            let text = sanitize_text(&l.text, 128);
            if text.is_empty() {
                return Err("label text must not be empty".to_owned());
            }
            let badge = l
                .badge
                .map(|b| sanitize_text(&b, 32))
                .filter(|b| !b.is_empty());
            let height_cubes =
                validate_finite_range(l.height_cubes, 0.05, 10.0, "label.height_cubes")?;
            ScenePrimitive::Label {
                text,
                badge,
                tone: UiTone::from(l.tone),
                height_cubes,
                interactive: l.interactive,
            }
        }
        wit_scene::ScenePrimitive::Marker(m) => {
            let radius = validate_finite_range(m.radius, 0.001, 25.0, "marker.radius")?;
            let color = validate_color_rgba(m.color, "marker.color")?;
            ScenePrimitive::Marker {
                shape: MarkerShape::from(m.shape),
                radius,
                color,
                interactive: m.interactive,
            }
        }
    };

    Ok(ScenePrimEntry {
        id,
        transform: validated_transform,
        prim: validated_prim,
        visible,
    })
}

/// Validates a scoped `request-plugin-http` call against traversal/smuggling
/// tricks and the module's explicit `viewer_plugin_http` allowlist.
pub fn validate_plugin_http_request(
    method: HttpMethod,
    raw_path: &str,
    body_json: Option<&str>,
    allowlist: &[HttpRouteDecl],
) -> Result<(), String> {
    if allowlist.is_empty() {
        return Err("permission denied: viewer_plugin_http allowlist is empty".to_owned());
    }
    if raw_path.is_empty() {
        return Err("http path must not be empty".to_owned());
    }
    if !raw_path.is_ascii() {
        return Err("http path must be pure ASCII".to_owned());
    }
    if raw_path
        .bytes()
        .any(|b| b <= 0x20 || b == 0x7f || b == b'#' || b == b'\\')
    {
        return Err(
            "http path contains forbidden characters (whitespace, control, `#`, or `\\`)"
                .to_owned(),
        );
    }

    let (path_only, query) = match raw_path.split_once('?') {
        Some((p, q)) => (p, Some(q)),
        None => (raw_path, None),
    };
    if path_only.len() > MAX_HTTP_PATH_BYTES {
        return Err(format!(
            "http path exceeds {MAX_HTTP_PATH_BYTES} byte limit"
        ));
    }
    if let Some(q) = query {
        if q.len() > MAX_HTTP_QUERY_BYTES {
            return Err(format!(
                "http query exceeds {MAX_HTTP_QUERY_BYTES} byte limit"
            ));
        }
        if q.contains('?') {
            return Err("http query must not contain extra `?`".to_owned());
        }
    }

    let Some(tail) = path_only.strip_prefix('/') else {
        return Err("http path must start with `/`".to_owned());
    };
    if tail.is_empty() {
        return Err("http path must target an allowlisted prefix, not `/`".to_owned());
    }
    for segment in tail.split('/') {
        if segment.is_empty() || matches!(segment, "." | "..") {
            return Err(format!("http path contains invalid segment `{segment}`"));
        }
        let decoded = percent_decode_segment(segment)?;
        if decoded.is_empty()
            || matches!(decoded.as_str(), "." | "..")
            || decoded
                .bytes()
                .any(|b| b <= 0x20 || b == 0x7f || matches!(b, b'/' | b'\\' | b'%' | b'#' | b'?'))
        {
            return Err(format!(
                "http path segment `{segment}` decodes to a forbidden traversal or separator"
            ));
        }
    }

    let permitted = allowlist.iter().any(|route| {
        route.methods.contains(&method)
            && is_valid_route_prefix(&route.prefix)
            && http_prefix_matches(&route.prefix, path_only)
    });
    if !permitted {
        return Err(format!(
            "permission denied: {} `{path_only}` is not in viewer_plugin_http allowlist",
            method.as_str()
        ));
    }

    if let Some(body) = body_json {
        if method == HttpMethod::Get {
            return Err("GET requests must not include a JSON body".to_owned());
        }
        if body.len() > MAX_BACKEND_BODY_BYTES {
            return Err(format!(
                "http body exceeds {MAX_BACKEND_BODY_BYTES} byte limit"
            ));
        }
        serde_json::from_str::<serde_json::Value>(body)
            .map_err(|err| format!("http body is not valid JSON: {err}"))?;
    }

    Ok(())
}

/// Validates a normalized literal route prefix (e.g. `"/catalog/summary"`).
pub fn is_valid_route_prefix(prefix: &str) -> bool {
    prefix.strip_prefix('/').is_some_and(|tail| {
        !tail.is_empty()
            && tail.split('/').all(|segment| {
                !segment.is_empty()
                    && !matches!(segment, "." | "..")
                    && segment.bytes().all(|b| {
                        b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~')
                    })
            })
    })
}

fn http_prefix_matches(prefix: &str, path_only: &str) -> bool {
    path_only == prefix
        || path_only
            .strip_prefix(prefix)
            .is_some_and(|tail| tail.starts_with('/'))
}

fn percent_decode_segment(segment: &str) -> Result<String, String> {
    let bytes = segment.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return Err("malformed percent-encoding in http path".to_owned());
            }
            let hi = hex_nibble(bytes[i + 1])
                .ok_or_else(|| "malformed percent-encoding in http path".to_owned())?;
            let lo = hex_nibble(bytes[i + 2])
                .ok_or_else(|| "malformed percent-encoding in http path".to_owned())?;
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    String::from_utf8(out)
        .map_err(|_| "http path contains non-UTF-8 percent-encoded bytes".to_owned())
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slider_rejects_infinite_span_select_clamps_empty_and_get_rejects_body() {
        let owned = BTreeSet::new();

        // N1a: Slider with finite min/max whose span overflows f32 to infinity is rejected.
        let bad_slider = wit_ui::UiNode {
            id: 1,
            parent: None,
            order: 0,
            visible: true,
            widget: wit_ui::UiWidget::Slider(wit_ui::SliderWidget {
                label: "gain".to_owned(),
                value: 0.0,
                min: -f32::MAX,
                max: f32::MAX,
                step: 0.1,
                unit: None,
                enabled: true,
            }),
        };
        assert!(validate_ui_node(bad_slider, false, &owned).is_err());

        // N1b: Empty Select clamps selected to 0.
        let empty_select = wit_ui::UiNode {
            id: 2,
            parent: None,
            order: 0,
            visible: true,
            widget: wit_ui::UiWidget::Select(wit_ui::SelectWidget {
                label: "mode".to_owned(),
                options: vec![],
                selected: 99,
                enabled: true,
            }),
        };
        let validated = validate_ui_node(empty_select, false, &owned).expect("empty select valid");
        match validated.widget {
            UiWidget::Select {
                options, selected, ..
            } => {
                assert!(options.is_empty());
                assert_eq!(selected, 0);
            }
            other => panic!("expected Select, got {other:?}"),
        }

        // N1c: GET with JSON body is rejected.
        let allowlist = vec![HttpRouteDecl {
            prefix: "/items".to_owned(),
            methods: vec![HttpMethod::Get, HttpMethod::Post],
        }];
        assert!(
            validate_plugin_http_request(HttpMethod::Get, "/items", Some("{}"), &allowlist)
                .is_err()
        );
        assert!(validate_plugin_http_request(HttpMethod::Get, "/items", None, &allowlist).is_ok());
        assert!(
            validate_plugin_http_request(HttpMethod::Post, "/items", Some("{}"), &allowlist)
                .is_ok()
        );
    }

    #[test]
    fn sanitize_point_label_trims_trailing_slashes() {
        assert_eq!(sanitize_point_label("/home/alice/folder/"), "folder");
        assert_eq!(
            sanitize_point_label("C:\\Users\\alice\\folder\\\\"),
            "folder"
        );
        assert_eq!(sanitize_point_label("///"), "");
    }
}
