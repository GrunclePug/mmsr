//! In-memory WebAssembly Component Model builders for adversarial and lifecycle tests.
//!
//! Constructs genuine `spatial:viewer/plugin@1.0.0` WebAssembly Component binaries
//! purely in memory via `wasm-encoder` (zero external CLIs, zero `wasm32` target
//! required) so every test exercises the full production pipeline:
//! `validate_component_bytes` -> `SandboxEngine::compile_component` ->
//! `SandboxEngine::instantiate_module` -> `SandboxWorker`.

#![allow(dead_code)]

use std::sync::Arc;

use spatial_api::{ViewerModuleLimits, ViewerSurfaceKind};
use spatial_viewer_sandbox::{
    CameraPose, HttpMethod, HttpRouteDecl, ModuleKey, ModulePermissions, ModuleSpec, PointSummary,
    SampledPoint, SceneSnapshot,
};
use wasm_encoder::{
    BlockType, CanonicalOption, CodeSection, ComponentBuilder, ComponentExportKind,
    ComponentTypeRef, ComponentValType, ConstExpr, DataSection, EntityType, ExportKind,
    ExportSection, Function, FunctionSection, GlobalSection, GlobalType, ImportSection,
    InstanceType, Instruction, MemorySection, MemoryType, Module, ModuleArg, PrimitiveValType,
    TableSection, TableType, TypeSection, ValType,
};

/// Shared WIT component type indices registered inside a [`ComponentBuilder`].
pub struct WitTypeIds {
    pub vec2: u32,
    pub vec3: u32,
    pub quat: u32,
    pub color_rgba: u32,
    pub ui_tone: u32,
    pub ui_text_role: u32,
    pub ui_surface_style: u32,
    pub panel_anchor: u32,
    pub coord_space: u32,
    pub billboard_mode: u32,
    pub marker_shape: u32,
    pub surface_filter: u32,
    pub pointer_button: u32,
    pub log_level: u32,
    pub http_method: u32,
    pub key_nav_action: u32,
    pub init_info: u32,
    pub viewer_event: u32,
    pub result_unit_str: u32,
    pub result_u64_str: u32,
    pub option_str: u32,
    pub list_str: u32,
    pub list_u8: u32,
    pub list_vec3: u32,
    pub sampled_points_result: u32,
    pub init_fn_ty: u32,
    pub on_event_fn_ty: u32,
}

/// Encodes `spatial:viewer/types@1.0.0` as an imported interface instance and
/// aliases its nominal types into `cb` (matching `wit/spatial-viewer.wit` and
/// `wit-component` output), plus defines the `init` and `on-event` function types.
pub fn register_wit_types(cb: &mut ComponentBuilder) -> WitTypeIds {
    use wasm_encoder::TypeBounds;

    let mut ti = InstanceType::new();

    // 0: vec2
    ti.ty().defined_type().record([
        ("x", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("y", ComponentValType::Primitive(PrimitiveValType::F32)),
    ]);
    ti.export("vec2", ComponentTypeRef::Type(TypeBounds::Eq(0))); // type 1

    // 2: vec3
    ti.ty().defined_type().record([
        ("x", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("y", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("z", ComponentValType::Primitive(PrimitiveValType::F32)),
    ]);
    ti.export("vec3", ComponentTypeRef::Type(TypeBounds::Eq(2))); // type 3

    // 4: quat
    ti.ty().defined_type().record([
        ("x", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("y", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("z", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("w", ComponentValType::Primitive(PrimitiveValType::F32)),
    ]);
    ti.export("quat", ComponentTypeRef::Type(TypeBounds::Eq(4))); // type 5

    // 6: color-rgba
    ti.ty().defined_type().record([
        ("r", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("g", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("b", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("a", ComponentValType::Primitive(PrimitiveValType::F32)),
    ]);
    ti.export("color-rgba", ComponentTypeRef::Type(TypeBounds::Eq(6))); // type 7

    // 8: ui-tone
    ti.ty().defined_type().enum_type([
        "primary",
        "secondary",
        "muted",
        "readout",
        "header",
        "badge",
        "accent-hardware",
        "accent-search",
        "accent-meter",
        "status-live",
        "status-info",
        "status-ok",
        "status-warning",
        "status-error",
        "axis-x",
        "axis-y",
        "axis-z",
    ]);
    ti.export("ui-tone", ComponentTypeRef::Type(TypeBounds::Eq(8))); // type 9

    // 10: ui-text-role
    ti.ty()
        .defined_type()
        .enum_type(["body", "control", "label", "title", "display", "mono"]);
    ti.export("ui-text-role", ComponentTypeRef::Type(TypeBounds::Eq(10))); // type 11

    // 12: ui-surface-style
    ti.ty()
        .defined_type()
        .enum_type(["transparent", "chassis", "tray", "sunken", "raised"]);
    ti.export(
        "ui-surface-style",
        ComponentTypeRef::Type(TypeBounds::Eq(12)),
    ); // type 13

    // 14: panel-anchor
    ti.ty()
        .defined_type()
        .enum_type(["right-column", "left-stack", "floating"]);
    ti.export("panel-anchor", ComponentTypeRef::Type(TypeBounds::Eq(14))); // type 15

    // 16: coord-space
    ti.ty().defined_type().enum_type(["cube", "world"]);
    ti.export("coord-space", ComponentTypeRef::Type(TypeBounds::Eq(16))); // type 17

    // 18: billboard-mode
    ti.ty()
        .defined_type()
        .enum_type(["fixed", "face-camera", "face-camera-y"]);
    ti.export("billboard-mode", ComponentTypeRef::Type(TypeBounds::Eq(18))); // type 19

    // 20: marker-shape
    ti.ty()
        .defined_type()
        .enum_type(["sphere", "diamond", "ring"]);
    ti.export("marker-shape", ComponentTypeRef::Type(TypeBounds::Eq(20))); // type 21

    // 22: surface-filter
    ti.ty().defined_type().enum_type(["linear", "nearest"]);
    ti.export("surface-filter", ComponentTypeRef::Type(TypeBounds::Eq(22))); // type 23

    // 24: pointer-button
    ti.ty().defined_type().enum_type(["primary", "secondary"]);
    ti.export("pointer-button", ComponentTypeRef::Type(TypeBounds::Eq(24))); // type 25

    // 26: log-level
    ti.ty()
        .defined_type()
        .enum_type(["debug", "info", "warn", "error"]);
    ti.export("log-level", ComponentTypeRef::Type(TypeBounds::Eq(26))); // type 27

    // 28: http-method
    ti.ty().defined_type().enum_type(["get", "post"]);
    ti.export("http-method", ComponentTypeRef::Type(TypeBounds::Eq(28))); // type 29

    // 30: key-nav-action
    ti.ty().defined_type().enum_type([
        "confirm",
        "cancel",
        "step-up",
        "step-down",
        "step-left",
        "step-right",
        "backspace",
    ]);
    ti.export("key-nav-action", ComponentTypeRef::Type(TypeBounds::Eq(30))); // type 31

    // 32: option<u32>
    ti.ty()
        .defined_type()
        .option(ComponentValType::Primitive(PrimitiveValType::U32));
    // 33: option<f32>
    ti.ty()
        .defined_type()
        .option(ComponentValType::Primitive(PrimitiveValType::F32));
    // 34: option<string>
    ti.ty()
        .defined_type()
        .option(ComponentValType::Primitive(PrimitiveValType::String));
    // 35: list<option<string>>
    ti.ty().defined_type().list(ComponentValType::Type(34));

    // 36: camera-pose
    ti.ty().defined_type().record([
        ("position-world", ComponentValType::Type(3)),
        ("position-cube", ComponentValType::Type(3)),
        ("forward", ComponentValType::Type(3)),
        ("up", ComponentValType::Type(3)),
        (
            "fov-y-radians",
            ComponentValType::Primitive(PrimitiveValType::F32),
        ),
        ("viewport-px", ComponentValType::Type(1)),
    ]);
    ti.export("camera-pose", ComponentTypeRef::Type(TypeBounds::Eq(36))); // type 37

    // 38: point-summary
    ti.ty().defined_type().record([
        (
            "point-key",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        (
            "label",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        (
            "media-type",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        ("position-cube", ComponentValType::Type(3)),
        ("position-world", ComponentValType::Type(3)),
        ("width", ComponentValType::Type(32)),
        ("height", ComponentValType::Type(32)),
        ("score", ComponentValType::Type(33)),
        ("group-key", ComponentValType::Type(34)),
        ("coordinate-labels", ComponentValType::Type(35)),
    ]);
    ti.export("point-summary", ComponentTypeRef::Type(TypeBounds::Eq(38))); // type 39

    // 40: option<point-summary>
    ti.ty().defined_type().option(ComponentValType::Type(39));
    // 41: list<point-summary>
    ti.ty().defined_type().list(ComponentValType::Type(39));
    // 42: tuple<vec3, vec3>
    ti.ty()
        .defined_type()
        .tuple([ComponentValType::Type(3), ComponentValType::Type(3)]);
    // 43: option<tuple<vec3, vec3>>
    ti.ty().defined_type().option(ComponentValType::Type(42));

    // 44: scene-context
    ti.ty().defined_type().record([
        ("camera", ComponentValType::Type(37)),
        (
            "billboard-world-size",
            ComponentValType::Primitive(PrimitiveValType::F32),
        ),
        (
            "coord-revision",
            ComponentValType::Primitive(PrimitiveValType::U64),
        ),
        (
            "scene-revision",
            ComponentValType::Primitive(PrimitiveValType::U64),
        ),
        ("bounds-cube", ComponentValType::Type(43)),
        (
            "total-points",
            ComponentValType::Primitive(PrimitiveValType::U32),
        ),
        (
            "visible-points",
            ComponentValType::Primitive(PrimitiveValType::U32),
        ),
        ("axis-labels", ComponentValType::Type(35)),
        ("score-label", ComponentValType::Type(34)),
        ("hovered-point", ComponentValType::Type(40)),
        ("selected-points", ComponentValType::Type(41)),
        (
            "selected-count",
            ComponentValType::Primitive(PrimitiveValType::U32),
        ),
        (
            "hud-hidden",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
    ]);
    ti.export("scene-context", ComponentTypeRef::Type(TypeBounds::Eq(44))); // type 45

    // 46: init-info
    ti.ty().defined_type().record([
        (
            "qualified-id",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        (
            "plugin-id",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        (
            "plugin-alias",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        (
            "plugin-version",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        (
            "settings-json",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        (
            "max-ui-nodes",
            ComponentValType::Primitive(PrimitiveValType::U32),
        ),
        (
            "max-scene-primitives",
            ComponentValType::Primitive(PrimitiveValType::U32),
        ),
        (
            "max-pixel-buffers",
            ComponentValType::Primitive(PrimitiveValType::U32),
        ),
        (
            "max-pixel-width",
            ComponentValType::Primitive(PrimitiveValType::U32),
        ),
        (
            "max-pixel-height",
            ComponentValType::Primitive(PrimitiveValType::U32),
        ),
        (
            "max-pixel-bytes-total",
            ComponentValType::Primitive(PrimitiveValType::U32),
        ),
    ]);
    ti.export("init-info", ComponentTypeRef::Type(TypeBounds::Eq(46))); // type 47

    // Helper tuples/results for viewer-event inside `types`:
    // 48: tuple<u32, bool>
    ti.ty().defined_type().tuple([
        ComponentValType::Primitive(PrimitiveValType::U32),
        ComponentValType::Primitive(PrimitiveValType::Bool),
    ]);
    // 49: tuple<u32, f32>
    ti.ty().defined_type().tuple([
        ComponentValType::Primitive(PrimitiveValType::U32),
        ComponentValType::Primitive(PrimitiveValType::F32),
    ]);
    // 50: tuple<u32, u32>
    ti.ty().defined_type().tuple([
        ComponentValType::Primitive(PrimitiveValType::U32),
        ComponentValType::Primitive(PrimitiveValType::U32),
    ]);
    // 51: tuple<u32, string>
    ti.ty().defined_type().tuple([
        ComponentValType::Primitive(PrimitiveValType::U32),
        ComponentValType::Primitive(PrimitiveValType::String),
    ]);
    // 52: tuple<u32, vec2>
    ti.ty().defined_type().tuple([
        ComponentValType::Primitive(PrimitiveValType::U32),
        ComponentValType::Type(1),
    ]);
    // 53: tuple<u32, vec2, pointer-button>
    ti.ty().defined_type().tuple([
        ComponentValType::Primitive(PrimitiveValType::U32),
        ComponentValType::Type(1),
        ComponentValType::Type(25),
    ]);
    // 54: tuple<u32, vec2, f32>
    ti.ty().defined_type().tuple([
        ComponentValType::Primitive(PrimitiveValType::U32),
        ComponentValType::Type(1),
        ComponentValType::Primitive(PrimitiveValType::F32),
    ]);
    // 55: tuple<u32, u32, u32>
    ti.ty().defined_type().tuple([
        ComponentValType::Primitive(PrimitiveValType::U32),
        ComponentValType::Primitive(PrimitiveValType::U32),
        ComponentValType::Primitive(PrimitiveValType::U32),
    ]);
    // 56: tuple<u32, pointer-button, vec3>
    ti.ty().defined_type().tuple([
        ComponentValType::Primitive(PrimitiveValType::U32),
        ComponentValType::Type(25),
        ComponentValType::Type(3),
    ]);
    // 57: tuple<u32, vec3, bool>
    ti.ty().defined_type().tuple([
        ComponentValType::Primitive(PrimitiveValType::U32),
        ComponentValType::Type(3),
        ComponentValType::Primitive(PrimitiveValType::Bool),
    ]);
    // 58: result<string, string>
    ti.ty().defined_type().result(
        Some(ComponentValType::Primitive(PrimitiveValType::String)),
        Some(ComponentValType::Primitive(PrimitiveValType::String)),
    );
    // 59: tuple<u64, result<string, string>>
    ti.ty().defined_type().tuple([
        ComponentValType::Primitive(PrimitiveValType::U64),
        ComponentValType::Type(58),
    ]);
    // 60: tuple<u16, string>
    ti.ty().defined_type().tuple([
        ComponentValType::Primitive(PrimitiveValType::U16),
        ComponentValType::Primitive(PrimitiveValType::String),
    ]);
    // 61: result<tuple<u16, string>, string>
    ti.ty().defined_type().result(
        Some(ComponentValType::Type(60)),
        Some(ComponentValType::Primitive(PrimitiveValType::String)),
    );
    // 62: tuple<u64, result<tuple<u16, string>, string>>
    ti.ty().defined_type().tuple([
        ComponentValType::Primitive(PrimitiveValType::U64),
        ComponentValType::Type(61),
    ]);

    // 63: viewer-event
    ti.ty().defined_type().variant([
        (
            "frame-tick",
            Some(ComponentValType::Primitive(PrimitiveValType::F32)),
            None,
        ),
        ("scene-changed", Some(ComponentValType::Type(45)), None),
        (
            "config-changed",
            Some(ComponentValType::Primitive(PrimitiveValType::String)),
            None,
        ),
        (
            "ui-click",
            Some(ComponentValType::Primitive(PrimitiveValType::U32)),
            None,
        ),
        ("ui-toggle", Some(ComponentValType::Type(48)), None),
        ("ui-slider", Some(ComponentValType::Type(49)), None),
        ("ui-select", Some(ComponentValType::Type(50)), None),
        ("ui-text-change", Some(ComponentValType::Type(51)), None),
        ("ui-text-submit", Some(ComponentValType::Type(51)), None),
        ("ui-hover", Some(ComponentValType::Type(48)), None),
        (
            "surface-pointer-move",
            Some(ComponentValType::Type(52)),
            None,
        ),
        (
            "surface-pointer-down",
            Some(ComponentValType::Type(53)),
            None,
        ),
        ("surface-pointer-up", Some(ComponentValType::Type(53)), None),
        (
            "surface-pointer-leave",
            Some(ComponentValType::Primitive(PrimitiveValType::U32)),
            None,
        ),
        ("surface-scroll", Some(ComponentValType::Type(54)), None),
        ("surface-resized", Some(ComponentValType::Type(55)), None),
        ("scene-prim-hover", Some(ComponentValType::Type(48)), None),
        ("scene-prim-click", Some(ComponentValType::Type(56)), None),
        ("scene-prim-drag", Some(ComponentValType::Type(57)), None),
        ("focus-changed", Some(ComponentValType::Type(32)), None),
        ("key-nav", Some(ComponentValType::Type(31)), None),
        (
            "backend-action-result",
            Some(ComponentValType::Type(59)),
            None,
        ),
        (
            "backend-http-result",
            Some(ComponentValType::Type(62)),
            None,
        ),
    ]);
    ti.export("viewer-event", ComponentTypeRef::Type(TypeBounds::Eq(63)));

    let types_inst_ty = cb.type_instance(&ti);
    let types_inst = cb.import(
        "spatial:viewer/types@1.0.0",
        ComponentTypeRef::Instance(types_inst_ty),
    );

    let vec2 = cb.alias_export(types_inst, "vec2", ComponentExportKind::Type);
    let vec3 = cb.alias_export(types_inst, "vec3", ComponentExportKind::Type);
    let quat = cb.alias_export(types_inst, "quat", ComponentExportKind::Type);
    let color_rgba = cb.alias_export(types_inst, "color-rgba", ComponentExportKind::Type);
    let ui_tone = cb.alias_export(types_inst, "ui-tone", ComponentExportKind::Type);
    let ui_text_role = cb.alias_export(types_inst, "ui-text-role", ComponentExportKind::Type);
    let ui_surface_style =
        cb.alias_export(types_inst, "ui-surface-style", ComponentExportKind::Type);
    let panel_anchor = cb.alias_export(types_inst, "panel-anchor", ComponentExportKind::Type);
    let coord_space = cb.alias_export(types_inst, "coord-space", ComponentExportKind::Type);
    let billboard_mode = cb.alias_export(types_inst, "billboard-mode", ComponentExportKind::Type);
    let marker_shape = cb.alias_export(types_inst, "marker-shape", ComponentExportKind::Type);
    let surface_filter = cb.alias_export(types_inst, "surface-filter", ComponentExportKind::Type);
    let pointer_button = cb.alias_export(types_inst, "pointer-button", ComponentExportKind::Type);
    let log_level = cb.alias_export(types_inst, "log-level", ComponentExportKind::Type);
    let http_method = cb.alias_export(types_inst, "http-method", ComponentExportKind::Type);
    let key_nav_action = cb.alias_export(types_inst, "key-nav-action", ComponentExportKind::Type);
    let init_info = cb.alias_export(types_inst, "init-info", ComponentExportKind::Type);
    let viewer_event = cb.alias_export(types_inst, "viewer-event", ComponentExportKind::Type);

    let (option_f32, enc) = cb.type_defined();
    enc.option(ComponentValType::Primitive(PrimitiveValType::F32));

    let (option_str, enc) = cb.type_defined();
    enc.option(ComponentValType::Primitive(PrimitiveValType::String));

    let (list_str, enc) = cb.type_defined();
    enc.list(ComponentValType::Primitive(PrimitiveValType::String));

    let (list_u8, enc) = cb.type_defined();
    enc.list(ComponentValType::Primitive(PrimitiveValType::U8));

    let (list_vec3, enc) = cb.type_defined();
    enc.list(ComponentValType::Type(vec3));

    let (result_unit_str, enc) = cb.type_defined();
    enc.result(
        None,
        Some(ComponentValType::Primitive(PrimitiveValType::String)),
    );

    let (result_u64_str, enc) = cb.type_defined();
    enc.result(
        Some(ComponentValType::Primitive(PrimitiveValType::U64)),
        Some(ComponentValType::Primitive(PrimitiveValType::String)),
    );

    let (sampled_tuple, enc) = cb.type_defined();
    enc.tuple([
        ComponentValType::Primitive(PrimitiveValType::String),
        ComponentValType::Type(vec3),
        ComponentValType::Type(option_f32),
    ]);
    let (sampled_list, enc) = cb.type_defined();
    enc.list(ComponentValType::Type(sampled_tuple));
    let (sampled_points_result, enc) = cb.type_defined();
    enc.result(
        Some(ComponentValType::Type(sampled_list)),
        Some(ComponentValType::Primitive(PrimitiveValType::String)),
    );

    let (init_fn_ty, mut enc) = cb.type_function();
    enc.params([("info", ComponentValType::Type(init_info))]);
    enc.result(Some(ComponentValType::Type(result_unit_str)));

    let (on_event_fn_ty, mut enc) = cb.type_function();
    enc.params([("event", ComponentValType::Type(viewer_event))]);
    enc.result(None);

    WitTypeIds {
        vec2,
        vec3,
        quat,
        color_rgba,
        ui_tone,
        ui_text_role,
        ui_surface_style,
        panel_anchor,
        coord_space,
        billboard_mode,
        marker_shape,
        surface_filter,
        pointer_button,
        log_level,
        http_method,
        key_nav_action,
        init_info,
        viewer_event,
        result_unit_str,
        result_u64_str,
        option_str,
        list_str,
        list_u8,
        list_vec3,
        sampled_points_result,
        init_fn_ty,
        on_event_fn_ty,
    }
}

/// Builds a tiny core memory + bump `cabi_realloc` module that instantiates
/// first so component host imports can lower against its `memory` and `cabi_realloc`.
pub fn build_mem_realloc_core_module(initial_pages: u64, static_data: &[(u32, &[u8])]) -> Module {
    let mut m = Module::new();

    // type 0: cabi_realloc(old_ptr, old_size, align, new_size) -> i32
    let mut types = TypeSection::new();
    types.ty().function(
        [ValType::I32, ValType::I32, ValType::I32, ValType::I32],
        [ValType::I32],
    );
    m.section(&types);

    let mut funcs = FunctionSection::new();
    funcs.function(0);
    m.section(&funcs);

    let mut mems = MemorySection::new();
    mems.memory(MemoryType {
        minimum: initial_pages,
        maximum: None,
        memory64: false,
        shared: false,
        page_size_log2: None,
    });
    m.section(&mems);

    // Bump pointer starts at 32 KiB so [0..32 KiB) is available for test static data & scratch.
    let mut globals = GlobalSection::new();
    globals.global(
        GlobalType {
            val_type: ValType::I32,
            mutable: true,
            shared: false,
        },
        &ConstExpr::i32_const(32 * 1024),
    );
    m.section(&globals);

    let mut exports = ExportSection::new();
    exports.export("memory", ExportKind::Memory, 0);
    exports.export("cabi_realloc", ExportKind::Func, 0);
    m.section(&exports);

    // cabi_realloc: align bump ptr, grow memory if needed, advance bump ptr.
    let mut code = CodeSection::new();
    let mut f = Function::new([(2, ValType::I32)]); // local 4 = ptr, local 5 = end
                                                    // ptr = (bump + (align - 1)) & !(align - 1)
    f.instruction(&Instruction::GlobalGet(0));
    f.instruction(&Instruction::LocalGet(2));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalGet(2));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::I32Sub);
    f.instruction(&Instruction::I32Const(-1));
    f.instruction(&Instruction::I32Xor);
    f.instruction(&Instruction::I32And);
    f.instruction(&Instruction::LocalTee(4));
    // end = ptr + new_size
    f.instruction(&Instruction::LocalGet(3));
    f.instruction(&Instruction::I32Add);
    f.instruction(&Instruction::LocalSet(5));
    // while end > memory.size * 65536 { memory.grow(1); }
    f.instruction(&Instruction::Block(wasm_encoder::BlockType::Empty));
    f.instruction(&Instruction::Loop(wasm_encoder::BlockType::Empty));
    f.instruction(&Instruction::LocalGet(5));
    f.instruction(&Instruction::MemorySize(0));
    f.instruction(&Instruction::I32Const(16));
    f.instruction(&Instruction::I32Shl);
    f.instruction(&Instruction::I32LeU);
    f.instruction(&Instruction::BrIf(1));
    f.instruction(&Instruction::I32Const(1));
    f.instruction(&Instruction::MemoryGrow(0));
    f.instruction(&Instruction::I32Const(-1));
    f.instruction(&Instruction::I32Eq);
    f.instruction(&Instruction::If(wasm_encoder::BlockType::Empty));
    f.instruction(&Instruction::Unreachable);
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::Br(0));
    f.instruction(&Instruction::End);
    f.instruction(&Instruction::End);
    // bump = end; return ptr
    f.instruction(&Instruction::LocalGet(5));
    f.instruction(&Instruction::GlobalSet(0));
    f.instruction(&Instruction::LocalGet(4));
    f.instruction(&Instruction::End);
    code.function(&f);
    m.section(&code);

    if !static_data.is_empty() {
        let mut data = DataSection::new();
        for &(offset, bytes) in static_data {
            data.active(
                0,
                &ConstExpr::i32_const(offset as i32),
                bytes.iter().copied(),
            );
        }
        m.section(&data);
    }

    m
}

/// Helper building a minimal valid component from a caller-provided core plugin
/// module that imports `env.memory` (plus optional lowered host functions) and
/// exports `init` `(param i32 x 16) (result i32)` and `on-event` `(param i32)`.
pub struct TestComponentSpec {
    pub initial_pages: u64,
    pub static_data: Vec<(u32, Vec<u8>)>,
    pub host_imports: Vec<HostImportSpec>,
    pub core_module: Module,
    pub extra_component_import: Option<String>,
    pub omit_on_event: bool,
}

/// Which host interface functions to import and lower into `env.<core_name>`.
#[derive(Clone, Copy, Debug)]
pub enum HostImportSpec {
    HostLog,
    HostToast,
    HostSamplePointPositions,
    HostDispatchAction,
    HostRequestPluginHttp,
    HostRequestCameraFocus,
    SurfaceCreate,
    SurfaceResize,
    SurfaceUpdate,
    SurfaceDestroy,
    UiSetPanel,
    UiUpsertNode,
    UiClear,
    SceneUpsertPrim,
    SceneClearPrims,
}

impl HostImportSpec {
    pub fn core_import_name(self) -> &'static str {
        match self {
            Self::HostLog => "host_log",
            Self::HostToast => "host_toast",
            Self::HostSamplePointPositions => "host_sample_points",
            Self::HostDispatchAction => "host_dispatch_action",
            Self::HostRequestPluginHttp => "host_request_http",
            Self::HostRequestCameraFocus => "host_camera_focus",
            Self::SurfaceCreate => "surface_create",
            Self::SurfaceResize => "surface_resize",
            Self::SurfaceUpdate => "surface_update",
            Self::SurfaceDestroy => "surface_destroy",
            Self::UiSetPanel => "ui_set_panel",
            Self::UiUpsertNode => "ui_upsert_node",
            Self::UiClear => "ui_clear",
            Self::SceneUpsertPrim => "scene_upsert_prim",
            Self::SceneClearPrims => "scene_clear_prims",
        }
    }
}

/// Builds a complete WebAssembly Component binary from [`TestComponentSpec`].
pub fn build_test_component(spec: TestComponentSpec) -> Vec<u8> {
    let mut cb = ComponentBuilder::default();
    let ty = register_wit_types(&mut cb);

    // Optional extra disallowed import for negative validation tests.
    if let Some(ref extra) = spec.extra_component_import {
        let mut inst_ty = InstanceType::new();
        inst_ty
            .ty()
            .function()
            .params(std::iter::empty::<(&str, ComponentValType)>())
            .result(None);
        inst_ty.export("ping", ComponentTypeRef::Func(0));
        let idx = cb.type_instance(&inst_ty);
        cb.import(extra, ComponentTypeRef::Instance(idx));
    }

    // Core Module 0: memory + cabi_realloc
    let static_slices: Vec<(u32, &[u8])> = spec
        .static_data
        .iter()
        .map(|(off, bytes)| (*off, bytes.as_slice()))
        .collect();
    let mem_mod = build_mem_realloc_core_module(spec.initial_pages, &static_slices);
    let mem_mod_idx = cb.core_module(&mem_mod);
    let mem_inst_idx = cb.core_instantiate(mem_mod_idx, std::iter::empty());
    let core_mem = cb.core_alias_export(mem_inst_idx, "memory", ExportKind::Memory);
    let core_realloc = cb.core_alias_export(mem_inst_idx, "cabi_realloc", ExportKind::Func);

    let lower_opts = [
        CanonicalOption::UTF8,
        CanonicalOption::Memory(core_mem),
        CanonicalOption::Realloc(core_realloc),
    ];

    // Group requested host imports by interface so each interface is imported at most once.
    let need_host = spec.host_imports.iter().any(|h| {
        matches!(
            h,
            HostImportSpec::HostLog
                | HostImportSpec::HostToast
                | HostImportSpec::HostSamplePointPositions
                | HostImportSpec::HostDispatchAction
                | HostImportSpec::HostRequestPluginHttp
                | HostImportSpec::HostRequestCameraFocus
        )
    });
    let need_surface = spec.host_imports.iter().any(|h| {
        matches!(
            h,
            HostImportSpec::SurfaceCreate
                | HostImportSpec::SurfaceResize
                | HostImportSpec::SurfaceUpdate
                | HostImportSpec::SurfaceDestroy
        )
    });
    let need_ui = spec.host_imports.iter().any(|h| {
        matches!(
            h,
            HostImportSpec::UiSetPanel | HostImportSpec::UiUpsertNode | HostImportSpec::UiClear
        )
    });
    let need_scene = spec.host_imports.iter().any(|h| {
        matches!(
            h,
            HostImportSpec::SceneUpsertPrim | HostImportSpec::SceneClearPrims
        )
    });

    let mut env_exports: Vec<(&'static str, ExportKind, u32)> =
        vec![("memory", ExportKind::Memory, core_mem)];

    if need_host {
        let host_inst = import_host_interface(&mut cb, &ty);
        for h in &spec.host_imports {
            let wit_name = match h {
                HostImportSpec::HostLog => "log",
                HostImportSpec::HostToast => "toast",
                HostImportSpec::HostSamplePointPositions => "sample-point-positions",
                HostImportSpec::HostDispatchAction => "dispatch-action",
                HostImportSpec::HostRequestPluginHttp => "request-plugin-http",
                HostImportSpec::HostRequestCameraFocus => "request-camera-focus",
                _ => continue,
            };
            let comp_fn = cb.alias_export(host_inst, wit_name, ComponentExportKind::Func);
            let core_fn = cb.lower_func(comp_fn, lower_opts);
            env_exports.push((h.core_import_name(), ExportKind::Func, core_fn));
        }
    }

    if need_surface {
        let surf_inst = import_surface_interface(&mut cb, &ty);
        for h in &spec.host_imports {
            let wit_name = match h {
                HostImportSpec::SurfaceCreate => "create-surface",
                HostImportSpec::SurfaceResize => "resize-surface",
                HostImportSpec::SurfaceUpdate => "update-surface",
                HostImportSpec::SurfaceDestroy => "destroy-surface",
                _ => continue,
            };
            let comp_fn = cb.alias_export(surf_inst, wit_name, ComponentExportKind::Func);
            let core_fn = cb.lower_func(comp_fn, lower_opts);
            env_exports.push((h.core_import_name(), ExportKind::Func, core_fn));
        }
    }

    if need_ui {
        let ui_inst = import_ui_interface(&mut cb, &ty);
        for h in &spec.host_imports {
            let wit_name = match h {
                HostImportSpec::UiSetPanel => "set-panel",
                HostImportSpec::UiUpsertNode => "upsert-node",
                HostImportSpec::UiClear => "clear",
                _ => continue,
            };
            let comp_fn = cb.alias_export(ui_inst, wit_name, ComponentExportKind::Func);
            let core_fn = cb.lower_func(comp_fn, lower_opts);
            env_exports.push((h.core_import_name(), ExportKind::Func, core_fn));
        }
    }

    if need_scene {
        let scene_inst = import_scene_interface(&mut cb, &ty);
        for h in &spec.host_imports {
            let wit_name = match h {
                HostImportSpec::SceneUpsertPrim => "upsert-prim",
                HostImportSpec::SceneClearPrims => "clear-prims",
                _ => continue,
            };
            let comp_fn = cb.alias_export(scene_inst, wit_name, ComponentExportKind::Func);
            let core_fn = cb.lower_func(comp_fn, lower_opts);
            env_exports.push((h.core_import_name(), ExportKind::Func, core_fn));
        }
    }

    let env_inst = cb.core_instantiate_exports(env_exports);

    // Core Module 1: test plugin logic
    let plugin_mod_idx = cb.core_module(&spec.core_module);
    let plugin_inst_idx =
        cb.core_instantiate(plugin_mod_idx, [("env", ModuleArg::Instance(env_inst))]);

    let core_init = cb.core_alias_export(plugin_inst_idx, "init", ExportKind::Func);
    let lift_opts = [
        CanonicalOption::UTF8,
        CanonicalOption::Memory(core_mem),
        CanonicalOption::Realloc(core_realloc),
    ];
    let comp_init = cb.lift_func(core_init, ty.init_fn_ty, lift_opts);
    cb.export("init", ComponentExportKind::Func, comp_init, None);

    if !spec.omit_on_event {
        let core_on_event = cb.core_alias_export(plugin_inst_idx, "on-event", ExportKind::Func);
        let comp_on_event = cb.lift_func(core_on_event, ty.on_event_fn_ty, lift_opts);
        cb.export("on-event", ComponentExportKind::Func, comp_on_event, None);
    }

    cb.finish()
}

fn import_host_interface(cb: &mut ComponentBuilder, ty: &WitTypeIds) -> u32 {
    let mut inst = InstanceType::new();
    // Alias outer component types into this InstanceType (local type indices 0..=8)
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.log_level,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 0: log_level
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.http_method,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 1: http_method
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.vec3,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 2: vec3
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.result_unit_str,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 3: result<_, string>
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.result_u64_str,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 4: result<u64, string>
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.list_str,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 5: list<string>
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.option_str,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 6: option<string>
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.sampled_points_result,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 7: result<list<tuple<string, vec3, option<f32>>>, string>

    // 8: log
    inst.ty()
        .function()
        .params([
            ("level", ComponentValType::Type(0)),
            ("msg", ComponentValType::Primitive(PrimitiveValType::String)),
        ])
        .result(None);
    inst.export("log", ComponentTypeRef::Func(8));

    // 9: toast
    inst.ty()
        .function()
        .params([
            ("msg", ComponentValType::Primitive(PrimitiveValType::String)),
            (
                "is-error",
                ComponentValType::Primitive(PrimitiveValType::Bool),
            ),
        ])
        .result(None);
    inst.export("toast", ComponentTypeRef::Func(9));

    // 10: sample-point-positions
    inst.ty()
        .function()
        .params([(
            "max-points",
            ComponentValType::Primitive(PrimitiveValType::U32),
        )])
        .result(Some(ComponentValType::Type(7)));
    inst.export("sample-point-positions", ComponentTypeRef::Func(10));

    // 11: dispatch-action
    inst.ty()
        .function()
        .params([
            (
                "action-id",
                ComponentValType::Primitive(PrimitiveValType::String),
            ),
            ("point-keys", ComponentValType::Type(5)),
            ("value-json", ComponentValType::Type(6)),
        ])
        .result(Some(ComponentValType::Type(4)));
    inst.export("dispatch-action", ComponentTypeRef::Func(11));

    // 12: request-plugin-http
    inst.ty()
        .function()
        .params([
            ("method", ComponentValType::Type(1)),
            (
                "path",
                ComponentValType::Primitive(PrimitiveValType::String),
            ),
            ("body-json", ComponentValType::Type(6)),
        ])
        .result(Some(ComponentValType::Type(4)));
    inst.export("request-plugin-http", ComponentTypeRef::Func(12));

    // 13: request-camera-focus
    inst.ty()
        .function()
        .params([
            ("target-cube", ComponentValType::Type(2)),
            (
                "radius-cubes",
                ComponentValType::Primitive(PrimitiveValType::F32),
            ),
        ])
        .result(Some(ComponentValType::Type(3)));
    inst.export("request-camera-focus", ComponentTypeRef::Func(13));

    let inst_ty = cb.type_instance(&inst);
    cb.import(
        "spatial:viewer/host@1.0.0",
        ComponentTypeRef::Instance(inst_ty),
    )
}

fn import_surface_interface(cb: &mut ComponentBuilder, ty: &WitTypeIds) -> u32 {
    use wasm_encoder::TypeBounds;

    let mut inst = InstanceType::new();
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.surface_filter,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 0: surface_filter
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.result_unit_str,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 1: result<_, string>
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.list_u8,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 2: list<u8>

    // 3: pixel-rect -> exported as 4
    inst.ty().defined_type().record([
        ("x", ComponentValType::Primitive(PrimitiveValType::U32)),
        ("y", ComponentValType::Primitive(PrimitiveValType::U32)),
        ("width", ComponentValType::Primitive(PrimitiveValType::U32)),
        ("height", ComponentValType::Primitive(PrimitiveValType::U32)),
    ]);
    inst.export("pixel-rect", ComponentTypeRef::Type(TypeBounds::Eq(3))); // 4

    // 5: create-surface
    inst.ty()
        .function()
        .params([
            ("id", ComponentValType::Primitive(PrimitiveValType::U32)),
            ("width", ComponentValType::Primitive(PrimitiveValType::U32)),
            ("height", ComponentValType::Primitive(PrimitiveValType::U32)),
            ("filter", ComponentValType::Type(0)),
        ])
        .result(Some(ComponentValType::Type(1)));
    inst.export("create-surface", ComponentTypeRef::Func(5));

    // 6: resize-surface
    inst.ty()
        .function()
        .params([
            ("id", ComponentValType::Primitive(PrimitiveValType::U32)),
            ("width", ComponentValType::Primitive(PrimitiveValType::U32)),
            ("height", ComponentValType::Primitive(PrimitiveValType::U32)),
        ])
        .result(Some(ComponentValType::Type(1)));
    inst.export("resize-surface", ComponentTypeRef::Func(6));

    // 7: update-surface
    inst.ty()
        .function()
        .params([
            ("id", ComponentValType::Primitive(PrimitiveValType::U32)),
            ("rect", ComponentValType::Type(4)),
            ("rgba", ComponentValType::Type(2)),
        ])
        .result(Some(ComponentValType::Type(1)));
    inst.export("update-surface", ComponentTypeRef::Func(7));

    // 8: destroy-surface
    inst.ty()
        .function()
        .params([("id", ComponentValType::Primitive(PrimitiveValType::U32))])
        .result(None);
    inst.export("destroy-surface", ComponentTypeRef::Func(8));

    let inst_ty = cb.type_instance(&inst);
    cb.import(
        "spatial:viewer/surface@1.0.0",
        ComponentTypeRef::Instance(inst_ty),
    )
}

fn import_ui_interface(cb: &mut ComponentBuilder, ty: &WitTypeIds) -> u32 {
    use wasm_encoder::TypeBounds;

    let mut inst = InstanceType::new();
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.ui_tone,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 0: ui_tone
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.ui_text_role,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 1: ui_text_role
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.ui_surface_style,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 2: ui_surface_style
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.panel_anchor,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 3: panel_anchor
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.result_unit_str,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 4: result<_, string>
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.option_str,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 5: option<string>
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.list_str,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 6: list<string>

    // 7: option<u32>
    inst.ty()
        .defined_type()
        .option(ComponentValType::Primitive(PrimitiveValType::U32));
    // 8: panel-spec -> 9
    inst.ty().defined_type().record([
        (
            "title",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        ("anchor", ComponentValType::Type(3)),
        (
            "width-px",
            ComponentValType::Primitive(PrimitiveValType::F32),
        ),
        (
            "max-height-px",
            ComponentValType::Primitive(PrimitiveValType::F32),
        ),
        (
            "collapsible",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
        (
            "expanded",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
        (
            "visible",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
    ]);
    inst.export("panel-spec", ComponentTypeRef::Type(TypeBounds::Eq(8))); // 9

    // 10: layout-box -> 11
    inst.ty().defined_type().record([
        ("gap-px", ComponentValType::Primitive(PrimitiveValType::F32)),
        (
            "padding-px",
            ComponentValType::Primitive(PrimitiveValType::F32),
        ),
        ("wrap", ComponentValType::Primitive(PrimitiveValType::Bool)),
    ]);
    inst.export("layout-box", ComponentTypeRef::Type(TypeBounds::Eq(10))); // 11

    // 12: card tuple
    inst.ty()
        .defined_type()
        .tuple([ComponentValType::Type(2), ComponentValType::Type(11)]);

    // 13: text-widget -> 14
    inst.ty().defined_type().record([
        (
            "text",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        ("role", ComponentValType::Type(1)),
        ("tone", ComponentValType::Type(0)),
    ]);
    inst.export("text-widget", ComponentTypeRef::Type(TypeBounds::Eq(13))); // 14

    // 15: badge-widget -> 16
    inst.ty().defined_type().record([
        (
            "text",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        ("tone", ComponentValType::Type(0)),
    ]);
    inst.export("badge-widget", ComponentTypeRef::Type(TypeBounds::Eq(15))); // 16

    // 17: stat-widget -> 18
    inst.ty().defined_type().record([
        (
            "label",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        (
            "value",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        ("tone", ComponentValType::Type(0)),
    ]);
    inst.export("stat-widget", ComponentTypeRef::Type(TypeBounds::Eq(17))); // 18

    // 19: button-widget -> 20
    inst.ty().defined_type().record([
        (
            "label",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        ("tone", ComponentValType::Type(0)),
        (
            "enabled",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
        (
            "active",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
    ]);
    inst.export("button-widget", ComponentTypeRef::Type(TypeBounds::Eq(19))); // 20

    // 21: toggle-widget -> 22
    inst.ty().defined_type().record([
        (
            "label",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        (
            "checked",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
        (
            "enabled",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
    ]);
    inst.export("toggle-widget", ComponentTypeRef::Type(TypeBounds::Eq(21))); // 22

    // 23: slider-widget -> 24
    inst.ty().defined_type().record([
        (
            "label",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        ("value", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("min", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("max", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("step", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("unit", ComponentValType::Type(5)),
        (
            "enabled",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
    ]);
    inst.export("slider-widget", ComponentTypeRef::Type(TypeBounds::Eq(23))); // 24

    // 25: select-widget -> 26
    inst.ty().defined_type().record([
        (
            "label",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        ("options", ComponentValType::Type(6)),
        (
            "selected",
            ComponentValType::Primitive(PrimitiveValType::U32),
        ),
        (
            "enabled",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
    ]);
    inst.export("select-widget", ComponentTypeRef::Type(TypeBounds::Eq(25))); // 26

    // 27: text-input-widget -> 28
    inst.ty().defined_type().record([
        (
            "placeholder",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        (
            "value",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        (
            "max-len",
            ComponentValType::Primitive(PrimitiveValType::U32),
        ),
        (
            "enabled",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
    ]);
    inst.export(
        "text-input-widget",
        ComponentTypeRef::Type(TypeBounds::Eq(27)),
    ); // 28

    // 29: meter-widget -> 30
    inst.ty().defined_type().record([
        (
            "fraction",
            ComponentValType::Primitive(PrimitiveValType::F32),
        ),
        ("label", ComponentValType::Type(5)),
        ("tone", ComponentValType::Type(0)),
    ]);
    inst.export("meter-widget", ComponentTypeRef::Type(TypeBounds::Eq(29))); // 30

    // 31: pixel-canvas-widget -> 32
    inst.ty().defined_type().record([
        (
            "surface",
            ComponentValType::Primitive(PrimitiveValType::U32),
        ),
        (
            "display-width-px",
            ComponentValType::Primitive(PrimitiveValType::F32),
        ),
        (
            "display-height-px",
            ComponentValType::Primitive(PrimitiveValType::F32),
        ),
        (
            "interactive",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
    ]);
    inst.export(
        "pixel-canvas-widget",
        ComponentTypeRef::Type(TypeBounds::Eq(31)),
    ); // 32

    // 33: ui-widget -> 34
    inst.ty().defined_type().variant([
        ("column", Some(ComponentValType::Type(11)), None),
        ("row", Some(ComponentValType::Type(11)), None),
        ("card", Some(ComponentValType::Type(12)), None),
        ("text", Some(ComponentValType::Type(14)), None),
        ("badge", Some(ComponentValType::Type(16)), None),
        ("stat", Some(ComponentValType::Type(18)), None),
        ("button", Some(ComponentValType::Type(20)), None),
        ("toggle", Some(ComponentValType::Type(22)), None),
        ("slider", Some(ComponentValType::Type(24)), None),
        ("select", Some(ComponentValType::Type(26)), None),
        ("text-input", Some(ComponentValType::Type(28)), None),
        ("meter", Some(ComponentValType::Type(30)), None),
        ("divider", None, None),
        ("pixel-canvas", Some(ComponentValType::Type(32)), None),
    ]);
    inst.export("ui-widget", ComponentTypeRef::Type(TypeBounds::Eq(33))); // 34

    // 35: ui-node -> 36
    inst.ty().defined_type().record([
        ("id", ComponentValType::Primitive(PrimitiveValType::U32)),
        ("parent", ComponentValType::Type(7)),
        ("order", ComponentValType::Primitive(PrimitiveValType::U32)),
        (
            "visible",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
        ("widget", ComponentValType::Type(34)),
    ]);
    inst.export("ui-node", ComponentTypeRef::Type(TypeBounds::Eq(35))); // 36

    // 37: set-panel
    inst.ty()
        .function()
        .params([("spec", ComponentValType::Type(9))])
        .result(Some(ComponentValType::Type(4)));
    inst.export("set-panel", ComponentTypeRef::Func(37));

    // 38: upsert-node
    inst.ty()
        .function()
        .params([("node", ComponentValType::Type(36))])
        .result(Some(ComponentValType::Type(4)));
    inst.export("upsert-node", ComponentTypeRef::Func(38));

    // 39: clear
    inst.ty()
        .function()
        .params(std::iter::empty::<(&str, ComponentValType)>())
        .result(None);
    inst.export("clear", ComponentTypeRef::Func(39));

    let inst_ty = cb.type_instance(&inst);
    cb.import(
        "spatial:viewer/ui@1.0.0",
        ComponentTypeRef::Instance(inst_ty),
    )
}

fn import_scene_interface(cb: &mut ComponentBuilder, ty: &WitTypeIds) -> u32 {
    use wasm_encoder::TypeBounds;

    let mut inst = InstanceType::new();
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.vec2,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 0: vec2
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.vec3,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 1: vec3
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.quat,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 2: quat
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.color_rgba,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 3: color_rgba
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.coord_space,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 4: coord_space
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.billboard_mode,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 5: billboard_mode
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.marker_shape,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 6: marker_shape
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.ui_tone,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 7: ui_tone
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.list_vec3,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 8: list<vec3>
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.option_str,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 9: option<string>
    inst.alias(wasm_encoder::Alias::Outer {
        count: 1,
        index: ty.result_unit_str,
        kind: wasm_encoder::ComponentOuterAliasKind::Type,
    }); // 10: result<_, string>

    // 11: option<u32>
    inst.ty()
        .defined_type()
        .option(ComponentValType::Primitive(PrimitiveValType::U32));
    // 12: prim-transform -> 13
    inst.ty().defined_type().record([
        ("space", ComponentValType::Type(4)),
        ("translation", ComponentValType::Type(1)),
        ("rotation", ComponentValType::Type(2)),
        ("scale", ComponentValType::Type(1)),
        ("billboard", ComponentValType::Type(5)),
    ]);
    inst.export("prim-transform", ComponentTypeRef::Type(TypeBounds::Eq(12))); // 13

    // 14: quad-prim -> 15
    inst.ty().defined_type().record([
        ("size", ComponentValType::Type(0)),
        ("color", ComponentValType::Type(3)),
        ("surface", ComponentValType::Type(11)),
        (
            "double-sided",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
        ("unlit", ComponentValType::Primitive(PrimitiveValType::Bool)),
        (
            "interactive",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
        (
            "draggable",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
    ]);
    inst.export("quad-prim", ComponentTypeRef::Type(TypeBounds::Eq(14))); // 15

    // 16: polyline-prim -> 17
    inst.ty().defined_type().record([
        ("points", ComponentValType::Type(8)),
        (
            "thickness",
            ComponentValType::Primitive(PrimitiveValType::F32),
        ),
        ("color", ComponentValType::Type(3)),
        (
            "closed",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
    ]);
    inst.export("polyline-prim", ComponentTypeRef::Type(TypeBounds::Eq(16))); // 17

    // 18: box-frame-prim -> 19
    inst.ty().defined_type().record([
        ("half-extents", ComponentValType::Type(1)),
        ("color", ComponentValType::Type(3)),
        (
            "fill-alpha",
            ComponentValType::Primitive(PrimitiveValType::F32),
        ),
        (
            "line-thickness",
            ComponentValType::Primitive(PrimitiveValType::F32),
        ),
        (
            "interactive",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
    ]);
    inst.export("box-frame-prim", ComponentTypeRef::Type(TypeBounds::Eq(18))); // 19

    // 20: label-prim -> 21
    inst.ty().defined_type().record([
        (
            "text",
            ComponentValType::Primitive(PrimitiveValType::String),
        ),
        ("badge", ComponentValType::Type(9)),
        ("tone", ComponentValType::Type(7)),
        (
            "height-cubes",
            ComponentValType::Primitive(PrimitiveValType::F32),
        ),
        (
            "interactive",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
    ]);
    inst.export("label-prim", ComponentTypeRef::Type(TypeBounds::Eq(20))); // 21

    // 22: marker-prim -> 23
    inst.ty().defined_type().record([
        ("shape", ComponentValType::Type(6)),
        ("radius", ComponentValType::Primitive(PrimitiveValType::F32)),
        ("color", ComponentValType::Type(3)),
        (
            "interactive",
            ComponentValType::Primitive(PrimitiveValType::Bool),
        ),
    ]);
    inst.export("marker-prim", ComponentTypeRef::Type(TypeBounds::Eq(22))); // 23

    // 24: scene-primitive -> 25
    inst.ty().defined_type().variant([
        ("quad", Some(ComponentValType::Type(15)), None),
        ("polyline", Some(ComponentValType::Type(17)), None),
        ("box-frame", Some(ComponentValType::Type(19)), None),
        ("label", Some(ComponentValType::Type(21)), None),
        ("marker", Some(ComponentValType::Type(23)), None),
    ]);
    inst.export(
        "scene-primitive",
        ComponentTypeRef::Type(TypeBounds::Eq(24)),
    ); // 25

    // 26: upsert-prim
    inst.ty()
        .function()
        .params([
            ("id", ComponentValType::Primitive(PrimitiveValType::U32)),
            ("transform", ComponentValType::Type(13)),
            ("prim", ComponentValType::Type(25)),
            (
                "visible",
                ComponentValType::Primitive(PrimitiveValType::Bool),
            ),
        ])
        .result(Some(ComponentValType::Type(10)));
    inst.export("upsert-prim", ComponentTypeRef::Func(26));

    // 27: clear-prims
    inst.ty()
        .function()
        .params(std::iter::empty::<(&str, ComponentValType)>())
        .result(None);
    inst.export("clear-prims", ComponentTypeRef::Func(27));

    let inst_ty = cb.type_instance(&inst);
    cb.import(
        "spatial:viewer/scene@1.0.0",
        ComponentTypeRef::Instance(inst_ty),
    )
}

/// Signature `(params, results)` paired with its encoded core function body.
pub type ExtraCoreFunc = ((Vec<ValType>, Vec<ValType>), Function);

/// Core module helper that imports `env.memory` + specified host imports and
/// lets the caller write custom `init` and `on-event` function bodies.
pub fn build_core_plugin_module(
    host_imports: &[HostImportSpec],
    with_table: bool,
    init_body: Function,
    on_event_body: Function,
    extra_funcs: Vec<ExtraCoreFunc>,
) -> Module {
    let mut m = Module::new();

    let mut types = TypeSection::new();
    // Type 0: init (16 x i32 -> i32)
    types.ty().function([ValType::I32; 16], [ValType::I32]);
    // Type 1: on-event (i32 -> ())
    types.ty().function([ValType::I32], []);

    let mut import_type_indices = Vec::new();
    let mut next_type = 2u32;
    for &h in host_imports {
        let (params, results) = host_import_core_sig(h);
        types.ty().function(params, results);
        import_type_indices.push(next_type);
        next_type += 1;
    }

    let mut extra_type_indices = Vec::new();
    for ((params, results), _) in &extra_funcs {
        types
            .ty()
            .function(params.iter().copied(), results.iter().copied());
        extra_type_indices.push(next_type);
        next_type += 1;
    }
    m.section(&types);

    let mut imports = ImportSection::new();
    imports.import(
        "env",
        "memory",
        MemoryType {
            minimum: 1,
            maximum: None,
            memory64: false,
            shared: false,
            page_size_log2: None,
        },
    );
    for (&h, &ty_idx) in host_imports.iter().zip(&import_type_indices) {
        imports.import("env", h.core_import_name(), EntityType::Function(ty_idx));
    }
    m.section(&imports);

    let base_fn_idx = host_imports.len() as u32;
    let mut funcs = FunctionSection::new();
    funcs.function(0); // init at base_fn_idx
    funcs.function(1); // on-event at base_fn_idx + 1
    for &ty_idx in &extra_type_indices {
        funcs.function(ty_idx);
    }
    m.section(&funcs);

    if with_table {
        let mut tables = TableSection::new();
        tables.table(TableType {
            element_type: wasm_encoder::RefType::FUNCREF,
            minimum: 1,
            maximum: None,
            table64: false,
            shared: false,
        });
        m.section(&tables);
    }

    let mut exports = ExportSection::new();
    exports.export("init", ExportKind::Func, base_fn_idx);
    exports.export("on-event", ExportKind::Func, base_fn_idx + 1);
    m.section(&exports);

    let mut code = CodeSection::new();
    code.function(&init_body);
    code.function(&on_event_body);
    for (_, f) in extra_funcs {
        code.function(&f);
    }
    m.section(&code);

    m
}

/// Core Wasm Canonical ABI signature for each [`HostImportSpec`] lowered into `env`.
pub fn host_import_core_sig(spec: HostImportSpec) -> (Vec<ValType>, Vec<ValType>) {
    use ValType::{F32, I32};
    match spec {
        // log(level: u8, msg_ptr, msg_len)
        HostImportSpec::HostLog => (vec![I32, I32, I32], vec![]),
        // toast(msg_ptr, msg_len, is_error)
        HostImportSpec::HostToast => (vec![I32, I32, I32], vec![]),
        // sample-point-positions(max_points, retptr)
        HostImportSpec::HostSamplePointPositions => (vec![I32, I32], vec![]),
        // dispatch-action(act_ptr, act_len, keys_ptr, keys_len, val_disc, val_ptr, val_len, retptr)
        HostImportSpec::HostDispatchAction => (vec![I32; 8], vec![]),
        // request-plugin-http(method, path_ptr, path_len, body_disc, body_ptr, body_len, retptr)
        HostImportSpec::HostRequestPluginHttp => (vec![I32; 7], vec![]),
        // request-camera-focus(x, y, z, radius, retptr)
        HostImportSpec::HostRequestCameraFocus => (vec![F32, F32, F32, F32, I32], vec![]),
        // create-surface(id, w, h, filter, retptr)
        HostImportSpec::SurfaceCreate => (vec![I32; 5], vec![]),
        // resize-surface(id, w, h, retptr)
        HostImportSpec::SurfaceResize => (vec![I32; 4], vec![]),
        // update-surface(id, rx, ry, rw, rh, ptr, len, retptr)
        HostImportSpec::SurfaceUpdate => (vec![I32; 8], vec![]),
        // destroy-surface(id)
        HostImportSpec::SurfaceDestroy => (vec![I32], vec![]),
        // set-panel(title_ptr, title_len, anchor, width, max_h, collapsible, expanded, visible, retptr)
        HostImportSpec::UiSetPanel => (vec![I32, I32, I32, F32, F32, I32, I32, I32, I32], vec![]),
        // upsert-node(id, parent_disc, parent_id, order, visible, widget_disc, 10 joined flat i32s, retptr)
        HostImportSpec::UiUpsertNode => (vec![I32; 17], vec![]),
        // clear()
        HostImportSpec::UiClear => (vec![], vec![]),
        // upsert-prim(params_ptr, retptr) — prim-transform + scene-primitive > 16 flat params -> indirect ptr!
        HostImportSpec::SceneUpsertPrim => (vec![I32, I32], vec![]),
        // clear-prims()
        HostImportSpec::SceneClearPrims => (vec![], vec![]),
    }
}

/// Default no-op `init` returning `Ok(())` (writes `0` tag at addr `0` and returns `0`).
pub fn noop_init_fn() -> Function {
    let mut f = Function::new([]);
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::I32Store8(wasm_encoder::MemArg {
        offset: 0,
        align: 0,
        memory_index: 0,
    }));
    f.instruction(&Instruction::I32Const(0));
    f.instruction(&Instruction::End);
    f
}

/// Default no-op `on-event` returning immediately.
pub fn noop_on_event_fn() -> Function {
    let mut f = Function::new([]);
    f.instruction(&Instruction::End);
    f
}

/// Builds a default permissive [`ModuleSpec`] for tests.
pub fn make_test_spec(
    alias: &str,
    module_id: &str,
    wasm_bytes: Vec<u8>,
    permissions: ModulePermissions,
    limits: ViewerModuleLimits,
) -> ModuleSpec {
    let mut surfaces = Vec::new();
    if permissions.viewer_ui {
        surfaces.push(ViewerSurfaceKind::Ui);
    }
    if permissions.viewer_scene_3d {
        surfaces.push(ViewerSurfaceKind::Scene3d);
    }
    if permissions.viewer_pixel_buffer {
        surfaces.push(ViewerSurfaceKind::PixelBuffer);
    }
    let key = ModuleKey::new(alias, module_id);
    ModuleSpec {
        key,
        plugin_id: format!("builtin:{alias}"),
        plugin_alias: alias.to_owned(),
        module_id: module_id.to_owned(),
        plugin_version: "0.1.0".to_owned(),
        sha256: String::new(),
        settings_json: "{}".to_owned(),
        surfaces,
        permissions,
        limits,
        wasm_bytes: Arc::from(wasm_bytes),
    }
}

pub fn all_viewer_permissions() -> ModulePermissions {
    ModulePermissions {
        viewer_ui: true,
        viewer_scene_3d: true,
        viewer_pixel_buffer: true,
        viewer_scene_read: true,
        viewer_input: true,
        viewer_morph: true,
        viewer_scenery: true,
        viewer_dispatch_actions: vec!["inspect".to_owned()],
        viewer_plugin_http: vec![HttpRouteDecl::new(
            "/catalog/summary",
            vec![HttpMethod::Get],
        )],
    }
}

pub fn sample_scene_snapshot(scene_revision: u64, count: usize) -> SceneSnapshot {
    let sampled: Vec<SampledPoint> = (0..count)
        .map(|i| SampledPoint {
            point_key: format!("pt:{}", i + 1),
            position_cube: [i as f32 * 0.1, 0.0, -(i as f32) * 0.1],
            score: Some(0.5),
        })
        .collect();
    let selected: Vec<PointSummary> = (0..count.min(10))
        .map(|i| PointSummary {
            point_key: format!("pt:{}", i + 1),
            label: format!("item_{i}.png"),
            media_type: "image/png".to_owned(),
            position_cube: [i as f32, 0.0, 0.0],
            position_world: [i as f32, 0.0, 0.0],
            width: Some(512),
            height: Some(512),
            score: Some(0.75),
            group_key: Some("grp_a".to_owned()),
            coordinate_labels: vec![Some("x".to_owned())],
        })
        .collect();
    SceneSnapshot {
        camera: CameraPose::default(),
        billboard_world_size: 1.0,
        coord_revision: scene_revision,
        scene_revision,
        bounds_cube: Some(([-10.0, -10.0, -10.0], [10.0, 10.0, 10.0])),
        total_points: count as u32,
        visible_points: count as u32,
        axis_labels: vec![
            Some("X".to_owned()),
            Some("Y".to_owned()),
            Some("Z".to_owned()),
        ],
        score_label: Some("score".to_owned()),
        hovered_point: selected.first().cloned(),
        selected_points: selected,
        selected_count: count as u32,
        hud_hidden: false,
        sampled_points: Arc::from(sampled),
    }
}

/// A guest whose `on_event` never returns. Each 64 KiB `memory.fill` costs only
/// ~6 Wasm fuel but takes microseconds, so in 4 ms it burns < 10_000 fuel (out
/// of 8_000_000): only the time budget can stop it.
pub fn spinning_component() -> Vec<u8> {
    let mut on_event = Function::new([]);
    on_event.instruction(&Instruction::Loop(BlockType::Empty));
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::I32Const(0x55));
    on_event.instruction(&Instruction::I32Const(65_536));
    on_event.instruction(&Instruction::MemoryFill(0));
    on_event.instruction(&Instruction::Br(0));
    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(&[], false, noop_init_fn(), on_event, vec![]);
    build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    })
}
