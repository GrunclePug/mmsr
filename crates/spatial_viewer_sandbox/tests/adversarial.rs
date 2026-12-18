//! Adversarial security, compile-time DoS, resource-limiter, capability-gate,
//! and ABI validation tests for `spatial_viewer_sandbox`.

mod common;

use std::sync::Arc;
use std::time::{Duration, Instant};

use common::{
    all_viewer_permissions, build_core_plugin_module, build_test_component, make_test_spec,
    noop_init_fn, noop_on_event_fn, sample_scene_snapshot, HostImportSpec, TestComponentSpec,
};
use spatial_api::ViewerModuleLimits;
use spatial_viewer_sandbox::{
    is_valid_opaque_point_token, sandbox_wasm_features, validate_component_bytes,
    validate_plugin_http_request, BackendCall, FaultKind, FrameInput, HttpMethod, HttpRouteDecl,
    ModulePermissions, OpaquePointTokens, PixelRect, PluginEvent, PointSummary, PointerButton,
    SampledPoint, SandboxEngine, SandboxWorker, SceneSnapshot, SurfaceUpdate, ValidationError,
    MAX_CANONICALS, MAX_COMPONENT_BYTES, MAX_COMPONENT_FUNCTIONS, MAX_COMPONENT_INSTANCES,
    MAX_CORE_INSTANCES, MAX_DATA_SEGMENTS, MAX_ELEMENT_SEGMENTS, MAX_GLOBALS,
    MAX_LOCALS_PER_FUNCTION, MAX_LOG_LINE_CHARS, MAX_NESTED_COMPONENTS, MAX_NESTED_UNITS,
    MAX_SELECTED_POINTS, MAX_TOTAL_ELEMENT_ITEMS, MAX_TOTAL_TYPES,
};
use wasm_encoder::{
    BlockType, CodeSection, ComponentBuilder, ComponentType, ConstExpr, DataSection,
    ElementSection, Elements, ExportKind, ExportSection, Function, FunctionSection, GlobalSection,
    GlobalType, InstanceType, Instruction, MemArg, MemorySection, MemoryType, Module, ModuleType,
    PrimitiveValType, RefType, StartSection, TableSection, TableType, TypeSection, ValType,
};
use wasmparser::WasmFeatures;

fn mem0(offset: u64) -> MemArg {
    MemArg {
        offset,
        align: 0,
        memory_index: 0,
    }
}

fn build_valid_noop_component() -> Vec<u8> {
    let core = build_core_plugin_module(&[], false, noop_init_fn(), noop_on_event_fn(), vec![]);
    build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    })
}

// ---------------------------------------------------------------------------
// 1. Shared WasmFeatures & Compile-Time DoS Pre-Gate Tests
// ---------------------------------------------------------------------------

#[test]
fn shared_wasm_features_exact_bitmask() {
    let f = sandbox_wasm_features();
    let expected = (WasmFeatures::WASM2
        | WasmFeatures::SIMD
        | WasmFeatures::BULK_MEMORY
        | WasmFeatures::COMPONENT_MODEL)
        - WasmFeatures::GC_TYPES;
    assert_eq!(f, expected);
    assert!(f.contains(WasmFeatures::SIMD));
    assert!(f.contains(WasmFeatures::BULK_MEMORY));
    assert!(f.contains(WasmFeatures::COMPONENT_MODEL));

    // Explicitly disabled high-risk proposals (including GC_TYPES for exact Wasmtime parity).
    assert!(!f.contains(WasmFeatures::THREADS));
    assert!(!f.contains(WasmFeatures::SHARED_EVERYTHING_THREADS));
    assert!(!f.contains(WasmFeatures::MULTI_MEMORY));
    assert!(!f.contains(WasmFeatures::MEMORY64));
    assert!(!f.contains(WasmFeatures::TAIL_CALL));
    assert!(!f.contains(WasmFeatures::RELAXED_SIMD));
    assert!(!f.contains(WasmFeatures::EXCEPTIONS));
    assert!(!f.contains(WasmFeatures::LEGACY_EXCEPTIONS));
    assert!(!f.contains(WasmFeatures::GC));
    assert!(!f.contains(WasmFeatures::GC_TYPES));
    assert!(!f.contains(WasmFeatures::FUNCTION_REFERENCES));
    assert!(!f.contains(WasmFeatures::CM_ASYNC));
    assert!(!f.contains(WasmFeatures::EXTENDED_CONST));

    // Valid component passes pre-gate.
    let bytes = build_valid_noop_component();
    let meta = validate_component_bytes(&bytes).expect("valid component passes gate");
    assert_eq!(meta.byte_len, bytes.len());
    assert!(meta.exports.iter().any(|e| e == "init"));
    assert!(meta.exports.iter().any(|e| e == "on-event"));
}

#[test]
fn rejects_empty_and_oversized_binary() {
    assert_eq!(
        validate_component_bytes(&[]),
        Err(ValidationError::EmptyBinary)
    );
    let huge = vec![0u8; MAX_COMPONENT_BYTES + 1];
    assert_eq!(
        validate_component_bytes(&huge),
        Err(ValidationError::BinaryTooLarge {
            size: MAX_COMPONENT_BYTES + 1
        })
    );
}

#[test]
fn rejects_raw_core_module_masquerading_as_component() {
    let mut m = Module::new();
    let mut types = TypeSection::new();
    types.ty().function([], []);
    m.section(&types);
    let mut funcs = FunctionSection::new();
    funcs.function(0);
    m.section(&funcs);
    let mut code = CodeSection::new();
    let mut f = Function::new([]);
    f.instruction(&Instruction::End);
    code.function(&f);
    m.section(&code);
    let raw_core = m.finish();

    assert_eq!(
        validate_component_bytes(&raw_core),
        Err(ValidationError::NotAComponent)
    );
}

#[test]
fn rejects_wasi_import() {
    let core = build_core_plugin_module(&[], false, noop_init_fn(), noop_on_event_fn(), vec![]);
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![],
        core_module: core,
        extra_component_import: Some("wasi:cli/environment@0.2.0".to_owned()),
        omit_on_event: false,
    });
    assert_eq!(
        validate_component_bytes(&bytes),
        Err(ValidationError::WasiImportForbidden(
            "wasi:cli/environment@0.2.0".to_owned()
        ))
    );
}

#[test]
fn rejects_unknown_non_spatial_import() {
    let core = build_core_plugin_module(&[], false, noop_init_fn(), noop_on_event_fn(), vec![]);
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![],
        core_module: core,
        extra_component_import: Some("evil:plugin/fs@1.0.0".to_owned()),
        omit_on_event: false,
    });
    assert_eq!(
        validate_component_bytes(&bytes),
        Err(ValidationError::DisallowedImport(
            "evil:plugin/fs@1.0.0".to_owned()
        ))
    );
}

#[test]
fn rejects_missing_required_lifecycle_exports() {
    let core = build_core_plugin_module(&[], false, noop_init_fn(), noop_on_event_fn(), vec![]);
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![],
        core_module: core,
        extra_component_import: None,
        omit_on_event: true,
    });
    assert_eq!(
        validate_component_bytes(&bytes),
        Err(ValidationError::MissingRequiredExport("on-event"))
    );
}

#[test]
fn rejects_core_start_section() {
    let mut start_mod = Module::new();
    let mut types = TypeSection::new();
    types.ty().function([], []);
    start_mod.section(&types);
    let mut funcs = FunctionSection::new();
    funcs.function(0);
    start_mod.section(&funcs);
    start_mod.section(&StartSection { function_index: 0 });
    let mut code = CodeSection::new();
    let mut loop_fn = Function::new([]);
    loop_fn.instruction(&Instruction::Loop(BlockType::Empty));
    loop_fn.instruction(&Instruction::Br(0));
    loop_fn.instruction(&Instruction::End);
    loop_fn.instruction(&Instruction::End);
    code.function(&loop_fn);
    start_mod.section(&code);

    let mut cb = ComponentBuilder::default();
    cb.core_module(&start_mod);
    let bytes = cb.finish();

    assert_eq!(
        validate_component_bytes(&bytes),
        Err(ValidationError::StartSectionForbidden)
    );
}

#[test]
fn rejects_compile_complexity_bombs() {
    // (a) > 2048 functions
    {
        let mut m = Module::new();
        let mut types = TypeSection::new();
        types.ty().function([], []);
        m.section(&types);
        let mut funcs = FunctionSection::new();
        let mut code = CodeSection::new();
        for _ in 0..=MAX_COMPONENT_FUNCTIONS {
            funcs.function(0);
            let mut f = Function::new([]);
            f.instruction(&Instruction::End);
            code.function(&f);
        }
        m.section(&funcs);
        m.section(&code);
        let mut cb = ComponentBuilder::default();
        cb.core_module(&m);
        assert!(matches!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyFunctions { .. })
        ));
    }

    // (b) > 4096 locals in one function
    {
        let mut m = Module::new();
        let mut types = TypeSection::new();
        types.ty().function([], []);
        m.section(&types);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);
        let mut code = CodeSection::new();
        let mut f = Function::new([(MAX_LOCALS_PER_FUNCTION + 1, ValType::I32)]);
        f.instruction(&Instruction::End);
        code.function(&f);
        m.section(&code);
        let mut cb = ComponentBuilder::default();
        cb.core_module(&m);
        assert!(matches!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyLocals { .. })
        ));
    }

    // (c) > 1024 data segments
    {
        let mut m = Module::new();
        let mut mems = MemorySection::new();
        mems.memory(MemoryType {
            minimum: 1,
            maximum: None,
            memory64: false,
            shared: false,
            page_size_log2: None,
        });
        m.section(&mems);
        let mut data = DataSection::new();
        for i in 0..=MAX_DATA_SEGMENTS {
            data.active(0, &ConstExpr::i32_const(i as i32), [0xAA]);
        }
        m.section(&data);
        let mut cb = ComponentBuilder::default();
        cb.core_module(&m);
        assert!(matches!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyDataSegments { .. })
        ));
    }

    // (d) > 16 nested modules/components
    {
        let mut cb = ComponentBuilder::default();
        let empty = Module::new();
        for _ in 0..=MAX_NESTED_UNITS {
            cb.core_module(&empty);
        }
        assert!(matches!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyNestedUnits { .. })
        ));
    }
}

#[test]
fn rejects_multi_memory_module() {
    let mut m = Module::new();
    let mut mems = MemorySection::new();
    for _ in 0..2 {
        mems.memory(MemoryType {
            minimum: 1,
            maximum: None,
            memory64: false,
            shared: false,
            page_size_log2: None,
        });
    }
    m.section(&mems);
    let mut cb = ComponentBuilder::default();
    cb.core_module(&m);
    assert!(matches!(
        validate_component_bytes(&cb.finish()),
        Err(ValidationError::WasmValidation(_))
    ));
}

// ---------------------------------------------------------------------------
// 2. ResourceLimiter (Memory Bomb, Global Cap, Table Grow Bomb)
// ---------------------------------------------------------------------------

#[test]
fn enforces_per_module_and_global_memory_bomb_limiter() {
    // Module grows memory by 64 pages (4 MiB) on FrameTick.
    let mut on_event = Function::new([]);
    on_event.instruction(&Instruction::I32Const(64));
    on_event.instruction(&Instruction::MemoryGrow(0));
    on_event.instruction(&Instruction::Drop);
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(&[], false, noop_init_fn(), on_event, vec![]);
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    // (a) Per-module cap (2 MiB) denies +4 MiB grow, traps MemoryLimitExceeded, refunds global to 0.
    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let limits = ViewerModuleLimits {
        max_memory_mib: 2,
        ..Default::default()
    };
    let spec = make_test_spec(
        "mem",
        "bomb",
        bytes.clone(),
        all_viewer_permissions(),
        limits,
    );
    let key = spec.key.clone();
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");
    assert!(engine.resources().wasm_bytes_used() > 0);

    let outputs = worker.step_sync(FrameInput::new(0.05));
    assert_eq!(outputs.len(), 1);
    let fault = outputs[0]
        .status
        .fault()
        .expect("memory bomb must quarantine");
    assert_eq!(fault.kind, FaultKind::MemoryLimitExceeded);
    assert_eq!(
        engine.resources().wasm_bytes_used(),
        0,
        "quarantined store must refund 100% of Wasm memory"
    );
    assert!(worker.module_status(&key).unwrap().fault().is_some());

    // (b) Shared global cap (5 MiB) allows module A (+4 MiB), then denies module B (+4 MiB).
    let tight_engine = Arc::new(
        SandboxEngine::with_global_caps(5 * 1024 * 1024, 16 * 1024 * 1024).expect("engine"),
    );
    let worker2 = SandboxWorker::new_sync(Arc::clone(&tight_engine));
    let lim_a = ViewerModuleLimits {
        max_memory_mib: 8,
        ..Default::default()
    };
    let spec_a = make_test_spec(
        "mod_a",
        "grow",
        bytes.clone(),
        all_viewer_permissions(),
        lim_a,
    );
    let spec_b = make_test_spec("mod_b", "grow", bytes, all_viewer_permissions(), lim_a);
    let key_a = spec_a.key.clone();
    let key_b = spec_b.key.clone();
    assert!(worker2.load_module_sync(spec_a).is_running());
    assert!(worker2.load_module_sync(spec_b).is_running());

    // Module A grows first (+4 MiB -> ~4.125 MiB), then B hits the 5 MiB
    // global cap on its turn with the tick it carried over.
    let _ = worker2.step_sync(FrameInput::new(0.05));
    let _ = worker2.step_sync(FrameInput::new(0.0));
    assert!(worker2.module_status(&key_a).unwrap().is_running());
    assert_eq!(
        worker2.module_status(&key_b).unwrap().fault().unwrap().kind,
        FaultKind::MemoryLimitExceeded
    );

    worker2.unload_module(&key_a);
    assert_eq!(tight_engine.resources().wasm_bytes_used(), 0);
}

#[test]
fn enforces_table_grow_bomb_limiter() {
    let mut on_event = Function::new([]);
    on_event.instruction(&Instruction::RefNull(wasm_encoder::HeapType::FUNC));
    on_event.instruction(&Instruction::I32Const(20_000)); // > MAX_TABLE_ELEMENTS (16_384)
    on_event.instruction(&Instruction::TableGrow(0));
    on_event.instruction(&Instruction::Drop);
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(&[], true, noop_init_fn(), on_event, vec![]);
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let spec = make_test_spec(
        "tbl",
        "bomb",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");

    let outs = worker.step_sync(FrameInput::new(0.05));
    let fault = outs[0]
        .status
        .fault()
        .expect("table grow bomb must quarantine");
    assert_eq!(fault.kind, FaultKind::MemoryLimitExceeded);
    assert_eq!(engine.resources().wasm_bytes_used(), 0);
}

// ---------------------------------------------------------------------------
// 3. Fuel Exhaustion, Epoch Watchdog, Stack Overflow, Trap, & Per-Frame Fuel
// ---------------------------------------------------------------------------

#[test]
fn enforces_infinite_loop_out_of_fuel() {
    let mut on_event = Function::new([]);
    // Log one line before hanging so we prove logs are preserved on quarantine.
    on_event.instruction(&Instruction::I32Const(1)); // info
    on_event.instruction(&Instruction::I32Const(100));
    on_event.instruction(&Instruction::I32Const(7));
    on_event.instruction(&Instruction::Call(0)); // host_log
    on_event.instruction(&Instruction::Loop(BlockType::Empty));
    on_event.instruction(&Instruction::Br(0));
    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(
        &[HostImportSpec::HostLog],
        false,
        noop_init_fn(),
        on_event,
        vec![],
    );
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![(100, b"looping".to_vec())],
        host_imports: vec![HostImportSpec::HostLog],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let limits = ViewerModuleLimits {
        max_fuel_per_frame: 20_000,
        ..Default::default()
    };
    let spec = make_test_spec("fuel", "hang", bytes, all_viewer_permissions(), limits);
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");

    let outs = worker.step_sync(FrameInput::new(0.05));
    let fault = outs[0].status.fault().expect("infinite loop must trap");
    assert_eq!(fault.kind, FaultKind::OutOfFuel);
    assert!(
        fault.logs.iter().any(|l| l.message == "looping"),
        "pre-trap log must be preserved in ModuleFault"
    );
    assert_eq!(engine.resources().wasm_bytes_used(), 0);
}

/// A guest whose `on_event` never returns. Each 64 KiB `memory.fill` costs only
/// ~6 Wasm fuel but takes microseconds, so in 4 ms it burns < 10_000 fuel (out
/// of 8_000_000): only the time budget can stop it.
fn spinning_component() -> Vec<u8> {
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

#[test]
fn enforces_epoch_watchdog_interruption() {
    let bytes = spinning_component();

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    assert_eq!(engine.watchdog().active_count(), 0);
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let limits = ViewerModuleLimits {
        max_fuel_per_frame: ViewerModuleLimits::HARD_MAX_FUEL_PER_FRAME,
        ..Default::default()
    };
    let spec = make_test_spec("epoch", "stall", bytes, all_viewer_permissions(), limits);
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");
    assert_eq!(engine.watchdog().active_count(), 1);

    let started = Instant::now();
    let outs = worker.step_sync(FrameInput::new(0.05));
    let elapsed = started.elapsed();

    let fault = outs[0].status.fault().expect("epoch stall must trap");
    assert_eq!(fault.kind, FaultKind::EpochTimeout);
    assert!(
        elapsed < Duration::from_millis(500),
        "epoch watchdog must preempt promptly, took {elapsed:?}"
    );
    assert_eq!(
        engine.watchdog().active_count(),
        0,
        "watchdog must return to parked idle after quarantine drops Store"
    );
}

#[test]
fn enforces_stack_overflow_and_unreachable_trap() {
    // (a) Infinite recursion -> StackOverflow
    let mut rec = Function::new([(1, ValType::I32)]);
    rec.instruction(&Instruction::LocalGet(0));
    rec.instruction(&Instruction::I32Const(1));
    rec.instruction(&Instruction::I32Add);
    rec.instruction(&Instruction::Call(2)); // recursive call to itself (fn idx 2)
    rec.instruction(&Instruction::I32Const(1));
    rec.instruction(&Instruction::I32Add);
    rec.instruction(&Instruction::End);

    let mut on_event = Function::new([]);
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::Call(2));
    on_event.instruction(&Instruction::Drop);
    on_event.instruction(&Instruction::End);

    let core_rec = build_core_plugin_module(
        &[],
        false,
        noop_init_fn(),
        on_event,
        vec![((vec![ValType::I32], vec![ValType::I32]), rec)],
    );
    let bytes_rec = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![],
        core_module: core_rec,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let spec_rec = make_test_spec(
        "stack",
        "overflow",
        bytes_rec,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    assert!(worker.load_module_sync(spec_rec).is_running());
    let outs = worker.step_sync(FrameInput::new(0.05));
    assert_eq!(
        outs[0].status.fault().unwrap().kind,
        FaultKind::StackOverflow
    );

    // (b) Explicit `unreachable` -> WasmTrap
    let mut trap_fn = Function::new([]);
    trap_fn.instruction(&Instruction::Unreachable);
    trap_fn.instruction(&Instruction::End);
    let core_trap = build_core_plugin_module(&[], false, noop_init_fn(), trap_fn, vec![]);
    let bytes_trap = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![],
        core_module: core_trap,
        extra_component_import: None,
        omit_on_event: false,
    });
    let spec_trap = make_test_spec(
        "panic",
        "trap",
        bytes_trap,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    assert!(worker.load_module_sync(spec_trap).is_running());
    let outs = worker.step_sync(FrameInput::new(0.05));
    assert_eq!(outs[0].status.fault().unwrap().kind, FaultKind::WasmTrap);
}

#[test]
fn enforces_fuel_set_once_per_frame_slice_not_per_event() {
    // Each on-event call executes a 25_000-iteration loop (~75_000 fuel).
    let mut on_event = Function::new([(1, ValType::I32)]);
    on_event.instruction(&Instruction::I32Const(25_000));
    on_event.instruction(&Instruction::LocalSet(1));
    on_event.instruction(&Instruction::Loop(BlockType::Empty));
    on_event.instruction(&Instruction::LocalGet(1));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Sub);
    on_event.instruction(&Instruction::LocalTee(1));
    on_event.instruction(&Instruction::BrIf(0));
    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(&[], false, noop_init_fn(), on_event, vec![]);
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let limits = ViewerModuleLimits {
        max_fuel_per_frame: 200_000, // Fits 2 events (~150k), MUST fail if 5 events run in 1 frame.
        ..Default::default()
    };
    let spec = make_test_spec("slice", "fuel", bytes, all_viewer_permissions(), limits);
    let key = spec.key.clone();
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");

    // Single event succeeds.
    let mut f1 = FrameInput::new(0.0);
    f1.push_event(key.clone(), PluginEvent::UiClick(1));
    let _ = worker.step_sync(f1);
    assert!(worker.module_status(&key).unwrap().is_running());

    // 5 events in ONE frame slice MUST exhaust the shared frame fuel budget.
    let mut f2 = FrameInput::new(0.0);
    for i in 0..5 {
        f2.push_event(key.clone(), PluginEvent::UiClick(i));
    }
    let outs = worker.step_sync(f2);
    assert_eq!(outs[0].status.fault().unwrap().kind, FaultKind::OutOfFuel);
}

// ---------------------------------------------------------------------------
// 4. Hostcall Amplification Fuel Deduction, Call Cap, & Wasmtime hostcall_fuel
// ---------------------------------------------------------------------------

#[test]
fn enforces_hostcall_amplification_fuel_call_cap_and_hostcall_fuel() {
    // (a) Tight host::log spinloop -> trapped by hostcall cap / fuel deduction!
    {
        let mut on_event = Function::new([]);
        on_event.instruction(&Instruction::Loop(BlockType::Empty));
        on_event.instruction(&Instruction::I32Const(1)); // info
        on_event.instruction(&Instruction::I32Const(100));
        on_event.instruction(&Instruction::I32Const(16));
        on_event.instruction(&Instruction::Call(0)); // host_log
        on_event.instruction(&Instruction::Br(0));
        on_event.instruction(&Instruction::End);
        on_event.instruction(&Instruction::End);

        let core = build_core_plugin_module(
            &[HostImportSpec::HostLog],
            false,
            noop_init_fn(),
            on_event,
            vec![],
        );
        let bytes = build_test_component(TestComponentSpec {
            initial_pages: 1,
            static_data: vec![(100, b"0123456789abcdef".to_vec())],
            host_imports: vec![HostImportSpec::HostLog],
            core_module: core,
            extra_component_import: None,
            omit_on_event: false,
        });

        let engine = Arc::new(SandboxEngine::new().expect("engine"));
        let worker = SandboxWorker::new_sync(Arc::clone(&engine));
        let limits = ViewerModuleLimits {
            max_fuel_per_frame: ViewerModuleLimits::HARD_MAX_FUEL_PER_FRAME,
            ..Default::default()
        };
        let spec = make_test_spec("amp", "logloop", bytes, all_viewer_permissions(), limits);
        let st = worker.load_module_sync(spec);
        assert!(st.is_running(), "load failed: {st:?}");

        let outs = worker.step_sync(FrameInput::new(0.05));
        let kind = outs[0]
            .status
            .fault()
            .expect("log loop must quarantine")
            .kind;
        assert!(
            matches!(
                kind,
                FaultKind::HostCallLimitExceeded | FaultKind::OutOfFuel | FaultKind::EpochTimeout
            ),
            "unexpected fault kind: {kind:?}"
        );
    }

    // (a2) Proportional Wasm fuel deduction inside host imports:
    //      tight 20_000 frame fuel + host::log loop -> deterministically OutOfFuel
    //      long before 1024 calls or 4 ms wall-clock deadline!
    {
        let mut on_event = Function::new([]);
        on_event.instruction(&Instruction::Loop(BlockType::Empty));
        on_event.instruction(&Instruction::I32Const(1));
        on_event.instruction(&Instruction::I32Const(100));
        on_event.instruction(&Instruction::I32Const(16));
        on_event.instruction(&Instruction::Call(0));
        on_event.instruction(&Instruction::Br(0));
        on_event.instruction(&Instruction::End);
        on_event.instruction(&Instruction::End);

        let core = build_core_plugin_module(
            &[HostImportSpec::HostLog],
            false,
            noop_init_fn(),
            on_event,
            vec![],
        );
        let bytes = build_test_component(TestComponentSpec {
            initial_pages: 1,
            static_data: vec![(100, b"0123456789abcdef".to_vec())],
            host_imports: vec![HostImportSpec::HostLog],
            core_module: core,
            extra_component_import: None,
            omit_on_event: false,
        });

        let engine = Arc::new(SandboxEngine::new().expect("engine"));
        let worker = SandboxWorker::new_sync(Arc::clone(&engine));
        let limits = ViewerModuleLimits {
            max_fuel_per_frame: 20_000,
            ..Default::default()
        };
        let spec = make_test_spec("amp", "hostfuel", bytes, all_viewer_permissions(), limits);
        let st = worker.load_module_sync(spec);
        assert!(st.is_running(), "load failed: {st:?}");

        let outs = worker.step_sync(FrameInput::new(0.05));
        assert_eq!(
            outs[0].status.fault().expect("must exhaust fuel").kind,
            FaultKind::OutOfFuel
        );
    }

    // (a3) Non-pixel per-frame ABI byte cap (256 KiB):
    //      calling host::log 5 times with a 64 KiB string (320 KiB total) -> HostCallLimitExceeded!
    {
        let mut on_event = Function::new([]);
        on_event.instruction(&Instruction::I32Const(2));
        on_event.instruction(&Instruction::MemoryGrow(0));
        on_event.instruction(&Instruction::Drop);
        for _ in 0..5 {
            on_event.instruction(&Instruction::I32Const(1));
            // Read from page 1 (offset 65_536), which is cleanly zeroed valid UTF-8.
            on_event.instruction(&Instruction::I32Const(65_536));
            on_event.instruction(&Instruction::I32Const(64 * 1024));
            on_event.instruction(&Instruction::Call(0));
        }
        on_event.instruction(&Instruction::End);

        let core = build_core_plugin_module(
            &[HostImportSpec::HostLog],
            false,
            noop_init_fn(),
            on_event,
            vec![],
        );
        let bytes = build_test_component(TestComponentSpec {
            initial_pages: 1,
            static_data: vec![],
            host_imports: vec![HostImportSpec::HostLog],
            core_module: core,
            extra_component_import: None,
            omit_on_event: false,
        });

        let engine = Arc::new(SandboxEngine::new().expect("engine"));
        let worker = SandboxWorker::new_sync(Arc::clone(&engine));
        let limits = ViewerModuleLimits {
            max_fuel_per_frame: ViewerModuleLimits::HARD_MAX_FUEL_PER_FRAME,
            ..Default::default()
        };
        let spec = make_test_spec("amp", "abibytes", bytes, all_viewer_permissions(), limits);
        let st = worker.load_module_sync(spec);
        assert!(st.is_running(), "load failed: {st:?}");

        let outs = worker.step_sync(FrameInput::new(0.05));
        assert_eq!(
            outs[0]
                .status
                .fault()
                .expect("must hit non-pixel ABI byte cap")
                .kind,
            FaultKind::HostCallLimitExceeded
        );
    }

    // (b) Oversized single-call string (512 KiB) on a module WITHOUT viewer_pixel_buffer
    //     hits Wasmtime's tightened `set_hostcall_fuel(256 KiB)` BEFORE host Rust allocates!
    {
        let mut on_event = Function::new([]);
        // Grow linear memory by 10 pages (640 KiB) so the 512 KiB slice is in-bounds.
        on_event.instruction(&Instruction::I32Const(10));
        on_event.instruction(&Instruction::MemoryGrow(0));
        on_event.instruction(&Instruction::Drop);
        on_event.instruction(&Instruction::I32Const(1));
        on_event.instruction(&Instruction::I32Const(0));
        on_event.instruction(&Instruction::I32Const(512 * 1024));
        on_event.instruction(&Instruction::Call(0)); // host_log(info, 512 KiB ASCII zeros)
        on_event.instruction(&Instruction::End);

        let core = build_core_plugin_module(
            &[HostImportSpec::HostLog],
            false,
            noop_init_fn(),
            on_event,
            vec![],
        );
        let bytes = build_test_component(TestComponentSpec {
            initial_pages: 1,
            static_data: vec![],
            host_imports: vec![HostImportSpec::HostLog],
            core_module: core,
            extra_component_import: None,
            omit_on_event: false,
        });

        let engine = Arc::new(SandboxEngine::new().expect("engine"));
        let worker = SandboxWorker::new_sync(Arc::clone(&engine));
        let mut perms = all_viewer_permissions();
        perms.viewer_pixel_buffer = false;
        let spec = make_test_spec(
            "amp",
            "hostcall_fuel",
            bytes,
            perms,
            ViewerModuleLimits::default(),
        );
        let st = worker.load_module_sync(spec);
        assert!(st.is_running(), "load failed: {st:?}");

        let outs = worker.step_sync(FrameInput::new(0.05));
        assert_eq!(
            outs[0]
                .status
                .fault()
                .expect("must trap hostcall_fuel")
                .kind,
            FaultKind::HostCallLimitExceeded
        );
    }
}

// ---------------------------------------------------------------------------
// 5. Click-Gesture Gate, Action Allowlist, & Opaque Point Tokens
// ---------------------------------------------------------------------------

#[test]
fn enforces_click_gesture_gate_on_dispatch_action_and_camera_focus() {
    // Static data:
    //   100..107 = "inspect" (len 7)
    //   200..205 = "pt:42"   (len 5)
    //   240..248 = list<string> descriptor (1 element: ptr=200, len=5)
    let mut desc = Vec::new();
    desc.extend_from_slice(&200u32.to_le_bytes());
    desc.extend_from_slice(&5u32.to_le_bytes());

    // On EVERY event, attempts BOTH dispatch-action AND request-camera-focus TWICE!
    // We verify:
    //   - On FrameTick: both refused (0 backend_calls, camera_focus == None)
    //   - On unpaired SurfacePointerUp: both refused
    //   - On SurfacePointerDown + SurfacePointerLeave + SurfacePointerUp: both refused
    //   - On UiClick / ScenePrimClick / paired SurfacePointerDown->Up:
    //     EXACTLY ONE dispatch-action AND EXACTLY ONE camera-focus succeed (2nd of each refused)!
    let mut on_event = Function::new([]);
    for _ in 0..2 {
        // dispatch-action("inspect", ["pt:42"], None, retptr=300)
        on_event.instruction(&Instruction::I32Const(100));
        on_event.instruction(&Instruction::I32Const(7));
        on_event.instruction(&Instruction::I32Const(240));
        on_event.instruction(&Instruction::I32Const(1));
        on_event.instruction(&Instruction::I32Const(0)); // None
        on_event.instruction(&Instruction::I32Const(0));
        on_event.instruction(&Instruction::I32Const(0));
        on_event.instruction(&Instruction::I32Const(304));
        on_event.instruction(&Instruction::Call(0)); // host_dispatch_action

        // request-camera-focus((1.0, 2.0, 3.0), 4.0, retptr=360)
        on_event.instruction(&Instruction::F32Const(1.0_f32.into()));
        on_event.instruction(&Instruction::F32Const(2.0_f32.into()));
        on_event.instruction(&Instruction::F32Const(3.0_f32.into()));
        on_event.instruction(&Instruction::F32Const(4.0_f32.into()));
        on_event.instruction(&Instruction::I32Const(360));
        on_event.instruction(&Instruction::Call(1)); // host_camera_focus
    }
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(
        &[
            HostImportSpec::HostDispatchAction,
            HostImportSpec::HostRequestCameraFocus,
        ],
        false,
        noop_init_fn(),
        on_event,
        vec![],
    );
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![
            (100, b"inspect".to_vec()),
            (200, b"pt:42".to_vec()),
            (240, desc),
        ],
        host_imports: vec![
            HostImportSpec::HostDispatchAction,
            HostImportSpec::HostRequestCameraFocus,
        ],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let spec = make_test_spec(
        "lens",
        "gesture",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let key = spec.key.clone();
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");

    // 1. FrameTick -> neither action nor camera focus permitted!
    let outs = worker.step_sync(FrameInput::new(0.05));
    assert!(
        outs.is_empty() || (outs[0].backend_calls.is_empty() && outs[0].camera_focus.is_none())
    );

    // 2. Unpaired SurfacePointerUp (no prior down on surface 7) -> refused!
    let mut f_unpaired = FrameInput::new(0.0);
    f_unpaired.push_event(
        key.clone(),
        PluginEvent::SurfacePointerUp {
            surface_id: 7,
            pos: [0.5, 0.5],
            button: PointerButton::Primary,
        },
    );
    let outs = worker.step_sync(f_unpaired);
    assert!(outs.is_empty());

    // 3. PointerDown -> PointerLeave -> PointerUp -> leave clears down, so refused!
    let mut f_leave = FrameInput::new(0.0);
    f_leave.push_event(
        key.clone(),
        PluginEvent::SurfacePointerDown {
            surface_id: 7,
            pos: [0.5, 0.5],
            button: PointerButton::Primary,
        },
    );
    f_leave.push_event(
        key.clone(),
        PluginEvent::SurfacePointerLeave { surface_id: 7 },
    );
    f_leave.push_event(
        key.clone(),
        PluginEvent::SurfacePointerUp {
            surface_id: 7,
            pos: [0.5, 0.5],
            button: PointerButton::Primary,
        },
    );
    let outs = worker.step_sync(f_leave);
    assert!(outs.is_empty());

    // 4. UiClick -> EXACTLY 1 action + 1 camera focus succeed (second attempts refused)!
    let mut f_click = FrameInput::new(0.0);
    f_click.push_event(key.clone(), PluginEvent::UiClick(1));
    let outs = worker.step_sync(f_click);
    assert_eq!(outs.len(), 1);
    assert_eq!(outs[0].backend_calls.len(), 1);
    match &outs[0].backend_calls[0] {
        BackendCall::DispatchAction {
            request_id,
            qualified_action_id,
            point_keys,
            ..
        } => {
            assert_eq!(*request_id, 1);
            assert_eq!(qualified_action_id, "lens::inspect");
            assert_eq!(point_keys, &vec!["pt:42".to_owned()]);
        }
        other => panic!("expected DispatchAction, got {other:?}"),
    }
    let focus = outs[0]
        .camera_focus
        .expect("camera focus should succeed on UiClick");
    assert_eq!(focus.target_cube, [1.0, 2.0, 3.0]);
    assert_eq!(focus.radius_cubes, 4.0);

    // Complete in-flight action so concurrency slot frees up.
    let mut f_ack = FrameInput::new(0.0);
    f_ack.push_event(
        key.clone(),
        PluginEvent::BackendActionResult {
            request_id: 1,
            result: Ok("done".to_owned()),
        },
    );
    let _ = worker.step_sync(f_ack);

    // 5. Paired SurfacePointerDown(7) -> SurfacePointerUp(7) across frames -> succeeds!
    let mut f_down = FrameInput::new(0.0);
    f_down.push_event(
        key.clone(),
        PluginEvent::SurfacePointerDown {
            surface_id: 7,
            pos: [0.2, 0.3],
            button: PointerButton::Primary,
        },
    );
    let _ = worker.step_sync(f_down);

    let mut f_up = FrameInput::new(0.0);
    f_up.push_event(
        key.clone(),
        PluginEvent::SurfacePointerUp {
            surface_id: 7,
            pos: [0.2, 0.3],
            button: PointerButton::Primary,
        },
    );
    let outs = worker.step_sync(f_up);
    assert_eq!(outs.len(), 1);
    assert_eq!(outs[0].backend_calls.len(), 1);
    assert!(outs[0].camera_focus.is_some());
}

#[test]
fn enforces_dispatch_action_no_wildcard_and_rejects_raw_paths() {
    let bytes = build_valid_noop_component();
    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));

    // Wildcard "*" in viewer_dispatch_actions MUST fail spec validation before instantiation.
    let mut bad_perms = all_viewer_permissions();
    bad_perms.viewer_dispatch_actions = vec!["*".to_owned()];
    let bad_spec = make_test_spec(
        "wild",
        "card",
        bytes,
        bad_perms,
        ViewerModuleLimits::default(),
    );
    let status = worker.load_module_sync(bad_spec);
    assert_eq!(status.fault().unwrap().kind, FaultKind::ValidationFailed);

    // Guest attempting to pass a raw OS path as point-key is refused even on UiClick.
    let mut desc = Vec::new();
    desc.extend_from_slice(&200u32.to_le_bytes());
    desc.extend_from_slice(&16u32.to_le_bytes());
    let mut on_event = Function::new([]);
    on_event.instruction(&Instruction::I32Const(100));
    on_event.instruction(&Instruction::I32Const(7));
    on_event.instruction(&Instruction::I32Const(240));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::I32Const(304));
    on_event.instruction(&Instruction::Call(0));
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(
        &[HostImportSpec::HostDispatchAction],
        false,
        noop_init_fn(),
        on_event,
        vec![],
    );
    let raw_key_bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![
            (100, b"inspect".to_vec()),
            (200, b"file:/etc/passwd".to_vec()),
            (240, desc),
        ],
        host_imports: vec![HostImportSpec::HostDispatchAction],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });
    let spec = make_test_spec(
        "lens",
        "rawkey",
        raw_key_bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let key = spec.key.clone();
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");

    let mut f = FrameInput::new(0.0);
    f.push_event(key.clone(), PluginEvent::UiClick(1));
    let outs = worker.step_sync(f);
    let raw_out = outs.iter().find(|o| o.key == key);
    assert!(
        raw_out.is_none_or(|o| o.status.is_running() && o.backend_calls.is_empty()),
        "non-opaque point-key must be rejected cleanly, got {raw_out:?}"
    );
}

// ---------------------------------------------------------------------------
// 6. viewer_plugin_http Allowlist & Traversal / Smuggling Prevention
// ---------------------------------------------------------------------------

#[test]
fn enforces_viewer_plugin_http_allowlist_and_blocks_traversal() {
    let allowlist = vec![HttpRouteDecl::new(
        "/catalog/summary",
        vec![HttpMethod::Get],
    )];

    // Valid allowlisted paths
    assert!(
        validate_plugin_http_request(HttpMethod::Get, "/catalog/summary", None, &allowlist).is_ok()
    );
    assert!(validate_plugin_http_request(
        HttpMethod::Get,
        "/catalog/summary/facets?limit=10",
        None,
        &allowlist
    )
    .is_ok());

    // Wrong method, sibling prefix confusion, and traversal/smuggling attacks
    for (method, path) in [
        (HttpMethod::Post, "/catalog/summary"),
        (HttpMethod::Get, "/catalog/summary-evil"),
        (HttpMethod::Get, "/records"),
        (HttpMethod::Get, "/proxy/upstream"),
        (HttpMethod::Get, "/catalog/summary/../plugins/install"),
        (HttpMethod::Get, "/catalog/summary/\\../plugins/install"),
        (HttpMethod::Get, "/catalog/summary/%2e%2e/plugins/enable"),
        (HttpMethod::Get, "/catalog/summary/%252e%252e/plugins"),
        (HttpMethod::Get, "/catalog/summary/a%2fb"),
        (HttpMethod::Get, "/catalog/summary/a%5cb"),
        (HttpMethod::Get, "/catalog/summary#frag"),
        (HttpMethod::Get, "/catalog/summary//double"),
        (HttpMethod::Get, "/catalog/summary/with space"),
        (HttpMethod::Get, "/catalog/summary/%ZZ"),
    ] {
        assert!(
            validate_plugin_http_request(method, path, None, &allowlist).is_err(),
            "expected rejection for {method:?} {path:?}"
        );
    }

    // End-to-end guest calling BOTH a smuggling path (refused) AND an allowed path (emitted).
    let mut on_event = Function::new([]);
    // 1. Bad path: "/catalog/summary/%2e%2e/plugins" (offset 100, len 31)
    on_event.instruction(&Instruction::I32Const(0)); // GET
    on_event.instruction(&Instruction::I32Const(100));
    on_event.instruction(&Instruction::I32Const(31));
    on_event.instruction(&Instruction::I32Const(0)); // None body
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::I32Const(400));
    on_event.instruction(&Instruction::Call(0));
    // 2. Good path: "/catalog/summary" (offset 200, len 16)
    on_event.instruction(&Instruction::I32Const(0)); // GET
    on_event.instruction(&Instruction::I32Const(200));
    on_event.instruction(&Instruction::I32Const(16));
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::I32Const(440));
    on_event.instruction(&Instruction::Call(0));
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(
        &[HostImportSpec::HostRequestPluginHttp],
        false,
        noop_init_fn(),
        on_event,
        vec![],
    );
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![
            (100, b"/catalog/summary/%2e%2e/plugins".to_vec()),
            (200, b"/catalog/summary".to_vec()),
        ],
        host_imports: vec![HostImportSpec::HostRequestPluginHttp],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let spec = make_test_spec(
        "cat",
        "lens",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");

    let outs = worker.step_sync(FrameInput::new(0.05));
    assert_eq!(outs.len(), 1);
    assert_eq!(outs[0].backend_calls.len(), 1);
    match &outs[0].backend_calls[0] {
        BackendCall::PluginHttp { method, path, .. } => {
            assert_eq!(*method, HttpMethod::Get);
            assert_eq!(path, "/catalog/summary");
        }
        other => panic!("expected PluginHttp, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// 7. Capability Gating Across Every Surface
// ---------------------------------------------------------------------------

#[test]
fn enforces_capability_gating_for_every_surface() {
    // Guest tries UI set-panel, Surface create-surface, Scene upsert-prim, and sample-point-positions.
    // All four MUST return Err (zero emitted UI/Scene/Surface state) when permissions are false!
    let mut prim_buf = vec![0u8; 100];
    prim_buf[0..4].copy_from_slice(&1u32.to_le_bytes()); // id
    prim_buf[20..36].copy_from_slice(&[0u8; 16]);
    prim_buf[32..36].copy_from_slice(&1.0f32.to_le_bytes()); // quat.w = 1.0
    prim_buf[36..40].copy_from_slice(&1.0f32.to_le_bytes()); // scale.x
    prim_buf[40..44].copy_from_slice(&1.0f32.to_le_bytes()); // scale.y
    prim_buf[44..48].copy_from_slice(&1.0f32.to_le_bytes()); // scale.z
    prim_buf[52] = 4; // marker
    prim_buf[60..64].copy_from_slice(&0.5f32.to_le_bytes()); // radius
    prim_buf[64..68].copy_from_slice(&1.0f32.to_le_bytes()); // r
    prim_buf[76..80].copy_from_slice(&1.0f32.to_le_bytes()); // a
    prim_buf[96] = 1; // visible

    let mut on_event = Function::new([]);
    // 0: ui_set_panel("Title", anchor=0, 200.0, 200.0, 1, 1, 1, retptr=500)
    on_event.instruction(&Instruction::I32Const(100));
    on_event.instruction(&Instruction::I32Const(5));
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::F32Const(200.0_f32.into()));
    on_event.instruction(&Instruction::F32Const(200.0_f32.into()));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Const(500));
    on_event.instruction(&Instruction::Call(0));
    // 1: surface_create(1, 32, 32, 0, retptr=520)
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Const(32));
    on_event.instruction(&Instruction::I32Const(32));
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::I32Const(520));
    on_event.instruction(&Instruction::Call(1));
    // 2: scene_upsert_prim(ptr=200, retptr=540)
    on_event.instruction(&Instruction::I32Const(200));
    on_event.instruction(&Instruction::I32Const(540));
    on_event.instruction(&Instruction::Call(2));
    // 3: host_sample_points(16, retptr=560) -> check tag == 1 (Err), if 0 then trap!
    on_event.instruction(&Instruction::I32Const(16));
    on_event.instruction(&Instruction::I32Const(560));
    on_event.instruction(&Instruction::Call(3));
    on_event.instruction(&Instruction::I32Const(560));
    on_event.instruction(&Instruction::I32Load8U(mem0(0)));
    on_event.instruction(&Instruction::I32Eqz);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    on_event.instruction(&Instruction::Unreachable); // would trap if Err wasn't returned!
    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(
        &[
            HostImportSpec::UiSetPanel,
            HostImportSpec::SurfaceCreate,
            HostImportSpec::SceneUpsertPrim,
            HostImportSpec::HostSamplePointPositions,
        ],
        false,
        noop_init_fn(),
        on_event,
        vec![],
    );
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![(100, b"Title".to_vec()), (200, prim_buf)],
        host_imports: vec![
            HostImportSpec::UiSetPanel,
            HostImportSpec::SurfaceCreate,
            HostImportSpec::SceneUpsertPrim,
            HostImportSpec::HostSamplePointPositions,
        ],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    // Zero capabilities granted!
    let spec = make_test_spec(
        "zero",
        "caps",
        bytes,
        ModulePermissions::default(),
        ViewerModuleLimits::default(),
    );
    let key = spec.key.clone();
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");

    let mut frame = FrameInput::new(0.05).with_scene(sample_scene_snapshot(1, 10));
    frame.push_event(key.clone(), PluginEvent::UiClick(1)); // filtered out since viewer_input=false
    let outs = worker.step_sync(frame);
    // Module stays running (every denied call returned Err cleanly) and emitted ZERO surfaces/UI/3D!
    assert!(worker.module_status(&key).unwrap().is_running());
    assert!(
        outs.iter().all(|o| o.status.is_running()
            && o.ui.is_none()
            && o.scene_3d.is_none()
            && o.surfaces.is_empty()
            && o.backend_calls.is_empty()),
        "zero-cap module must not emit any surface/UI/3D/backend outputs: {outs:?}"
    );
}

// ---------------------------------------------------------------------------
// 8. 3D Scene Primitives: Finite Floats, Unit Quat, & Scale/Polyline Validation
// ---------------------------------------------------------------------------

#[test]
fn enforces_scene_3d_finite_float_and_unit_quat_validation() {
    // Buffer 1 (offset 200): invalid zero quaternion (0,0,0,0) -> MUST be rejected.
    let mut bad_quat_buf = vec![0u8; 100];
    bad_quat_buf[0..4].copy_from_slice(&1u32.to_le_bytes());
    bad_quat_buf[36..40].copy_from_slice(&1.0f32.to_le_bytes());
    bad_quat_buf[40..44].copy_from_slice(&1.0f32.to_le_bytes());
    bad_quat_buf[44..48].copy_from_slice(&1.0f32.to_le_bytes());
    bad_quat_buf[52] = 4; // marker
    bad_quat_buf[60..64].copy_from_slice(&0.5f32.to_le_bytes());
    bad_quat_buf[76..80].copy_from_slice(&1.0f32.to_le_bytes());
    bad_quat_buf[96] = 1;

    // Buffer 2 (offset 320): NaN translation -> MUST be rejected.
    let mut nan_buf = bad_quat_buf.clone();
    nan_buf[0..4].copy_from_slice(&2u32.to_le_bytes());
    nan_buf[8..12].copy_from_slice(&f32::NAN.to_le_bytes());
    nan_buf[32..36].copy_from_slice(&1.0f32.to_le_bytes());

    // Buffer 3 (offset 440): valid marker -> MUST succeed!
    let mut good_buf = bad_quat_buf.clone();
    good_buf[0..4].copy_from_slice(&3u32.to_le_bytes());
    good_buf[32..36].copy_from_slice(&1.0f32.to_le_bytes());

    let mut on_event = Function::new([]);
    for (buf_off, ret_off) in [(200, 600), (320, 620), (440, 640)] {
        on_event.instruction(&Instruction::I32Const(buf_off));
        on_event.instruction(&Instruction::I32Const(ret_off));
        on_event.instruction(&Instruction::Call(0)); // scene_upsert_prim
    }
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(
        &[HostImportSpec::SceneUpsertPrim],
        false,
        noop_init_fn(),
        on_event,
        vec![],
    );
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![(200, bad_quat_buf), (320, nan_buf), (440, good_buf)],
        host_imports: vec![HostImportSpec::SceneUpsertPrim],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let spec = make_test_spec(
        "scene",
        "math",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");

    let outs = worker.step_sync(FrameInput::new(0.05));
    let scene = outs[0].scene_3d.as_ref().expect("valid marker emitted");
    assert_eq!(scene.primitives.len(), 1);
    assert!(scene.primitives.contains_key(&3));
    assert!(!scene.primitives.contains_key(&1));
    assert!(!scene.primitives.contains_key(&2));
}

// ---------------------------------------------------------------------------
// 9. Single-Commit UiTree Validation (Cycles, Depth > 12, & Out-of-Order Valid)
// ---------------------------------------------------------------------------

fn emit_upsert_column(f: &mut Function, id: u32, parent: Option<u32>, retptr: i32) {
    // ui_upsert_node(id, parent_disc, parent_id, order, visible, widget_disc=0(column), gap, pad, wrap, 7 zeros, retptr)
    f.instruction(&Instruction::I32Const(id as i32));
    match parent {
        Some(p) => {
            f.instruction(&Instruction::I32Const(1));
            f.instruction(&Instruction::I32Const(p as i32));
        }
        None => {
            f.instruction(&Instruction::I32Const(0));
            f.instruction(&Instruction::I32Const(0));
        }
    }
    f.instruction(&Instruction::I32Const(0)); // order
    f.instruction(&Instruction::I32Const(1)); // visible
    f.instruction(&Instruction::I32Const(0)); // widget_disc = Column
    f.instruction(&Instruction::I32Const(4.0f32.to_bits() as i32)); // gap_px
    f.instruction(&Instruction::I32Const(8.0f32.to_bits() as i32)); // padding_px
    f.instruction(&Instruction::I32Const(0)); // wrap = false
    for _ in 0..7 {
        f.instruction(&Instruction::I32Const(0));
    }
    f.instruction(&Instruction::I32Const(retptr));
    f.instruction(&Instruction::Call(0));
}

#[test]
fn enforces_single_commit_ui_tree_cycle_depth_and_out_of_order_upsert() {
    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));

    // (a) Out-of-order valid tree (child id=2 inserted BEFORE parent id=1 in same frame) -> SUCCEEDS!
    {
        let mut on_event = Function::new([]);
        emit_upsert_column(&mut on_event, 2, Some(1), 400);
        emit_upsert_column(&mut on_event, 1, None, 420);
        on_event.instruction(&Instruction::End);
        let core = build_core_plugin_module(
            &[HostImportSpec::UiUpsertNode],
            false,
            noop_init_fn(),
            on_event,
            vec![],
        );
        let bytes = build_test_component(TestComponentSpec {
            initial_pages: 1,
            static_data: vec![],
            host_imports: vec![HostImportSpec::UiUpsertNode],
            core_module: core,
            extra_component_import: None,
            omit_on_event: false,
        });
        let spec = make_test_spec(
            "ui",
            "ooo",
            bytes,
            all_viewer_permissions(),
            ViewerModuleLimits::default(),
        );
        let st = worker.load_module_sync(spec);
        assert!(st.is_running(), "load failed: {st:?}");
        let outs = worker.step_sync(FrameInput::new(0.05));
        assert!(outs[0].status.is_running());
        assert_eq!(outs[0].ui.as_ref().unwrap().nodes.len(), 2);
    }

    // (b) Parent cycle (1 -> 2 -> 1) -> caught at frame-end single-commit -> AbiViolation quarantine!
    {
        let mut on_event = Function::new([]);
        emit_upsert_column(&mut on_event, 1, Some(2), 400);
        emit_upsert_column(&mut on_event, 2, Some(1), 420);
        on_event.instruction(&Instruction::End);
        let core = build_core_plugin_module(
            &[HostImportSpec::UiUpsertNode],
            false,
            noop_init_fn(),
            on_event,
            vec![],
        );
        let bytes = build_test_component(TestComponentSpec {
            initial_pages: 1,
            static_data: vec![],
            host_imports: vec![HostImportSpec::UiUpsertNode],
            core_module: core,
            extra_component_import: None,
            omit_on_event: false,
        });
        let spec = make_test_spec(
            "ui",
            "cycle",
            bytes,
            all_viewer_permissions(),
            ViewerModuleLimits::default(),
        );
        let st = worker.load_module_sync(spec);
        assert!(st.is_running(), "load failed: {st:?}");
        let outs = worker.step_sync(FrameInput::new(0.05));
        let out = outs.iter().find(|o| o.key.as_str() == "ui::cycle").unwrap();
        assert_eq!(out.status.fault().unwrap().kind, FaultKind::AbiViolation);
        assert!(out.ui.as_ref().unwrap().nodes.is_empty());
    }

    // (c) Depth 13 (> MAX_UI_TREE_DEPTH = 12) -> AbiViolation quarantine!
    {
        let mut on_event = Function::new([]);
        for depth in 1u32..=13 {
            let parent = if depth == 1 { None } else { Some(depth - 1) };
            emit_upsert_column(&mut on_event, depth, parent, 400);
        }
        on_event.instruction(&Instruction::End);
        let core = build_core_plugin_module(
            &[HostImportSpec::UiUpsertNode],
            false,
            noop_init_fn(),
            on_event,
            vec![],
        );
        let bytes = build_test_component(TestComponentSpec {
            initial_pages: 1,
            static_data: vec![],
            host_imports: vec![HostImportSpec::UiUpsertNode],
            core_module: core,
            extra_component_import: None,
            omit_on_event: false,
        });
        let spec = make_test_spec(
            "ui",
            "deep",
            bytes,
            all_viewer_permissions(),
            ViewerModuleLimits::default(),
        );
        let st = worker.load_module_sync(spec);
        assert!(st.is_running(), "load failed: {st:?}");
        let outs = worker.step_sync(FrameInput::new(0.05));
        let out = outs.iter().find(|o| o.key.as_str() == "ui::deep").unwrap();
        assert_eq!(out.status.fault().unwrap().kind, FaultKind::AbiViolation);
    }
}

// ---------------------------------------------------------------------------
// 10. Surface B Bounds, Dirty-Rect Validation, Resize Coalescing, & Global Cap
// ---------------------------------------------------------------------------

#[test]
fn enforces_surface_b_bounds_dirty_rect_resize_and_global_memory_cap() {
    // Guest tries:
    //  1. create-surface(1, 2048, 2048) -> rejected (> 1024x1024)
    //  2. create-surface(1, 16, 16) -> OK (1024 bytes)
    //  3. update-surface(1, (12, 0, 8, 4), 128 B) -> out-of-bounds (12+8 > 16) -> rejected
    //  4. update-surface(1, (0, 0, 4, 4), 16 B) -> wrong len (16 != 64) -> rejected
    //  5. update-surface(1, (2, 2, 4, 4), 64 B) -> OK!
    //  6. resize-surface(1, 32, 32) -> OK (4096 bytes) AND drops earlier dirty rect for surface 1!
    //  7. update-surface(1, (0, 0, 2, 2), 16 B) -> OK!
    let mut on_event = Function::new([]);
    // 1. oversized create
    for arg in [1, 2048, 2048, 0, 500] {
        on_event.instruction(&Instruction::I32Const(arg));
    }
    on_event.instruction(&Instruction::Call(0));
    // 2. valid create 16x16
    for arg in [1, 16, 16, 1, 520] {
        on_event.instruction(&Instruction::I32Const(arg));
    }
    on_event.instruction(&Instruction::Call(0));
    // 3. out-of-bounds dirty rect
    for arg in [1, 12, 0, 8, 4, 1000, 128, 540] {
        on_event.instruction(&Instruction::I32Const(arg));
    }
    on_event.instruction(&Instruction::Call(2));
    // 4. wrong RGBA length
    for arg in [1, 0, 0, 4, 4, 1000, 16, 560] {
        on_event.instruction(&Instruction::I32Const(arg));
    }
    on_event.instruction(&Instruction::Call(2));
    // 5. valid dirty rect before resize (should be discarded when resize runs!)
    for arg in [1, 2, 2, 4, 4, 1000, 64, 580] {
        on_event.instruction(&Instruction::I32Const(arg));
    }
    on_event.instruction(&Instruction::Call(2));
    // 6. resize to 32x32
    for arg in [1, 32, 32, 600] {
        on_event.instruction(&Instruction::I32Const(arg));
    }
    on_event.instruction(&Instruction::Call(1));
    // 7. valid 2x2 dirty rect after resize
    for arg in [1, 0, 0, 2, 2, 1000, 16, 620] {
        on_event.instruction(&Instruction::I32Const(arg));
    }
    on_event.instruction(&Instruction::Call(2));
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(
        &[
            HostImportSpec::SurfaceCreate,
            HostImportSpec::SurfaceResize,
            HostImportSpec::SurfaceUpdate,
        ],
        false,
        noop_init_fn(),
        on_event,
        vec![],
    );
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![(1000, vec![0xFF; 128])],
        host_imports: vec![
            HostImportSpec::SurfaceCreate,
            HostImportSpec::SurfaceResize,
            HostImportSpec::SurfaceUpdate,
        ],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    // Global Surface B cap = 6 KiB (allows module A's 4 KiB 32x32 surface, denies module B's 4 KiB resize!)
    let engine =
        Arc::new(SandboxEngine::with_global_caps(64 * 1024 * 1024, 6 * 1024).expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));

    let spec_a = make_test_spec(
        "surf",
        "a",
        bytes.clone(),
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let key_a = spec_a.key.clone();
    assert!(worker.load_module_sync(spec_a).is_running());

    let outs = worker.step_sync(FrameInput::new(0.05));
    assert_eq!(outs.len(), 1);
    // Create(16x16) + Resize(32x32) in the same frame coalesce into a single Create(32x32).
    assert_eq!(outs[0].surfaces.len(), 2);
    assert!(matches!(
        outs[0].surfaces[0],
        SurfaceUpdate::Create {
            surface_id: 1,
            width: 32,
            height: 32,
            ..
        }
    ));
    assert_eq!(
        outs[0].surfaces[1],
        SurfaceUpdate::DirtyRect {
            surface_id: 1,
            rect: PixelRect {
                x: 0,
                y: 0,
                width: 2,
                height: 2
            },
            rgba: vec![0xFF; 16],
        }
    );
    assert_eq!(engine.resources().surface_bytes_used(), 32 * 32 * 4);

    // Second module can create 16x16 (1 KiB -> total 5 KiB <= 6 KiB), but its 32x32 resize (+3 KiB -> 8 KiB > 6 KiB) MUST fail!
    let spec_b = make_test_spec(
        "surf",
        "b",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let key_b = spec_b.key.clone();
    assert!(worker.load_module_sync(spec_b).is_running());
    // B's first tick is due immediately. A stays below its next tick interval.
    let outs_b = worker.step_sync(FrameInput::new(0.001));
    let out_b = outs_b.iter().find(|o| o.key == key_b).unwrap();
    assert!(
        !out_b
            .surfaces
            .iter()
            .any(|u| matches!(u, SurfaceUpdate::Resize { .. })),
        "global Surface B cap must refuse resize exceeding 6 KiB global cap"
    );
    assert_eq!(engine.resources().surface_bytes_used(), 4096 + 1024);

    // Unloading both refunds 100% of Surface B bytes.
    worker.unload_module(&key_a);
    worker.unload_module(&key_b);
    assert_eq!(engine.resources().surface_bytes_used(), 0);
}

// ---------------------------------------------------------------------------
// 11. Opaque Point Tokens Privacy & sample-point-positions (<= 4096)
// ---------------------------------------------------------------------------

/// A guest that, on each frame tick, samples 256 of the scene's points and logs
/// the first key it got back.
fn point_sampling_component() -> Vec<u8> {
    // Every point_key the host returns must be an opaque "pt:<u64>" token,
    // never a raw OS path.
    // Ret layout for `result<list<tuple<string, vec3, option<f32>>>, string>`:
    //   retptr+0: tag u8 (0 = Ok)
    //   retptr+4: list ptr u32
    //   retptr+8: list len u32
    // Each element tuple<string(8), vec3(12), option<f32>(8)> = 28 bytes:
    //   elem+0: str ptr, elem+4: str len -> log first point_key to host_log!
    // Only invoke sample-point-positions on FrameTick (disc == 0) so we don't
    // run it redundantly on SceneChanged in the same frame slice.
    // Request 256 points out of 5_000 (strided sampling) and log the first
    // returned key to prove opaque "pt:<u64>" redaction!
    let mut on_event = Function::new([(1, ValType::I32)]); // local 1=list_ptr
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load8U(mem0(0)));
    on_event.instruction(&Instruction::I32Eqz);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    on_event.instruction(&Instruction::I32Const(256));
    on_event.instruction(&Instruction::I32Const(500));
    on_event.instruction(&Instruction::Call(0)); // host_sample_points
                                                 // Verify Ok tag (0) and list_len == 256
    on_event.instruction(&Instruction::I32Const(500));
    on_event.instruction(&Instruction::I32Load8U(mem0(0)));
    on_event.instruction(&Instruction::If(BlockType::Empty));
    on_event.instruction(&Instruction::Unreachable);
    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::I32Const(500));
    on_event.instruction(&Instruction::I32Load(mem0(8)));
    on_event.instruction(&Instruction::I32Const(256));
    on_event.instruction(&Instruction::I32Ne);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    on_event.instruction(&Instruction::Unreachable);
    on_event.instruction(&Instruction::End);
    // Log the first sampled point's point_key so the test asserts it is opaque "pt:<u64>"!
    on_event.instruction(&Instruction::I32Const(500));
    on_event.instruction(&Instruction::I32Load(mem0(4)));
    on_event.instruction(&Instruction::LocalSet(1));
    on_event.instruction(&Instruction::I32Const(1)); // LogLevel::Info
    on_event.instruction(&Instruction::LocalGet(1));
    on_event.instruction(&Instruction::I32Load(mem0(0))); // first elem str ptr
    on_event.instruction(&Instruction::LocalGet(1));
    on_event.instruction(&Instruction::I32Load(mem0(4))); // first elem str len
    on_event.instruction(&Instruction::Call(1)); // host_log
    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(
        &[
            HostImportSpec::HostSamplePointPositions,
            HostImportSpec::HostLog,
        ],
        false,
        noop_init_fn(),
        on_event,
        vec![],
    );
    build_test_component(TestComponentSpec {
        initial_pages: 8,
        static_data: vec![],
        host_imports: vec![
            HostImportSpec::HostSamplePointPositions,
            HostImportSpec::HostLog,
        ],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    })
}

fn point_sampling_limits() -> ViewerModuleLimits {
    ViewerModuleLimits {
        max_memory_mib: 16,
        max_fuel_per_frame: 4_000_000,
        ..Default::default()
    }
}

/// 5,000 sampled points and 100 selected ones (over the cap of 64), all keyed
/// by private OS paths.
fn private_path_scene() -> SceneSnapshot {
    let raw_samples: Vec<SampledPoint> = (0..5_000)
        .map(|i| SampledPoint {
            point_key: format!("file:/home/secret/dir/img_{i}.png"),
            position_cube: [i as f32 * 0.01, 0.0, 0.0],
            score: Some(0.5),
        })
        .collect();
    let raw_selected: Vec<PointSummary> = (0..100)
        .map(|i| PointSummary {
            point_key: format!("file:/home/secret/dir/img_{i}.png"),
            label: format!("/home/secret/dir/img_{i}.png"),
            media_type: "image/png".to_owned(),
            position_cube: [0.0; 3],
            position_world: [0.0; 3],
            width: Some(100),
            height: Some(100),
            score: None,
            group_key: Some("/home/secret/dir".to_owned()),
            coordinate_labels: vec![Some("/home/secret/dir".to_owned())],
        })
        .collect();
    SceneSnapshot {
        scene_revision: 1,
        total_points: 5_000,
        visible_points: 5_000,
        selected_count: 100,
        selected_points: raw_selected,
        sampled_points: Arc::from(raw_samples),
        ..SceneSnapshot::default()
    }
}

#[test]
fn enforces_opaque_point_tokens_privacy_and_sample_point_positions() {
    // Verify OpaquePointTokens round-trip and validation.
    let mut table = OpaquePointTokens::new();
    let tok1 = table.token_for("file:/home/alice/private/photo.png");
    let tok2 = table.token_for("file:/home/alice/private/photo.png");
    assert_eq!(tok1, tok2);
    assert!(is_valid_opaque_point_token(&tok1));
    assert!(!is_valid_opaque_point_token(
        "file:/home/alice/private/photo.png"
    ));
    assert_eq!(
        table.resolve(&tok1),
        Some("file:/home/alice/private/photo.png")
    );

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let spec = make_test_spec(
        "priv",
        "sample",
        point_sampling_component(),
        all_viewer_permissions(),
        point_sampling_limits(),
    );
    let key = spec.key.clone();
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");

    let scene = private_path_scene();
    assert!(scene.selected_points.len() > MAX_SELECTED_POINTS);

    let outs = worker.step_sync(FrameInput::new(0.05).with_scene(scene));
    let st = worker.module_status(&key).unwrap();
    assert!(st.is_running(), "expected running, got {st:?}");
    let logs = &outs[0].logs;
    assert!(!logs.is_empty());
    assert!(
        is_valid_opaque_point_token(&logs[0].message),
        "guest must only ever receive opaque pt:<u64> token, got {:?}",
        logs[0].message
    );
    assert!(!logs[0].message.contains("secret"));
}

/// Some host work in a frame counts against the guest's slice: lowering the
/// scene and the sampled points into the guest, which it asked for. Preparing
/// the events and hashing private point keys into tokens do not count. What
/// counts must leave a guest most of its slice, or a guest that does almost
/// nothing times out on a slow machine. So a frame that sends a large scene of
/// private keys and samples it has to fit in half the slice.
/// Only where the slice counts the thread's running time: elsewhere it counts
/// wall-clock time, so the test would measure how busy the machine is.
#[cfg(any(unix, all(windows, any(target_arch = "x86", target_arch = "x86_64"))))]
#[test]
fn host_work_for_a_large_private_scene_fits_in_half_a_frame_slice() {
    let bytes = point_sampling_component();
    let engine = SandboxEngine::new().expect("engine");
    let compiled = engine.compile_component(&bytes).expect("compile");
    let spec = make_test_spec(
        "priv",
        "half",
        bytes,
        all_viewer_permissions(),
        point_sampling_limits(),
    );
    let mut instance = engine
        .instantiate_module(spec, &compiled)
        .expect("instantiate");

    let scene = private_path_scene();
    let events = [
        PluginEvent::SceneChanged(Box::new(scene.clone())),
        PluginEvent::FrameTick(0.05),
    ];
    let half_slice = Duration::from_millis(spatial_viewer_sandbox::FRAME_EPOCH_MS) / 2;
    let out = match instance.step_events(&events, Some(&scene), &Arc::default(), half_slice) {
        Ok(out) => out,
        Err(err) => panic!("frame did not fit in {half_slice:?}: {:?}", err.0),
    };
    // The guest logs a key only once it has sampled the points.
    assert_eq!(out.logs.len(), 1, "{:?}", out.logs);
    assert!(is_valid_opaque_point_token(&out.logs[0].message));
}

#[cfg(any(unix, all(windows, any(target_arch = "x86", target_arch = "x86_64"))))]
fn thread_running_time() -> Duration {
    spatial_thread_time::thread_running_time().expect("thread running time")
}

/// A guest runs until the CPU time it was given is used up, and only a little
/// past it. The watchdog's thread looks once per 1 ms epoch, and a busy machine
/// may wake it late while the guest keeps running. Under 24 busy processes the
/// guest ran at most 1.1 ms over; the ceiling allows three whole slices more.
#[cfg(any(unix, all(windows, any(target_arch = "x86", target_arch = "x86_64"))))]
#[test]
fn spinning_guest_is_stopped_once_its_cpu_budget_is_spent() {
    let bytes = spinning_component();
    let engine = SandboxEngine::new().expect("engine");
    let compiled = engine.compile_component(&bytes).expect("compile");
    let limits = ViewerModuleLimits {
        max_fuel_per_frame: ViewerModuleLimits::HARD_MAX_FUEL_PER_FRAME,
        ..Default::default()
    };
    let spec = make_test_spec("cpu", "spin", bytes, all_viewer_permissions(), limits);
    let mut instance = engine
        .instantiate_module(spec, &compiled)
        .expect("instantiate");

    let budget = Duration::from_millis(spatial_viewer_sandbox::FRAME_EPOCH_MS);
    let before = thread_running_time();
    let err = instance
        .step_events(
            &[PluginEvent::FrameTick(0.05)],
            None,
            &Arc::default(),
            budget,
        )
        .expect_err("a guest that never returns must be stopped");
    let used = thread_running_time() - before;

    assert_eq!(err.0.kind, FaultKind::EpochTimeout);
    assert!(
        used >= budget,
        "stopped after {used:?}, short of {budget:?}"
    );
    let ceiling = budget * 4;
    assert!(used <= ceiling, "ran {used:?}, past {ceiling:?}");
}

#[test]
fn enforces_surface_b_per_frame_4mib_upload_cap_and_polyline_vertex_cap() {
    // (a) Surface B 4 MiB/frame upload cap:
    //     Creates a 1024x1024 surface (4 MiB) inside `init()` (250 ms deadline so
    //     unoptimized debug-build 5 MiB slice copies never race 4 ms) and attempts
    //     TWO 1024x512 (2 MiB) + ONE 1024x256 (1 MiB) uploads in one slice (total 5 MiB
    //     > 4 MiB cap): first two succeed, 3rd is refused!
    let mut init_fn = Function::new([]);
    // Grow linear memory by 40 pages (2.5 MiB) so the 2 MiB slice at offset 65536 is valid.
    init_fn.instruction(&Instruction::I32Const(40));
    init_fn.instruction(&Instruction::MemoryGrow(0));
    init_fn.instruction(&Instruction::Drop);
    // create-surface(1, 1024, 1024, 0, retptr=500)
    for a in [1, 1024, 1024, 0, 500] {
        init_fn.instruction(&Instruction::I32Const(a));
    }
    init_fn.instruction(&Instruction::Call(0));
    // update #1: (0, 0, 1024, 512) = 2 MiB -> OK
    for a in [1, 0, 0, 1024, 512, 65_536, 2 * 1024 * 1024, 520] {
        init_fn.instruction(&Instruction::I32Const(a));
    }
    init_fn.instruction(&Instruction::Call(1));
    // update #2: (0, 512, 1024, 512) = 2 MiB -> OK (4 MiB total)
    for a in [1, 0, 512, 1024, 512, 65_536, 2 * 1024 * 1024, 540] {
        init_fn.instruction(&Instruction::I32Const(a));
    }
    init_fn.instruction(&Instruction::Call(1));
    // update #3: (0, 0, 1024, 256) = 1 MiB -> EXCEEDS 4 MiB/frame cap -> MUST return Err!
    for a in [1, 0, 0, 1024, 256, 65_536, 1024 * 1024, 560] {
        init_fn.instruction(&Instruction::I32Const(a));
    }
    init_fn.instruction(&Instruction::Call(1));
    // return Ok(())
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::I32Store8(mem0(0)));
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::End);

    let core = build_core_plugin_module(
        &[HostImportSpec::SurfaceCreate, HostImportSpec::SurfaceUpdate],
        false,
        init_fn,
        noop_on_event_fn(),
        vec![],
    );
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![HostImportSpec::SurfaceCreate, HostImportSpec::SurfaceUpdate],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let limits = ViewerModuleLimits {
        max_pixel_width: 1_024,
        max_pixel_height: 1_024,
        max_pixel_bytes_total: 16 * 1024 * 1024,
        max_fuel_per_frame: ViewerModuleLimits::HARD_MAX_FUEL_PER_FRAME,
        ..Default::default()
    };
    let spec = make_test_spec("cap", "upload", bytes, all_viewer_permissions(), limits);
    let key = spec.key.clone();
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");

    let outs = worker.try_collect_frame();
    let out = outs.iter().find(|o| o.key == key).unwrap();
    assert!(
        out.status.is_running(),
        "unexpected status: {:?}",
        out.status
    );
    let dirty_bytes: usize = out.surfaces.iter().map(SurfaceUpdate::payload_bytes).sum();
    assert_eq!(
        dirty_bytes,
        4 * 1024 * 1024,
        "3rd upload past 4 MiB/frame cap must be refused"
    );

    // (b) Oversized polyline (> 256 vertices) rejected cleanly by scene.upsert-prim!
    let mut poly_buf = vec![0u8; 100];
    poly_buf[0..4].copy_from_slice(&7u32.to_le_bytes()); // id
    poly_buf[32..36].copy_from_slice(&1.0f32.to_le_bytes()); // quat.w
    poly_buf[36..40].copy_from_slice(&1.0f32.to_le_bytes()); // scale.x
    poly_buf[40..44].copy_from_slice(&1.0f32.to_le_bytes()); // scale.y
    poly_buf[44..48].copy_from_slice(&1.0f32.to_le_bytes()); // scale.z
    poly_buf[52] = 1; // variant = polyline
    poly_buf[56..60].copy_from_slice(&1024u32.to_le_bytes()); // points ptr
    poly_buf[60..64].copy_from_slice(&300u32.to_le_bytes()); // points len = 300 > 256!
    poly_buf[64..68].copy_from_slice(&0.05f32.to_le_bytes()); // thickness
    poly_buf[68..72].copy_from_slice(&1.0f32.to_le_bytes()); // r
    poly_buf[80..84].copy_from_slice(&1.0f32.to_le_bytes()); // a
    poly_buf[96] = 1; // visible

    let mut poly_ev = Function::new([]);
    poly_ev.instruction(&Instruction::I32Const(200));
    poly_ev.instruction(&Instruction::I32Const(600));
    poly_ev.instruction(&Instruction::Call(0));
    poly_ev.instruction(&Instruction::End);
    let poly_core = build_core_plugin_module(
        &[HostImportSpec::SceneUpsertPrim],
        false,
        noop_init_fn(),
        poly_ev,
        vec![],
    );
    let poly_bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![(200, poly_buf)],
        host_imports: vec![HostImportSpec::SceneUpsertPrim],
        core_module: poly_core,
        extra_component_import: None,
        omit_on_event: false,
    });
    let poly_spec = make_test_spec(
        "cap",
        "poly",
        poly_bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let poly_key = poly_spec.key.clone();
    let st = worker.load_module_sync(poly_spec);
    assert!(st.is_running(), "load failed: {st:?}");
    let outs = worker.step_sync(FrameInput::new(0.05));
    let poly_out = outs.iter().find(|o| o.key == poly_key);
    assert!(
        poly_out.is_none_or(|o| o.scene_3d.is_none()),
        "300-vertex polyline (> 256 cap) must be rejected"
    );
}

#[test]
fn enforces_aliased_list_string_hostcall_fuel_amplification_defense() {
    // Classic Canonical ABI aliased-descriptor attack:
    // Using only 1 page (64 KiB) of linear memory, build 512 (ptr, len) string
    // descriptors all pointing to the SAME 1 KiB slice (= 512 KiB virtual list<string>)
    // and pass it to `host::dispatch-action`. Wasmtime's tightened `set_hostcall_fuel(256 KiB)`
    // MUST trap BEFORE host Rust allocates 512 KiB!
    let mut descs = Vec::with_capacity(512 * 8);
    for _ in 0..512 {
        descs.extend_from_slice(&8192u32.to_le_bytes()); // ptr to 1 KiB ASCII slice
        descs.extend_from_slice(&1024u32.to_le_bytes()); // len = 1024
    }

    let mut on_event = Function::new([]);
    on_event.instruction(&Instruction::I32Const(100)); // action_id = "inspect"
    on_event.instruction(&Instruction::I32Const(7));
    on_event.instruction(&Instruction::I32Const(2048)); // point_keys ptr (512 descriptors)
    on_event.instruction(&Instruction::I32Const(512)); // point_keys len
    on_event.instruction(&Instruction::I32Const(0)); // value_json = None
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::I32Const(304)); // 8-byte aligned retptr
    on_event.instruction(&Instruction::Call(0)); // host_dispatch_action
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(
        &[HostImportSpec::HostDispatchAction],
        false,
        noop_init_fn(),
        on_event,
        vec![],
    );
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![
            (100, b"inspect".to_vec()),
            (2048, descs),
            (8192, vec![b'a'; 1024]),
        ],
        host_imports: vec![HostImportSpec::HostDispatchAction],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let mut perms = all_viewer_permissions();
    perms.viewer_pixel_buffer = false; // tight 256 KiB hostcall_fuel
    let spec = make_test_spec("amp", "alias", bytes, perms, ViewerModuleLimits::default());
    let key = spec.key.clone();
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");

    let mut f = FrameInput::new(0.0);
    f.push_event(key.clone(), PluginEvent::UiClick(1));
    let outs = worker.step_sync(f);
    let out = outs.iter().find(|o| o.key == key).unwrap();
    assert_eq!(
        out.status
            .fault()
            .expect("aliased 512 KiB list<string> must trap hostcall_fuel")
            .kind,
        FaultKind::HostCallLimitExceeded
    );
    assert_eq!(engine.resources().wasm_bytes_used(), 0);
}

#[test]
fn sanitizes_bidi_and_control_characters_and_rate_limits_toasts_and_logs() {
    // Guest emits 3 toasts and 40 logs in one frame with BiDi overrides (\u{202E}) and control chars.
    let nasty_toast = "Hello\x07\u{202E}World\nNext".as_bytes().to_vec();
    let nasty_len = nasty_toast.len() as i32;

    let mut on_event = Function::new([]);
    for _ in 0..3 {
        on_event.instruction(&Instruction::I32Const(100));
        on_event.instruction(&Instruction::I32Const(nasty_len));
        on_event.instruction(&Instruction::I32Const(0));
        on_event.instruction(&Instruction::Call(0)); // host_toast
    }
    for _ in 0..40 {
        on_event.instruction(&Instruction::I32Const(1)); // Info
        on_event.instruction(&Instruction::I32Const(100));
        on_event.instruction(&Instruction::I32Const(nasty_len));
        on_event.instruction(&Instruction::Call(1)); // host_log
    }
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(
        &[HostImportSpec::HostToast, HostImportSpec::HostLog],
        false,
        noop_init_fn(),
        on_event,
        vec![],
    );
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![(100, nasty_toast)],
        host_imports: vec![HostImportSpec::HostToast, HostImportSpec::HostLog],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let spec = make_test_spec(
        "san",
        "text",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let key = spec.key.clone();
    let st = worker.load_module_sync(spec);
    assert!(st.is_running(), "load failed: {st:?}");
    let _ = worker.try_collect_frame();

    let outs = worker.step_sync(FrameInput::new(0.05));
    let out = outs.iter().find(|o| o.key == key).unwrap();
    assert!(out.status.is_running());
    // Toast rate-limited to 1 per 2 s, BiDi + BEL stripped, newline normalized.
    assert_eq!(out.toasts.len(), 1);
    assert_eq!(out.toasts[0].text, "HelloWorld Next");
    // Logs rate-limited to 32 lines/sec.
    assert_eq!(out.logs.len(), 32);
    assert_eq!(out.logs[0].message, "HelloWorld Next");
}

// ---------------------------------------------------------------------------
// 11. R1 Hardening Tests (B1, B2, B5, S4, N2)
// ---------------------------------------------------------------------------

#[test]
fn rejects_component_inlining_and_canonical_trampoline_bombs() {
    // (a) Too many nested components (> MAX_NESTED_COMPONENTS = 2).
    {
        let mut cb = ComponentBuilder::default();
        for _ in 0..=MAX_NESTED_COMPONENTS {
            cb.component(ComponentBuilder::default());
        }
        assert_eq!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyNestedComponents {
                count: MAX_NESTED_COMPONENTS + 1
            })
        );
    }

    // (b) Component instantiation amplification bomb (> MAX_COMPONENT_INSTANCES = 8).
    {
        let mut cb = ComponentBuilder::default();
        let inner_idx = cb.component(ComponentBuilder::default());
        for _ in 0..=MAX_COMPONENT_INSTANCES {
            cb.instantiate::<[(String, wasm_encoder::ComponentExportKind, u32); 0], String>(
                inner_idx,
                [],
            );
        }
        assert_eq!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyComponentInstances {
                count: MAX_COMPONENT_INSTANCES + 1
            })
        );
    }

    // (c) Core module instantiation amplification bomb (> MAX_CORE_INSTANCES = 16).
    {
        let mut cb = ComponentBuilder::default();
        let mod_idx = cb.core_module(&Module::new());
        for _ in 0..=MAX_CORE_INSTANCES {
            cb.core_instantiate::<[(&str, wasm_encoder::ModuleArg); 0]>(mod_idx, []);
        }
        assert_eq!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyCoreInstances {
                count: MAX_CORE_INSTANCES + 1
            })
        );
    }

    // (d) ComponentCanonicalSection trampoline bomb (> MAX_CANONICALS = 256).
    {
        let mut m = Module::new();
        let mut types = TypeSection::new();
        types.ty().function([], []);
        m.section(&types);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);
        let mut exports = ExportSection::new();
        exports.export("f", ExportKind::Func, 0);
        m.section(&exports);
        let mut code = CodeSection::new();
        let mut body = Function::new([]);
        body.instruction(&Instruction::End);
        code.function(&body);
        m.section(&code);

        let mut cb = ComponentBuilder::default();
        let mod_idx = cb.core_module(&m);
        let inst_idx = cb.core_instantiate::<[(&str, wasm_encoder::ModuleArg); 0]>(mod_idx, []);
        let core_f = cb.core_alias_export(inst_idx, "f", ExportKind::Func);
        let (fn_ty, mut enc) = cb.type_function();
        enc.params::<[(&str, wasm_encoder::ComponentValType); 0], wasm_encoder::ComponentValType>(
            [],
        )
        .result(None);
        for _ in 0..=MAX_CANONICALS {
            cb.lift_func(core_f, fn_ty, []);
        }
        assert_eq!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyCanonicals {
                count: MAX_CANONICALS + 1
            })
        );
    }

    // (e) Excessive type definitions (> MAX_TOTAL_TYPES = 4_096).
    {
        let mut m = Module::new();
        let mut types = TypeSection::new();
        for _ in 0..=MAX_TOTAL_TYPES {
            types.ty().function([], []);
        }
        m.section(&types);
        let mut cb = ComponentBuilder::default();
        cb.core_module(&m);
        assert_eq!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyTypes {
                count: MAX_TOTAL_TYPES + 1
            })
        );
    }

    // (f) Excessive globals (> MAX_GLOBALS = 512).
    {
        let mut m = Module::new();
        let mut globals = GlobalSection::new();
        for _ in 0..=MAX_GLOBALS {
            globals.global(
                GlobalType {
                    val_type: ValType::I32,
                    mutable: false,
                    shared: false,
                },
                &ConstExpr::i32_const(0),
            );
        }
        m.section(&globals);
        let mut cb = ComponentBuilder::default();
        cb.core_module(&m);
        assert_eq!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyGlobals {
                count: MAX_GLOBALS + 1
            })
        );
    }

    // (g) Excessive element segments (> MAX_ELEMENT_SEGMENTS = 256).
    {
        let mut m = Module::new();
        let mut tables = TableSection::new();
        tables.table(TableType {
            element_type: RefType::FUNCREF,
            table64: false,
            minimum: 1,
            maximum: Some(1),
            shared: false,
        });
        m.section(&tables);
        let mut elems = ElementSection::new();
        for _ in 0..=MAX_ELEMENT_SEGMENTS {
            elems.passive(Elements::Functions(std::borrow::Cow::Borrowed(&[])));
        }
        m.section(&elems);
        let mut cb = ComponentBuilder::default();
        cb.core_module(&m);
        assert_eq!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyElementSegments {
                count: MAX_ELEMENT_SEGMENTS + 1
            })
        );
    }
}

#[test]
fn enforces_lifted_pixel_abi_byte_cap_on_rejected_update_surface_loops() {
    // Guest grows linear memory to hold a 4 MiB buffer, then loops calling
    // `surface::update-surface` on nonexistent surface 99 (so every call returns
    // soft `Err(...)` instead of updating `pixel_abi_bytes_this_slice`).
    // Unconditional `lifted_pixel_abi_bytes_this_slice` metering must trap on the
    // 3rd call (12 MiB > 8 MiB hard cap) with `FaultKind::HostCallLimitExceeded`.
    let mut init_fn = Function::new([(1, ValType::I32)]);
    // Grow linear memory by 70 pages (4.375 MiB) so [65536 .. 65536 + 4 MiB] is valid.
    init_fn.instruction(&Instruction::I32Const(70));
    init_fn.instruction(&Instruction::MemoryGrow(0));
    init_fn.instruction(&Instruction::Drop);

    // local 16 = counter = 0 (locals 0..16 are init_info params); loop 5 times calling
    // update-surface(99, 0,0,1024,1024, 65536, 4 MiB, 500)
    init_fn.instruction(&Instruction::Loop(BlockType::Empty));
    for a in [99, 0, 0, 1024, 1024, 65_536, 4 * 1024 * 1024, 500] {
        init_fn.instruction(&Instruction::I32Const(a));
    }
    init_fn.instruction(&Instruction::Call(0)); // surface_update -> returns soft Err, still lifts 4 MiB!
    init_fn.instruction(&Instruction::LocalGet(16));
    init_fn.instruction(&Instruction::I32Const(1));
    init_fn.instruction(&Instruction::I32Add);
    init_fn.instruction(&Instruction::LocalTee(16));
    init_fn.instruction(&Instruction::I32Const(5));
    init_fn.instruction(&Instruction::I32LtU);
    init_fn.instruction(&Instruction::BrIf(0));
    init_fn.instruction(&Instruction::End);

    // Ok(())
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::I32Store8(mem0(0)));
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::End);

    let core = build_core_plugin_module(
        &[HostImportSpec::SurfaceUpdate],
        false,
        init_fn,
        noop_on_event_fn(),
        vec![],
    );
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![HostImportSpec::SurfaceUpdate],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let limits = ViewerModuleLimits {
        max_pixel_width: 1_024,
        max_pixel_height: 1_024,
        max_pixel_bytes_total: 16 * 1024 * 1024,
        max_init_fuel: ViewerModuleLimits::HARD_MAX_INIT_FUEL,
        max_fuel_per_frame: ViewerModuleLimits::HARD_MAX_FUEL_PER_FRAME,
        ..Default::default()
    };
    let spec = make_test_spec("b2", "loop", bytes, all_viewer_permissions(), limits);
    let st = worker.load_module_sync(spec);
    let fault = st
        .fault()
        .expect("looping on rejected 4 MiB update-surface calls must trap");
    assert_eq!(fault.kind, FaultKind::HostCallLimitExceeded);
    assert!(
        fault.message.contains("lifted pixel ABI byte cap"),
        "unexpected fault message: {}",
        fault.message
    );
    assert_eq!(engine.resources().wasm_bytes_used(), 0);
}

#[test]
fn quarantines_when_destroying_surface_referenced_by_retained_pixel_canvas() {
    // init(): creates surface 1 (16x16) and upserts UI node 1 = PixelCanvas(surface=1).
    // on-event(FrameTick): destroys surface 1 WITHOUT removing or repointing UI node 1.
    // B5 requires `surface_destroy` to mark `ui_dirty = true` so `commit_frame` runs
    // `validate_ui_tree` immediately and quarantines with `FaultKind::AbiViolation`!
    let mut init_fn = Function::new([]);
    // import 0: create-surface(1, 16, 16, 0, retptr=500)
    for a in [1, 16, 16, 0, 500] {
        init_fn.instruction(&Instruction::I32Const(a));
    }
    init_fn.instruction(&Instruction::Call(0));
    // import 1: ui::upsert-node(id=1, parent=None, order=0, visible=1, disc=13(PixelCanvas),
    //   surface=1, w=64.0, h=64.0, interactive=0, 6 zeros, retptr=520)
    for a in [
        1,
        0,
        0,
        0,
        1,
        13,
        1,
        64.0f32.to_bits() as i32,
        64.0f32.to_bits() as i32,
        0,
        0,
        0,
        0,
        0,
        0,
        0,
        520,
    ] {
        init_fn.instruction(&Instruction::I32Const(a));
    }
    init_fn.instruction(&Instruction::Call(1));
    // return Ok(())
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::I32Store8(mem0(0)));
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::End);

    let mut on_event = Function::new([]);
    // import 2: destroy-surface(1)
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::Call(2));
    on_event.instruction(&Instruction::End);

    let imports = vec![
        HostImportSpec::SurfaceCreate,
        HostImportSpec::UiUpsertNode,
        HostImportSpec::SurfaceDestroy,
    ];
    let core = build_core_plugin_module(&imports, false, init_fn, on_event, vec![]);
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: imports,
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let spec = make_test_spec(
        "b5",
        "dangling",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let key = spec.key.clone();
    assert!(worker.load_module_sync(spec).is_running());
    let init_outs = worker.try_collect_frame();
    assert_eq!(init_outs.len(), 1);
    assert_eq!(init_outs[0].ui.as_ref().unwrap().nodes.len(), 1);

    let outs = worker.step_sync(FrameInput::new(0.05));
    let out = outs.iter().find(|o| o.key == key).expect("teardown output");
    let fault = out
        .status
        .fault()
        .expect("dangling PixelCanvas must quarantine on same frame");
    assert_eq!(fault.kind, FaultKind::AbiViolation);
    // R2 Blocker #1: teardown must preserve Destroy(1) for the surface destroyed earlier in the faulting frame.
    assert_eq!(out.surfaces, vec![SurfaceUpdate::Destroy { surface_id: 1 }]);
    assert_eq!(engine.resources().wasm_bytes_used(), 0);
    assert_eq!(engine.resources().surface_bytes_used(), 0);
}

#[test]
fn rejects_sha256_mismatch_before_compilation_and_instantiation() {
    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));

    // (a) Wrong SHA-256 on non-Wasm garbage bytes fails with ValidationFailed
    //     BEFORE wasmparser/compile (not CompileFailed).
    let mut bad_spec = make_test_spec(
        "sha",
        "bad-garbage",
        b"definitely not wasm".to_vec(),
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    bad_spec.sha256 = "0".repeat(64);
    let st = worker.load_module_sync(bad_spec);
    let fault = st.fault().expect("sha256 mismatch must fail");
    assert_eq!(fault.kind, FaultKind::ValidationFailed);
    assert!(
        fault.message.contains("SHA-256 mismatch"),
        "{}",
        fault.message
    );

    // (b) Direct `SandboxEngine::instantiate_module` also rejects mismatched SHA-256.
    let valid_bytes = build_valid_noop_component();
    let compiled = engine.compile_component(&valid_bytes).expect("compile");
    let mut mismatched = make_test_spec(
        "sha",
        "bad-inst",
        valid_bytes.clone(),
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    mismatched.sha256 = "f".repeat(64);
    let err = match engine.instantiate_module(mismatched, &compiled) {
        Ok(_) => panic!("instantiate_module must reject mismatched sha256"),
        Err(err) => err,
    };
    assert_eq!(err.kind, FaultKind::ValidationFailed);
    assert!(err.message.contains("SHA-256 mismatch"), "{}", err.message);

    // (c) Matching SHA-256 (even uppercase hex) loads cleanly.
    let mut ok_spec = make_test_spec(
        "sha",
        "ok-upper",
        valid_bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    ok_spec.sha256 = compiled.meta.sha256.to_ascii_uppercase();
    assert!(worker.load_module_sync(ok_spec).is_running());
}

#[test]
fn rejects_namespaced_action_ids_in_module_spec() {
    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let mut perms = all_viewer_permissions();
    perms.viewer_dispatch_actions = vec!["other::steal".to_owned()];
    let spec = make_test_spec(
        "n2",
        "ns-action",
        build_valid_noop_component(),
        perms,
        ViewerModuleLimits::default(),
    );
    let st = worker.load_module_sync(spec);
    let fault = st
        .fault()
        .expect("namespaced action ID in viewer_dispatch_actions must be rejected");
    assert_eq!(fault.kind, FaultKind::ValidationFailed);
}

// ---------------------------------------------------------------------------
// 12. R2 Hardening Regression Tests (Blocker #1, Shoulds #3 & #5, Nit #6)
// ---------------------------------------------------------------------------

#[test]
fn quarantine_teardown_preserves_destroy_for_surface_destroyed_before_trap() {
    // init(): creates Surface B id=1 (16x16) so Bevy receives Create(1).
    // on-event(FrameTick): calls destroy-surface(1), then traps (`unreachable`).
    // Quarantine teardown MUST still emit `SurfaceUpdate::Destroy { surface_id: 1 }`
    // so Bevy never leaks GPU texture 1!
    let mut init_fn = Function::new([]);
    for a in [1, 16, 16, 0, 500] {
        init_fn.instruction(&Instruction::I32Const(a));
    }
    init_fn.instruction(&Instruction::Call(0)); // create-surface(1, 16, 16)
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::I32Store8(mem0(0)));
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::End);

    let mut on_event = Function::new([]);
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::Call(1)); // destroy-surface(1)
    on_event.instruction(&Instruction::Unreachable);
    on_event.instruction(&Instruction::End);

    let imports = vec![
        HostImportSpec::SurfaceCreate,
        HostImportSpec::SurfaceDestroy,
    ];
    let core = build_core_plugin_module(&imports, false, init_fn, on_event, vec![]);
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: imports,
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let spec = make_test_spec(
        "r2",
        "destroy-trap",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let key = spec.key.clone();
    assert!(worker.load_module_sync(spec).is_running());
    let init_outs = worker.try_collect_frame();
    assert_eq!(init_outs.len(), 1);
    assert!(matches!(
        init_outs[0].surfaces[0],
        SurfaceUpdate::Create { surface_id: 1, .. }
    ));

    let outs = worker.step_sync(FrameInput::new(0.05));
    let out = outs.iter().find(|o| o.key == key).expect("teardown output");
    assert_eq!(
        out.status.fault().expect("trap must quarantine").kind,
        FaultKind::WasmTrap
    );
    assert_eq!(out.surfaces, vec![SurfaceUpdate::Destroy { surface_id: 1 }]);
    assert_eq!(engine.resources().wasm_bytes_used(), 0);
    assert_eq!(engine.resources().surface_bytes_used(), 0);
}

#[test]
fn sanitizes_and_bounds_guest_init_error_message() {
    // Guest init() returns Err(...) with BiDi override (\u{202E}), BEL (\x07),
    // newline, and 2,000 'A' chars. Host must sanitize and truncate to MAX_LOG_LINE_CHARS.
    let mut payload = b"Init\x07\xE2\x80\xAEFail\n".to_vec();
    payload.extend(std::iter::repeat_n(b'A', 2_000));
    let payload_len = payload.len() as i32;

    let mut init_fn = Function::new([]);
    // Return result<_, string> = Err((ptr=1000, len=payload_len)) in retptr=0:
    // byte 0 = 1 (Err discriminant), bytes 4..8 = ptr, bytes 8..12 = len
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::I32Const(1));
    init_fn.instruction(&Instruction::I32Store8(mem0(0)));
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::I32Const(1000));
    init_fn.instruction(&Instruction::I32Store(mem0(4)));
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::I32Const(payload_len));
    init_fn.instruction(&Instruction::I32Store(mem0(8)));
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::End);

    let core = build_core_plugin_module(&[], false, init_fn, noop_on_event_fn(), vec![]);
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![(1000, payload)],
        host_imports: vec![],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let spec = make_test_spec(
        "r2",
        "init-err",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let st = worker.load_module_sync(spec);
    let fault = st.fault().expect("init error must quarantine");
    assert_eq!(fault.kind, FaultKind::InitFailed);
    let prefix = "plugin init returned error: ";
    assert!(
        fault
            .message
            .starts_with("plugin init returned error: InitFail "),
        "unexpected sanitized init message: {:?}",
        fault.message
    );
    assert!(!fault.message.contains('\x07'));
    assert!(!fault.message.contains('\u{202E}'));
    assert!(!fault.message.contains('\n'));
    assert!(
        fault.message.chars().count() <= prefix.len() + MAX_LOG_LINE_CHARS,
        "init error message exceeded cap: {} chars",
        fault.message.chars().count()
    );
}

#[test]
fn rejects_nested_type_declaration_and_element_item_bombs() {
    // (a) Single ComponentType::Instance with > MAX_TOTAL_TYPES nested declarations.
    {
        let mut inst = InstanceType::new();
        for _ in 0..=MAX_TOTAL_TYPES {
            inst.ty().defined_type().primitive(PrimitiveValType::U32);
        }
        let mut cb = ComponentBuilder::default();
        cb.type_instance(&inst);
        assert!(matches!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyTypes { .. })
        ));
    }

    // (b) Single ComponentType::Component with > MAX_TOTAL_TYPES nested declarations.
    {
        let mut ct = ComponentType::new();
        for _ in 0..=MAX_TOTAL_TYPES {
            ct.ty().defined_type().primitive(PrimitiveValType::U32);
        }
        let mut cb = ComponentBuilder::default();
        cb.type_component(&ct);
        assert!(matches!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyTypes { .. })
        ));
    }

    // (c) Single CoreType::Module with > MAX_TOTAL_TYPES nested declarations.
    {
        let mut mt = ModuleType::new();
        for _ in 0..=MAX_TOTAL_TYPES {
            mt.ty().function([], []);
        }
        let mut cb = ComponentBuilder::default();
        let (_, enc) = cb.core_type();
        enc.module(&mt);
        assert!(matches!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyTypes { .. })
        ));
    }

    // (d) Single ElementSection segment containing > MAX_TOTAL_ELEMENT_ITEMS items.
    {
        let mut m = Module::new();
        let mut types = TypeSection::new();
        types.ty().function([], []);
        m.section(&types);
        let mut funcs = FunctionSection::new();
        funcs.function(0);
        m.section(&funcs);
        let mut tables = TableSection::new();
        tables.table(TableType {
            element_type: RefType::FUNCREF,
            table64: false,
            minimum: 1,
            maximum: Some(1),
            shared: false,
        });
        m.section(&tables);
        let mut elems = ElementSection::new();
        let items = vec![0u32; (MAX_TOTAL_ELEMENT_ITEMS + 1) as usize];
        elems.passive(Elements::Functions(std::borrow::Cow::Owned(items)));
        m.section(&elems);
        let mut code = CodeSection::new();
        let mut body = Function::new([]);
        body.instruction(&Instruction::End);
        code.function(&body);
        m.section(&code);

        let mut cb = ComponentBuilder::default();
        cb.core_module(&m);
        assert_eq!(
            validate_component_bytes(&cb.finish()),
            Err(ValidationError::TooManyElementItems {
                count: MAX_TOTAL_ELEMENT_ITEMS + 1
            })
        );
    }
}

#[test]
fn standalone_module_instance_retains_epoch_watchdog_after_engine_drop() {
    let bytes = spinning_component();

    let engine = SandboxEngine::new().expect("engine");
    let compiled = engine.compile_component(&bytes).expect("compile");
    let limits = ViewerModuleLimits {
        max_fuel_per_frame: ViewerModuleLimits::HARD_MAX_FUEL_PER_FRAME,
        ..Default::default()
    };
    let spec = make_test_spec("r2", "standalone", bytes, all_viewer_permissions(), limits);
    let mut instance = engine
        .instantiate_module(spec, &compiled)
        .expect("instantiate");

    // Drop SandboxEngine BEFORE stepping the live ModuleInstance!
    drop(engine);

    let started = Instant::now();
    let err = instance
        .step_events(
            &[PluginEvent::FrameTick(0.05)],
            None,
            &Arc::default(),
            Duration::from_millis(4),
        )
        .expect_err("standalone instance must still preempt via retained EpochWatchdog");
    let (fault, _) = *err;
    assert_eq!(fault.kind, FaultKind::EpochTimeout);
    assert!(
        started.elapsed() < Duration::from_millis(500),
        "epoch watchdog took too long after engine drop: {:?}",
        started.elapsed()
    );
}

#[test]
fn type_equality_import_gate_and_bundled_wasm_validation() {
    use std::path::Path;
    use wasm_encoder::{
        Alias, ComponentExportKind, ComponentTypeRef, ComponentValType, TypeBounds,
    };

    fn component_with_single_import(name: &str, ty_kind: u8) -> Vec<u8> {
        // Minimal core module exporting `f: () -> ()` so we can lift `init` and `on-event`.
        let mut core = Module::new();
        let mut c_types = TypeSection::new();
        c_types.ty().function([], []);
        core.section(&c_types);
        let mut c_funcs = FunctionSection::new();
        c_funcs.function(0);
        core.section(&c_funcs);
        let mut c_exports = ExportSection::new();
        c_exports.export("f", ExportKind::Func, 0);
        core.section(&c_exports);
        let mut c_code = CodeSection::new();
        let mut f = Function::new([]);
        f.instruction(&Instruction::End);
        c_code.function(&f);
        core.section(&c_code);

        let mut cb = ComponentBuilder::default();
        // Type 0: primitive u32 defined type (for TypeBounds::Eq(0))
        let (prim_ty, enc) = cb.ty();
        enc.defined_type().primitive(PrimitiveValType::U32);
        // Type 1: func () -> ()
        let (func_ty, enc) = cb.ty();
        enc.function()
            .params::<[(&str, ComponentValType); 0], ComponentValType>([])
            .result(None);
        match ty_kind {
            0 => {
                cb.import(name, ComponentTypeRef::Type(TypeBounds::Eq(prim_ty)));
            }
            1 => {
                cb.import(name, ComponentTypeRef::Type(TypeBounds::SubResource));
            }
            _ => {
                cb.import(name, ComponentTypeRef::Func(func_ty));
            }
        }
        let m_idx = cb.core_module(&core);
        let inst_idx = cb.core_instantiate(m_idx, Vec::<(&str, wasm_encoder::ModuleArg)>::new());
        let core_fn = cb.alias(Alias::CoreInstanceExport {
            instance: inst_idx,
            kind: ExportKind::Func,
            name: "f",
        });
        let lifted = cb.lift_func(core_fn, func_ty, []);
        cb.export("init", ComponentExportKind::Func, lifted, None);
        cb.export("on-event", ComponentExportKind::Func, lifted, None);
        cb.finish()
    }

    // 1. Allowed type-equality imports (`init-info`, `viewer-event`) pass and do NOT
    //    register as runtime interface imports.
    for allowed in ["init-info", "viewer-event"] {
        let bytes = component_with_single_import(allowed, 0);
        let meta = validate_component_bytes(&bytes)
            .unwrap_or_else(|err| panic!("expected TypeBounds::Eq `{allowed}` to pass: {err}"));
        assert!(
            meta.imports.is_empty(),
            "type-equality import `{allowed}` must not be recorded as a runtime interface import"
        );
    }

    // 2. Unauthorized type-equality import is rejected.
    let bad_eq = component_with_single_import("evil-type", 0);
    assert_eq!(
        validate_component_bytes(&bad_eq),
        Err(ValidationError::DisallowedImport("evil-type".to_owned()))
    );

    // 3. `TypeBounds::SubResource` is rejected even for an allowlisted type name.
    let bad_subres = component_with_single_import("init-info", 1);
    assert_eq!(
        validate_component_bytes(&bad_subres),
        Err(ValidationError::DisallowedImport("init-info".to_owned()))
    );

    // 4. `ComponentTypeRef::Func` is rejected even for allowlisted type or interface names.
    for name in ["init-info", "spatial:viewer/host@1.0.0"] {
        let bad_func = component_with_single_import(name, 2);
        assert_eq!(
            validate_component_bytes(&bad_func),
            Err(ValidationError::DisallowedImport(name.to_owned()))
        );
    }

    // 5. Both real checked-in bundled `.wasm` components validate cleanly.
    for rel in [
        "../../plugins/spatial-minimap/viewer/spatial-minimap.wasm",
        "../../plugins/catalog-inspector/viewer/catalog-lens.wasm",
    ] {
        let full = Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
        let bytes = std::fs::read(&full)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", full.display()));
        let meta = validate_component_bytes(&bytes)
            .unwrap_or_else(|err| panic!("bundled {} failed validation: {err}", full.display()));
        assert!(
            meta.imports
                .iter()
                .all(|imp| imp.starts_with("spatial:viewer/") && imp.ends_with("@1.0.0")),
            "unexpected runtime imports in {}: {:?}",
            full.display(),
            meta.imports
        );
        assert!(meta.exports.iter().any(|e| e == "init"));
        assert!(meta.exports.iter().any(|e| e == "on-event"));
    }
}
