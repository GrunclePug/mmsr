//! Lifecycle, quarantine teardown, manual reload recovery, threaded coalescing
//! mailbox, deterministic `step_sync()`, and theme-resolution tests for
//! `spatial_viewer_sandbox`.

mod common;

use std::sync::{Arc, Barrier};
use std::time::{Duration, Instant};

use common::{
    all_viewer_permissions, build_core_plugin_module, build_test_component, make_test_spec,
    noop_init_fn, sample_scene_snapshot, HostImportSpec, TestComponentSpec,
};
use spatial_api::ViewerModuleLimits;
use spatial_theme::ThemeRegistry;
use spatial_viewer_sandbox::{
    FaultKind, FrameInput, ModuleKey, ModuleStatus, PluginEvent, SandboxEngine, SandboxWorker,
    SurfaceUpdate, UiSurfaceStyle, UiTone, MAX_OUTBOUND_SURFACE_UPDATES_PER_MODULE,
};
use wasm_encoder::{BlockType, Function, Instruction, MemArg, ValType};

fn mem0(offset: u64) -> MemArg {
    MemArg {
        offset,
        align: 0,
        memory_index: 0,
    }
}

/// Builds a component that:
/// - In `init()`: creates Surface B id=1 (32x32), sets a UI panel, inserts a 3D marker, and logs "ready".
/// - On `UiClick(999)`: logs "fatal" and executes `unreachable` to trigger quarantine!
/// - On `UiClick(1)`: logs "clicked" cleanly.
/// - On `FrameTick`: writes a 2x2 dirty rect to Surface B id=1.
fn build_full_lifecycle_component() -> Vec<u8> {
    let mut prim_buf = vec![0u8; 100];
    prim_buf[0..4].copy_from_slice(&10u32.to_le_bytes()); // prim id 10
    prim_buf[32..36].copy_from_slice(&1.0f32.to_le_bytes()); // quat.w = 1.0
    prim_buf[36..40].copy_from_slice(&1.0f32.to_le_bytes()); // scale.x
    prim_buf[40..44].copy_from_slice(&1.0f32.to_le_bytes()); // scale.y
    prim_buf[44..48].copy_from_slice(&1.0f32.to_le_bytes()); // scale.z
    prim_buf[52] = 4; // marker
    prim_buf[60..64].copy_from_slice(&0.5f32.to_le_bytes()); // radius
    prim_buf[64..68].copy_from_slice(&0.9f32.to_le_bytes()); // r
    prim_buf[76..80].copy_from_slice(&1.0f32.to_le_bytes()); // a
    prim_buf[96] = 1; // visible

    // Imports:
    // 0 = host_log
    // 1 = surface_create
    // 2 = surface_update
    // 3 = ui_set_panel
    // 4 = scene_upsert_prim
    let mut init = Function::new([]);
    // surface_create(1, 32, 32, Nearest(1), retptr=500)
    for a in [1, 32, 32, 1, 500] {
        init.instruction(&Instruction::I32Const(a));
    }
    init.instruction(&Instruction::Call(1));
    // ui_set_panel("Demo", anchor=0, 260.0, 300.0, 1, 1, 1, retptr=520)
    init.instruction(&Instruction::I32Const(100));
    init.instruction(&Instruction::I32Const(4));
    init.instruction(&Instruction::I32Const(0));
    init.instruction(&Instruction::F32Const(260.0_f32.into()));
    init.instruction(&Instruction::F32Const(300.0_f32.into()));
    init.instruction(&Instruction::I32Const(1));
    init.instruction(&Instruction::I32Const(1));
    init.instruction(&Instruction::I32Const(1));
    init.instruction(&Instruction::I32Const(520));
    init.instruction(&Instruction::Call(3));
    // scene_upsert_prim(ptr=200, retptr=540)
    init.instruction(&Instruction::I32Const(200));
    init.instruction(&Instruction::I32Const(540));
    init.instruction(&Instruction::Call(4));
    // host_log(Info=1, "ready")
    init.instruction(&Instruction::I32Const(1));
    init.instruction(&Instruction::I32Const(110));
    init.instruction(&Instruction::I32Const(5));
    init.instruction(&Instruction::Call(0));
    // return Ok(()) at addr 0
    init.instruction(&Instruction::I32Const(0));
    init.instruction(&Instruction::I32Const(0));
    init.instruction(&Instruction::I32Store8(mem0(0)));
    init.instruction(&Instruction::I32Const(0));
    init.instruction(&Instruction::End);

    // on-event(ev_ptr):
    //   disc == 0 (FrameTick): update-surface(1, 0, 0, 2, 2, 1000, 16)
    //   disc == 3 (UiClick): node_id at ev_ptr+4
    //     if node_id == 999 -> log("fatal"); unreachable!
    //     if node_id == 1   -> log("clicked")
    let mut on_event = Function::new([]);
    // Check FrameTick (disc == 0)
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load8U(mem0(0)));
    on_event.instruction(&Instruction::I32Eqz);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    for a in [1, 0, 0, 2, 2, 1000, 16, 600] {
        on_event.instruction(&Instruction::I32Const(a));
    }
    on_event.instruction(&Instruction::Call(2)); // surface_update
    on_event.instruction(&Instruction::End);

    // Check UiClick (disc == 3): payload starts at offset 8 (8-byte variant align).
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load8U(mem0(0)));
    on_event.instruction(&Instruction::I32Const(3));
    on_event.instruction(&Instruction::I32Eq);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    // node_id == 999?
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load(mem0(8)));
    on_event.instruction(&Instruction::I32Const(999));
    on_event.instruction(&Instruction::I32Eq);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    on_event.instruction(&Instruction::I32Const(3)); // Error
    on_event.instruction(&Instruction::I32Const(120));
    on_event.instruction(&Instruction::I32Const(5));
    on_event.instruction(&Instruction::Call(0));
    on_event.instruction(&Instruction::Unreachable);
    on_event.instruction(&Instruction::Else);
    on_event.instruction(&Instruction::I32Const(1)); // Info
    on_event.instruction(&Instruction::I32Const(130));
    on_event.instruction(&Instruction::I32Const(7));
    on_event.instruction(&Instruction::Call(0));
    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::End);

    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(
        &[
            HostImportSpec::HostLog,
            HostImportSpec::SurfaceCreate,
            HostImportSpec::SurfaceUpdate,
            HostImportSpec::UiSetPanel,
            HostImportSpec::SceneUpsertPrim,
        ],
        false,
        init,
        on_event,
        vec![],
    );
    build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![
            (100, b"Demo".to_vec()),
            (110, b"ready".to_vec()),
            (120, b"fatal".to_vec()),
            (130, b"clicked".to_vec()),
            (200, prim_buf),
            (1000, vec![0x42; 16]),
        ],
        host_imports: vec![
            HostImportSpec::HostLog,
            HostImportSpec::SurfaceCreate,
            HostImportSpec::SurfaceUpdate,
            HostImportSpec::UiSetPanel,
            HostImportSpec::SceneUpsertPrim,
        ],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    })
}

#[test]
fn quarantine_teardown_clears_all_surfaces_and_manual_reload_recovers() {
    let bytes = build_full_lifecycle_component();
    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));

    let spec = make_test_spec(
        "demo",
        "panel",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let key = spec.key.clone();
    assert!(worker.load_module_sync(spec).is_running());

    // Initial output contains panel, 3D marker, Surface Create, and "ready" log.
    let init_outs = worker.try_collect_frame();
    assert_eq!(init_outs.len(), 1);
    assert!(init_outs[0].ui.as_ref().unwrap().panel.is_some());
    assert_eq!(init_outs[0].scene_3d.as_ref().unwrap().primitives.len(), 1);
    assert_eq!(init_outs[0].surfaces.len(), 1);
    assert!(init_outs[0].logs.iter().any(|l| l.message == "ready"));
    assert!(engine.resources().wasm_bytes_used() > 0);
    assert_eq!(engine.resources().surface_bytes_used(), 32 * 32 * 4);

    // Trigger fatal trap via UiClick(999).
    let mut crash_frame = FrameInput::new(0.0);
    crash_frame.push_event(key.clone(), PluginEvent::UiClick(999));
    let crash_outs = worker.step_sync(crash_frame);
    assert_eq!(crash_outs.len(), 1);

    let fault = crash_outs[0]
        .status
        .fault()
        .expect("trap must quarantine module");
    assert_eq!(fault.kind, FaultKind::WasmTrap);
    assert!(fault.logs.iter().any(|l| l.message == "ready"));
    assert!(fault.logs.iter().any(|l| l.message == "fatal"));

    // Teardown output MUST clear UI, clear 3D, and destroy live Surface B id=1!
    let ui_clear = crash_outs[0]
        .ui
        .as_ref()
        .expect("empty UI snapshot emitted");
    assert!(ui_clear.panel.is_none() && ui_clear.nodes.is_empty());
    let scene_clear = crash_outs[0]
        .scene_3d
        .as_ref()
        .expect("empty 3D snapshot emitted");
    assert!(scene_clear.primitives.is_empty());
    assert_eq!(
        crash_outs[0].surfaces,
        vec![SurfaceUpdate::Destroy { surface_id: 1 }]
    );

    // Aggregate Wasm + Surface B counters MUST immediately drop to 0!
    assert_eq!(engine.resources().wasm_bytes_used(), 0);
    assert_eq!(engine.resources().surface_bytes_used(), 0);
    assert_eq!(engine.watchdog().active_count(), 0);

    // Manual reload recovers the module cleanly (reusing compiled component cache).
    let reloaded = worker
        .reload_module_sync(&key)
        .expect("known module can be reloaded");
    assert!(reloaded.is_running());
    assert!(engine.resources().wasm_bytes_used() > 0);
    assert_eq!(engine.resources().surface_bytes_used(), 32 * 32 * 4);

    // Stepping post-reload emits healthy dirty-rect updates again!
    let mut ok_frame = FrameInput::new(0.05);
    ok_frame.push_event(key.clone(), PluginEvent::UiClick(1));
    let ok_outs = worker.step_sync(ok_frame);
    assert_eq!(ok_outs.len(), 1);
    assert!(ok_outs[0].status.is_running());
    assert!(ok_outs[0].logs.iter().any(|l| l.message == "clicked"));
    assert!(ok_outs[0]
        .surfaces
        .iter()
        .any(|u| matches!(u, SurfaceUpdate::DirtyRect { surface_id: 1, .. })));

    worker.unload_module(&key);
    assert_eq!(engine.resources().wasm_bytes_used(), 0);
    assert_eq!(engine.resources().surface_bytes_used(), 0);
}

#[test]
fn threaded_worker_coalescing_mailbox_preserves_discrete_clicks_and_bounds_outputs() {
    let bytes = build_full_lifecycle_component();
    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::spawn(Arc::clone(&engine)).expect("spawn threaded worker");

    let spec = make_test_spec(
        "thr",
        "coalesce",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let key = spec.key.clone();

    // Async background load off calling thread.
    let gen = worker.load_module(spec);
    assert!(gen > 0);
    let deadline = Instant::now() + Duration::from_secs(5);
    while !worker.module_status(&key).is_some_and(|s| s.is_running()) {
        assert!(Instant::now() < deadline, "background load timed out");
        std::thread::sleep(Duration::from_millis(5));
    }
    let _ = worker.try_collect_frame();

    // Blast 15 frames WITHOUT draining try_collect_frame, mixing continuous pointer moves
    // and a discrete UiClick(1).
    for i in 0..15u32 {
        let mut frame = FrameInput::new(0.05);
        frame.push_event(
            key.clone(),
            PluginEvent::SurfacePointerMove {
                surface_id: 1,
                pos: [i as f32 * 0.05, 0.5],
            },
        );
        if i == 7 {
            frame.push_event(key.clone(), PluginEvent::UiClick(1));
        }
        worker.dispatch_frame(frame);
    }

    // Use a deterministic barrier step to ensure all queued frames have run.
    let outs = worker.step_sync(FrameInput::new(0.0));
    assert_eq!(
        outs.len(),
        1,
        "outbound mailbox must coalesce all unconsumed frames into 1 entry per module"
    );
    assert!(
        outs[0].logs.iter().any(|l| l.message == "clicked"),
        "discrete UiClick must NEVER be lost by frame coalescing"
    );
    assert!(outs[0].status.is_running());

    // Clean shutdown joins loader + worker threads and refunds all global memory.
    worker.shutdown();
    assert_eq!(engine.resources().wasm_bytes_used(), 0);
    assert_eq!(engine.resources().surface_bytes_used(), 0);
    assert_eq!(engine.watchdog().active_count(), 0);
}

#[test]
fn sync_worker_step_sync_is_deterministic_across_runs() {
    let bytes = build_full_lifecycle_component();

    let run_once = || {
        let engine = Arc::new(SandboxEngine::new().expect("engine"));
        let worker = SandboxWorker::new_sync(engine);
        let spec = make_test_spec(
            "det",
            "mod",
            bytes.clone(),
            all_viewer_permissions(),
            ViewerModuleLimits::default(),
        );
        let key = spec.key.clone();
        assert!(worker.load_module_sync(spec).is_running());
        let init_out = worker.try_collect_frame();

        let mut f1 = FrameInput::new(0.05).with_scene(sample_scene_snapshot(1, 20));
        f1.push_event(key.clone(), PluginEvent::UiClick(1));
        let step1 = worker.step_sync(f1);

        let f2 = FrameInput::new(0.05);
        let step2 = worker.step_sync(f2);
        (init_out, step1, step2)
    };

    let run_a = run_once();
    let run_b = run_once();
    assert_eq!(run_a, run_b);
}

#[test]
fn rejects_exceeding_max_active_modules() {
    let core = build_core_plugin_module(
        &[],
        false,
        noop_init_fn(),
        common::noop_on_event_fn(),
        vec![],
    );
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });
    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(engine);

    for i in 0..spatial_viewer_sandbox::MAX_ACTIVE_MODULES {
        let spec = make_test_spec(
            &format!("p{i}"),
            "m",
            bytes.clone(),
            all_viewer_permissions(),
            ViewerModuleLimits::default(),
        );
        assert!(worker.load_module_sync(spec).is_running());
    }
    assert_eq!(
        worker.active_module_count(),
        spatial_viewer_sandbox::MAX_ACTIVE_MODULES
    );

    // 17th module is rejected cleanly.
    let overflow = make_test_spec(
        "overflow",
        "m",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let status = worker.load_module_sync(overflow);
    assert_eq!(status.fault().unwrap().kind, FaultKind::ValidationFailed);

    // Unloading an unknown key is a safe no-op.
    worker.unload_module(&ModuleKey::new("nope", "missing"));
}

#[test]
fn ui_tone_and_surface_style_resolve_all_spatial_theme_presets() {
    let tones = [
        UiTone::Primary,
        UiTone::Secondary,
        UiTone::Muted,
        UiTone::Readout,
        UiTone::Header,
        UiTone::Badge,
        UiTone::AccentHardware,
        UiTone::AccentSearch,
        UiTone::AccentMeter,
        UiTone::StatusLive,
        UiTone::StatusInfo,
        UiTone::StatusOk,
        UiTone::StatusWarning,
        UiTone::StatusError,
        UiTone::AxisX,
        UiTone::AxisY,
        UiTone::AxisZ,
    ];
    let styles = [
        UiSurfaceStyle::Transparent,
        UiSurfaceStyle::Chassis,
        UiSurfaceStyle::Tray,
        UiSurfaceStyle::Sunken,
        UiSurfaceStyle::Raised,
    ];

    for id in ThemeRegistry::IDS {
        let theme = ThemeRegistry::get(id).expect("preset exists");
        for tone in tones {
            let rgba = tone.resolve_rgba(&theme);
            assert!(rgba
                .0
                .iter()
                .all(|c| c.is_finite() && (0.0..=1.0).contains(c)));
        }
        for style in styles {
            let grad = style.resolve_gradient(&theme);
            assert_eq!(grad.is_none(), matches!(style, UiSurfaceStyle::Transparent));
        }
    }
}

#[test]
fn compiled_component_cache_evicts_lru_entries_under_budget() {
    let engine = SandboxEngine::new().expect("engine");
    let mut cache = spatial_viewer_sandbox::CompiledComponentCache::new(1024 * 1024, 2);

    let make_distinct_component = |tag: u8| {
        let core = build_core_plugin_module(
            &[],
            false,
            noop_init_fn(),
            common::noop_on_event_fn(),
            vec![],
        );
        let bytes = build_test_component(TestComponentSpec {
            initial_pages: 1,
            static_data: vec![(100, vec![tag; 16])],
            host_imports: vec![],
            core_module: core,
            extra_component_import: None,
            omit_on_event: false,
        });
        engine.compile_component(&bytes).expect("compile succeeds")
    };

    let c1 = make_distinct_component(1);
    let c2 = make_distinct_component(2);
    let c3 = make_distinct_component(3);

    cache.insert(Arc::clone(&c1)).expect("insert c1");
    cache.insert(Arc::clone(&c2)).expect("insert c2");
    assert_eq!(cache.len(), 2);

    // Touch c1 so c2 becomes LRU.
    assert!(cache.get(&c1.meta.sha256).is_some());

    // Inserting c3 evicts c2, keeping c1 and c3.
    cache.insert(Arc::clone(&c3)).expect("insert c3");
    assert_eq!(cache.len(), 2);
    assert!(cache.get(&c1.meta.sha256).is_some());
    assert!(cache.get(&c2.meta.sha256).is_none());
    assert!(cache.get(&c3.meta.sha256).is_some());
}

// ---------------------------------------------------------------------------
// R1 Hardening Lifecycle Tests (B3, B4, B6, S1, S3, S7)
// ---------------------------------------------------------------------------

#[test]
fn coalesces_resize_spam_and_ephemeral_create_destroy_surface_churn() {
    // Event routing via UiClick(node_id):
    // - UiClick(1): create surface 1 (16x16), then resize surface 1 20x up to 36x36.
    // - UiClick(2): resize existing surface 1 20x up to 56x56.
    // - UiClick(3): create + immediately destroy 25 unique surface IDs (100..125).
    // - UiClick(4): destroy(1) -> create(1, 20x20) -> destroy(1) (already seen by Bevy!).
    let mut on_event = Function::new([(1, ValType::I32)]);

    // Check UiClick (disc == 3)
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load8U(mem0(0)));
    on_event.instruction(&Instruction::I32Const(3));
    on_event.instruction(&Instruction::I32Eq);
    on_event.instruction(&Instruction::If(BlockType::Empty));

    // Case 1: UiClick(1)
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load(mem0(8)));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Eq);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    for a in [1, 16, 16, 0, 500] {
        on_event.instruction(&Instruction::I32Const(a));
    }
    on_event.instruction(&Instruction::Call(0)); // create(1, 16, 16)
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::LocalSet(1));
    on_event.instruction(&Instruction::Loop(BlockType::Empty));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Const(16));
    on_event.instruction(&Instruction::LocalGet(1));
    on_event.instruction(&Instruction::I32Add);
    on_event.instruction(&Instruction::I32Const(16));
    on_event.instruction(&Instruction::LocalGet(1));
    on_event.instruction(&Instruction::I32Add);
    on_event.instruction(&Instruction::I32Const(520));
    on_event.instruction(&Instruction::Call(1)); // resize(1, 16+i, 16+i)
    on_event.instruction(&Instruction::LocalGet(1));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Add);
    on_event.instruction(&Instruction::LocalTee(1));
    on_event.instruction(&Instruction::I32Const(20));
    on_event.instruction(&Instruction::I32LeU);
    on_event.instruction(&Instruction::BrIf(0));
    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::End);

    // Case 2: UiClick(2)
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load(mem0(8)));
    on_event.instruction(&Instruction::I32Const(2));
    on_event.instruction(&Instruction::I32Eq);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::LocalSet(1));
    on_event.instruction(&Instruction::Loop(BlockType::Empty));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Const(36));
    on_event.instruction(&Instruction::LocalGet(1));
    on_event.instruction(&Instruction::I32Add);
    on_event.instruction(&Instruction::I32Const(36));
    on_event.instruction(&Instruction::LocalGet(1));
    on_event.instruction(&Instruction::I32Add);
    on_event.instruction(&Instruction::I32Const(520));
    on_event.instruction(&Instruction::Call(1)); // resize(1, 36+i, 36+i)
    on_event.instruction(&Instruction::LocalGet(1));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Add);
    on_event.instruction(&Instruction::LocalTee(1));
    on_event.instruction(&Instruction::I32Const(20));
    on_event.instruction(&Instruction::I32LeU);
    on_event.instruction(&Instruction::BrIf(0));
    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::End);

    // Case 3: UiClick(3) — create + destroy 25 unique ephemeral IDs (100..125)
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load(mem0(8)));
    on_event.instruction(&Instruction::I32Const(3));
    on_event.instruction(&Instruction::I32Eq);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    on_event.instruction(&Instruction::I32Const(100));
    on_event.instruction(&Instruction::LocalSet(1));
    on_event.instruction(&Instruction::Loop(BlockType::Empty));
    on_event.instruction(&Instruction::LocalGet(1));
    for a in [8, 8, 0, 500] {
        on_event.instruction(&Instruction::I32Const(a));
    }
    on_event.instruction(&Instruction::Call(0)); // create(id, 8, 8)
    on_event.instruction(&Instruction::LocalGet(1));
    on_event.instruction(&Instruction::Call(2)); // destroy(id)
    on_event.instruction(&Instruction::LocalGet(1));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Add);
    on_event.instruction(&Instruction::LocalTee(1));
    on_event.instruction(&Instruction::I32Const(125));
    on_event.instruction(&Instruction::I32LtU);
    on_event.instruction(&Instruction::BrIf(0));
    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::End);

    // Case 4: UiClick(4) — destroy(1) -> create(1, 20x20) -> destroy(1)
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load(mem0(8)));
    on_event.instruction(&Instruction::I32Const(4));
    on_event.instruction(&Instruction::I32Eq);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::Call(2)); // destroy(1)
    for a in [1, 20, 20, 0, 500] {
        on_event.instruction(&Instruction::I32Const(a));
    }
    on_event.instruction(&Instruction::Call(0)); // create(1, 20, 20)
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::Call(2)); // destroy(1)
    on_event.instruction(&Instruction::End);

    on_event.instruction(&Instruction::End); // end if UiClick
    on_event.instruction(&Instruction::End);

    let imports = vec![
        HostImportSpec::SurfaceCreate,
        HostImportSpec::SurfaceResize,
        HostImportSpec::SurfaceDestroy,
    ];
    let core = build_core_plugin_module(&imports, false, noop_init_fn(), on_event, vec![]);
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
        "b3",
        "coalesce",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let key = spec.key.clone();
    assert!(worker.load_module_sync(spec).is_running());
    let _ = worker.try_collect_frame();

    // 1. Create + 20 Resizes -> collapses into single Create(36x36).
    let mut f1 = FrameInput::new(0.0);
    f1.push_event(key.clone(), PluginEvent::UiClick(1));
    let outs1 = worker.step_sync(f1);
    assert_eq!(outs1[0].surfaces.len(), 1);
    assert!(matches!(
        outs1[0].surfaces[0],
        SurfaceUpdate::Create {
            surface_id: 1,
            width: 36,
            height: 36,
            ..
        }
    ));

    // 2. Two consecutive Resize-spam frames WITHOUT collecting between them -> single Resize(56x56).
    let mut f2a = FrameInput::new(0.0);
    f2a.push_event(key.clone(), PluginEvent::UiClick(2));
    worker.dispatch_frame(f2a);
    let mut f2b = FrameInput::new(0.0);
    f2b.push_event(key.clone(), PluginEvent::UiClick(2));
    worker.dispatch_frame(f2b);
    let outs2 = worker.try_collect_frame();
    assert_eq!(outs2[0].surfaces.len(), 1);
    assert_eq!(
        outs2[0].surfaces[0],
        SurfaceUpdate::Resize {
            surface_id: 1,
            width: 56,
            height: 56,
        }
    );

    // 3. Unique-ID Create+Destroy churn (25 IDs) -> emits ZERO surface entries!
    let mut f3 = FrameInput::new(0.0);
    f3.push_event(key.clone(), PluginEvent::UiClick(3));
    let outs3 = worker.step_sync(f3);
    assert!(
        outs3.is_empty() || outs3[0].surfaces.is_empty(),
        "ephemeral Create+Destroy churn must emit 0 entries, got {:?}",
        outs3
    );

    // 4. Destroy -> Create -> Destroy for surface 1 (already seen by Bevy) -> single Destroy(1).
    let mut f4 = FrameInput::new(0.0);
    f4.push_event(key.clone(), PluginEvent::UiClick(4));
    let outs4 = worker.step_sync(f4);
    assert_eq!(
        outs4[0].surfaces,
        vec![SurfaceUpdate::Destroy { surface_id: 1 }]
    );
    assert_eq!(engine.resources().surface_bytes_used(), 0);
}

#[test]
fn shutdown_drops_inflight_resources_and_post_shutdown_calls_never_deadlock() {
    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::spawn(Arc::clone(&engine)).expect("spawn worker");
    let bytes = build_full_lifecycle_component();

    // Load one live module synchronously, then queue several async loads right before shutdown.
    let live_spec = make_test_spec(
        "b4",
        "live",
        bytes.clone(),
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let live_key = live_spec.key.clone();
    assert!(worker.load_module_sync(live_spec).is_running());
    assert!(engine.resources().wasm_bytes_used() > 0);
    assert!(engine.resources().surface_bytes_used() > 0);
    assert_eq!(engine.watchdog().active_count(), 1);

    for i in 0..4 {
        let spec = make_test_spec(
            "b4",
            &format!("async-{i}"),
            bytes.clone(),
            all_viewer_permissions(),
            ViewerModuleLimits::default(),
        );
        let _ = worker.load_module(spec);
    }

    worker.shutdown();

    // Immediately after shutdown returns, every Store, Surface lease, and WatchdogActiveGuard
    // must already be dropped (zero leaked resources).
    assert_eq!(engine.resources().wasm_bytes_used(), 0);
    assert_eq!(engine.resources().surface_bytes_used(), 0);
    assert_eq!(engine.watchdog().active_count(), 0);

    // Every post-shutdown API call must return promptly without deadlocking.
    let start = Instant::now();
    let late_spec = make_test_spec(
        "b4",
        "post-shutdown",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    assert_eq!(worker.load_module(late_spec.clone()), 0);
    assert_eq!(worker.load_module_sync(late_spec), ModuleStatus::Stopped);
    assert!(!worker.reload_module(&live_key));
    assert_eq!(worker.reload_module_sync(&live_key), None);
    worker.dispatch_frame(FrameInput::new(0.05));
    assert!(worker.step_sync(FrameInput::new(0.05)).is_empty());
    assert!(worker.try_collect_frame().is_empty());
    assert_eq!(worker.module_status(&live_key), None);
    assert!(worker.all_statuses().is_empty());
    assert!(worker.module_logs(&live_key).is_empty());
    assert_eq!(worker.active_module_count(), 0);
    worker.shutdown(); // idempotent
    assert!(
        start.elapsed() < Duration::from_secs(1),
        "post-shutdown calls stalled for {:?}",
        start.elapsed()
    );
}

#[test]
fn quarantine_teardown_coalescing_wipes_stale_backend_calls_camera_focus_and_toasts() {
    // On UiClick(1): emits a toast, camera_focus, and dispatch-action("act").
    // On UiClick(2): executes `unreachable` -> quarantines!
    // Dispatch both frames BEFORE Bevy drains `try_collect_frame()` so teardown
    // coalesces over the unconsumed Frame 1 output.
    let mut on_event = Function::new([]);
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load8U(mem0(0)));
    on_event.instruction(&Instruction::I32Const(3)); // UiClick
    on_event.instruction(&Instruction::I32Eq);
    on_event.instruction(&Instruction::If(BlockType::Empty));

    // UiClick(1): toast + camera_focus + dispatch_action
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load(mem0(8)));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Eq);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    // import 0: toast("hi", false)
    on_event.instruction(&Instruction::I32Const(100));
    on_event.instruction(&Instruction::I32Const(2));
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::Call(0));
    // import 1: request-camera-focus((1,2,3), 5.0, retptr=300)
    on_event.instruction(&Instruction::F32Const(1.0f32.into()));
    on_event.instruction(&Instruction::F32Const(2.0f32.into()));
    on_event.instruction(&Instruction::F32Const(3.0f32.into()));
    on_event.instruction(&Instruction::F32Const(5.0f32.into()));
    on_event.instruction(&Instruction::I32Const(300));
    on_event.instruction(&Instruction::Call(1));
    // import 2: dispatch-action("act", [], None, retptr=304)
    for a in [120, 3, 0, 0, 0, 0, 0, 304] {
        on_event.instruction(&Instruction::I32Const(a));
    }
    on_event.instruction(&Instruction::Call(2));
    on_event.instruction(&Instruction::End);

    // UiClick(2): trap!
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load(mem0(8)));
    on_event.instruction(&Instruction::I32Const(2));
    on_event.instruction(&Instruction::I32Eq);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    on_event.instruction(&Instruction::Unreachable);
    on_event.instruction(&Instruction::End);

    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::End);

    let imports = vec![
        HostImportSpec::HostToast,
        HostImportSpec::HostRequestCameraFocus,
        HostImportSpec::HostDispatchAction,
    ];
    let core = build_core_plugin_module(&imports, false, noop_init_fn(), on_event, vec![]);
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![(100, b"hi".to_vec()), (120, b"act".to_vec())],
        host_imports: imports,
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let mut perms = all_viewer_permissions();
    perms.viewer_dispatch_actions = vec!["act".to_owned()];
    let spec = make_test_spec("b6", "wipe", bytes, perms, ViewerModuleLimits::default());
    let key = spec.key.clone();
    assert!(worker.load_module_sync(spec).is_running());
    let _ = worker.try_collect_frame();

    // Frame 1 (not collected yet): emits toast, camera_focus, and backend call.
    let mut f1 = FrameInput::new(0.0);
    f1.push_event(key.clone(), PluginEvent::UiClick(1));
    worker.dispatch_frame(f1);

    // Frame 2: traps -> teardown coalesces over Frame 1 in outbound mailbox.
    let mut f2 = FrameInput::new(0.0);
    f2.push_event(key.clone(), PluginEvent::UiClick(2));
    worker.dispatch_frame(f2);

    let outs = worker.try_collect_frame();
    assert_eq!(outs.len(), 1);
    assert_eq!(
        outs[0].status.fault().expect("quarantined").kind,
        FaultKind::WasmTrap
    );
    assert!(outs[0].backend_calls.is_empty());
    assert!(outs[0].camera_focus.is_none());
    assert!(outs[0].toasts.is_empty());
}

#[test]
fn ui_and_scene_revisions_remain_strictly_monotonic_across_quarantine_unload_and_reload() {
    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let bytes = build_full_lifecycle_component();

    let spec = make_test_spec(
        "s1",
        "revs",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let key = spec.key.clone();

    // 1. Initial load: init() emits UI + 3D -> rev 1 / 1.
    assert!(worker.load_module_sync(spec).is_running());
    let out1 = worker.try_collect_frame();
    let ui_rev_1 = out1[0].ui.as_ref().unwrap().revision;
    let scene_rev_1 = out1[0].scene_3d.as_ref().unwrap().revision;
    assert_eq!(ui_rev_1, 1);
    assert_eq!(scene_rev_1, 1);

    // 2. Trap via UiClick(999) -> teardown emits rev 2 / 2.
    let mut f_trap = FrameInput::new(0.0);
    f_trap.push_event(key.clone(), PluginEvent::UiClick(999));
    let out2 = worker.step_sync(f_trap);
    let ui_rev_2 = out2[0].ui.as_ref().unwrap().revision;
    let scene_rev_2 = out2[0].scene_3d.as_ref().unwrap().revision;
    assert!(ui_rev_2 > ui_rev_1, "{ui_rev_2} <= {ui_rev_1}");
    assert!(scene_rev_2 > scene_rev_1, "{scene_rev_2} <= {scene_rev_1}");

    // 3. Reload -> new instance init() emits UI + 3D -> rev 3 / 3 (NEVER regresses to 1!).
    assert!(worker.reload_module_sync(&key).unwrap().is_running());
    let out3 = worker.try_collect_frame();
    let ui_rev_3 = out3[0].ui.as_ref().unwrap().revision;
    let scene_rev_3 = out3[0].scene_3d.as_ref().unwrap().revision;
    assert!(ui_rev_3 > ui_rev_2, "{ui_rev_3} <= {ui_rev_2}");
    assert!(scene_rev_3 > scene_rev_2, "{scene_rev_3} <= {scene_rev_2}");

    // 4. Unload -> Stopped teardown emits rev 4 / 4.
    worker.unload_module(&key);
    let out4 = worker.try_collect_frame();
    let ui_rev_4 = out4[0].ui.as_ref().unwrap().revision;
    let scene_rev_4 = out4[0].scene_3d.as_ref().unwrap().revision;
    assert!(ui_rev_4 > ui_rev_3, "{ui_rev_4} <= {ui_rev_3}");
    assert!(scene_rev_4 > scene_rev_3, "{scene_rev_4} <= {scene_rev_3}");

    // 5. Failed load under same ModuleKey -> Quarantined teardown STILL advances revisions (never 0!).
    let bad_spec = make_test_spec(
        "s1",
        "revs",
        b"bad wasm".to_vec(),
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    assert!(!worker.load_module_sync(bad_spec).is_running());
    let out5 = worker.try_collect_frame();
    let ui_rev_5 = out5[0].ui.as_ref().unwrap().revision;
    let scene_rev_5 = out5[0].scene_3d.as_ref().unwrap().revision;
    assert!(ui_rev_5 > ui_rev_4, "{ui_rev_5} <= {ui_rev_4}");
    assert!(scene_rev_5 > scene_rev_4, "{scene_rev_5} <= {scene_rev_4}");
}

#[test]
fn pre_reload_queued_events_do_not_leak_into_reloaded_instance() {
    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::spawn(Arc::clone(&engine)).expect("spawn");
    let bytes = build_full_lifecycle_component();

    let spec = make_test_spec(
        "s3",
        "no-leak",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let key = spec.key.clone();
    assert!(worker.load_module_sync(spec).is_running());
    let _ = worker.try_collect_frame();

    // Enqueue a fatal UiClick(999) right before calling reload_module_sync so
    // even if both are drained in the same worker batch, S3 purges pre-reload
    // events for `&key` and the reloaded instance NEVER traps on the stale click!
    let mut f = FrameInput::new(0.0);
    f.push_event(key.clone(), PluginEvent::UiClick(999));
    worker.dispatch_frame(f);
    let st = worker.reload_module_sync(&key).expect("reload status");
    assert!(
        st.is_running(),
        "reloaded instance must stay running: {st:?}"
    );

    // Step a benign FrameTick: reloaded instance must still be running and healthy.
    let outs = worker.step_sync(FrameInput::new(0.05));
    let out = outs.iter().find(|o| o.key == key).expect("output");
    assert!(
        out.status.is_running(),
        "stale pre-reload UiClick(999) leaked into reloaded instance: {:?}",
        out.status
    );
    assert!(
        !worker
            .module_logs(&key)
            .iter()
            .any(|l| l.message == "fatal"),
        "fatal log must not appear in reloaded instance"
    );
}

#[test]
fn skipped_module_preserves_accumulated_clamped_dt_across_global_frame_slice() {
    // Two bulk-memory `memory.fill` spinners ("aa/spin1", "ab/spin2") deterministically
    // hit EpochTimeout (`>= 3 ms` + `>= 1 ms` >= `4 ms` global frame slice), guaranteeing
    // Module C ("zz/keep") is skipped on Frame 1 while still preserving its accumulated dt
    // for later frames with `dt = 0.0`.
    let mut spin_on_event = Function::new([]);
    spin_on_event.instruction(&Instruction::LocalGet(0));
    spin_on_event.instruction(&Instruction::I32Load8U(mem0(0)));
    spin_on_event.instruction(&Instruction::I32Eqz); // FrameTick == 0
    spin_on_event.instruction(&Instruction::If(BlockType::Empty));
    spin_on_event.instruction(&Instruction::Loop(BlockType::Empty));
    spin_on_event.instruction(&Instruction::I32Const(0));
    spin_on_event.instruction(&Instruction::I32Const(0x55));
    spin_on_event.instruction(&Instruction::I32Const(65_536));
    spin_on_event.instruction(&Instruction::MemoryFill(0));
    spin_on_event.instruction(&Instruction::Br(0));
    spin_on_event.instruction(&Instruction::End);
    spin_on_event.instruction(&Instruction::End);
    spin_on_event.instruction(&Instruction::End);
    let spin_core = build_core_plugin_module(&[], false, noop_init_fn(), spin_on_event, vec![]);
    let spin_bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![],
        core_module: spin_core,
        extra_component_import: None,
        omit_on_event: false,
    });

    // Module C ("zz/keep"): logs "TICK" on every FrameTick.
    let mut keep_on_event = Function::new([]);
    keep_on_event.instruction(&Instruction::LocalGet(0));
    keep_on_event.instruction(&Instruction::I32Load8U(mem0(0)));
    keep_on_event.instruction(&Instruction::I32Eqz); // FrameTick == 0
    keep_on_event.instruction(&Instruction::If(BlockType::Empty));
    keep_on_event.instruction(&Instruction::I32Const(1)); // Info
    keep_on_event.instruction(&Instruction::I32Const(100));
    keep_on_event.instruction(&Instruction::I32Const(4));
    keep_on_event.instruction(&Instruction::Call(0)); // host_log("TICK")
    keep_on_event.instruction(&Instruction::End);
    keep_on_event.instruction(&Instruction::End);
    let keep_core = build_core_plugin_module(
        &[HostImportSpec::HostLog],
        false,
        noop_init_fn(),
        keep_on_event,
        vec![],
    );
    let keep_bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![(100, b"TICK".to_vec())],
        host_imports: vec![HostImportSpec::HostLog],
        core_module: keep_core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));

    // Load "zz/keep" first and consume its initial `first_tick_pending` tick.
    let keep_limits = ViewerModuleLimits {
        max_tick_hz: 20, // interval = 0.05s
        ..Default::default()
    };
    let keep_spec = make_test_spec(
        "zz",
        "keep",
        keep_bytes,
        all_viewer_permissions(),
        keep_limits,
    );
    let keep_key = keep_spec.key.clone();
    assert!(worker.load_module_sync(keep_spec).is_running());
    let warmup = worker.step_sync(FrameInput::new(0.05));
    assert_eq!(warmup.len(), 1);
    assert_eq!(warmup[0].logs[0].message, "TICK");

    // Load "aa/spin1" and "ab/spin2" (both sort before "zz/keep"; cursor is at 0).
    let spin_limits = ViewerModuleLimits {
        max_fuel_per_frame: ViewerModuleLimits::HARD_MAX_FUEL_PER_FRAME,
        ..Default::default()
    };
    let spin1 = make_test_spec(
        "aa",
        "spin1",
        spin_bytes.clone(),
        all_viewer_permissions(),
        spin_limits,
    );
    let spin2 = make_test_spec(
        "ab",
        "spin2",
        spin_bytes,
        all_viewer_permissions(),
        spin_limits,
    );
    let spin1_key = spin1.key.clone();
    assert!(worker.load_module_sync(spin1).is_running());
    assert!(worker.load_module_sync(spin2).is_running());
    let _ = worker.try_collect_frame();

    // Frame 1 (dt = 0.06s >= 0.05s interval):
    // Spinners exhaust the 4 ms global frame slice via EpochTimeout before reaching
    // "zz/keep", so "zz/keep" MUST be skipped on Frame 1 while preserving its dt!
    let outs1 = worker.step_sync(FrameInput::new(0.06));
    let spin1_out = outs1
        .iter()
        .find(|o| o.key == spin1_key)
        .expect("spin1 fault");
    assert_eq!(
        spin1_out.status.fault().expect("spin1 trapped").kind,
        FaultKind::EpochTimeout
    );
    assert!(
        !outs1.iter().any(|o| o.key == keep_key),
        "zz/keep should have been skipped on Frame 1 after 4 ms slice expired"
    );

    // Subsequent frames with dt = 0.0 (zero new delta time!):
    // "zz/keep" MUST still deliver FrameTick from the dt accumulated before Frame 1's loop.
    let mut keep_ticked = false;
    for _ in 0..2 {
        let outs = worker.step_sync(FrameInput::new(0.0));
        if outs
            .iter()
            .any(|o| o.key == keep_key && o.logs.iter().any(|l| l.message == "TICK"))
        {
            keep_ticked = true;
            break;
        }
    }
    assert!(
        keep_ticked,
        "zz/keep must deliver its preserved dt from Frame 1 even when later frames pass dt = 0.0"
    );
}

// ---------------------------------------------------------------------------
// R2 Hardening Lifecycle Tests (Shoulds #2 & #4, Nit #8)
// ---------------------------------------------------------------------------

#[test]
fn single_frame_surface_update_burst_is_capped_in_empty_outbound_slot() {
    // Guest emits Create(1, 16x16) + 250 tiny 1x1 DirtyRect updates in a SINGLE frame
    // into an EMPTY outbound slot. `enforce_surface_update_caps` must enforce
    // `<= MAX_OUTBOUND_SURFACE_UPDATES_PER_MODULE` (128) while preserving Create(1).
    let mut on_event = Function::new([(1, ValType::I32)]);
    for a in [1, 16, 16, 0, 500] {
        on_event.instruction(&Instruction::I32Const(a));
    }
    on_event.instruction(&Instruction::Call(0)); // create-surface(1, 16, 16)

    // Loop 250 times calling update-surface(1, (0, 0, 1, 1), ptr=100, len=4, retptr=520)
    on_event.instruction(&Instruction::I32Const(0));
    on_event.instruction(&Instruction::LocalSet(1));
    on_event.instruction(&Instruction::Loop(BlockType::Empty));
    for a in [1, 0, 0, 1, 1, 100, 4, 520] {
        on_event.instruction(&Instruction::I32Const(a));
    }
    on_event.instruction(&Instruction::Call(1)); // update-surface
    on_event.instruction(&Instruction::LocalGet(1));
    on_event.instruction(&Instruction::I32Const(1));
    on_event.instruction(&Instruction::I32Add);
    on_event.instruction(&Instruction::LocalTee(1));
    on_event.instruction(&Instruction::I32Const(250));
    on_event.instruction(&Instruction::I32LtU);
    on_event.instruction(&Instruction::BrIf(0));
    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::End);

    let imports = vec![HostImportSpec::SurfaceCreate, HostImportSpec::SurfaceUpdate];
    let core = build_core_plugin_module(&imports, false, noop_init_fn(), on_event, vec![]);
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![(100, vec![0xFF; 4])],
        host_imports: imports,
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::new_sync(Arc::clone(&engine));
    let spec = make_test_spec(
        "r2",
        "burst",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    assert!(worker.load_module_sync(spec).is_running());
    let _ = worker.try_collect_frame();

    let outs = worker.step_sync(FrameInput::new(0.05));
    assert_eq!(outs.len(), 1);
    assert!(outs[0].status.is_running());
    assert_eq!(
        outs[0].surfaces.len(),
        MAX_OUTBOUND_SURFACE_UPDATES_PER_MODULE
    );
    assert!(matches!(
        outs[0].surfaces[0],
        SurfaceUpdate::Create {
            surface_id: 1,
            width: 16,
            height: 16,
            ..
        }
    ));
}

#[test]
fn events_dispatched_while_loading_never_leak_into_new_instance() {
    // Guest whose `init()` runs 3,000 bulk `memory.fill` iterations (~10-30 ms, well
    // under the 250 ms init budget) so the module reliably sits in `ModuleStatus::Loading`
    // while the test thread dispatches fatal `UiClick(999)` events via `step_sync`.
    let mut init_fn = Function::new([(1, ValType::I32)]);
    init_fn.instruction(&Instruction::Loop(BlockType::Empty));
    init_fn.instruction(&Instruction::I32Const(1024));
    init_fn.instruction(&Instruction::I32Const(0x11));
    init_fn.instruction(&Instruction::I32Const(64_512));
    init_fn.instruction(&Instruction::MemoryFill(0));
    init_fn.instruction(&Instruction::LocalGet(16));
    init_fn.instruction(&Instruction::I32Const(1));
    init_fn.instruction(&Instruction::I32Add);
    init_fn.instruction(&Instruction::LocalTee(16));
    init_fn.instruction(&Instruction::I32Const(3_000));
    init_fn.instruction(&Instruction::I32LtU);
    init_fn.instruction(&Instruction::BrIf(0));
    init_fn.instruction(&Instruction::End);
    // return Ok(())
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::I32Store8(mem0(0)));
    init_fn.instruction(&Instruction::I32Const(0));
    init_fn.instruction(&Instruction::End);

    // on-event: trap immediately if UiClick(999) ever arrives!
    let mut on_event = Function::new([]);
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load8U(mem0(0)));
    on_event.instruction(&Instruction::I32Const(3)); // UiClick
    on_event.instruction(&Instruction::I32Eq);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    on_event.instruction(&Instruction::LocalGet(0));
    on_event.instruction(&Instruction::I32Load(mem0(8)));
    on_event.instruction(&Instruction::I32Const(999));
    on_event.instruction(&Instruction::I32Eq);
    on_event.instruction(&Instruction::If(BlockType::Empty));
    on_event.instruction(&Instruction::Unreachable);
    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::End);
    on_event.instruction(&Instruction::End);

    let core = build_core_plugin_module(&[], false, init_fn, on_event, vec![]);
    let bytes = build_test_component(TestComponentSpec {
        initial_pages: 1,
        static_data: vec![],
        host_imports: vec![],
        core_module: core,
        extra_component_import: None,
        omit_on_event: false,
    });

    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = SandboxWorker::spawn(Arc::clone(&engine)).expect("spawn");
    let spec = make_test_spec(
        "r2",
        "loading-drop",
        bytes,
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    let key = spec.key.clone();

    // Start async load, assert the module is genuinely in `Loading` state while
    // we inject fatal `UiClick(999)` via `step_sync` so the worker processes the
    // event before `LoadFinished` arrives.
    let gen = worker.load_module(spec);
    assert!(gen > 0);
    assert_eq!(
        worker.module_status(&key),
        Some(ModuleStatus::Loading),
        "module should still be Loading during background compile + init"
    );
    let mut f = FrameInput::new(0.0);
    f.push_event(key.clone(), PluginEvent::UiClick(999));
    let _ = worker.step_sync(f);

    // Wait for background compile+init to finish.
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        match worker.module_status(&key) {
            Some(ModuleStatus::Running) => break,
            Some(ModuleStatus::Loading) if Instant::now() < deadline => {
                std::thread::sleep(Duration::from_millis(2));
            }
            other => panic!("unexpected module status while waiting for load: {other:?}"),
        }
    }

    // Step a benign FrameTick: module MUST stay Running (fatal UiClick(999) was dropped!).
    let _ = worker.step_sync(FrameInput::new(0.05));
    assert_eq!(worker.module_status(&key), Some(ModuleStatus::Running));
}

#[test]
fn concurrent_shutdown_callers_serialize_and_observe_reclaimed_resources() {
    let engine = Arc::new(SandboxEngine::new().expect("engine"));
    let worker = Arc::new(SandboxWorker::spawn(Arc::clone(&engine)).expect("spawn"));
    let bytes = build_full_lifecycle_component();

    let live = make_test_spec(
        "r2",
        "conc-live",
        bytes.clone(),
        all_viewer_permissions(),
        ViewerModuleLimits::default(),
    );
    assert!(worker.load_module_sync(live).is_running());
    for i in 0..4 {
        let spec = make_test_spec(
            "r2",
            &format!("conc-async-{i}"),
            bytes.clone(),
            all_viewer_permissions(),
            ViewerModuleLimits::default(),
        );
        let _ = worker.load_module(spec);
    }

    let barrier = Arc::new(Barrier::new(2));
    let mut joins = Vec::new();
    for _ in 0..2 {
        let w = Arc::clone(&worker);
        let e = Arc::clone(&engine);
        let b = Arc::clone(&barrier);
        joins.push(std::thread::spawn(move || {
            b.wait();
            w.shutdown();
            // Both concurrent callers must observe fully reclaimed resources upon return!
            assert_eq!(e.resources().wasm_bytes_used(), 0);
            assert_eq!(e.resources().surface_bytes_used(), 0);
            assert_eq!(e.watchdog().active_count(), 0);
        }));
    }
    for j in joins {
        j.join().expect("shutdown thread panicked");
    }
}
