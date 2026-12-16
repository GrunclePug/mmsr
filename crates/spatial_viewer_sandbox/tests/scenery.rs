//! The shipped component, on the real event and command path.
mod common;

use spatial_api::ViewerModuleLimits;
use spatial_viewer_sandbox::{
    FrameInput, ModulePermissions, PluginEvent, SandboxEngine, SandboxWorker, SceneryAvailability,
    SceneryCommand,
};
use std::sync::Arc;

#[test]
fn bundled_scenery_uses_clicks_and_needs_no_access_to_the_catalog() {
    let worker = SandboxWorker::new_sync(Arc::new(SandboxEngine::new().unwrap()));
    let spec = common::make_test_spec(
        "scenery",
        "scenery",
        include_bytes!("../../../plugins/scenery/viewer/scenery.wasm").to_vec(),
        ModulePermissions {
            viewer_ui: true,
            viewer_input: true,
            viewer_scenery: true,
            ..Default::default()
        },
        ViewerModuleLimits {
            max_memory_mib: 8,
            max_fuel_per_frame: 1_000_000,
            max_init_fuel: 10_000_000,
            max_ui_nodes: 28,
            max_tick_hz: 8,
            ..Default::default()
        },
    );
    let key = spec.key.clone();
    let loaded = worker.load_module_sync(spec);
    assert!(loaded.is_running(), "{loaded:?}");
    let frame = |state, click| {
        let mut input = FrameInput::new(0.2);
        input.scenery = state;
        if let Some(id) = click {
            input.push_event(key.clone(), PluginEvent::UiClick(id));
        }
        worker
            .step_sync(input)
            .into_iter()
            .flat_map(|out| {
                assert!(out.status.is_running(), "{:?}", out.status);
                assert!(out.backend_calls.is_empty() && out.camera_focus.is_none());
                out.scenery_commands
            })
            .collect::<Vec<_>>()
    };
    let off = SceneryAvailability::default();
    assert!(frame(off, None).is_empty());
    assert!(frame(off, Some(14)).is_empty());
    assert_eq!(frame(off, Some(10)), [SceneryCommand::Lagoon]);
    assert_eq!(frame(off, Some(30)), [SceneryCommand::BloodMoon]);
    let on = SceneryAvailability {
        enabled: true,
        tools: true,
        water: true,
        physics: true,
        can_return: false,
        active_preset: Some(spatial_viewer_sandbox::SceneryPreset::Lagoon),
    };
    assert!(frame(on, None).is_empty());
    assert_eq!(frame(on, Some(14)), [SceneryCommand::Ignite]);
    assert_eq!(frame(on, Some(17)), [SceneryCommand::Ripple]);
    assert_eq!(frame(on, Some(19)), [SceneryCommand::Settings]);
    assert!(frame(on, None).is_empty());
}
