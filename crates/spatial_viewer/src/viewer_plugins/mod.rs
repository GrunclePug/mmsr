//! Sandboxed viewer-side plugin runtime, Surface A 3D primitives, Surface B
//! offscreen pixel textures, and scoped hybrid backend bridge.

pub(crate) mod backend_bridge;
pub(crate) mod bridge;
pub(crate) mod scene_3d;
pub mod surface_texture;

use bevy::prelude::*;
use spatial_viewer_ui::{
    handle_plugin_ui_interactions, update_plugin_surface_pointer_capture, PluginSurfacesPlugin,
};

use self::backend_bridge::{drive_plugin_backend_bridge, PluginBackendBridge};
use self::bridge::{
    collect_and_apply_sandbox_outputs, dispatch_sandbox_frame, sync_viewer_modules_from_client,
    ViewerPluginsRuntime,
};
use self::scene_3d::{
    handle_plugin_3d_interactions, orient_plugin_3d_billboards, sync_plugin_scene_3d,
    track_plugin_3d_pointer, PluginScene3dState,
};
use self::surface_texture::PluginSurfaceTexturePlugin;

/// Registers the full sandboxed viewer-plugin pipeline into Bevy:
/// - `PluginSurfacesPlugin` (Surface A retained HUD panels)
/// - `PluginSurfaceTexturePlugin` (Surface B GPU RGBA8 dirty-rect streaming)
/// - `ViewerPluginsRuntime` (`SandboxWorker` + `OpaquePointTokens`)
/// - `PluginScene3dState` (Surface A batched 3D scene primitives & ray picking)
/// - `PluginBackendBridge` (scoped HTTP proxy, click-gated actions, focus, toasts)
#[derive(Default)]
pub struct ViewerPluginsPlugin {
    headless_sync: bool,
}

impl ViewerPluginsPlugin {
    /// Deterministic single-threaded sandbox mode for headless Bevy tests.
    #[cfg(test)]
    pub(crate) fn headless_sync() -> Self {
        Self {
            headless_sync: true,
        }
    }
}

impl Plugin for ViewerPluginsPlugin {
    fn build(&self, app: &mut App) {
        if !app.is_plugin_added::<PluginSurfacesPlugin>() {
            app.add_plugins(PluginSurfacesPlugin);
        }
        if !app.is_plugin_added::<PluginSurfaceTexturePlugin>() {
            app.add_plugins(PluginSurfaceTexturePlugin);
        }

        let runtime = if self.headless_sync {
            ViewerPluginsRuntime::new_sync()
                .expect("failed to initialize synchronous viewer plugin sandbox")
        } else {
            match ViewerPluginsRuntime::new_threaded() {
                Ok(rt) => rt,
                Err(err) => {
                    error!(
                        error = %err,
                        "failed to spawn threaded viewer plugin sandbox; falling back to sync"
                    );
                    ViewerPluginsRuntime::new_sync()
                        .expect("failed to initialize fallback viewer plugin sandbox")
                }
            }
        };

        app.insert_resource(runtime)
            .init_resource::<PluginScene3dState>()
            .init_resource::<PluginBackendBridge>()
            .add_systems(
                PreUpdate,
                track_plugin_3d_pointer.after(update_plugin_surface_pointer_capture),
            )
            .add_systems(
                Update,
                (
                    sync_viewer_modules_from_client,
                    handle_plugin_3d_interactions,
                    dispatch_sandbox_frame,
                    collect_and_apply_sandbox_outputs,
                    sync_plugin_scene_3d,
                    orient_plugin_3d_billboards,
                    drive_plugin_backend_bridge,
                )
                    .chain()
                    .after(handle_plugin_ui_interactions),
            );
    }
}
