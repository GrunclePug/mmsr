//! Guest authoring SDK for sandboxed viewer-side plugin modules.
//!
//! Binds the `spatial:viewer/plugin@1.0.0` WIT contract cleanly for both
//! `wasm32-unknown-unknown` plugin builds and native host unit tests, and provides
//! ergonomic Surface A (`UiBuilder`, `SceneBuilder`) and Surface B (`RgbaCanvas`) helpers.

pub mod canvas;
pub mod font;
pub mod scene_builder;
pub mod ui_builder;

/// Generated WIT bindings for `spatial:viewer/plugin@1.0.0`.
#[allow(clippy::all)]
pub mod wit {
    wit_bindgen::generate!({
        path: "../spatial_viewer_sandbox/wit/spatial-viewer.wit",
        world: "plugin",
        pub_export_macro: true,
    });
}

pub use canvas::{rgba, Rgba, RgbaCanvas};
pub use scene_builder::{
    color_rgba, quat_identity, transform_cube, transform_world, vec2, vec3, SceneBuilder,
    ScenePrimEntry,
};
pub use ui_builder::{layout_box, PanelSpecBuilder, UiBuilder};
pub use wit::spatial::viewer::{host, scene, surface, types, ui};
pub use wit::Guest;

/// Optional JSON serialization helpers enabled via the `json` Cargo feature.
#[cfg(feature = "json")]
pub mod json {
    pub use serde;
    pub use serde_json;

    /// Parses a JSON payload string into `T`, returning a compact error message.
    pub fn parse<T: serde::de::DeserializeOwned>(raw: &str) -> Result<T, String> {
        serde_json::from_str(raw).map_err(|err| format!("json parse error: {err}"))
    }

    /// Serializes `value` into a compact JSON string.
    pub fn stringify<T: serde::Serialize>(value: &T) -> Result<String, String> {
        serde_json::to_string(value).map_err(|err| format!("json encode error: {err}"))
    }
}

/// Stateful guest plugin trait adapted by [`export_viewer_plugin!`].
///
/// Implementors receive `&mut self` across `init` and `on_event` without writing
/// static interior-mutability boilerplate.
pub trait ViewerPlugin: Default + Send + 'static {
    fn init(&mut self, info: types::InitInfo) -> Result<(), String>;
    fn on_event(&mut self, event: types::ViewerEvent);
}

/// Exports a [`ViewerPlugin`] implementation as a `spatial:viewer/plugin@1.0.0` component.
///
/// On `wasm32`, this expands to the WIT component export glue backed by a safe
/// `std::sync::Mutex`. On native targets, it statically asserts trait bounds without
/// emitting conflicting C symbols so guest crates pass `cargo test` and `cargo clippy`.
#[macro_export]
macro_rules! export_viewer_plugin {
    ($plugin:ty) => {
        #[cfg(target_arch = "wasm32")]
        #[allow(clippy::all)]
        mod __spatial_viewer_plugin_export {
            use super::*;
            use std::sync::Mutex;

            static PLUGIN_STATE: Mutex<Option<$plugin>> = Mutex::new(None);

            struct Component;

            impl $crate::wit::Guest for Component {
                fn init(info: $crate::types::InitInfo) -> Result<(), String> {
                    let mut guard = PLUGIN_STATE
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    let mut plugin = <$plugin as Default>::default();
                    plugin.init(info)?;
                    *guard = Some(plugin);
                    Ok(())
                }

                fn on_event(event: $crate::types::ViewerEvent) {
                    let mut guard = PLUGIN_STATE
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner());
                    if let Some(plugin) = guard.as_mut() {
                        plugin.on_event(event);
                    }
                }
            }

            $crate::wit::export!(Component with_types_in $crate::wit);
        }

        #[cfg(not(target_arch = "wasm32"))]
        const _: fn() = || {
            fn _assert_viewer_plugin<T: $crate::ViewerPlugin>() {}
            _assert_viewer_plugin::<$plugin>();
        };
    };
}

#[cfg(feature = "morph")]
pub mod morph;
#[cfg(feature = "scenery")]
pub mod scenery;
