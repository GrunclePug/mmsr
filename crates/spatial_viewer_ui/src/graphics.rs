//! Viewer lighting preferences and the renderer's report for Settings.

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Resource, Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphicsSettings {
    /// Use shadow maps for raster surfaces, including water.
    pub shadows: bool,
    solari: bool,
    // A launch request must not become a preference when another setting changes.
    #[serde(skip)]
    launch_solari: bool,
}

impl Default for GraphicsSettings {
    fn default() -> Self {
        Self {
            shadows: true,
            solari: false,
            launch_solari: false,
        }
    }
}

impl GraphicsSettings {
    pub fn with_launch_solari(mut self, requested: bool) -> Self {
        self.launch_solari = requested;
        self
    }

    /// The choice shown in Settings, even when this device can only use raster.
    pub fn solari_requested(&self) -> bool {
        self.solari || self.launch_solari
    }

    pub fn toggle_solari(&mut self) {
        self.solari = !self.solari_requested();
        self.launch_solari = false;
    }
}

/// The adapter and lighting actually in use. Never written to the settings file.
#[derive(Resource, Debug, PartialEq, Eq)]
pub struct GraphicsStatus {
    pub gpu_name: String,
    /// A build or hardware limitation. Scene changes can never clear it.
    pub solari_unavailable: Option<&'static str>,
    pub lighting: &'static str,
}

impl Default for GraphicsStatus {
    fn default() -> Self {
        Self {
            gpu_name: String::new(),
            solari_unavailable: Some("Checking GPU support"),
            lighting: "Checking GPU support",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_launch_request_is_local_until_the_lighting_choice_is_edited() {
        let mut settings = GraphicsSettings::default().with_launch_solari(true);
        assert!(settings.solari_requested());
        settings.shadows = false;
        assert_eq!(
            serde_json::to_value(settings).unwrap(),
            serde_json::json!({"shadows": false, "solari": false}),
        );
        settings.toggle_solari();
        assert!(!settings.solari_requested());
        settings.toggle_solari();
        assert!(settings.solari_requested());
        assert_eq!(
            serde_json::to_value(settings).unwrap(),
            serde_json::json!({"shadows": false, "solari": true}),
        );
    }
}
