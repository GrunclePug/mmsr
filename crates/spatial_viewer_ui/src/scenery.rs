//! Viewer-owned controls for the scenery plugin. Transient simulation state,
//! dialog results and renderer capabilities never go into saved preferences.

use std::path::PathBuf;

use bevy::prelude::*;
use serde::{Deserialize, Serialize};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Background {
    #[default]
    Off,
    Sky,
    Panorama,
    Image,
}

impl Background {
    pub fn uses_file(self) -> bool {
        matches!(self, Self::Panorama | Self::Image)
    }
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum Preset {
    #[default]
    Lagoon,
    Sunset,
    Alpine,
    Midnight,
    BloodMoon,
}

pub(crate) const PRESETS: [(Preset, &str); 5] = [
    (Preset::Lagoon, "Lagoon"),
    (Preset::Sunset, "Sunset"),
    (Preset::Alpine, "Alpine"),
    (Preset::Midnight, "Midnight"),
    (Preset::BloodMoon, "Blood Moon"),
];

#[derive(Resource, Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct ScenerySettings {
    pub background: Background,
    pub image: Option<PathBuf>,
    /// Horizontal rotation, in degrees, for an equirectangular panorama.
    pub rotation: f32,
    /// sRGB colors, independent of the HUD palette.
    pub sky: [u8; 3],
    pub sun: [u8; 3],
    pub shadow: [u8; 3],
    pub sea: [u8; 3],
    pub azimuth: f32,
    pub elevation: f32,
    pub sunlight: f32,
    pub clouds: f32,
    pub shadows: bool,
    pub terrain: bool,
    pub water: bool,
    /// Offset from the bottom of the layout, in billboard widths.
    pub tide: f32,
    pub waves: f32,
    pub physics: bool,
    /// Acceleration in world units / s². Positive pulls down.
    pub gravity: f32,
    pub collisions: bool,
    pub solari: bool,
    /// Enlarged cratered crimson blood moon with dark gothic night aura.
    pub blood_moon: bool,
    /// Japanese sakura trees, lake Torii gate, glowing lanterns and drifting petals.
    pub sakura: bool,
}

impl Default for ScenerySettings {
    fn default() -> Self {
        Self {
            background: Background::Off,
            image: None,
            rotation: 0.0,
            sky: [59, 146, 207],
            sun: [255, 231, 179],
            shadow: [94, 139, 187],
            sea: [23, 137, 142],
            azimuth: 204.0,
            elevation: 30.0,
            sunlight: 1.0,
            clouds: 0.48,
            shadows: true,
            terrain: true,
            water: true,
            tide: 0.0,
            waves: 0.55,
            physics: false,
            gravity: 9.81,
            collisions: true,
            solari: false,
            blood_moon: false,
            sakura: false,
        }
    }
}

impl ScenerySettings {
    /// Both the pause screen and the guest reflect edits from either panel.
    pub fn current_preset(&self) -> Option<Preset> {
        if self.background != Background::Sky {
            return None;
        }
        let mut probe = self.clone();
        PRESETS.into_iter().find_map(|(preset, _)| {
            probe.apply_preset(preset);
            (probe == *self).then_some(preset)
        })
    }

    /// Change the scene without losing the last file choice or renderer.
    pub fn apply_preset(&mut self, preset: Preset) {
        *self = Self {
            background: Background::Sky,
            image: self.image.take(),
            rotation: self.rotation,
            solari: self.solari,
            physics: true,
            ..default()
        };
        match preset {
            Preset::Lagoon => {}
            Preset::Sunset => {
                self.sky = [98, 82, 158];
                self.sun = [255, 143, 77];
                self.shadow = [111, 78, 139];
                self.sea = [62, 87, 126];
                self.elevation = 6.0;
                self.azimuth = 243.0;
                self.clouds = 0.64;
                self.waves = 0.35;
            }
            Preset::Alpine => {
                self.sky = [61, 119, 183];
                self.sun = [255, 248, 219];
                self.shadow = [132, 154, 192];
                self.elevation = 37.0;
                self.sunlight = 1.25;
                self.water = false;
            }
            Preset::Midnight => {
                self.sky = [10, 15, 48];
                self.sun = [158, 199, 255];
                self.shadow = [40, 51, 110];
                self.sea = [19, 38, 75];
                self.elevation = 12.0;
                self.sunlight = 0.12;
                self.clouds = 0.24;
                self.waves = 0.24;
                self.gravity = 1.62;
            }
            Preset::BloodMoon => {
                self.sky = [14, 8, 30];
                self.sun = [255, 42, 66];
                self.shadow = [78, 36, 84];
                self.sea = [14, 5, 22];
                self.azimuth = 204.0;
                self.elevation = 16.5;
                self.sunlight = 0.30;
                self.clouds = 0.24;
                self.waves = 0.18;
                self.gravity = 1.62;
                self.blood_moon = true;
                self.sakura = true;
            }
        }
    }

    pub fn enabled(&self) -> bool {
        self.background != Background::Off
    }

    /// Bounds shared by UI controls and settings loaded from disk.
    pub fn sanitize(&mut self) {
        self.rotation = self.rotation.clamp(0.0, 360.0);
        self.azimuth = self.azimuth.clamp(0.0, 360.0);
        self.elevation = self.elevation.clamp(0.0, 89.0);
        self.sunlight = self.sunlight.clamp(0.0, 2.0);
        self.clouds = self.clouds.clamp(0.0, 1.0);
        self.tide = self.tide.clamp(-3.0, 3.0);
        self.waves = self.waves.clamp(0.0, 2.0);
        self.gravity = self.gravity.clamp(-20.0, 40.0);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneryTool {
    Ignite,
    Douse,
    Toss,
    Ripple,
    Restore,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneryView {
    Horizon,
    Overlook,
    Return,
}

#[derive(Message, Debug, Clone, Copy, PartialEq, Eq)]
pub enum SceneryRequest {
    ChooseImage,
    Tool(SceneryTool),
    View(SceneryView),
}

#[derive(Resource, Debug, Default, PartialEq)]
pub struct SceneryStatus {
    pub choosing: bool,
    pub can_return: bool,
    pub tools_paused: bool,
    pub solari_available: bool,
    pub lighting: String,
    pub simulation: String,
    pub image: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn old_settings_are_inert_and_saved_preferences_round_trip() {
        let mut scene: ScenerySettings = serde_json::from_str("{}").unwrap();
        assert!(!scene.enabled());
        scene.image = Some("horizon.png".into());
        scene.solari = true;
        for preset in [
            Preset::Sunset,
            Preset::Alpine,
            Preset::Midnight,
            Preset::BloodMoon,
            Preset::Lagoon,
        ] {
            scene.apply_preset(preset);
            assert!(scene.enabled() && scene.physics && scene.solari);
            assert_eq!(scene.image, Some("horizon.png".into()));
            let mut loaded: ScenerySettings =
                serde_json::from_str(&serde_json::to_string(&scene).unwrap()).unwrap();
            loaded.sanitize();
            assert_eq!(loaded, scene);
        }
    }

    #[test]
    fn external_preferences_cannot_exceed_slider_ranges() {
        let mut scene: ScenerySettings = serde_json::from_str(
            r#"{"tide":-100,"waves":-1,"gravity":300,"sunlight":4,"elevation":90}"#,
        )
        .unwrap();
        scene.sanitize();
        assert_eq!((scene.tide, scene.waves, scene.gravity), (-3.0, 0.0, 40.0));
        assert_eq!((scene.sunlight, scene.elevation), (2.0, 89.0));
    }
}
