//! The experimental features screen of the pause menu: opt-in Gaussian splat
//! rendering and NVIDIA DLSS (Super Resolution and Ray Reconstruction), plus
//! HDR and tonemapping controls.
//!
//! Both features default to off so the viewer keeps the standard BC7 billboard
//! renderer with zero extra VRAM or GPU passes until opted into.

use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::prelude::*;

use crate::hud_style::{HudKey, LabelInk, TextRole};
use crate::menu_style::{
    key_node, menu_chassis, spawn_key, spawn_key_row, spawn_labeled_slider, spawn_menu_head,
    spawn_menu_key, spawn_menu_text, spawn_toggle_row, spawn_tray, ActiveMenuSlider, KeyRow,
    MenuInk, MenuText, PANEL_GAP,
};
use crate::{
    dragged_sliders, set_button_color, set_disabled_switch, set_field, set_text_if_neq,
    ButtonInteractionQuery, MenuSliderQuery, PauseMenuState, PauseScreen, UiButtonColorQuery,
    UiPanelQuery, UiTextQuery, ViewerNotices, ViewerUiButton, ViewerUiPanel, ViewerUiText,
};

const DIMMED_ALPHA: f32 = 0.35;
const WHEEL_LINE_PIXELS: f32 = 28.0;

/// Text on the Experimental screen that dims while Gaussian splats are off.
#[derive(Component, Clone, Copy)]
pub struct DimmedWhileSplatsOff;

/// Text on the Experimental screen that dims while DLSS 5 Neural Rendering is off.
#[derive(Component, Clone, Copy)]
pub struct DimmedWhileDlss5Off;

/// Marker on the scrollable body container of the Experimental screen.
#[derive(Component, Clone, Copy)]
pub struct ExperimentalScrollList;

/// Marker on the inner content column of the Experimental screen.
#[derive(Component, Clone, Copy)]
pub struct ExperimentalScrollContent;

pub const DEFAULT_SPLAT_BUDGET_MIB: u32 = 6144;
pub const DEFAULT_SPLAT_GAUSSIANS_PER_PIXEL: f32 = 8.0;
pub const MIN_SPLAT_GAUSSIANS_PER_PIXEL: f32 = 1.0;
pub const MAX_SPLAT_GAUSSIANS_PER_PIXEL: f32 = 24.0;

pub const DEFAULT_SPLAT_FILL_RADIUS: u32 = 8;
pub const MAX_SPLAT_FILL_RADIUS: u32 = 32;

pub const MIN_DLSS5_PASSES: u32 = 1;
pub const MAX_DLSS5_PASSES: u32 = 8;
pub const DEFAULT_DLSS5_PASSES: u32 = 1;
pub const DEFAULT_DLSS5_INTENSITY: f32 = 1.0;

/// Style preset for DLSS 5 Neural Rendering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Dlss5Style {
    Off,
    #[default]
    Natural,
    Cinematic,
}

impl Dlss5Style {
    pub const ALL: [Self; 3] = [Self::Off, Self::Natural, Self::Cinematic];

    pub fn parse(value: &str) -> Option<Self> {
        Some(match value.trim().to_ascii_lowercase().as_str() {
            "off" | "none" | "0" => Self::Off,
            "natural" | "1" => Self::Natural,
            "cinematic" | "2" => Self::Cinematic,
            _ => return None,
        })
    }

    pub fn cli_name(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Natural => "natural",
            Self::Cinematic => "cinematic",
        }
    }

    pub fn display_label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Natural => "Natural",
            Self::Cinematic => "Cinematic",
        }
    }

    pub fn raw_id(self) -> u32 {
        match self {
            Self::Off => 0,
            Self::Natural => 1,
            Self::Cinematic => 2,
        }
    }
}

/// The settings of the Experimental screen that a slider changes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExperimentalSlider {
    SplatDetail,
    SplatFill,
    Dlss5Passes,
    Dlss5Strength,
}

impl ExperimentalSlider {
    /// Lowest and highest value, and how many equal steps lie between them.
    fn range(self) -> (f32, f32, f32) {
        match self {
            Self::SplatDetail => (
                MIN_SPLAT_GAUSSIANS_PER_PIXEL,
                MAX_SPLAT_GAUSSIANS_PER_PIXEL,
                MAX_SPLAT_GAUSSIANS_PER_PIXEL - MIN_SPLAT_GAUSSIANS_PER_PIXEL,
            ),
            Self::SplatFill => {
                let max = MAX_SPLAT_FILL_RADIUS as f32;
                (0.0, max, max / 2.0)
            }
            Self::Dlss5Passes => {
                let (min, max) = (MIN_DLSS5_PASSES as f32, MAX_DLSS5_PASSES as f32);
                (min, max, max - min)
            }
            Self::Dlss5Strength => (0.0, 1.0, 10.0),
        }
    }
}

/// Tonemapping curves accepted by `--tonemapping` and the Experimental screen.
pub const TONEMAPPING_NAMES: [&str; 8] = [
    "none",
    "reinhard",
    "reinhard-luminance",
    "aces",
    "agx",
    "somewhat-boring",
    "tony",
    "blender",
];

/// Sample pass preset for the stochastic Gaussian splat renderer.
///
/// Higher pass counts lower per-frame stochastic noise at the cost of image
/// buffer VRAM and resolve time.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SplatQualityMode {
    Performance,
    #[default]
    Quality,
    Ultra,
}

impl SplatQualityMode {
    pub const ALL: [Self; 3] = [Self::Performance, Self::Quality, Self::Ultra];

    /// Independent stochastic sample passes averaged per pixel.
    pub fn pass_count(self) -> u32 {
        match self {
            Self::Performance => 8,
            Self::Quality => 16,
            Self::Ultra => 32,
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Performance => "performance",
            Self::Quality => "quality",
            Self::Ultra => "ultra",
        }
    }

    pub fn display_label(self) -> &'static str {
        match self {
            Self::Performance => "Perf (8 passes)",
            Self::Quality => "Quality (16 passes)",
            Self::Ultra => "Ultra (32 passes)",
        }
    }

    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "performance" | "perf" => Some(Self::Performance),
            "quality" => Some(Self::Quality),
            "ultra" => Some(Self::Ultra),
            _ => None,
        }
    }
}

/// How DLSS trades internal render resolution against image quality.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DlssQuality {
    /// No DLSS upscaling or denoising.
    #[default]
    Off,
    /// Full render resolution, denoising and antialiasing only.
    Dlaa,
    /// Let DLSS choose from the output resolution.
    Auto,
    Quality,
    Balanced,
    Performance,
    UltraPerformance,
}

impl DlssQuality {
    pub const ALL: [Self; 7] = [
        Self::Off,
        Self::Dlaa,
        Self::Auto,
        Self::Quality,
        Self::Balanced,
        Self::Performance,
        Self::UltraPerformance,
    ];

    pub fn parse(value: &str) -> Option<Self> {
        Some(match value.trim().to_ascii_lowercase().as_str() {
            "off" => Self::Off,
            "dlaa" => Self::Dlaa,
            "auto" => Self::Auto,
            "quality" => Self::Quality,
            "balanced" => Self::Balanced,
            "performance" => Self::Performance,
            "ultra-performance" | "ultraperformance" => Self::UltraPerformance,
            _ => return None,
        })
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::Off => "off",
            Self::Dlaa => "dlaa",
            Self::Auto => "auto",
            Self::Quality => "quality",
            Self::Balanced => "balanced",
            Self::Performance => "performance",
            Self::UltraPerformance => "ultra-performance",
        }
    }

    pub fn display_label(self) -> &'static str {
        match self {
            Self::Off => "Off",
            Self::Dlaa => "DLAA",
            Self::Auto => "Auto",
            Self::Quality => "Quality",
            Self::Balanced => "Balanced",
            Self::Performance => "Perf",
            Self::UltraPerformance => "Ultra Perf",
        }
    }

    pub fn is_enabled(self) -> bool {
        self != Self::Off
    }
}

/// Which NVIDIA NGX model reconstructs the frame.
#[derive(Resource, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum DlssFeature {
    #[default]
    SuperResolution,
    RayReconstruction,
}

impl DlssFeature {
    pub fn parse(value: &str) -> Option<Self> {
        Some(match value.trim().to_ascii_lowercase().as_str() {
            "sr" | "super-resolution" | "super_resolution" => Self::SuperResolution,
            "rr" | "ray-reconstruction" | "ray_reconstruction" => Self::RayReconstruction,
            _ => return None,
        })
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::SuperResolution => "Super Resolution",
            Self::RayReconstruction => "Ray Reconstruction",
        }
    }

    /// Fewest distinct jitter positions this model should cycle through.
    ///
    /// Super Resolution scales with the upscale ratio above this floor; Ray
    /// Reconstruction recommends at least 32 phases at every ratio.
    pub fn min_jitter_phases(self) -> u32 {
        match self {
            Self::SuperResolution => 8,
            Self::RayReconstruction => 32,
        }
    }
}

/// Tonemapping curve used when the scene camera renders through an HDR target.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExperimentalTonemapping {
    /// Leave colours ungraded, matching the non-HDR path.
    #[default]
    None,
    TonyMcMapface,
    Reinhard,
    ReinhardLuminance,
    AcesFitted,
    AgX,
    SomewhatBoringDisplayTransform,
    BlenderFilmic,
}

impl ExperimentalTonemapping {
    pub const ALL: [Self; 8] = [
        Self::None,
        Self::TonyMcMapface,
        Self::Reinhard,
        Self::ReinhardLuminance,
        Self::AcesFitted,
        Self::AgX,
        Self::SomewhatBoringDisplayTransform,
        Self::BlenderFilmic,
    ];

    pub fn parse(value: &str) -> Option<Self> {
        Some(match value.trim().to_ascii_lowercase().as_str() {
            "none" => Self::None,
            "tony" => Self::TonyMcMapface,
            "reinhard" => Self::Reinhard,
            "reinhard-luminance" => Self::ReinhardLuminance,
            "aces" => Self::AcesFitted,
            "agx" => Self::AgX,
            "somewhat-boring" => Self::SomewhatBoringDisplayTransform,
            "blender" => Self::BlenderFilmic,
            _ => return None,
        })
    }

    pub fn cli_name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::TonyMcMapface => "tony",
            Self::Reinhard => "reinhard",
            Self::ReinhardLuminance => "reinhard-luminance",
            Self::AcesFitted => "aces",
            Self::AgX => "agx",
            Self::SomewhatBoringDisplayTransform => "somewhat-boring",
            Self::BlenderFilmic => "blender",
        }
    }

    pub fn display_label(self) -> &'static str {
        match self {
            Self::None => "None (ungraded)",
            Self::TonyMcMapface => "TonyMcMapface",
            Self::Reinhard => "Reinhard",
            Self::ReinhardLuminance => "Reinhard Luminance",
            Self::AcesFitted => "ACES Fitted",
            Self::AgX => "AgX",
            Self::SomewhatBoringDisplayTransform => "Somewhat Boring",
            Self::BlenderFilmic => "Blender Filmic",
        }
    }

    pub fn next(self) -> Self {
        let index = Self::ALL
            .iter()
            .position(|candidate| *candidate == self)
            .unwrap_or(0);
        Self::ALL[(index + 1) % Self::ALL.len()]
    }
}

/// Hardware capabilities and live runtime state reported by the viewer back to
/// the Experimental screen.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ExperimentalStatus {
    /// True once the GPU device has been inspected for 64-bit atomics.
    pub splat_probed: bool,
    /// GPU supports `SHADER_INT64` and `SHADER_INT64_ATOMIC_MIN_MAX`.
    pub splat_supported: bool,
    /// Resident `.splat` images currently uploaded to the GPU.
    pub splat_resident_images: usize,
    /// Images in the current catalog that lacked a readable `.splat` sidecar.
    pub splat_missing_sidecars: usize,
    /// True when the viewer binary was compiled with `--features dlss`.
    pub dlss_compiled: bool,
    /// Negotiated GPU and NGX runtime support DLSS Super Resolution.
    pub dlss_sr_supported: bool,
    /// Negotiated GPU and NGX runtime support DLSS Ray Reconstruction.
    pub dlss_rr_supported: bool,
    /// Why DLSS cannot run on this build or device, when unavailable.
    pub dlss_unavailable_reason: Option<String>,
    /// Active DLSS resolutions `(render, upscaled, feature)` when driving.
    pub dlss_active: Option<(UVec2, UVec2, DlssFeature)>,
    /// Runtime error latched by the DLSS node if feature creation failed.
    pub dlss_runtime_error: Option<String>,
    /// True when the local DLSS 5 Neural Rendering runtime and model weights are present.
    pub dlss5_available: bool,
    /// Vulkan device name reported by the DLSS 5 engine once initialized.
    pub dlss5_device_name: Option<String>,
    /// Why DLSS 5 cannot run, when unavailable.
    pub dlss5_unavailable_reason: Option<String>,
    /// Number of DLSS 5 passes running per frame (0 when inactive).
    pub dlss5_active_passes: u32,
    /// Last measured DLSS 5 execution time in tenths of a millisecond.
    pub dlss5_last_ms_tenths: u32,
    /// Runtime error latched by the DLSS 5 node if execution failed.
    pub dlss5_runtime_error: Option<String>,
}

/// Resolved DLSS routing derived from [`ExperimentalSettings`].
///
/// Computed in one place so the camera setup, splat pipeline, composite pass,
/// DLSS render node, and UI status text can never disagree.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EffectiveDlss {
    pub quality: DlssQuality,
    pub feature: DlssFeature,
    /// Upscale the entire 3D view (`ViewTarget` + prepasses) through DLSS.
    pub view_upscaling: bool,
    /// Upscale only the splat compute layer (splats on, DLSS on, HDR off).
    pub layer_upscaling: bool,
    /// Explanation when a requested mode or model had to fall back.
    pub fallback_note: Option<&'static str>,
}

impl EffectiveDlss {
    pub const OFF: Self = Self {
        quality: DlssQuality::Off,
        feature: DlssFeature::SuperResolution,
        view_upscaling: false,
        layer_upscaling: false,
        fallback_note: None,
    };

    pub fn is_active(self) -> bool {
        self.quality.is_enabled() && (self.view_upscaling || self.layer_upscaling)
    }
}

/// Opt-in experimental rendering settings controlled from the Experimental
/// screen and matching CLI flags.
#[derive(Resource, Clone, Debug, PartialEq)]
pub struct ExperimentalSettings {
    /// Draw catalog images with stochastic 2D Gaussian splats instead of BC7
    /// billboard textures.
    pub gaussian_splats: bool,
    pub splat_quality: SplatQualityMode,
    /// Target gaussians splatted per covered screen pixel.
    pub splat_gaussians_per_pixel: f32,
    /// Interior hole-fill radius in output pixels (0 disables fill).
    pub splat_fill_radius: u32,
    /// Apply sub-pixel Halton camera jitter.
    pub splat_jitter: bool,
    /// Explicit override for splat temporal history blend in `[0, 1)`.
    /// `None` uses the automatic default (0.9 native, 0.0 under DLSS).
    pub splat_history_blend_override: Option<f32>,
    /// VRAM ceiling in MiB for the resident gaussian storage buffer.
    pub splat_budget_mib: u32,
    /// Requested DLSS preset (`Off` by default).
    pub dlss_quality: DlssQuality,
    /// Requested DLSS model (Super Resolution or Ray Reconstruction).
    pub dlss_feature: DlssFeature,
    /// Enable DLSS 5 Neural Rendering post-pass (viewer-owned).
    pub dlss5_enabled: bool,
    /// Number of sequential DLSS 5 passes applied per frame (`1..=8`).
    pub dlss5_passes: u32,
    /// The passes a held slider points at, applied when it is released.
    pub dlss5_dragged_passes: Option<u32>,
    /// Neural Rendering look/style preset.
    pub dlss5_style: Dlss5Style,
    /// Blend strength of the neural residual (`0.0..=1.0`).
    pub dlss5_intensity: f32,
    /// Use motion-reprojected neural temporal history across frames.
    pub dlss5_temporal: bool,
    /// Render the scene camera through an HDR (`Rgba16Float`) intermediate
    /// target. Required for whole-view DLSS and Ray Reconstruction.
    pub hdr: bool,
    /// Tonemapping curve applied when `hdr` is enabled.
    pub tonemapping: ExperimentalTonemapping,
    /// Live hardware support and runtime status populated by the viewer.
    pub status: ExperimentalStatus,
}

impl Default for ExperimentalSettings {
    fn default() -> Self {
        Self {
            gaussian_splats: false,
            splat_quality: SplatQualityMode::default(),
            splat_gaussians_per_pixel: DEFAULT_SPLAT_GAUSSIANS_PER_PIXEL,
            splat_fill_radius: DEFAULT_SPLAT_FILL_RADIUS,
            splat_jitter: true,
            splat_history_blend_override: None,
            splat_budget_mib: DEFAULT_SPLAT_BUDGET_MIB,
            dlss_quality: DlssQuality::Off,
            dlss_feature: DlssFeature::SuperResolution,
            dlss5_enabled: false,
            dlss5_passes: DEFAULT_DLSS5_PASSES,
            dlss5_dragged_passes: None,
            dlss5_style: Dlss5Style::Natural,
            dlss5_intensity: DEFAULT_DLSS5_INTENSITY,
            dlss5_temporal: true,
            hdr: false,
            tonemapping: ExperimentalTonemapping::None,
            status: ExperimentalStatus::default(),
        }
    }
}

impl ExperimentalSettings {
    /// Whether Gaussian splatting can currently be enabled on this GPU.
    pub fn splats_available(&self) -> bool {
        !self.status.splat_probed || self.status.splat_supported
    }

    /// Whether Gaussian splatting is both opted into and supported by the GPU.
    pub fn splats_active(&self) -> bool {
        self.gaussian_splats && self.splats_available()
    }

    /// Whether DLSS Super Resolution is compiled in and supported by this GPU.
    pub fn dlss_available(&self) -> bool {
        self.status.dlss_compiled && self.status.dlss_sr_supported
    }

    /// Whether DLSS 5 Neural Rendering runtime and model weights are ready.
    pub fn dlss5_available(&self) -> bool {
        self.status.dlss5_available
    }

    /// Whether DLSS 5 Neural Rendering is enabled and available.
    pub fn dlss5_active(&self) -> bool {
        self.dlss5_enabled && self.dlss5_available()
    }

    /// Human-readable reason DLSS 5 is unavailable.
    pub fn dlss5_unavailable_message(&self) -> String {
        if let Some(reason) = self.status.dlss5_unavailable_reason.as_deref() {
            return reason.to_owned();
        }
        "DLSS 5 runtime/model not installed. Run scripts/setup_sdks.sh (or setup_sdks.ps1)."
            .to_owned()
    }

    pub fn dlss5_status_summary(&self) -> String {
        if !self.dlss5_available() {
            let prefix = if self.dlss5_enabled {
                "Requested, unavailable: "
            } else {
                "Unavailable: "
            };
            return format!("{prefix}{}", self.dlss5_unavailable_message());
        }
        if let Some(error) = self.status.dlss5_runtime_error.as_deref() {
            return format!("Error (bypassed): {error}");
        }
        if self.dlss5_active() && self.status.dlss5_active_passes > 0 {
            let ms = self.status.dlss5_last_ms_tenths as f32 / 10.0;
            return format!(
                "Active: {}x {} ({ms:.1} ms)",
                self.status.dlss5_active_passes,
                self.dlss5_style.display_label()
            );
        }
        if self.dlss5_active() {
            return format!(
                "Starting {}x {}...",
                self.dlss5_passes.clamp(MIN_DLSS5_PASSES, MAX_DLSS5_PASSES),
                self.dlss5_style.display_label()
            );
        }
        if let Some(device) = self.status.dlss5_device_name.as_deref() {
            format!("Available ({device}) - Off")
        } else {
            "Available (RTX 40+ / Vulkan FP8) - Off".to_owned()
        }
    }

    /// Whether `slider` can change anything now: its feature is on.
    pub fn slider_enabled(&self, slider: ExperimentalSlider) -> bool {
        match slider {
            ExperimentalSlider::SplatDetail | ExperimentalSlider::SplatFill => self.splats_active(),
            ExperimentalSlider::Dlss5Passes | ExperimentalSlider::Dlss5Strength => {
                self.dlss5_active()
            }
        }
    }

    /// The setting `slider` shows: for the passes, the one being dragged to.
    fn slider_value(&self, slider: ExperimentalSlider) -> f32 {
        match slider {
            ExperimentalSlider::SplatDetail => self.splat_gaussians_per_pixel,
            ExperimentalSlider::SplatFill => self.splat_fill_radius as f32,
            ExperimentalSlider::Dlss5Passes => {
                self.dlss5_dragged_passes.unwrap_or(self.dlss5_passes) as f32
            }
            ExperimentalSlider::Dlss5Strength => self.dlss5_intensity,
        }
    }

    pub fn slider_percent(&self, slider: ExperimentalSlider) -> f32 {
        let (min, max, _) = slider.range();
        ((self.slider_value(slider) - min) / (max - min)).clamp(0.0, 1.0) * 100.0
    }

    pub fn slider_text(&self, slider: ExperimentalSlider) -> String {
        let value = self.slider_value(slider);
        match slider {
            ExperimentalSlider::SplatDetail => format!("{value:.0} splats/px"),
            ExperimentalSlider::SplatFill if value == 0.0 => "Off".to_owned(),
            ExperimentalSlider::SplatFill => format!("{value:.0} px"),
            ExperimentalSlider::Dlss5Passes => format!("{value:.0}x"),
            ExperimentalSlider::Dlss5Strength => format!("{:.0}%", value * 100.0),
        }
    }

    /// Moves `slider`'s setting to a position along its track. The passes
    /// wait in [`Self::dlss5_dragged_passes`] for the release: every change
    /// drops the neural history, and high counts cost many passes a frame.
    fn set_from_slider(&mut self, slider: ExperimentalSlider, normalized_x: f32) {
        let (min, max, steps) = slider.range();
        let value = min + (normalized_x.clamp(0.0, 1.0) * steps).round() / steps * (max - min);
        match slider {
            ExperimentalSlider::SplatDetail => self.splat_gaussians_per_pixel = value,
            ExperimentalSlider::SplatFill => self.splat_fill_radius = value.round() as u32,
            ExperimentalSlider::Dlss5Passes => {
                self.dlss5_dragged_passes = Some(value.round() as u32);
            }
            ExperimentalSlider::Dlss5Strength => self.dlss5_intensity = value,
        }
    }

    /// Resolves the requested DLSS mode/model against build support, hardware
    /// capabilities, and whether HDR whole-view upscaling is enabled.
    pub fn effective_dlss(&self) -> EffectiveDlss {
        if !self.dlss_quality.is_enabled() {
            return EffectiveDlss::OFF;
        }
        if !self.dlss_available() {
            return EffectiveDlss::OFF;
        }
        let splats = self.splats_active();
        let (view_upscaling, layer_upscaling, path_note) = match (splats, self.hdr) {
            (_, true) => (true, false, None),
            (true, false) => (false, true, None),
            (false, false) => {
                return EffectiveDlss {
                    quality: DlssQuality::Off,
                    feature: DlssFeature::SuperResolution,
                    view_upscaling: false,
                    layer_upscaling: false,
                    fallback_note: Some(
                        "DLSS with billboards requires Whole-view HDR; enable HDR or turn DLSS off.",
                    ),
                };
            }
        };
        let (feature, feature_note) = match self.dlss_feature {
            DlssFeature::SuperResolution => (DlssFeature::SuperResolution, None),
            DlssFeature::RayReconstruction if !view_upscaling => (
                DlssFeature::SuperResolution,
                Some("Ray Reconstruction needs Whole-view HDR; using Super Resolution."),
            ),
            DlssFeature::RayReconstruction if !self.status.dlss_rr_supported => (
                DlssFeature::SuperResolution,
                Some("Ray Reconstruction is unsupported on this device; using Super Resolution."),
            ),
            DlssFeature::RayReconstruction => (DlssFeature::RayReconstruction, None),
        };
        EffectiveDlss {
            quality: self.dlss_quality,
            feature,
            view_upscaling,
            layer_upscaling,
            fallback_note: path_note.or(feature_note),
        }
    }

    /// Human-readable reason DLSS is unavailable, if it cannot run.
    pub fn dlss_unavailable_message(&self) -> String {
        if let Some(reason) = self.status.dlss_unavailable_reason.as_deref() {
            return reason.to_owned();
        }
        if !self.status.dlss_compiled {
            return "Built without the 'dlss' Cargo feature (requires NVIDIA DLSS SDK, Vulkan SDK, and clang)."
                .to_owned();
        }
        "No compatible NVIDIA RTX GPU or NGX DLSS runtime detected.".to_owned()
    }

    pub fn splat_status_summary(&self) -> String {
        if self.status.splat_probed && !self.status.splat_supported {
            return "Unavailable: GPU lacks 64-bit atomic min/max (SHADER_INT64_ATOMIC_MIN_MAX)."
                .to_owned();
        }
        if !self.gaussian_splats {
            return "Off (using standard BC7 billboards)".to_owned();
        }
        if self.status.splat_missing_sidecars > 0 {
            format!(
                "Active: {} resident, {} missing .splat sidecars (run splat_encode)",
                self.status.splat_resident_images, self.status.splat_missing_sidecars
            )
        } else {
            format!("Active: {} resident", self.status.splat_resident_images)
        }
    }

    pub fn dlss_status_summary(&self) -> String {
        if !self.dlss_available() {
            let prefix = if self.dlss_quality.is_enabled() {
                "Requested, unavailable: "
            } else {
                "Unavailable: "
            };
            return format!("{prefix}{}", self.dlss_unavailable_message());
        }
        if let Some(error) = self.status.dlss_runtime_error.as_deref() {
            return format!("Fallback to native: {error}");
        }
        let effective = self.effective_dlss();
        if let Some((render, upscaled, feature)) = self.status.dlss_active {
            let scope = if effective.view_upscaling {
                "whole view"
            } else {
                "splat layer"
            };
            let mut line = format!(
                "Active: {} {} ({scope}) - {}x{} to {}x{}",
                feature.label(),
                effective.quality.display_label(),
                render.x,
                render.y,
                upscaled.x,
                upscaled.y
            );
            if let Some(note) = effective.fallback_note {
                line.push('\n');
                line.push_str(note);
            }
            return line;
        }
        if let Some(note) = effective.fallback_note {
            return note.to_owned();
        }
        if effective.is_active() {
            return format!(
                "Starting {} ({})...",
                effective.feature.label(),
                effective.quality.display_label()
            );
        }
        let caps = if self.status.dlss_rr_supported {
            "SR + RR"
        } else {
            "SR"
        };
        format!("Available ({caps}) - Off")
    }

    pub fn tonemapping_button_label(&self) -> String {
        format!("Tonemapping: {}", self.tonemapping.display_label())
    }
}

/// Viewer-owned DLSS controls live exclusively on the Experimental pause screen.
fn spawn_dlss_tray(body: &mut ChildSpawnerCommands) {
    spawn_tray(body, Some("DLSS")).with_children(|tray| {
        spawn_menu_text(
            tray,
            ViewerUiText::ExperimentalDlssStatus,
            MenuInk::SECONDARY,
        );
        spawn_key_row(
            tray,
            &[
                (ViewerUiButton::SetDlssQuality(DlssQuality::Off), "Off"),
                (ViewerUiButton::SetDlssQuality(DlssQuality::Dlaa), "DLAA"),
                (ViewerUiButton::SetDlssQuality(DlssQuality::Auto), "Auto"),
                (
                    ViewerUiButton::SetDlssQuality(DlssQuality::Quality),
                    "Quality",
                ),
            ],
            KeyRow::Segmented,
        );
        spawn_key_row(
            tray,
            &[
                (
                    ViewerUiButton::SetDlssQuality(DlssQuality::Balanced),
                    "Balanced",
                ),
                (
                    ViewerUiButton::SetDlssQuality(DlssQuality::Performance),
                    "Perf",
                ),
                (
                    ViewerUiButton::SetDlssQuality(DlssQuality::UltraPerformance),
                    "Ultra Perf",
                ),
            ],
            KeyRow::Segmented,
        );
        spawn_key_row(
            tray,
            &[
                (
                    ViewerUiButton::SetDlssFeature(DlssFeature::SuperResolution),
                    "Super Resolution",
                ),
                (
                    ViewerUiButton::SetDlssFeature(DlssFeature::RayReconstruction),
                    "Ray Reconstruction",
                ),
            ],
            KeyRow::Segmented,
        );
    });
}

fn spawn_dlss5_tray(body: &mut ChildSpawnerCommands) {
    spawn_tray(body, Some("DLSS 5 Neural Rendering")).with_children(|tray| {
        spawn_toggle_row(
            tray,
            ViewerUiButton::ToggleDlss5,
            ViewerUiText::ExperimentalDlss5Mark,
            "Enable DLSS 5 Neural Rendering",
            (),
        );
        spawn_menu_text(
            tray,
            ViewerUiText::ExperimentalDlss5Status,
            MenuInk::SECONDARY,
        );
        spawn_key_row(
            tray,
            &[
                (ViewerUiButton::SetDlss5Style(Dlss5Style::Off), "Off"),
                (
                    ViewerUiButton::SetDlss5Style(Dlss5Style::Natural),
                    "Natural",
                ),
                (
                    ViewerUiButton::SetDlss5Style(Dlss5Style::Cinematic),
                    "Cinematic",
                ),
            ],
            KeyRow::Segmented,
        );
        spawn_slider_pair(
            tray,
            [
                (ExperimentalSlider::Dlss5Passes, "Passes"),
                (ExperimentalSlider::Dlss5Strength, "Strength"),
            ],
            DimmedWhileDlss5Off,
        );
        spawn_toggle_row(
            tray,
            ViewerUiButton::ToggleDlss5Temporal,
            ViewerUiText::ExperimentalDlss5TemporalMark,
            "Temporal history (motion reprojection)",
            DimmedWhileDlss5Off,
        );
    });
}

/// Two sliders side by side, each under its label, which dims with `dim`
/// while their feature is off, and its value.
fn spawn_slider_pair(
    parent: &mut ChildSpawnerCommands,
    sliders: [(ExperimentalSlider, &str); 2],
    dim: impl Component + Copy,
) {
    parent
        .spawn(Node {
            width: Val::Percent(100.0),
            display: Display::Grid,
            grid_template_columns: RepeatedGridTrack::flex(2, 1.0),
            column_gap: Val::Px(16.0),
            ..default()
        })
        .with_children(|pair| {
            for (slider, label) in sliders {
                spawn_labeled_slider(
                    pair,
                    (
                        Text::new(label),
                        MenuText::body(MenuInk::SECONDARY),
                        // Keeps both texts clear of the needle's cap.
                        Node {
                            margin: UiRect::bottom(Val::Px(5.0)),
                            ..default()
                        },
                        dim,
                    ),
                    (
                        Text::default(),
                        MenuText::new(TextRole::Mono, MenuInk::Readout),
                        ViewerUiText::ExperimentalSlider(slider),
                    ),
                    ViewerUiButton::SetExperimentalFromSlider(slider),
                    ViewerUiPanel::ExperimentalSliderFill(slider),
                );
            }
        });
}

/// A full-width key whose label `text_kind` names.
fn spawn_dynamic_button(
    parent: &mut ChildSpawnerCommands,
    action: ViewerUiButton,
    text_kind: ViewerUiText,
) {
    spawn_key(
        parent,
        HudKey::raised(),
        Node {
            width: Val::Percent(100.0),
            ..key_node()
        },
        action,
        (Text::default(), text_kind),
    );
}

pub(crate) fn spawn_experimental_screen(overlay: &mut ChildSpawnerCommands) {
    let panel = menu_chassis(ViewerUiPanel::PauseExperimental, 500.0);
    overlay.spawn(panel).with_children(|screen| {
        spawn_menu_head(screen, "Experimental", &[]);
        screen.spawn((
            Text::new("Opt-in rendering features. Defaults stay on standard billboards."),
            MenuText::body(MenuInk::MUTED),
        ));

        screen
            .spawn((
                Node {
                    width: Val::Percent(100.0),
                    flex_grow: 1.0,
                    flex_shrink: 1.0,
                    min_height: Val::Px(0.0),
                    flex_direction: FlexDirection::Column,
                    overflow: Overflow::scroll_y(),
                    ..default()
                },
                ScrollPosition::default(),
                ExperimentalScrollList,
            ))
            .with_children(|scroll| {
                scroll
                    .spawn((
                        Node {
                            width: Val::Percent(100.0),
                            flex_shrink: 0.0,
                            flex_direction: FlexDirection::Column,
                            row_gap: Val::Px(PANEL_GAP),
                            ..default()
                        },
                        ExperimentalScrollContent,
                    ))
                    .with_children(|body| {
                        spawn_tray(body, Some("Gaussian splats")).with_children(|tray| {
                            spawn_toggle_row(
                                tray,
                                ViewerUiButton::ToggleGaussianSplats,
                                ViewerUiText::ExperimentalSplatsMark,
                                "Use Gaussian splat renderer (.splat sidecars)",
                                (),
                            );
                            spawn_menu_text(
                                tray,
                                ViewerUiText::ExperimentalSplatStatus,
                                MenuInk::SECONDARY,
                            );
                            spawn_key_row(
                                tray,
                                &[
                                    (
                                        ViewerUiButton::SetSplatQuality(
                                            SplatQualityMode::Performance,
                                        ),
                                        SplatQualityMode::Performance.display_label(),
                                    ),
                                    (
                                        ViewerUiButton::SetSplatQuality(SplatQualityMode::Quality),
                                        SplatQualityMode::Quality.display_label(),
                                    ),
                                    (
                                        ViewerUiButton::SetSplatQuality(SplatQualityMode::Ultra),
                                        SplatQualityMode::Ultra.display_label(),
                                    ),
                                ],
                                KeyRow::Segmented,
                            );
                            spawn_slider_pair(
                                tray,
                                [
                                    (ExperimentalSlider::SplatDetail, "Detail"),
                                    (ExperimentalSlider::SplatFill, "Hole fill"),
                                ],
                                DimmedWhileSplatsOff,
                            );
                            spawn_toggle_row(
                                tray,
                                ViewerUiButton::ToggleSplatJitter,
                                ViewerUiText::ExperimentalSplatJitterMark,
                                "Sub-pixel camera jitter",
                                DimmedWhileSplatsOff,
                            );
                        });

                        spawn_dlss_tray(body);
                        spawn_dlss5_tray(body);

                        spawn_tray(body, Some("HDR & tonemapping")).with_children(|tray| {
                            spawn_toggle_row(
                                tray,
                                ViewerUiButton::ToggleExperimentalHdr,
                                ViewerUiText::ExperimentalHdrMark,
                                "Whole-view HDR target (Rgba16Float)",
                                (),
                            );
                            spawn_dynamic_button(
                                tray,
                                ViewerUiButton::CycleExperimentalTonemapping,
                                ViewerUiText::ExperimentalTonemappingLabel,
                            );
                        });
                    });
            });

        spawn_menu_key(screen, ViewerUiButton::PauseBack, "Back");
    });
}

pub fn handle_experimental_buttons(
    mut settings: ResMut<ExperimentalSettings>,
    mut notices: ResMut<ViewerNotices>,
    mouse_buttons: Option<Res<ButtonInput<MouseButton>>>,
    active_slider: Option<Res<ActiveMenuSlider>>,
    sliders: MenuSliderQuery,
    interaction_query: ButtonInteractionQuery,
) {
    let mut dragging_passes = false;
    for (button, fraction) in
        dragged_sliders(&sliders, mouse_buttons.as_deref(), active_slider.as_deref())
    {
        let ViewerUiButton::SetExperimentalFromSlider(slider) = button else {
            continue;
        };
        if settings.slider_enabled(slider) {
            dragging_passes |= slider == ExperimentalSlider::Dlss5Passes;
            settings.set_from_slider(slider, fraction);
        }
    }
    if let Some(passes) = settings.dlss5_dragged_passes.filter(|_| !dragging_passes) {
        settings.dlss5_dragged_passes = None;
        // Turned off or lost during the drag, the feature keeps what it had.
        if settings.slider_enabled(ExperimentalSlider::Dlss5Passes) {
            settings.dlss5_passes = passes;
        }
    }
    for (interaction, button) in &interaction_query {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match *button {
            ViewerUiButton::ToggleGaussianSplats => {
                if !settings.splats_available() {
                    notices.post(
                        "Gaussian splats require GPU 64-bit atomic min/max support; staying on billboards.",
                    );
                } else {
                    settings.gaussian_splats = !settings.gaussian_splats;
                }
            }
            ViewerUiButton::SetSplatQuality(mode) if settings.splats_active() => {
                settings.splat_quality = mode;
            }
            ViewerUiButton::ToggleSplatJitter if settings.splats_active() => {
                settings.splat_jitter = !settings.splat_jitter;
            }
            ViewerUiButton::SetDlssQuality(mode) => {
                if mode == DlssQuality::Off {
                    settings.dlss_quality = DlssQuality::Off;
                    settings.status.dlss_runtime_error = None;
                } else if !settings.dlss_available() {
                    let reason = settings.dlss_unavailable_message();
                    notices.post(format!("DLSS unavailable: {reason}"));
                } else {
                    settings.dlss_quality = mode;
                    settings.status.dlss_runtime_error = None;
                    // Whole-view HDR keeps meshes, billboards, and Ray
                    // Reconstruction coherent when enabling DLSS from the UI.
                    if !settings.hdr {
                        settings.hdr = true;
                    }
                }
            }
            ViewerUiButton::SetDlssFeature(feature) if settings.effective_dlss().is_active() => {
                if feature == DlssFeature::RayReconstruction && !settings.status.dlss_rr_supported {
                    notices.post(
                        "DLSS Ray Reconstruction is not supported on this device; using Super Resolution.",
                    );
                } else {
                    settings.dlss_feature = feature;
                    if feature == DlssFeature::RayReconstruction && !settings.hdr {
                        settings.hdr = true;
                    }
                }
            }
            ViewerUiButton::ToggleDlss5 => {
                if !settings.dlss5_available() {
                    let reason = settings.dlss5_unavailable_message();
                    notices.post(format!("DLSS 5 unavailable: {reason}"));
                } else {
                    settings.dlss5_enabled = !settings.dlss5_enabled;
                    settings.status.dlss5_runtime_error = None;
                    if settings.dlss5_enabled && !settings.hdr {
                        settings.hdr = true;
                    }
                }
            }
            ViewerUiButton::SetDlss5Style(style) if settings.dlss5_active() => {
                settings.dlss5_style = style;
            }
            ViewerUiButton::ToggleDlss5Temporal if settings.dlss5_active() => {
                settings.dlss5_temporal = !settings.dlss5_temporal;
            }
            ViewerUiButton::ToggleExperimentalHdr => {
                settings.hdr = !settings.hdr;
                if !settings.hdr && settings.dlss_quality.is_enabled() && !settings.splats_active()
                {
                    // Billboards only upscale via the whole-view HDR path.
                    settings.dlss_quality = DlssQuality::Off;
                }
            }
            ViewerUiButton::CycleExperimentalTonemapping => {
                settings.tonemapping = settings.tonemapping.next();
            }
            _ => {}
        }
    }
}

pub fn update_experimental_text(
    settings: Res<ExperimentalSettings>,
    pause_menu: Option<Res<PauseMenuState>>,
    added: Query<(), Added<ViewerUiText>>,
    mut initialized: Local<bool>,
    mut was_open: Local<bool>,
    mut text_query: UiTextQuery,
) {
    let open = pause_menu
        .as_deref()
        .is_none_or(|menu| menu.paused && menu.screen == PauseScreen::Experimental);
    if !open {
        *was_open = false;
        return;
    }
    let just_opened = !*was_open;
    if *initialized && !just_opened && !settings.is_changed() && added.is_empty() {
        return;
    }
    *initialized = true;
    *was_open = true;

    let mark = |checked: bool| if checked { "X" } else { "" };
    for (mut text, text_kind) in &mut text_query {
        match *text_kind {
            ViewerUiText::ExperimentalSplatsMark => {
                set_text_if_neq(&mut text, mark(settings.splats_active()));
            }
            ViewerUiText::ExperimentalSplatStatus => {
                set_text_if_neq(&mut text, settings.splat_status_summary());
            }
            ViewerUiText::ExperimentalSlider(slider) => {
                set_text_if_neq(&mut text, settings.slider_text(slider));
            }
            ViewerUiText::ExperimentalSplatJitterMark => {
                set_text_if_neq(&mut text, mark(settings.splat_jitter));
            }
            ViewerUiText::ExperimentalDlssStatus => {
                set_text_if_neq(&mut text, settings.dlss_status_summary());
            }
            ViewerUiText::ExperimentalDlss5Mark => {
                set_text_if_neq(&mut text, mark(settings.dlss5_active()));
            }
            ViewerUiText::ExperimentalDlss5Status => {
                set_text_if_neq(&mut text, settings.dlss5_status_summary());
            }
            ViewerUiText::ExperimentalDlss5TemporalMark => {
                set_text_if_neq(&mut text, mark(settings.dlss5_temporal));
            }
            ViewerUiText::ExperimentalHdrMark => {
                set_text_if_neq(&mut text, mark(settings.hdr));
            }
            ViewerUiText::ExperimentalTonemappingLabel => {
                set_text_if_neq(&mut text, settings.tonemapping_button_label());
            }
            _ => {}
        }
    }
}

pub type ExperimentalScrollListQuery<'w, 's> = Query<
    'w,
    's,
    (&'static ComputedNode, &'static mut ScrollPosition),
    (
        With<ExperimentalScrollList>,
        Without<ExperimentalScrollContent>,
    ),
>;

/// Scrolls the Experimental screen body with the mouse wheel when a short
/// viewport requires scrolling, and resets to the top when closed.
pub fn scroll_experimental_screen(
    mut wheel: MessageReader<MouseWheel>,
    pause_menu: Res<PauseMenuState>,
    mut lists: ExperimentalScrollListQuery,
    contents: Query<&ComputedNode, With<ExperimentalScrollContent>>,
) {
    let pixels: f32 = wheel
        .read()
        .map(|event| match event.unit {
            MouseScrollUnit::Line => event.y * WHEEL_LINE_PIXELS,
            MouseScrollUnit::Pixel => event.y,
        })
        .sum();
    let (Ok((viewport, mut scroll)), Ok(content)) = (lists.single_mut(), contents.single()) else {
        return;
    };
    if !pause_menu.paused || pause_menu.screen != PauseScreen::Experimental {
        if scroll.y != 0.0 {
            scroll.y = 0.0;
        }
        return;
    }
    let scale = viewport.inverse_scale_factor();
    let max_scroll = ((content.size().y - viewport.size().y) * scale).max(0.0);
    let next_y = (scroll.y - pixels).clamp(0.0, max_scroll);
    if scroll.y != next_y {
        scroll.y = next_y;
    }
}

type AddedExperimentalButtons<'w, 's> =
    Query<'w, 's, (), Or<(Added<ViewerUiButton>, Added<DimmedWhileSplatsOff>)>>;

#[allow(clippy::too_many_arguments)]
pub fn update_experimental_button_colors(
    settings: Res<ExperimentalSettings>,
    changed_interactions: Query<(), (With<ViewerUiButton>, Changed<Interaction>)>,
    added: AddedExperimentalButtons,
    mut initialized: Local<bool>,
    mut button_query: UiButtonColorQuery,
    mut panels: UiPanelQuery,
    mut dimmed_splats_texts: Query<
        &mut TextColor,
        (With<DimmedWhileSplatsOff>, Without<DimmedWhileDlss5Off>),
    >,
    mut dimmed_dlss5_texts: Query<
        &mut TextColor,
        (With<DimmedWhileDlss5Off>, Without<DimmedWhileSplatsOff>),
    >,
    mut values: Query<(&ViewerUiText, &mut MenuText)>,
) {
    if *initialized && !settings.is_changed() && changed_interactions.is_empty() && added.is_empty()
    {
        return;
    }
    *initialized = true;

    let splats_available = settings.splats_available();
    let splats_on = settings.splats_active();
    let dlss_available = settings.dlss_available();
    let effective_dlss = settings.effective_dlss();
    let dlss_on = effective_dlss.is_active();
    let dlss5_on = settings.dlss5_active();

    let splats_alpha = if splats_on { 1.0 } else { DIMMED_ALPHA };
    for mut text_color in &mut dimmed_splats_texts {
        if text_color.0.alpha() != splats_alpha {
            text_color.0.set_alpha(splats_alpha);
        }
    }
    let dlss5_alpha = if dlss5_on { 1.0 } else { DIMMED_ALPHA };
    for mut text_color in &mut dimmed_dlss5_texts {
        if text_color.0.alpha() != dlss5_alpha {
            text_color.0.set_alpha(dlss5_alpha);
        }
    }

    for (text, mut style) in &mut values {
        if let ViewerUiText::ExperimentalSlider(kind) = text {
            let ink = if settings.slider_enabled(*kind) {
                MenuInk::Readout
            } else {
                MenuInk::Label(LabelInk::Disabled)
            };
            let next = MenuText::new(style.role, ink);
            style.set_if_neq(next);
        }
    }

    for (mut node, panel) in &mut panels {
        if let ViewerUiPanel::ExperimentalSliderFill(kind) = *panel {
            set_field(
                &mut node,
                |node| &mut node.width,
                Val::Percent(settings.slider_percent(kind)),
            );
        }
    }

    for (button, interaction, face) in &mut button_query {
        let state = match *button {
            ViewerUiButton::ToggleGaussianSplats => Some((splats_available, splats_on)),
            ViewerUiButton::SetSplatQuality(mode) => {
                Some((splats_on, splats_on && settings.splat_quality == mode))
            }
            ViewerUiButton::SetExperimentalFromSlider(slider) => {
                Some((settings.slider_enabled(slider), false))
            }
            ViewerUiButton::ToggleSplatJitter => {
                Some((splats_on, splats_on && settings.splat_jitter))
            }
            ViewerUiButton::SetDlssQuality(mode) => {
                let enabled = dlss_available || mode == DlssQuality::Off;
                let active = if dlss_available {
                    effective_dlss.quality == mode
                } else {
                    mode == DlssQuality::Off
                };
                Some((enabled, active))
            }
            ViewerUiButton::SetDlssFeature(feature) => {
                let supported = dlss_on
                    && (feature == DlssFeature::SuperResolution
                        || settings.status.dlss_rr_supported);
                let active = supported && effective_dlss.feature == feature;
                Some((supported, active))
            }
            ViewerUiButton::ToggleDlss5 => Some((settings.dlss5_available(), dlss5_on)),
            ViewerUiButton::SetDlss5Style(style) => {
                Some((dlss5_on, dlss5_on && settings.dlss5_style == style))
            }
            ViewerUiButton::ToggleDlss5Temporal => {
                Some((dlss5_on, dlss5_on && settings.dlss5_temporal))
            }
            ViewerUiButton::ToggleExperimentalHdr => Some((true, settings.hdr)),
            ViewerUiButton::CycleExperimentalTonemapping => Some((settings.hdr, false)),
            _ => None,
        };
        let Some((enabled, active)) = state else {
            continue;
        };
        // A disabled switch still shows the setting it holds.
        let saved = match *button {
            ViewerUiButton::ToggleGaussianSplats => settings.gaussian_splats,
            ViewerUiButton::ToggleSplatJitter => settings.splat_jitter,
            ViewerUiButton::ToggleDlss5 => settings.dlss5_enabled,
            ViewerUiButton::ToggleDlss5Temporal => settings.dlss5_temporal,
            _ => false,
        };
        if enabled {
            set_button_color(face, active, interaction);
        } else {
            set_disabled_switch(face, saved);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hud_style::HudToggle;
    use crate::menu_style::MenuSlider;
    use bevy::ui::RelativeCursorPosition;

    /// The switch for `action` after the color system ran over `settings`.
    fn shown_switch(settings: ExperimentalSettings, action: ViewerUiButton) -> HudToggle {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .insert_resource(settings)
            .add_systems(Update, update_experimental_button_colors);
        let switch = app
            .world_mut()
            .spawn((Button, action, HudToggle::default()))
            .id();
        app.update();
        *app.world().get::<HudToggle>(switch).expect("switch")
    }

    #[test]
    fn disabled_switches_still_show_their_saved_setting() {
        // Jitter is saved on but splats are off, so it cannot change.
        let jitter = ExperimentalSettings {
            splat_jitter: true,
            ..default()
        };
        let shown = shown_switch(jitter, ViewerUiButton::ToggleSplatJitter);
        assert!(shown.disabled && shown.on);

        // Splats are saved on, but the GPU turned out not to support them.
        let mut unsupported = ExperimentalSettings {
            gaussian_splats: true,
            ..default()
        };
        unsupported.status.splat_probed = true;
        unsupported.status.splat_supported = false;
        let shown = shown_switch(unsupported, ViewerUiButton::ToggleGaussianSplats);
        assert!(shown.disabled && shown.on);

        // DLSS 5 temporal history is saved on but DLSS 5 is off, so it dims while keeping its knob position.
        let mut dlss5_off = ExperimentalSettings {
            dlss5_enabled: false,
            dlss5_temporal: true,
            ..default()
        };
        dlss5_off.status.dlss5_available = true;
        let shown = shown_switch(dlss5_off, ViewerUiButton::ToggleDlss5Temporal);
        assert!(shown.disabled && shown.on);
    }

    #[test]
    fn defaults_stay_on_standard_billboards_with_dlss_off() {
        let settings = ExperimentalSettings::default();
        assert!(!settings.gaussian_splats);
        assert_eq!(settings.dlss_quality, DlssQuality::Off);
        assert_eq!(settings.dlss_feature, DlssFeature::SuperResolution);
        assert!(!settings.hdr);
        assert_eq!(settings.tonemapping, ExperimentalTonemapping::None);
        assert_eq!(settings.effective_dlss(), EffectiveDlss::OFF);
    }

    #[test]
    fn quality_feature_and_tonemapping_parsers_round_trip() {
        for mode in SplatQualityMode::ALL {
            assert_eq!(SplatQualityMode::parse(mode.label()), Some(mode));
        }
        assert!(
            SplatQualityMode::Performance.pass_count() < SplatQualityMode::Quality.pass_count()
                && SplatQualityMode::Quality.pass_count() < SplatQualityMode::Ultra.pass_count()
        );
        for mode in DlssQuality::ALL {
            assert_eq!(DlssQuality::parse(mode.label()), Some(mode));
        }
        assert_eq!(
            DlssQuality::parse("ultraperformance"),
            Some(DlssQuality::UltraPerformance)
        );
        assert_eq!(DlssFeature::parse("sr"), Some(DlssFeature::SuperResolution));
        assert_eq!(
            DlssFeature::parse("rr"),
            Some(DlssFeature::RayReconstruction)
        );
        for name in TONEMAPPING_NAMES {
            let parsed = ExperimentalTonemapping::parse(name).expect("known tonemapping");
            assert_eq!(parsed.cli_name(), name);
        }
        assert_eq!(ExperimentalTonemapping::parse("bogus"), None);
    }

    #[test]
    fn effective_dlss_handles_uncompiled_layer_whole_view_and_rr_fallbacks() {
        // Without the dlss Cargo feature, DLSS stays off even when requested.
        let mut settings = ExperimentalSettings {
            gaussian_splats: true,
            dlss_quality: DlssQuality::Quality,
            hdr: true,
            ..default()
        };
        assert_eq!(settings.effective_dlss(), EffectiveDlss::OFF);

        // Enable build + SR support (no RR yet).
        settings.status.dlss_compiled = true;
        settings.status.dlss_sr_supported = true;

        // Whole-view SR with splats + HDR.
        let whole = settings.effective_dlss();
        assert!(whole.view_upscaling);
        assert!(!whole.layer_upscaling);
        assert_eq!(whole.feature, DlssFeature::SuperResolution);

        // Layer-only SR with splats + no HDR.
        settings.hdr = false;
        let layer = settings.effective_dlss();
        assert!(!layer.view_upscaling);
        assert!(layer.layer_upscaling);
        assert_eq!(layer.feature, DlssFeature::SuperResolution);

        // RR without HDR falls back to SR with an explanatory note.
        settings.dlss_feature = DlssFeature::RayReconstruction;
        let rr_no_hdr = settings.effective_dlss();
        assert_eq!(rr_no_hdr.feature, DlssFeature::SuperResolution);
        assert!(rr_no_hdr.fallback_note.is_some());

        // RR with HDR but no RR device support falls back to SR.
        settings.hdr = true;
        let rr_unsupported = settings.effective_dlss();
        assert_eq!(rr_unsupported.feature, DlssFeature::SuperResolution);
        assert!(rr_unsupported.fallback_note.is_some());

        // RR with HDR + RR device support runs RR on the whole view.
        settings.status.dlss_rr_supported = true;
        let rr_ok = settings.effective_dlss();
        assert!(rr_ok.view_upscaling);
        assert_eq!(rr_ok.feature, DlssFeature::RayReconstruction);
        assert!(rr_ok.fallback_note.is_none());

        // Billboards + DLSS without HDR reports why DLSS cannot run.
        settings.gaussian_splats = false;
        settings.hdr = false;
        let billboard_no_hdr = settings.effective_dlss();
        assert!(!billboard_no_hdr.is_active());
        assert!(billboard_no_hdr.fallback_note.is_some());

        // Billboards + DLSS + HDR runs whole-view DLSS.
        settings.hdr = true;
        let billboard_hdr = settings.effective_dlss();
        assert!(billboard_hdr.view_upscaling);
        assert_eq!(billboard_hdr.feature, DlssFeature::RayReconstruction);
    }

    #[test]
    fn status_messages_explain_unavailability_and_active_resolutions() {
        let mut settings = ExperimentalSettings::default();
        assert!(settings.dlss_status_summary().contains("dlss"));
        assert!(settings.splat_status_summary().contains("billboards"));

        settings.status.splat_probed = true;
        settings.status.splat_supported = false;
        assert!(settings.splat_status_summary().contains("64-bit"));

        settings.status.splat_supported = true;
        settings.gaussian_splats = true;
        settings.status.splat_resident_images = 12;
        settings.status.splat_missing_sidecars = 4;
        let splat_text = settings.splat_status_summary();
        assert!(splat_text.contains("12 resident"));
        assert!(splat_text.contains("splat_encode"));

        settings.status.dlss_compiled = true;
        settings.status.dlss_sr_supported = true;
        settings.dlss_quality = DlssQuality::Quality;
        settings.hdr = true;
        settings.status.dlss_active = Some((
            UVec2::new(800, 500),
            UVec2::new(1600, 1000),
            DlssFeature::SuperResolution,
        ));
        let dlss_text = settings.dlss_status_summary();
        assert!(dlss_text.contains("800x500 to 1600x1000"));
        assert!(dlss_text.contains("whole view"));
        assert!(
            dlss_text.is_ascii(),
            "UI status strings must stay ASCII for Bevy's built-in font: {dlss_text}"
        );
        settings.dlss_quality = DlssQuality::Off;
        settings.status.dlss_active = None;
        let idle_dlss = settings.dlss_status_summary();
        assert!(
            idle_dlss.is_ascii(),
            "Idle DLSS summary must stay ASCII for Bevy's built-in font: {idle_dlss}"
        );
    }

    /// Splats and DLSS 5 on, as their sliders need.
    fn tunable() -> ExperimentalSettings {
        let mut settings = ExperimentalSettings {
            gaussian_splats: true,
            dlss5_enabled: true,
            ..default()
        };
        settings.status.dlss5_available = true;
        settings
    }

    #[test]
    fn sliders_cover_their_ranges_and_show_where_they_are() {
        use ExperimentalSlider::{Dlss5Passes, Dlss5Strength, SplatDetail, SplatFill};

        for (slider, texts) in [
            (SplatDetail, ["1 splats/px", "13 splats/px", "24 splats/px"]),
            (SplatFill, ["Off", "16 px", "32 px"]),
            (Dlss5Passes, ["1x", "5x", "8x"]),
            (Dlss5Strength, ["0%", "50%", "100%"]),
        ] {
            let mut settings = tunable();
            for (position, text) in [0.0, 0.51, 7.0].into_iter().zip(texts) {
                settings.set_from_slider(slider, position);
                assert_eq!(settings.slider_text(slider), text);
                let shown = settings.slider_percent(slider) / 100.0;
                assert!(
                    (shown - position.min(1.0)).abs() < 0.08,
                    "{slider:?} {shown}"
                );
            }
        }
    }

    /// Changing the passes drops the neural history, so a drag across the
    /// track changes them once, on release; the rest follow the pointer.
    #[test]
    fn dragging_the_passes_applies_them_on_release() {
        let mut app = App::new();
        app.insert_resource(tunable())
            .init_resource::<ViewerNotices>()
            .init_resource::<ButtonInput<MouseButton>>()
            .add_systems(Update, handle_experimental_buttons);
        app.world_mut()
            .commands()
            .spawn(Node::default())
            .with_children(spawn_dlss5_tray);
        app.update();
        let slider = |app: &mut App, kind| {
            let world = app.world_mut();
            world
                .query_filtered::<(Entity, &ViewerUiButton), With<MenuSlider>>()
                .iter(world)
                .find(|(_, button)| {
                    matches!(button, ViewerUiButton::SetExperimentalFromSlider(slider) if *slider == kind)
                })
                .map(|(entity, _)| entity)
                .expect("slider")
        };
        let passes = slider(&mut app, ExperimentalSlider::Dlss5Passes);
        let strength = slider(&mut app, ExperimentalSlider::Dlss5Strength);
        let drag = |app: &mut App, entity, x: f32| {
            let mut mouse = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mouse.press(MouseButton::Left);
            *app.world_mut().get_mut::<Interaction>(entity).unwrap() = Interaction::Pressed;
            let mut cursor = app
                .world_mut()
                .get_mut::<RelativeCursorPosition>(entity)
                .unwrap();
            cursor.normalized = Some(Vec2::new(x - 0.5, 0.0));
            app.update();
        };
        let release = |app: &mut App, entity| {
            let mut mouse = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mouse.release(MouseButton::Left);
            *app.world_mut().get_mut::<Interaction>(entity).unwrap() = Interaction::None;
            app.update();
        };
        let settings = |app: &App| app.world().resource::<ExperimentalSettings>().clone();

        for x in [0.3, 0.6, 1.0] {
            drag(&mut app, passes, x);
            assert_eq!(settings(&app).dlss5_passes, 1, "held at {x}");
        }
        assert_eq!(
            settings(&app).slider_text(ExperimentalSlider::Dlss5Passes),
            "8x",
            "the slider shows where the pointer is"
        );
        release(&mut app, passes);
        assert_eq!(settings(&app).dlss5_passes, 8);

        drag(&mut app, strength, 0.5);
        assert_eq!(settings(&app).dlss5_intensity, 0.5);
        release(&mut app, strength);

        // Lost during a drag, the passes stay as they were.
        drag(&mut app, passes, 0.0);
        let mut status = app.world_mut().resource_mut::<ExperimentalSettings>();
        status.status.dlss5_available = false;
        release(&mut app, passes);
        assert_eq!(settings(&app).dlss5_passes, 8);
        assert_eq!(settings(&app).dlss5_dragged_passes, None);
        let mut status = app.world_mut().resource_mut::<ExperimentalSettings>();
        status.status.dlss5_available = true;

        // Turned off, the sliders take nothing.
        app.world_mut()
            .resource_mut::<ExperimentalSettings>()
            .dlss5_enabled = false;
        drag(&mut app, strength, 0.1);
        assert_eq!(settings(&app).dlss5_intensity, 0.5);
    }
}
