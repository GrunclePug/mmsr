//! Themed HUD styling: the resolved theme resource and the shader-drawn
//! primitives widgets are built from.
//!
//! Spawn a [`Chassis`], [`DotMatrix`], [`CapButton`], [`HudKey`],
//! [`HudSegmented`], [`HudToggle`] or [`StatusLamp`] component on a UI node.
//! [`HudStylePlugin`] gives it the matching UI material and keeps that
//! material in step with the component, the node's size, the window scale
//! factor, its [`HudInteraction`] and [`HudTheme`], so changing the theme
//! restyles every primitive. Hover and press come from Bevy's own
//! [`Interaction`] (see [`HudInteraction`]); input stays with Bevy and the
//! code that owns each widget. [`EngravedLabel`] lays out the design's
//! tracked uppercase labels.

mod cap_button;
mod chassis;
mod color;
mod controls;
mod dot_matrix;
mod fonts;
mod icons;
mod interaction;
mod label;
mod material;
mod shape;
mod theme;

use std::path::PathBuf;

use bevy::asset::{embedded_asset, AssetEventSystems};
use bevy::prelude::*;
use bevy::shader::load_shader_library;
use bevy::ui::UiSystems;
use bevy::ui_render::prelude::UiMaterialPlugin;

pub use cap_button::{
    cap_button_uniform, CapButton, CapButtonMaterial, CapButtonUniform, CapLed, HudAccent,
    CAP_TO_SEAT,
};
pub use chassis::{
    chassis_drop_shadow, chassis_uniform, css_blur, css_shadow, floating_drop_shadow,
    place_grille_slots, Chassis, ChassisMaterial, ChassisSurface, ChassisUniform, GrilleRegion,
    GrilleSlot, CHAMFER_SOFTEN_PX,
};
pub use color::{srgb, srgb_lightened, srgb_scaled, srgb_with_alpha, ui_color, ui_color_scaled};
pub use controls::{
    animate_status_lamps, apply_control_presses, key_shadow, key_uniform, lamp_animation_factor,
    lamp_uniform, segmented_uniform, style_key_labels, sync_key_pips, sync_segments,
    toggle_uniform, ControlMaterial, ControlUniform, HudKey, HudKeyLabel, HudKeyPip, HudSegment,
    HudSegmented, HudToggle, KeyStyle, LampAnimation, LampTone, StatusLamp,
};
pub use dot_matrix::{
    dot_matrix_uniform, pack_levels, set_slider_fraction, ColumnLevel, DotMatrix,
    DotMatrixMaterial, DotMatrixUniform, MatrixFill, MatrixHead, MatrixLayout, MATRIX_PAD,
    MAX_LEVEL_COLUMNS, NEEDLE_OVERHANG_PX,
};
#[cfg(test)]
pub(crate) use fonts::add_embedded_fonts;
pub(crate) use fonts::embedded_font_bytes;
pub use fonts::{
    sync_font_settings, FontSettings, HudFonts, TextRole, DOTO, GEIST, GEIST_MONO, INTER,
    NOTO_SANS_MONO,
};
pub use icons::HudIcon;
pub use interaction::{sync_hud_interactions, HudInteraction};
pub use label::{layout_engraved_labels, EngravedGlyph, EngravedLabel, LabelInk};
pub use material::{
    release_hud_materials, sync_hud_corners, sync_hud_materials, HudMaterialOwner, HudMaterialSpec,
    NodeMetrics,
};
pub use shape::{Corner, CornerShape};
pub use theme::{
    read_user_theme, sync_server_theme, HudTheme, HudThemePlugin, HudThemeSystems, ThemeLayers,
    USER_THEME_FILE_NAME,
};

/// Systems that turn Bevy's [`Interaction`] into widget state: hover and
/// press looks, flipped toggles and selected segments. In [`PreUpdate`]
/// after Bevy's UI focus pass, so [`Update`] systems see this frame's state.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct HudStateSystems;

/// Systems that bring node styles (corner radii, labels, segments) in step
/// with specs and the theme, in
/// [`PostUpdate`] before layout.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct HudLayoutSystems;

/// Systems that create and update HUD materials, in [`PostUpdate`] after
/// layout and before Bevy turns queued asset changes into events, so a
/// material change renders in the frame that caused it.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct HudMaterialSystems;

/// Registers the HUD theme, its fonts, materials and shaders. Add it after
/// Bevy's text plugin so the fonts land in its font assets.
pub struct HudStylePlugin {
    /// Location of the user theme file; `None` skips that layer.
    pub user_theme_path: Option<PathBuf>,
}

impl Plugin for HudStylePlugin {
    fn build(&self, app: &mut App) {
        load_shader_library!(app, "shaders/hud_common.wgsl");
        embedded_asset!(app, "shaders/chassis.wgsl");
        embedded_asset!(app, "shaders/dot_matrix.wgsl");
        embedded_asset!(app, "shaders/cap_button.wgsl");
        embedded_asset!(app, "shaders/control.wgsl");
        fonts::add_embedded_fonts(app);
        icons::add_embedded_icons(app);
        app.init_resource::<FontSettings>()
            .add_plugins(HudThemePlugin {
                user_theme_path: self.user_theme_path.clone(),
            })
            .add_systems(Update, fonts::sync_font_settings.in_set(HudThemeSystems))
            .add_plugins((
                UiMaterialPlugin::<ChassisMaterial>::default(),
                UiMaterialPlugin::<DotMatrixMaterial>::default(),
                UiMaterialPlugin::<CapButtonMaterial>::default(),
                UiMaterialPlugin::<ControlMaterial>::default(),
            ))
            .configure_sets(PreUpdate, HudStateSystems.after(UiSystems::Focus))
            .add_systems(
                PreUpdate,
                (sync_hud_interactions, apply_control_presses).in_set(HudStateSystems),
            );
        add_style_systems(app);
    }

    fn finish(&self, app: &mut App) {
        fonts::install_system_font_fallbacks(app);
    }
}

/// Corner, release and material systems for each spec, in that order.
macro_rules! spec_systems {
    ($($spec:ty),*) => {
        (
            ($(sync_hud_corners::<$spec>,)*),
            ($(release_hud_materials::<$spec>,)*),
            ($(sync_hud_materials::<$spec>,)*),
        )
    };
}

fn add_style_systems(app: &mut App) {
    let (corners, releases, materials) = spec_systems!(
        Chassis,
        DotMatrix,
        CapButton,
        HudKey,
        HudSegmented,
        HudToggle,
        StatusLamp
    );
    app.configure_sets(PostUpdate, HudLayoutSystems.before(UiSystems::Prepare))
        .configure_sets(
            PostUpdate,
            HudMaterialSystems
                .after(UiSystems::Layout)
                .after(bevy::camera::visibility::VisibilitySystems::VisibilityPropagate)
                .before(AssetEventSystems),
        )
        .add_systems(
            PostUpdate,
            (
                corners,
                layout_engraved_labels,
                (sync_segments, sync_key_pips).chain(),
                style_key_labels,
            )
                .in_set(HudLayoutSystems),
        )
        .add_systems(
            PostUpdate,
            (
                place_grille_slots,
                releases,
                materials,
                animate_status_lamps,
            )
                .chain()
                .in_set(HudMaterialSystems),
        );
}

#[cfg(test)]
mod tests;
