//! Typefaces named by the theme's typography tokens.
//!
//! The default theme's families ship with the viewer as embedded variable
//! fonts, so `TextFont::weight` selects any weight. Bevy's text database
//! holds only fonts the app loads (no system fonts), and a glyph missing from
//! the requested face falls back only to other loaded faces.

use bevy::asset::uuid_handle;
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use spatial_theme::Theme;

/// Geist, the proportional family.
pub const GEIST: Handle<Font> = uuid_handle!("1476af1f-9346-44cb-b00a-9278a4eb74e7");
/// Geist Mono, the monospaced family.
pub const GEIST_MONO: Handle<Font> = uuid_handle!("89b04d72-8b0e-4aa0-8e8d-bd2c5ef9459a");
/// Doto, the dot-matrix display family.
pub const DOTO: Handle<Font> = uuid_handle!("094e3a75-bfc5-4400-8c08-fbd9e0e8e3a4");

/// Family name of Bevy's built-in font.
const BUILT_IN_FAMILY: &str = "Fira Mono";

/// Embedded faces: family name, handle and font data.
const EMBEDDED: [(&str, Handle<Font>, &[u8]); 3] = [
    (
        "Geist",
        GEIST,
        include_bytes!("../../../../assets/fonts/Geist-Variable.ttf"),
    ),
    (
        "Geist Mono",
        GEIST_MONO,
        include_bytes!("../../../../assets/fonts/GeistMono-Variable.ttf"),
    ),
    (
        "Doto",
        DOTO,
        include_bytes!("../../../../assets/fonts/Doto-Variable.ttf"),
    ),
];

/// Text role, mapped to a theme family, size and weight.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TextRole {
    /// Body and actionable text.
    Body,
    /// Button labels.
    Control,
    /// Engraved uppercase labels (monospaced, semibold).
    Label,
    /// Headings.
    Title,
    /// Monospaced numbers and paths.
    Mono,
    /// Dot-matrix numeric readouts.
    Display,
}

/// Font handles keyed by the family names theme tokens use.
#[derive(Resource, Debug, Clone)]
pub struct HudFonts {
    families: HashMap<&'static str, Handle<Font>>,
}

impl Default for HudFonts {
    fn default() -> Self {
        let mut families: HashMap<_, _> = EMBEDDED
            .iter()
            .map(|(family, handle, _)| (*family, handle.clone()))
            .collect();
        families.insert(BUILT_IN_FAMILY, Handle::default());
        Self { families }
    }
}

impl HudFonts {
    /// Handle for a family name, if the viewer has that family.
    pub fn family(&self, name: &str) -> Option<Handle<Font>> {
        self.families.get(name).cloned()
    }

    /// Handle for a family name, or Bevy's built-in font when the viewer
    /// does not have that family.
    pub fn family_or_default(&self, name: &str) -> Handle<Font> {
        self.family(name).unwrap_or_default()
    }

    /// Font, size and weight for a text role under `theme`.
    pub fn text_font(&self, theme: &Theme, role: TextRole) -> TextFont {
        let tokens = &theme.typography;
        let (family, size, weight) = match role {
            TextRole::Body => (tokens.sans_family, tokens.body_px, tokens.regular_weight),
            TextRole::Control => (tokens.sans_family, tokens.control_px, tokens.medium_weight),
            TextRole::Label => (tokens.mono_family, tokens.label_px, tokens.semibold_weight),
            TextRole::Title => (tokens.sans_family, tokens.title_px, tokens.semibold_weight),
            TextRole::Mono => (tokens.mono_family, tokens.body_px, tokens.medium_weight),
            TextRole::Display => (
                tokens.display_family,
                tokens.display_px,
                tokens.display_weight,
            ),
        };
        TextFont {
            font: self.family_or_default(family),
            font_size: size,
            weight: FontWeight(weight),
            ..default()
        }
    }
}

/// Raw bytes for an embedded font family, for width measurement.
pub(crate) fn embedded_font_bytes(family: &str) -> Option<&'static [u8]> {
    EMBEDDED
        .iter()
        .find_map(|(name, _, bytes)| (*name == family).then_some(*bytes))
}

/// Add the embedded faces to the app's fonts. Without text support (no
/// `Assets<Font>`), there is nothing to add.
pub(super) fn add_embedded_fonts(app: &mut App) {
    app.init_resource::<HudFonts>();
    let Some(mut fonts) = app.world_mut().get_resource_mut::<Assets<Font>>() else {
        return;
    };
    for (family, handle, data) in EMBEDDED {
        match Font::try_from_bytes(data.to_vec()) {
            Ok(font) => {
                if let Err(error) = fonts.insert(handle.id(), font) {
                    error!("Could not add the {family} font: {error}");
                }
            }
            Err(error) => error!("Could not read the embedded {family} font: {error}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_theme::{ThemeRegistry, CLASSIC_PRESET_ID};

    #[test]
    fn embedded_fonts_parse() {
        for (family, _, data) in EMBEDDED {
            assert!(Font::try_from_bytes(data.to_vec()).is_ok(), "{family}");
        }
    }

    #[test]
    fn default_theme_families_are_embedded() {
        let fonts = HudFonts::default();
        let typography = Theme::default().typography;
        for family in [
            typography.sans_family,
            typography.mono_family,
            typography.display_family,
        ] {
            assert!(fonts.family(family).is_some(), "{family}");
        }
        assert_eq!(fonts.family("Geist"), Some(GEIST));
    }

    #[test]
    fn classic_uses_the_built_in_font() {
        let fonts = HudFonts::default();
        let classic = ThemeRegistry::get(CLASSIC_PRESET_ID).expect("classic preset");
        let label = fonts.text_font(&classic, TextRole::Label);
        assert_eq!(label.font, Handle::default());
        assert_eq!(fonts.family_or_default("No Such Family"), Handle::default());
    }

    #[test]
    fn roles_follow_the_typography_tokens() {
        let fonts = HudFonts::default();
        let theme = Theme::default();
        let display = fonts.text_font(&theme, TextRole::Display);
        assert_eq!(display.font, DOTO);
        assert_eq!(display.font_size, theme.typography.display_px);
        assert_eq!(display.weight, FontWeight(theme.typography.display_weight));
        let label = fonts.text_font(&theme, TextRole::Label);
        assert_eq!(label.font, GEIST_MONO);
        assert_eq!(label.weight, FontWeight(theme.typography.semibold_weight));
    }

    #[test]
    fn fonts_load_into_the_app() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Font>();
        add_embedded_fonts(&mut app);
        let fonts = app.world().resource::<Assets<Font>>();
        assert!(fonts.get(GEIST.id()).is_some());
        assert!(fonts.get(DOTO.id()).is_some());
    }
}
