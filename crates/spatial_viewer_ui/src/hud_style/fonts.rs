//! Typefaces named by the theme's typography tokens.
//!
//! The default theme's families ship with the viewer as embedded variable
//! fonts, so `TextFont::weight` selects any weight. At plugin startup,
//! installed system fonts are loaded once into Bevy's [`CosmicFontSystem`]
//! database (excluding any faces whose family collides with the embedded
//! theme families) so every UTF-8 glyph missing from Geist, Geist Mono, or
//! Doto falls back cleanly to system fonts instead of rendering a missing-
//! glyph box.

use std::sync::{Arc, OnceLock};

use bevy::asset::uuid_handle;
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::text::CosmicFontSystem;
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

/// Standard CSS weights registered for each bundled variable/default face so
/// `cosmic-text`'s exact-weight primary match (`font_weight_diff == 0`) always
/// selects the bundled theme family instead of jumping to a static system font
/// whose OS/2 weight happens to match (e.g. 500 or 600).
const BUNDLED_WEIGHTS: [u16; 9] = [100, 200, 300, 400, 500, 600, 700, 800, 900];

/// Register a bundled font blob in `db` across all [`BUNDLED_WEIGHTS`] using
/// one shared `Arc` slice (zero extra copies of the font data).
fn register_bundled_weights(db: &mut cosmic_text::fontdb::Database, data: &'static [u8]) {
    let source = cosmic_text::fontdb::Source::Binary(Arc::new(data));
    let ids = db.load_font_source(source);
    let base_faces: Vec<_> = ids
        .into_iter()
        .filter_map(|id| db.face(id).cloned())
        .collect();
    for base in base_faces {
        for weight in BUNDLED_WEIGHTS {
            let weight = cosmic_text::Weight(weight);
            if base.weight == weight {
                continue;
            }
            let mut info = base.clone();
            info.id = cosmic_text::fontdb::ID::dummy();
            info.weight = weight;
            db.push_face_info(info);
        }
    }
}

/// System fonts scanned once per process, with any local faces matching our
/// bundled families stripped and our bundled faces pre-registered at every
/// standard CSS weight so bundled typography always wins for theme roles while
/// every other UTF-8 script/symbol resolves via system fallback.
fn cached_system_font_db() -> &'static cosmic_text::fontdb::Database {
    static DB: OnceLock<cosmic_text::fontdb::Database> = OnceLock::new();
    DB.get_or_init(|| {
        let mut db = cosmic_text::fontdb::Database::new();
        db.set_monospace_family("Noto Sans Mono");
        db.set_sans_serif_family("Open Sans");
        db.set_serif_family("DejaVu Serif");
        db.load_system_fonts();
        let colliding: Vec<_> = db
            .faces()
            .filter(|face| {
                face.families.iter().any(|(name, _)| {
                    name.eq_ignore_ascii_case(BUILT_IN_FAMILY)
                        || EMBEDDED
                            .iter()
                            .any(|(embedded, _, _)| name.eq_ignore_ascii_case(embedded))
                })
            })
            .map(|face| face.id)
            .collect();
        for id in colliding {
            db.remove_face(id);
        }
        for (_, _, data) in EMBEDDED {
            register_bundled_weights(&mut db, data);
        }
        register_bundled_weights(&mut db, bevy::text::DEFAULT_FONT_DATA);
        db
    })
}

/// Populate Bevy's [`CosmicFontSystem`] with installed system fonts so
/// arbitrary UTF-8 glyphs (symbols, arrows, CJK, Cyrillic, Arabic, emoji)
/// resolve through `cosmic-text`'s platform fallback chain when absent from
/// the embedded theme faces.
///
/// Called from [`HudStylePlugin::finish`](super::HudStylePlugin) so it runs
/// after `TextPlugin` regardless of plugin registration order. No-op when the
/// app has no `CosmicFontSystem` (e.g. minimal headless tests) or when fonts
/// have already been loaded into the database.
pub(super) fn install_system_font_fallbacks(app: &mut App) {
    let Some(mut font_system) = app.world_mut().get_resource_mut::<CosmicFontSystem>() else {
        return;
    };
    if !font_system.0.db().is_empty() {
        return;
    }
    let locale = font_system.0.locale().to_owned();
    let db = cached_system_font_db().clone();
    font_system.0 = cosmic_text::FontSystem::new_with_locale_and_db(locale, db);
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::text::{LineBreak, TextBounds, TextPipeline};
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

    #[test]
    fn system_font_db_uses_only_binary_bundled_faces_for_theme_families() {
        let db = cached_system_font_db();
        for face in db.faces() {
            let is_bundled_family = face.families.iter().any(|(name, _)| {
                name.eq_ignore_ascii_case(BUILT_IN_FAMILY)
                    || EMBEDDED
                        .iter()
                        .any(|(embedded, _, _)| name.eq_ignore_ascii_case(embedded))
            });
            if is_bundled_family {
                assert!(
                    matches!(face.source, cosmic_text::fontdb::Source::Binary(_)),
                    "bundled family {:?} should not come from an on-disk system face",
                    face.families
                );
            }
        }
    }

    fn text_test_app() -> App {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Font>()
            .init_resource::<CosmicFontSystem>()
            .init_resource::<TextPipeline>();
        let built_in = Font::try_from_bytes(bevy::text::DEFAULT_FONT_DATA.to_vec())
            .expect("built-in default font parses");
        app.world_mut()
            .resource_mut::<Assets<Font>>()
            .insert(Handle::<Font>::default().id(), built_in)
            .expect("insert default font");
        add_embedded_fonts(&mut app);
        install_system_font_fallbacks(&mut app);
        app
    }

    #[test]
    fn every_text_role_keeps_its_bundled_family_with_system_fonts_loaded() {
        let mut app = text_test_app();
        let hud_fonts = HudFonts::default();
        let all_roles = [
            TextRole::Body,
            TextRole::Control,
            TextRole::Label,
            TextRole::Title,
            TextRole::Mono,
            TextRole::Display,
        ];
        let themes = [
            ("default", Theme::default()),
            (
                "classic",
                ThemeRegistry::get(CLASSIC_PRESET_ID).expect("classic preset"),
            ),
        ];

        for (theme_name, theme) in themes {
            for role in all_roles {
                let text_font = hud_fonts.text_font(&theme, role);
                let expected_family = match role {
                    TextRole::Body | TextRole::Control | TextRole::Title => {
                        theme.typography.sans_family
                    }
                    TextRole::Label | TextRole::Mono => theme.typography.mono_family,
                    TextRole::Display => theme.typography.display_family,
                };
                let sample = match role {
                    TextRole::Display => "123.4%",
                    _ => "NAVIGATION Settings 0123",
                };
                let mut computed = bevy::text::ComputedTextBlock::default();
                app.world_mut()
                    .resource_scope(|world, mut pipeline: Mut<TextPipeline>| {
                        world.resource_scope(|world, mut font_system: Mut<CosmicFontSystem>| {
                            let fonts = world.resource::<Assets<Font>>();
                            pipeline
                                .update_buffer(
                                    fonts,
                                    std::iter::once((
                                        Entity::PLACEHOLDER,
                                        0,
                                        sample,
                                        &text_font,
                                        Color::WHITE,
                                        bevy::text::LineHeight::default(),
                                    )),
                                    LineBreak::NoWrap,
                                    Justify::Left,
                                    TextBounds::UNBOUNDED,
                                    1.0,
                                    &mut computed,
                                    &mut font_system,
                                    bevy::text::FontHinting::Enabled,
                                )
                                .expect("shape role sample");

                            let mut checked = 0usize;
                            for run in computed.buffer().layout_runs() {
                                for glyph in run.glyphs {
                                    let slice = &run.text[glyph.start..glyph.end];
                                    if slice.trim().is_empty() {
                                        continue;
                                    }
                                    checked += 1;
                                    let face = font_system
                                        .0
                                        .db()
                                        .face(glyph.font_id)
                                        .expect("shaped face exists");
                                    assert!(
                                        face.families
                                            .iter()
                                            .any(|(name, _)| name == expected_family),
                                        "theme={theme_name} role={role:?} weight={:?} glyph={slice:?} \
                                         fell back to {:?} instead of {expected_family:?}",
                                        text_font.weight,
                                        face.families
                                    );
                                }
                            }
                            assert!(checked > 0, "expected shaped glyphs for {role:?}");
                        });
                    });
            }
        }
    }

    #[test]
    fn utf8_glyphs_covered_by_loaded_fonts_resolve_via_fallback() {
        let mut app = text_test_app();
        let theme = Theme::default();
        let geist_font = HudFonts::default().text_font(&theme, TextRole::Body);

        // Probe characters across arrows, symbols, Greek, Cyrillic, and CJK.
        // Only require characters that Geist lacks and at least one other
        // loaded face covers, so slim Linux/CI containers never false-fail for
        // missing CJK/emoji packs while still verifying real UTF-8 fallback.
        let candidates = ['▾', '↔', '→', '×', 'α', 'Я', '日', '★', '─', '│'];
        let covered: Vec<char> = {
            use cosmic_text::skrifa::{FontRef as SkrifaFontRef, MetadataProvider};
            let font_system = app.world().resource::<CosmicFontSystem>();
            let db = font_system.0.db();
            let face_covers = |id: cosmic_text::fontdb::ID, ch: char| -> bool {
                db.with_face_data(id, |data, index| {
                    SkrifaFontRef::from_index(data, index)
                        .ok()
                        .and_then(|font| font.charmap().map(ch))
                        .is_some_and(|gid| gid.to_u32() != 0)
                })
                .unwrap_or(false)
            };
            let (geist_ids, other_ids): (Vec<_>, Vec<_>) = db.faces().partition(|face| {
                face.families
                    .iter()
                    .any(|(name, _)| name.eq_ignore_ascii_case("Geist"))
            });
            let geist_ids: Vec<_> = geist_ids.into_iter().map(|f| f.id).collect();
            let other_ids: Vec<_> = other_ids.into_iter().map(|f| f.id).collect();

            candidates
                .into_iter()
                .filter(|&ch| {
                    !geist_ids.iter().any(|&id| face_covers(id, ch))
                        && other_ids.iter().any(|&id| face_covers(id, ch))
                })
                .collect()
        };

        assert!(
            !covered.is_empty(),
            "at least bundled fallback faces (Fira Mono / Geist Mono) should cover a non-Geist probe char"
        );

        let mut sample = String::from("UMAP ");
        for ch in &covered {
            sample.push(*ch);
            sample.push(' ');
        }

        let mut computed = bevy::text::ComputedTextBlock::default();
        app.world_mut()
            .resource_scope(|world, mut pipeline: Mut<TextPipeline>| {
                world.resource_scope(|world, mut font_system: Mut<CosmicFontSystem>| {
                    let fonts = world.resource::<Assets<Font>>();
                    pipeline
                        .update_buffer(
                            fonts,
                            std::iter::once((
                                Entity::PLACEHOLDER,
                                0,
                                sample.as_str(),
                                &geist_font,
                                Color::WHITE,
                                bevy::text::LineHeight::default(),
                            )),
                            LineBreak::NoWrap,
                            Justify::Left,
                            TextBounds::UNBOUNDED,
                            1.0,
                            &mut computed,
                            &mut font_system,
                            bevy::text::FontHinting::Enabled,
                        )
                        .expect("shape UTF-8 sample");

                    let mut missing_glyphs = Vec::new();
                    let mut used_geist = false;
                    let mut used_fallback = false;
                    for run in computed.buffer().layout_runs() {
                        for glyph in run.glyphs {
                            let slice = &run.text[glyph.start..glyph.end];
                            if slice.trim().is_empty() {
                                continue;
                            }
                            if glyph.glyph_id == 0 {
                                missing_glyphs.push(slice.to_owned());
                            }
                            if let Some(face) = font_system.0.db().face(glyph.font_id) {
                                if face.families.iter().any(|(name, _)| name == "Geist") {
                                    used_geist = true;
                                } else {
                                    used_fallback = true;
                                }
                            }
                        }
                    }
                    assert!(used_geist, "ASCII portion should stay on embedded Geist");
                    assert!(
                        used_fallback,
                        "covered non-Geist UTF-8 glyphs ({covered:?}) should resolve via fallback"
                    );
                    assert!(
                        missing_glyphs.is_empty(),
                        "unexpected missing glyphs (.notdef) for covered chars {covered:?}: {missing_glyphs:?}"
                    );
                });
            });
    }
}
