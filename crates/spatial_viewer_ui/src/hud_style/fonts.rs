//! Typefaces named by the theme's typography tokens and user-selectable UI fonts.
//!
//! The default theme ships broad-coverage UTF-8 variable fonts (`Inter` and
//! `Noto Sans Mono`, plus `Doto` for numeric readouts, and `Geist` / `Geist Mono`
//! as a built-in geometric preset). At plugin startup, installed system fonts
//! are loaded once into Bevy's [`CosmicFontSystem`] database (excluding any
//! faces whose family collides with the embedded families) so:
//!
//! 1. All theme weights stay on the active UI family without jumping to a
//!    different system font at medium/semibold weights.
//! 2. Any UTF-8 glyph absent from the active family (e.g. CJK, Arabic, Hebrew,
//!    emoji) falls back cleanly to system fonts instead of rendering a missing-
//!    glyph box.
//! 3. Users can choose any bundled or installed system font live from
//!    Settings > Display > Font via [`FontSettings`].

use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};

use bevy::asset::uuid_handle;
use bevy::platform::collections::HashMap;
use bevy::prelude::*;
use bevy::text::CosmicFontSystem;
use spatial_api::ControlOption;
use spatial_theme::Theme;

use crate::choice_control::ComboChoices;
use crate::ellipsize::{embedded_advance_table, parse_advance_table, TtfAdvanceTable};

/// Inter, the default UTF-8 proportional UI family.
pub const INTER: Handle<Font> = uuid_handle!("3f9a1c4e-6e8b-4a51-b9d2-1f0c8e7a2b41");
/// Noto Sans Mono, the default UTF-8 monospaced UI family.
pub const NOTO_SANS_MONO: Handle<Font> = uuid_handle!("9c2d5e7a-4b13-4f88-a61e-5d3b9a2f8c14");
/// Geist, the built-in geometric proportional family.
pub const GEIST: Handle<Font> = uuid_handle!("1476af1f-9346-44cb-b00a-9278a4eb74e7");
/// Geist Mono, the built-in geometric monospaced family.
pub const GEIST_MONO: Handle<Font> = uuid_handle!("89b04d72-8b0e-4aa0-8e8d-bd2c5ef9459a");
/// Doto, the dot-matrix display family.
pub const DOTO: Handle<Font> = uuid_handle!("094e3a75-bfc5-4400-8c08-fbd9e0e8e3a4");

/// Family name of Bevy's built-in font.
const BUILT_IN_FAMILY: &str = "Fira Mono";

/// Embedded faces: family name, handle and font data.
const EMBEDDED: [(&str, Handle<Font>, &[u8]); 5] = [
    (
        "Inter",
        INTER,
        include_bytes!("../../../../assets/fonts/Inter-Variable.ttf"),
    ),
    (
        "Noto Sans Mono",
        NOTO_SANS_MONO,
        include_bytes!("../../../../assets/fonts/NotoSansMono-Variable.ttf"),
    ),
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

/// User-selected UI font setting (Settings > Display > Font).
///
/// `None` uses the active theme's native UTF-8 default (`Inter` +
/// `Noto Sans Mono`, with `Doto` for numeric readouts). `Some(family)` selects
/// a built-in preset or an installed system font family.
#[derive(Resource, Debug, Clone, Default, PartialEq, Eq)]
pub struct FontSettings {
    /// Selected family name, or `None` for the theme default.
    pub family: Option<String>,
}

impl FontSettings {
    /// Construct settings from a combobox option value (`""` selects default).
    pub fn from_option_value(value: &str) -> Self {
        let trimmed = value.trim();
        Self {
            family: (!trimmed.is_empty()).then(|| trimmed.to_owned()),
        }
    }

    /// Combobox option value representing the current selection (`""` for default).
    pub fn option_value(&self) -> &str {
        self.family.as_deref().unwrap_or("")
    }

    /// Human-readable label shown on the Settings > Display > Font control.
    pub fn display_label(&self, theme: &Theme) -> String {
        match self.family.as_deref().map(str::trim) {
            None | Some("") => format!("Default ({})", theme.typography.sans_family),
            Some(family) if family.eq_ignore_ascii_case(theme.typography.sans_family) => {
                format!("Default ({})", theme.typography.sans_family)
            }
            Some(family) => family.to_owned(),
        }
    }
}

/// Font handles keyed by the family names theme tokens use, plus any active
/// user font override and discovered system UI font choices.
#[derive(Resource, Debug, Clone)]
pub struct HudFonts {
    families: HashMap<&'static str, Handle<Font>>,
    dynamic_families: HashMap<String, Handle<Font>>,
    dynamic_metrics: HashMap<String, Arc<TtfAdvanceTable>>,
    override_sans: Option<Handle<Font>>,
    override_mono: Option<Handle<Font>>,
    override_sans_metrics: Option<Arc<TtfAdvanceTable>>,
    override_mono_metrics: Option<Arc<TtfAdvanceTable>>,
    applied_selection: Option<Option<String>>,
    unavailable_family: Option<String>,
    missing_warned: Option<String>,
    system_choices: Vec<String>,
}

impl Default for HudFonts {
    fn default() -> Self {
        let mut families: HashMap<_, _> = EMBEDDED
            .iter()
            .map(|(family, handle, _)| (*family, handle.clone()))
            .collect();
        families.insert(BUILT_IN_FAMILY, Handle::default());
        Self {
            families,
            dynamic_families: HashMap::default(),
            dynamic_metrics: HashMap::default(),
            override_sans: None,
            override_mono: None,
            override_sans_metrics: None,
            override_mono_metrics: None,
            applied_selection: None,
            unavailable_family: None,
            missing_warned: None,
            system_choices: Vec::new(),
        }
    }
}

impl HudFonts {
    /// Handle for a family name, if the viewer has loaded that family.
    pub fn family(&self, name: &str) -> Option<Handle<Font>> {
        if let Some(handle) = self.families.get(name) {
            return Some(handle.clone());
        }
        self.families
            .iter()
            .find_map(|(k, v)| k.eq_ignore_ascii_case(name).then(|| v.clone()))
            .or_else(|| {
                self.dynamic_families
                    .get(&name.to_ascii_lowercase())
                    .cloned()
            })
    }

    /// Handle for a family name, or Bevy's built-in font when the viewer
    /// does not have that family.
    pub fn family_or_default(&self, name: &str) -> Handle<Font> {
        self.family(name).unwrap_or_default()
    }

    /// Font, size and weight for a text role under `theme`, honoring any
    /// active user font override from [`FontSettings`].
    pub fn text_font(&self, theme: &Theme, role: TextRole) -> TextFont {
        let tokens = &theme.typography;
        let (handle, size, weight) = match role {
            TextRole::Body => (
                self.override_sans
                    .clone()
                    .unwrap_or_else(|| self.family_or_default(tokens.sans_family)),
                tokens.body_px,
                tokens.regular_weight,
            ),
            TextRole::Control => (
                self.override_sans
                    .clone()
                    .unwrap_or_else(|| self.family_or_default(tokens.sans_family)),
                tokens.control_px,
                tokens.medium_weight,
            ),
            TextRole::Label => (
                self.override_mono
                    .clone()
                    .unwrap_or_else(|| self.family_or_default(tokens.mono_family)),
                tokens.label_px,
                tokens.semibold_weight,
            ),
            TextRole::Title => (
                self.override_sans
                    .clone()
                    .unwrap_or_else(|| self.family_or_default(tokens.sans_family)),
                tokens.title_px,
                tokens.semibold_weight,
            ),
            TextRole::Mono => (
                self.override_mono
                    .clone()
                    .unwrap_or_else(|| self.family_or_default(tokens.mono_family)),
                tokens.body_px,
                tokens.medium_weight,
            ),
            TextRole::Display => (
                self.family_or_default(tokens.display_family),
                tokens.display_px,
                tokens.display_weight,
            ),
        };
        TextFont {
            font: handle,
            font_size: size,
            weight: FontWeight(weight),
            ..default()
        }
    }

    /// Advance table for the active font override of `role`, when a user font
    /// override is in effect and its `hmtx` table was parsed.
    pub(crate) fn active_advance_table(&self, role: TextRole) -> Option<&TtfAdvanceTable> {
        match role {
            TextRole::Body | TextRole::Control | TextRole::Title => {
                self.override_sans_metrics.as_deref()
            }
            TextRole::Label | TextRole::Mono => self.override_mono_metrics.as_deref(),
            TextRole::Display => None,
        }
    }

    /// Label shown on the Settings > Display > Font control, surfacing
    /// `(unavailable)` when a saved system font is missing on this machine.
    pub fn display_label(&self, settings: &FontSettings, theme: &Theme) -> String {
        if let (Some(saved), Some(missing)) = (
            settings.family.as_deref().map(str::trim),
            self.unavailable_family.as_deref(),
        ) {
            if saved.eq_ignore_ascii_case(missing) {
                return format!("{saved} (unavailable)");
            }
        }
        settings.display_label(theme)
    }

    /// Available system font family names discovered for Settings > Display > Font.
    pub fn system_choices(&self) -> &[String] {
        &self.system_choices
    }

    /// Curated bundled presets followed by installed system UI fonts.
    pub fn font_options(&self, theme: &Theme) -> Vec<ControlOption> {
        let mut options = Vec::with_capacity(4 + self.system_choices.len());
        options.push(ControlOption {
            value: String::new(),
            label: format!("Default ({})", theme.typography.sans_family),
            detail: Some(format!(
                "Theme default ({} + {})",
                theme.typography.sans_family, theme.typography.mono_family
            )),
        });
        if !theme.typography.sans_family.eq_ignore_ascii_case("Inter") {
            options.push(ControlOption {
                value: "Inter".to_owned(),
                label: "Inter".to_owned(),
                detail: Some("Bundled UTF-8 variable fonts (Inter + Noto Sans Mono)".to_owned()),
            });
        }
        options.push(ControlOption {
            value: "Geist".to_owned(),
            label: "Geist".to_owned(),
            detail: Some("Bundled geometric variable fonts (Geist + Geist Mono)".to_owned()),
        });
        options.push(ControlOption {
            value: "Noto Sans Mono".to_owned(),
            label: "Noto Sans Mono".to_owned(),
            detail: Some("Bundled UTF-8 monospace variable font".to_owned()),
        });
        for family in &self.system_choices {
            options.push(ControlOption {
                value: family.clone(),
                label: family.clone(),
                detail: Some("Installed system font".to_owned()),
            });
        }
        options
    }

    /// Combobox model for Settings > Display > Font.
    pub fn font_choices(&self, settings: &FontSettings, theme: &Theme) -> ComboChoices {
        let selected = match settings.family.as_deref().map(str::trim) {
            None | Some("") => String::new(),
            Some(family) if family.eq_ignore_ascii_case(theme.typography.sans_family) => {
                String::new()
            }
            Some(family) => family.to_owned(),
        };
        ComboChoices {
            identity: "settings.display.font".to_owned(),
            title: "Font".to_owned(),
            options: self.font_options(theme),
            selected,
            disabled: Vec::new(),
        }
    }

    /// Populate system choices from the process-wide font cache.
    pub(super) fn set_system_choices(&mut self, choices: Vec<String>) {
        self.system_choices = choices;
    }

    /// Resolve a user font selection into handles, advance tables, and whether
    /// the requested family was unavailable.
    fn resolve_selection(
        &mut self,
        requested: Option<&str>,
        font_assets: Option<&mut Assets<Font>>,
        font_system: Option<&mut CosmicFontSystem>,
    ) -> ResolvedFontOverride {
        let Some(name) = requested.map(str::trim).filter(|s| !s.is_empty()) else {
            return ResolvedFontOverride::default();
        };

        // Curated bundled presets: explicit "Inter" still overrides non-Inter
        // themes such as Classic so the UTF-8 bundle is always selectable.
        if name.eq_ignore_ascii_case("Inter") {
            return ResolvedFontOverride {
                sans: Some(INTER),
                mono: Some(NOTO_SANS_MONO),
                sans_metrics: embedded_advance_table("Inter"),
                mono_metrics: embedded_advance_table("Noto Sans Mono"),
                unavailable: None,
            };
        }
        if name.eq_ignore_ascii_case("Geist") {
            return ResolvedFontOverride {
                sans: Some(GEIST),
                mono: Some(GEIST_MONO),
                sans_metrics: embedded_advance_table("Geist"),
                mono_metrics: embedded_advance_table("Geist Mono"),
                unavailable: None,
            };
        }
        if name.eq_ignore_ascii_case("Geist Mono") {
            let m = embedded_advance_table("Geist Mono");
            return ResolvedFontOverride {
                sans: Some(GEIST_MONO),
                mono: Some(GEIST_MONO),
                sans_metrics: m.clone(),
                mono_metrics: m,
                unavailable: None,
            };
        }
        if name.eq_ignore_ascii_case("Noto Sans Mono") {
            let m = embedded_advance_table("Noto Sans Mono");
            return ResolvedFontOverride {
                sans: Some(NOTO_SANS_MONO),
                mono: Some(NOTO_SANS_MONO),
                sans_metrics: m.clone(),
                mono_metrics: m,
                unavailable: None,
            };
        }
        if name.eq_ignore_ascii_case("Doto") {
            let m = embedded_advance_table("Doto");
            return ResolvedFontOverride {
                sans: Some(DOTO),
                mono: Some(DOTO),
                sans_metrics: m.clone(),
                mono_metrics: m,
                unavailable: None,
            };
        }
        if name.eq_ignore_ascii_case(BUILT_IN_FAMILY) {
            return ResolvedFontOverride {
                sans: Some(Handle::default()),
                mono: Some(Handle::default()),
                sans_metrics: None,
                mono_metrics: None,
                unavailable: None,
            };
        }

        // System font lookup & lazy asset load.
        let (Some(assets), Some(system)) = (font_assets, font_system) else {
            return ResolvedFontOverride {
                unavailable: Some(name.to_owned()),
                ..default()
            };
        };
        let Some((sans, sans_metrics)) = self.load_system_family(name, assets, system) else {
            if self.missing_warned.as_deref() != Some(name) {
                warn!(
                    "Saved UI font {name:?} is not available on this system; \
                     falling back to the default font"
                );
                self.missing_warned = Some(name.to_owned());
            }
            return ResolvedFontOverride {
                unavailable: Some(name.to_owned()),
                ..default()
            };
        };

        // Pair `<Family> Sans` with a matching `<Family> Mono` sibling when
        // available; otherwise use the chosen family across all text roles so
        // scripts like CJK stay visually cohesive without jarring transitions.
        let (mono, mono_metrics) = paired_mono_candidate(name)
            .and_then(|candidate| {
                if let Some(bundled) = self.family(&candidate) {
                    let metrics = embedded_advance_table(&candidate).or_else(|| {
                        self.dynamic_metrics
                            .get(&candidate.to_ascii_lowercase())
                            .cloned()
                    });
                    return Some((bundled, metrics));
                }
                self.load_system_family(&candidate, assets, system)
            })
            .unwrap_or_else(|| (sans.clone(), sans_metrics.clone()));

        ResolvedFontOverride {
            sans: Some(sans),
            mono: Some(mono),
            sans_metrics,
            mono_metrics,
            unavailable: None,
        }
    }

    /// Load a single-face system font family into Bevy's `Assets<Font>` and
    /// ensure `CosmicFontSystem` has weight coverage across all theme weights
    /// at the loaded face's stretch.
    fn load_system_family(
        &mut self,
        family: &str,
        font_assets: &mut Assets<Font>,
        font_system: &mut CosmicFontSystem,
    ) -> Option<(Handle<Font>, Option<Arc<TtfAdvanceTable>>)> {
        let key = family.to_ascii_lowercase();
        let (face_id, stretch) = best_regular_system_face(font_system.0.db(), family)?;
        if let Some(existing) = self.dynamic_families.get(&key) {
            ensure_family_covers_all_weights(font_system.0.db_mut(), family, stretch);
            return Some((existing.clone(), self.dynamic_metrics.get(&key).cloned()));
        }
        let bytes = font_system
            .0
            .db()
            .with_face_data(face_id, |data, _| data.to_vec())?;
        let metrics = parse_advance_table(&bytes);
        let font = Font::try_from_bytes(bytes).ok()?;
        let handle = font_assets.add(font);
        ensure_family_covers_all_weights(font_system.0.db_mut(), family, stretch);
        self.dynamic_families.insert(key.clone(), handle.clone());
        if let Some(table) = &metrics {
            self.dynamic_metrics.insert(key, table.clone());
        }
        Some((handle, metrics))
    }
}

#[derive(Default)]
struct ResolvedFontOverride {
    sans: Option<Handle<Font>>,
    mono: Option<Handle<Font>>,
    sans_metrics: Option<Arc<TtfAdvanceTable>>,
    mono_metrics: Option<Arc<TtfAdvanceTable>>,
    unavailable: Option<String>,
}

/// Suggest a paired monospace family for a proportional family name (e.g.
/// `"Noto Sans"` -> `"Noto Sans Mono"`, `"Adwaita Sans"` -> `"Adwaita Mono"`).
fn paired_mono_candidate(family: &str) -> Option<String> {
    if let Some(prefix) = family.strip_suffix(" Sans") {
        if prefix.eq_ignore_ascii_case("Noto") || prefix.eq_ignore_ascii_case("DejaVu") {
            return Some(format!("{prefix} Sans Mono"));
        }
        return Some(format!("{prefix} Mono"));
    }
    if let Some(prefix) = family.strip_suffix("Sans") {
        if !prefix.is_empty() {
            return Some(format!("{prefix}Mono"));
        }
    }
    None
}

/// Sync [`FontSettings`] into [`HudFonts`] whenever the user changes the font
/// or on initial startup. Leaves [`HudFonts`] untouched on idle frames so
/// `Res<HudFonts>::is_changed()` fires only on genuine font switches.
pub fn sync_font_settings(
    settings: Res<FontSettings>,
    mut hud_fonts: ResMut<HudFonts>,
    mut font_assets: Option<ResMut<Assets<Font>>>,
    mut font_system: Option<ResMut<CosmicFontSystem>>,
) {
    let desired = settings
        .family
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToOwned::to_owned);
    if hud_fonts
        .bypass_change_detection()
        .applied_selection
        .as_ref()
        == Some(&desired)
    {
        return;
    }
    let fonts = hud_fonts.bypass_change_detection();
    let resolved = fonts.resolve_selection(
        desired.as_deref(),
        font_assets.as_deref_mut(),
        font_system.as_deref_mut(),
    );
    let changed = fonts.override_sans != resolved.sans
        || fonts.override_mono != resolved.mono
        || fonts.unavailable_family != resolved.unavailable;
    fonts.override_sans = resolved.sans;
    fonts.override_mono = resolved.mono;
    fonts.override_sans_metrics = resolved.sans_metrics;
    fonts.override_mono_metrics = resolved.mono_metrics;
    fonts.unavailable_family = resolved.unavailable;
    fonts.applied_selection = Some(desired);
    if changed {
        hud_fonts.set_changed();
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
pub(crate) fn add_embedded_fonts(app: &mut App) {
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
/// selects the active UI family instead of jumping to a static system font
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

/// Ensure every standard CSS weight exists for `family` (Normal style,
/// matching `stretch`) inside `db`, aliasing the nearest available face at the
/// same stretch so `cosmic-text` never jumps to an unrelated system family at
/// weight 500/600 (e.g. when a family ships both Normal and Condensed faces).
fn ensure_family_covers_all_weights(
    db: &mut cosmic_text::fontdb::Database,
    family: &str,
    stretch: cosmic_text::Stretch,
) {
    let existing: Vec<_> = db
        .faces()
        .filter(|face| {
            face.style == cosmic_text::Style::Normal
                && face.stretch == stretch
                && face
                    .families
                    .iter()
                    .any(|(name, _)| name.eq_ignore_ascii_case(family))
        })
        .cloned()
        .collect();
    if existing.is_empty() {
        return;
    }
    for weight_num in BUNDLED_WEIGHTS {
        let weight = cosmic_text::Weight(weight_num);
        if existing.iter().any(|face| face.weight == weight) {
            continue;
        }
        let nearest = existing
            .iter()
            .min_by_key(|face| face.weight.0.abs_diff(weight_num))
            .expect("existing is non-empty");
        let mut info = nearest.clone();
        info.id = cosmic_text::fontdb::ID::dummy();
        info.weight = weight;
        db.push_face_info(info);
    }
}

/// Whether `data` is a single-face TTF/OTF covering basic printable ASCII so
/// Bevy's `load_font_to_fontdb` loads the exact requested face and the UI
/// stays readable.
fn is_usable_ui_face(data: &[u8]) -> bool {
    use cosmic_text::skrifa::{FontRef as SkrifaFontRef, MetadataProvider};

    let Ok(font) = SkrifaFontRef::from_index(data, 0) else {
        return false;
    };
    // Skip multi-face collections (.ttc) because Bevy's Font loader reads the
    // last face in a collection regardless of which family index was picked.
    if SkrifaFontRef::from_index(data, 1).is_ok() {
        return false;
    }
    let charmap = font.charmap();
    ['A', 'Z', 'a', 'z', '0', '9', ' ']
        .into_iter()
        .all(|ch| charmap.map(ch).is_some_and(|gid| gid.to_u32() != 0))
}

/// Pick the best Normal-style, closest-to-Regular (400) single-face font ID
/// and its [`Stretch`](cosmic_text::Stretch) for `family` in `db`.
fn best_regular_system_face(
    db: &cosmic_text::fontdb::Database,
    family: &str,
) -> Option<(cosmic_text::fontdb::ID, cosmic_text::Stretch)> {
    let mut candidates: Vec<(u16, u8, cosmic_text::fontdb::ID, cosmic_text::Stretch)> = db
        .faces()
        .filter(|face| {
            face.index == 0
                && face.style == cosmic_text::Style::Normal
                && face
                    .families
                    .iter()
                    .any(|(name, _)| name.eq_ignore_ascii_case(family))
        })
        .filter_map(|face| {
            let usable = db
                .with_face_data(face.id, |data, _| is_usable_ui_face(data))
                .unwrap_or(false);
            if !usable {
                return None;
            }
            let stretch_penalty = u8::from(face.stretch != cosmic_text::Stretch::Normal);
            Some((
                face.weight.0.abs_diff(400),
                stretch_penalty,
                face.id,
                face.stretch,
            ))
        })
        .collect();
    candidates.sort_by_key(|&(weight_diff, stretch_penalty, _, _)| (stretch_penalty, weight_diff));
    candidates.first().map(|&(_, _, id, stretch)| (id, stretch))
}

fn is_bundled_family_name(name: &str) -> bool {
    name.eq_ignore_ascii_case(BUILT_IN_FAMILY)
        || EMBEDDED
            .iter()
            .any(|(embedded, _, _)| name.eq_ignore_ascii_case(embedded))
}

/// System fonts scanned once per process, with any local faces matching our
/// bundled families stripped and our bundled faces pre-registered at every
/// standard CSS weight so bundled typography always wins for theme roles while
/// every other UTF-8 script/symbol resolves via system fallback.
fn cached_system_font_db() -> &'static cosmic_text::fontdb::Database {
    static DB: OnceLock<cosmic_text::fontdb::Database> = OnceLock::new();
    DB.get_or_init(|| {
        let mut db = cosmic_text::fontdb::Database::new();
        db.set_sans_serif_family("Inter");
        db.set_monospace_family("Noto Sans Mono");
        db.set_serif_family("DejaVu Serif");
        db.load_system_fonts();
        let colliding: Vec<_> = db
            .faces()
            .filter(|face| {
                face.families
                    .iter()
                    .any(|(name, _)| is_bundled_family_name(name))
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

/// Sorted, deduplicated list of usable installed system UI font family names
/// (excluding bundled families, emoji/symbol-only faces, and multi-face `.ttc`
/// collections).
fn cached_available_system_fonts() -> &'static [String] {
    static CHOICES: OnceLock<Vec<String>> = OnceLock::new();
    CHOICES.get_or_init(|| {
        let db = cached_system_font_db();
        let mut by_lower: BTreeMap<String, String> = BTreeMap::new();
        for face in db.faces() {
            if face.index != 0 || face.style != cosmic_text::Style::Normal {
                continue;
            }
            let Some((primary_family, _)) = face.families.first() else {
                continue;
            };
            let trimmed = primary_family.trim();
            if trimmed.is_empty() || is_bundled_family_name(trimmed) {
                continue;
            }
            let lower = trimmed.to_ascii_lowercase();
            if by_lower.contains_key(&lower) {
                continue;
            }
            let usable = db
                .with_face_data(face.id, |data, _| is_usable_ui_face(data))
                .unwrap_or(false);
            if usable {
                by_lower.insert(lower, trimmed.to_owned());
            }
        }
        by_lower.into_values().collect()
    })
}

/// Populate Bevy's [`CosmicFontSystem`] with installed system fonts so
/// arbitrary UTF-8 glyphs (symbols, arrows, CJK, Cyrillic, Arabic, emoji)
/// resolve through `cosmic-text`'s platform fallback chain when absent from
/// the active UI face, and populate [`HudFonts`] with the available system
/// font choices for Settings > Display > Font.
///
/// Called from [`HudStylePlugin::finish`](super::HudStylePlugin) so it runs
/// after `TextPlugin` regardless of plugin registration order. No-op for the
/// font database when the app has no `CosmicFontSystem` or when fonts are
/// already loaded.
pub(super) fn install_system_font_fallbacks(app: &mut App) {
    let choices = cached_available_system_fonts().to_vec();
    if let Some(mut hud_fonts) = app.world_mut().get_resource_mut::<HudFonts>() {
        hud_fonts.set_system_choices(choices);
    }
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
        assert_eq!(typography.sans_family, "Inter");
        assert_eq!(typography.mono_family, "Noto Sans Mono");
        for family in [
            typography.sans_family,
            typography.mono_family,
            typography.display_family,
        ] {
            assert!(fonts.family(family).is_some(), "{family}");
        }
        assert_eq!(fonts.family("Inter"), Some(INTER));
        assert_eq!(fonts.family("Noto Sans Mono"), Some(NOTO_SANS_MONO));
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
        let body = fonts.text_font(&theme, TextRole::Body);
        assert_eq!(body.font, INTER);
        let display = fonts.text_font(&theme, TextRole::Display);
        assert_eq!(display.font, DOTO);
        assert_eq!(display.font_size, theme.typography.display_px);
        assert_eq!(display.weight, FontWeight(theme.typography.display_weight));
        let label = fonts.text_font(&theme, TextRole::Label);
        assert_eq!(label.font, NOTO_SANS_MONO);
        assert_eq!(label.weight, FontWeight(theme.typography.semibold_weight));
    }

    #[test]
    fn fonts_load_into_the_app() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Font>();
        add_embedded_fonts(&mut app);
        let fonts = app.world().resource::<Assets<Font>>();
        assert!(fonts.get(INTER.id()).is_some());
        assert!(fonts.get(NOTO_SANS_MONO.id()).is_some());
        assert!(fonts.get(GEIST.id()).is_some());
        assert!(fonts.get(DOTO.id()).is_some());
    }

    #[test]
    fn system_font_db_uses_only_binary_bundled_faces_for_theme_families() {
        let db = cached_system_font_db();
        for face in db.faces() {
            let is_bundled_family = face
                .families
                .iter()
                .any(|(name, _)| is_bundled_family_name(name));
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
            .init_resource::<FontSettings>()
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
        app.add_systems(Update, sync_font_settings);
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
    fn default_native_fonts_cover_viewer_unicode_without_jarring_fallback() {
        let mut app = text_test_app();
        let theme = Theme::default();
        let hud_fonts = app.world().resource::<HudFonts>().clone();

        // Every character actively used across viewer UI (Latin extended,
        // Greek, Cyrillic, arrows, math, punctuation) must shape natively in
        // Inter and Noto Sans Mono with zero fallback jumps.
        let checks = [
            (
                TextRole::Body,
                "Inter",
                "éü αβΩ Привет ←↑→↔⇔ °·×−±≤≥ –—“”…› ✓★●◦",
            ),
            (
                TextRole::Mono,
                "Noto Sans Mono",
                "éü αβΩ Привет ←↑→↔⇔ °·×−±≤≥ ▾ ─│ ●◦",
            ),
        ];

        for (role, expected_family, sample) in checks {
            let text_font = hud_fonts.text_font(&theme, role);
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
                            .expect("shape native unicode sample");

                        for run in computed.buffer().layout_runs() {
                            for glyph in run.glyphs {
                                let slice = &run.text[glyph.start..glyph.end];
                                if slice.trim().is_empty() {
                                    continue;
                                }
                                assert_ne!(
                                    glyph.glyph_id, 0,
                                    "missing glyph for {slice:?} in {expected_family}"
                                );
                                let face = font_system
                                    .0
                                    .db()
                                    .face(glyph.font_id)
                                    .expect("face exists");
                                assert!(
                                    face.families.iter().any(|(name, _)| name == expected_family),
                                    "glyph {slice:?} jumped to {:?} instead of staying in native {expected_family}",
                                    face.families
                                );
                            }
                        }
                    });
                });
        }
    }

    #[test]
    fn utf8_glyphs_covered_by_loaded_fonts_resolve_via_fallback() {
        let mut app = text_test_app();
        let theme = Theme::default();
        let inter_font = HudFonts::default().text_font(&theme, TextRole::Body);

        // Probe characters that Inter lacks (box-drawing, small triangle, CJK,
        // cross) and require only those covered by at least one other loaded
        // face so slim CI containers never false-fail while verifying real
        // cross-face fallback.
        let candidates = ['▾', '─', '│', '✕', '日', '夜', '景'];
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
            let (primary_ids, other_ids): (Vec<_>, Vec<_>) = db.faces().partition(|face| {
                face.families
                    .iter()
                    .any(|(name, _)| name.eq_ignore_ascii_case("Inter"))
            });
            let primary_ids: Vec<_> = primary_ids.into_iter().map(|f| f.id).collect();
            let other_ids: Vec<_> = other_ids.into_iter().map(|f| f.id).collect();

            candidates
                .into_iter()
                .filter(|&ch| {
                    !primary_ids.iter().any(|&id| face_covers(id, ch))
                        && other_ids.iter().any(|&id| face_covers(id, ch))
                })
                .collect()
        };

        assert!(
            !covered.is_empty(),
            "at least bundled Noto Sans Mono should cover non-Inter probe chars (▾, ─, │)"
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
                                &inter_font,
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
                    let mut used_primary = false;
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
                                if face.families.iter().any(|(name, _)| name == "Inter") {
                                    used_primary = true;
                                } else {
                                    used_fallback = true;
                                }
                            }
                        }
                    }
                    assert!(used_primary, "ASCII portion should stay on embedded Inter");
                    assert!(
                        used_fallback,
                        "covered non-Inter UTF-8 glyphs ({covered:?}) should resolve via fallback"
                    );
                    assert!(
                        missing_glyphs.is_empty(),
                        "unexpected missing glyphs (.notdef) for covered chars {covered:?}: {missing_glyphs:?}"
                    );
                });
            });
    }

    #[test]
    fn switching_font_settings_updates_handles_and_falls_back_when_missing() {
        let mut app = text_test_app();
        let theme = Theme::default();
        app.update();

        // Default -> Inter + Noto Sans Mono.
        {
            let fonts = app.world().resource::<HudFonts>();
            assert_eq!(fonts.text_font(&theme, TextRole::Body).font, INTER);
            assert_eq!(fonts.text_font(&theme, TextRole::Mono).font, NOTO_SANS_MONO);
            assert_eq!(fonts.text_font(&theme, TextRole::Display).font, DOTO);
        }

        // Switch to bundled Geist preset.
        app.world_mut().resource_mut::<FontSettings>().family = Some("Geist".to_owned());
        app.update();
        {
            let fonts = app.world().resource::<HudFonts>();
            assert_eq!(fonts.text_font(&theme, TextRole::Body).font, GEIST);
            assert_eq!(fonts.text_font(&theme, TextRole::Label).font, GEIST_MONO);
            assert_eq!(fonts.text_font(&theme, TextRole::Display).font, DOTO);
        }

        // Switch to an installed system font when present, and verify real
        // shaping at weights 400 (Body), 500 (Control), and 600 (Title) stays
        // on the selected system family without falling back to another font.
        let system_choice = app
            .world()
            .resource::<HudFonts>()
            .system_choices()
            .first()
            .cloned();
        if let Some(system_family) = system_choice {
            app.world_mut().resource_mut::<FontSettings>().family = Some(system_family.clone());
            app.update();
            let hud_fonts = app.world().resource::<HudFonts>().clone();
            assert!(
                hud_fonts.active_advance_table(TextRole::Body).is_some(),
                "loaded system font should populate its hmtx advance table"
            );
            for role in [TextRole::Body, TextRole::Control, TextRole::Title] {
                let text_font = hud_fonts.text_font(&theme, role);
                assert_ne!(text_font.font, INTER);
                assert_ne!(text_font.font, GEIST);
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
                                        "Settings Display 0123",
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
                                .expect("shape system font sample");
                            for run in computed.buffer().layout_runs() {
                                for glyph in run.glyphs {
                                    let slice = &run.text[glyph.start..glyph.end];
                                    if slice.trim().is_empty() {
                                        continue;
                                    }
                                    let face = font_system
                                        .0
                                        .db()
                                        .face(glyph.font_id)
                                        .expect("shaped face exists");
                                    assert!(
                                        face.families
                                            .iter()
                                            .any(|(name, _)| name
                                                .eq_ignore_ascii_case(&system_family)),
                                        "system font {system_family:?} role={role:?} weight={:?} \
                                         glyph={slice:?} jumped to {:?}",
                                        text_font.weight,
                                        face.families
                                    );
                                }
                            }
                        });
                    });
            }
        }

        // Unknown / uninstalled saved font falls back cleanly to theme default
        // and marks its display label as unavailable.
        app.world_mut().resource_mut::<FontSettings>().family =
            Some("Nonexistent Saved Font XYZ".to_owned());
        app.update();
        {
            let settings = app.world().resource::<FontSettings>();
            let fonts = app.world().resource::<HudFonts>();
            assert_eq!(fonts.text_font(&theme, TextRole::Body).font, INTER);
            assert_eq!(
                fonts.text_font(&theme, TextRole::Label).font,
                NOTO_SANS_MONO
            );
            assert_eq!(
                fonts.display_label(settings, &theme),
                "Nonexistent Saved Font XYZ (unavailable)"
            );
        }
    }

    #[test]
    fn inter_is_selectable_under_non_inter_themes() {
        let mut app = text_test_app();
        let classic = ThemeRegistry::get(CLASSIC_PRESET_ID).expect("classic preset");
        let options = app.world().resource::<HudFonts>().font_options(&classic);
        assert!(
            options.iter().any(|opt| opt.value == "Inter"),
            "Classic theme should offer bundled Inter as a selectable option"
        );

        app.world_mut().resource_mut::<FontSettings>().family = Some("Inter".to_owned());
        app.update();
        let fonts = app.world().resource::<HudFonts>();
        assert_eq!(fonts.text_font(&classic, TextRole::Body).font, INTER);
        assert_eq!(
            fonts.text_font(&classic, TextRole::Mono).font,
            NOTO_SANS_MONO
        );
    }

    #[test]
    fn weight_aliasing_respects_stretch_and_never_uses_condensed_for_normal() {
        // Synthetic DejaVu-like family: Condensed (400, 500, 700) registered
        // BEFORE Normal (400, 700). Aliasing weight 500 & 600 for Normal must
        // neither treat Condensed 500 as coverage nor copy Condensed faces.
        let mut db = cosmic_text::fontdb::Database::new();
        let data: &'static [u8] = EMBEDDED[0].2;
        let ids = db.load_font_source(cosmic_text::fontdb::Source::Binary(Arc::new(data)));
        let template = db.face(ids[0]).expect("template face").clone();
        db.remove_face(ids[0]);

        let push =
            |db: &mut cosmic_text::fontdb::Database, stretch: cosmic_text::Stretch, weight: u16| {
                let mut info = template.clone();
                info.id = cosmic_text::fontdb::ID::dummy();
                info.families = vec![(
                    "MixedStretch".to_owned(),
                    cosmic_text::fontdb::Language::English_UnitedStates,
                )];
                info.stretch = stretch;
                info.weight = cosmic_text::Weight(weight);
                db.push_face_info(info);
            };
        push(&mut db, cosmic_text::Stretch::Condensed, 400);
        push(&mut db, cosmic_text::Stretch::Condensed, 500);
        push(&mut db, cosmic_text::Stretch::Condensed, 700);
        push(&mut db, cosmic_text::Stretch::Normal, 400);
        push(&mut db, cosmic_text::Stretch::Normal, 700);

        ensure_family_covers_all_weights(&mut db, "MixedStretch", cosmic_text::Stretch::Normal);

        for required in [400u16, 500, 600, 700] {
            let has_normal = db.faces().any(|face| {
                face.families.iter().any(|(n, _)| n == "MixedStretch")
                    && face.stretch == cosmic_text::Stretch::Normal
                    && face.weight == cosmic_text::Weight(required)
            });
            assert!(
                has_normal,
                "Normal stretch should cover weight {required} even when Condensed faces exist"
            );
        }
    }
}
