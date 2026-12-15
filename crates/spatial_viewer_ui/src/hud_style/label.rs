//! Engraved uppercase labels with the theme's letter tracking.

use bevy::prelude::*;
use spatial_theme::{Rgba, Theme};

use super::color::ui_color;
use super::fonts::{HudFonts, TextRole};
use super::theme::HudTheme;

/// Ink an engraved label takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LabelInk {
    /// Secondary ink, the design's default for engraved text.
    #[default]
    Secondary,
    /// Section heading ink.
    Header,
    /// Primary ink.
    Primary,
    /// De-emphasized ink.
    Muted,
    /// Disabled ink.
    Disabled,
}

impl LabelInk {
    /// The theme color for this ink.
    pub fn color(self, theme: &Theme) -> Rgba {
        match self {
            Self::Secondary => theme.ink.secondary,
            Self::Header => theme.section.header,
            Self::Primary => theme.ink.primary,
            Self::Muted => theme.ink.muted,
            Self::Disabled => theme.ink.disabled,
        }
    }
}

/// An uppercase label with the theme's letter tracking.
///
/// Bevy text has no letter spacing, so the label lays out one text node per
/// glyph with the tracking as the gap between them. It owns its node's
/// children and `column_gap`: glyphs are rebuilt when the label changes and
/// restyled when the theme does.
#[derive(Component, Debug, Clone, PartialEq)]
#[require(Node)]
pub struct EngravedLabel {
    /// Text, shown uppercased.
    pub text: String,
    /// Typeface role; engraved labels normally use [`TextRole::Label`].
    pub role: TextRole,
    /// Ink.
    pub ink: LabelInk,
}

impl EngravedLabel {
    /// A label in the label role and secondary ink.
    pub fn new(text: impl Into<String>) -> Self {
        Self {
            text: text.into(),
            role: TextRole::Label,
            ink: LabelInk::Secondary,
        }
    }

    /// The same label in `ink`.
    pub fn with_ink(mut self, ink: LabelInk) -> Self {
        self.ink = ink;
        self
    }

    /// The same label in `role`.
    pub fn with_role(mut self, role: TextRole) -> Self {
        self.role = role;
        self
    }
}

/// One glyph of an [`EngravedLabel`].
#[derive(Component, Debug, Clone, Copy)]
pub struct EngravedGlyph;

/// The engraving: a dark line under each glyph.
#[allow(clippy::disallowed_methods)]
fn engraving() -> TextShadow {
    TextShadow {
        offset: Vec2::new(0.0, 1.0),
        color: Color::srgba(0.0, 0.0, 0.0, 0.8),
    }
}

/// Font and color of a label's glyphs.
fn glyph_style(label: &EngravedLabel, theme: &Theme, fonts: &HudFonts) -> (TextFont, TextColor) {
    (
        fonts.text_font(theme, label.role),
        TextColor(ui_color(label.ink.color(theme))),
    )
}

/// Rebuild the glyphs of changed labels and restyle every label when the
/// theme changes.
pub fn layout_engraved_labels(
    mut commands: Commands,
    theme: Res<HudTheme>,
    fonts: Res<HudFonts>,
    changed: Query<(), Changed<EngravedLabel>>,
    mut initialized: Local<bool>,
    mut labels: Query<(Entity, Ref<EngravedLabel>, &mut Node, Option<&Children>)>,
    mut glyphs: Query<(&mut TextFont, &mut TextColor), With<EngravedGlyph>>,
) {
    if *initialized && !theme.is_changed() && !fonts.is_changed() && changed.is_empty() {
        return;
    }
    let first_run = !*initialized;
    *initialized = true;

    let tracking = Val::Px(theme.typography.uppercase_tracking_px);
    for (entity, label, mut node, children) in &mut labels {
        if !first_run && !label.is_changed() && !theme.is_changed() && !fonts.is_changed() {
            continue;
        }
        if node.column_gap != tracking {
            node.column_gap = tracking;
        }
        let (font, color) = glyph_style(&label, &theme, &fonts);
        if label.is_changed() {
            let mut label_entity = commands.entity(entity);
            label_entity.despawn_related::<Children>();
            label_entity.with_children(|row| {
                for glyph in label.text.to_uppercase().chars() {
                    row.spawn((
                        Text::new(glyph.to_string()),
                        font.clone(),
                        color,
                        engraving(),
                        EngravedGlyph,
                    ));
                }
            });
        } else if first_run || theme.is_changed() || fonts.is_changed() {
            let mut restyle = glyphs.iter_many_mut(children.into_iter().flatten());
            while let Some((mut glyph_font, mut glyph_color)) = restyle.fetch_next() {
                glyph_font.set_if_neq(font.clone());
                glyph_color.set_if_neq(color);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hud_style::HudTheme;
    use spatial_theme::{ThemeRegistry, CLASSIC_PRESET_ID};

    fn app() -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<HudTheme>()
            .init_resource::<HudFonts>()
            .add_systems(Update, layout_engraved_labels);
        app
    }

    fn glyphs(app: &mut App, label: Entity) -> Vec<String> {
        let children: Vec<Entity> = app
            .world()
            .get::<Children>(label)
            .map(|children| children.to_vec())
            .unwrap_or_default();
        children
            .into_iter()
            .map(|child| {
                app.world()
                    .get::<Text>(child)
                    .expect("glyph text")
                    .0
                    .clone()
            })
            .collect()
    }

    #[test]
    fn lays_out_one_tracked_uppercase_glyph_per_character() {
        let mut app = app();
        let label = app.world_mut().spawn(EngravedLabel::new("Axes 3")).id();
        app.update();
        assert_eq!(glyphs(&mut app, label), ["A", "X", "E", "S", " ", "3"]);
        let tracking = Theme::default().typography.uppercase_tracking_px;
        let node = app.world().get::<Node>(label).expect("node");
        assert_eq!(node.column_gap, Val::Px(tracking));
    }

    #[test]
    fn rebuilds_when_the_text_changes() {
        let mut app = app();
        let label = app.world_mut().spawn(EngravedLabel::new("ab")).id();
        app.update();
        app.world_mut()
            .get_mut::<EngravedLabel>(label)
            .expect("label")
            .text = "xyz".into();
        app.update();
        assert_eq!(glyphs(&mut app, label), ["X", "Y", "Z"]);
    }

    #[test]
    fn restyles_when_the_theme_changes() {
        let mut app = app();
        let label = app
            .world_mut()
            .spawn(EngravedLabel::new("a").with_ink(LabelInk::Header))
            .id();
        app.update();
        let classic = ThemeRegistry::get(CLASSIC_PRESET_ID).expect("classic preset");
        app.insert_resource(HudTheme(classic.clone()));
        app.update();
        let glyph = app.world().get::<Children>(label).expect("glyphs")[0];
        let color = app.world().get::<TextColor>(glyph).expect("color");
        assert_eq!(color.0, ui_color(classic.section.header));
        let gap = app.world().get::<Node>(label).expect("node").column_gap;
        assert_eq!(gap, Val::Px(classic.typography.uppercase_tracking_px));
        let font = app.world().get::<TextFont>(glyph).expect("font");
        assert_eq!(
            *font,
            HudFonts::default().text_font(&classic, TextRole::Label)
        );
    }
}
