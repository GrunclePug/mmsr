//! The search pill: a box that finds images by file name as it is typed,
//! with buttons that select the matches the scene shows and step the view
//! from one match to the next.

use bevy::prelude::*;

use crate::hud_chrome::{spawn_hud_key_row, spawn_hud_text, HudInk};
use crate::hud_style::{ui_color, Chassis, HudKey, HudTheme, LabelInk, TextRole};
use crate::text_entry::{TextEntry, TextEntryBox, TextEntryTarget};
use crate::text_field_view::{spawn_text_field_viewport, TextFieldBinding};
use crate::{
    display_if, expanded_panel, pill_node, set_field, set_text_if_neq, spawn_pill_button,
    ButtonInteractionQuery, UiPanelQuery, UiTextQuery, ViewerUiButton, ViewerUiPanel, ViewerUiText,
};

const COLLAPSED_WIDTH: f32 = 190.0;
const EXPANDED_WIDTH: f32 = 260.0;

/// A button press waiting for the viewer, which finds the matches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SearchRequest {
    /// Select every match the scene shows.
    SelectShown,
    /// Fly to the next match, opening the folders it is in.
    Next,
}

/// The query, what the viewer found for it, and the press it made.
#[derive(Resource, Default)]
pub struct SearchControls {
    query: String,
    pub match_count: usize,
    /// Matches not hidden in a closed folder.
    pub shown_count: usize,
    request: Option<SearchRequest>,
    pill_expanded: bool,
}

impl SearchControls {
    pub fn query(&self) -> &str {
        &self.query
    }

    pub fn take_request(&mut self) -> Option<SearchRequest> {
        self.request.take()
    }
}

pub(crate) fn spawn_search_pill(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn(pill_node(COLLAPSED_WIDTH, ViewerUiPanel::SearchPill))
        .with_children(|pill| {
            spawn_pill_button(
                pill,
                ViewerUiButton::ToggleSearchPill,
                ViewerUiText::SearchSummary,
                13.0,
            );
            pill.spawn(expanded_panel(ViewerUiPanel::SearchExpanded))
                .with_children(|expanded| {
                    expanded
                        .spawn((
                            Button,
                            Node {
                                width: Val::Percent(100.0),
                                min_height: Val::Px(28.0),
                                padding: UiRect::horizontal(Val::Px(8.0)),
                                align_items: AlignItems::Center,
                                overflow: Overflow::clip(),
                                ..default()
                            },
                            Chassis::well(),
                            Outline::default(),
                            ViewerUiButton::FocusSearch,
                            TextEntryBox(TextEntryTarget::Search),
                        ))
                        .with_children(|field| {
                            spawn_text_field_viewport(
                                field,
                                TextFieldBinding::Entry(TextEntryTarget::Search),
                                (
                                    Text::default(),
                                    TextColor::default(),
                                    HudInk::new(TextRole::Body, LabelInk::Primary),
                                    ViewerUiText::SearchQuery,
                                ),
                            );
                        });
                    spawn_hud_text(
                        expanded,
                        ViewerUiText::SearchResults,
                        TextRole::Body,
                        LabelInk::Secondary,
                    );
                    spawn_hud_key_row(
                        expanded,
                        &[
                            (ViewerUiButton::SelectSearchMatches, "Select shown"),
                            (ViewerUiButton::NextSearchMatch, "Next"),
                        ],
                    );
                });
        });
}

pub fn handle_search_buttons(
    mut controls: ResMut<SearchControls>,
    mut text_entry: ResMut<TextEntry>,
    interaction_query: ButtonInteractionQuery,
) {
    for (interaction, button) in &interaction_query {
        if *interaction != Interaction::Pressed {
            continue;
        }
        match *button {
            ViewerUiButton::ToggleSearchPill => controls.pill_expanded = !controls.pill_expanded,
            ViewerUiButton::FocusSearch => {
                if text_entry.editing() != Some(TextEntryTarget::Search) {
                    text_entry.begin(TextEntryTarget::Search, &controls.query);
                }
            }
            ViewerUiButton::SelectSearchMatches if controls.shown_count > 0 => {
                controls.request = Some(SearchRequest::SelectShown);
            }
            ViewerUiButton::NextSearchMatch if controls.match_count > 0 => {
                controls.request = Some(SearchRequest::Next);
            }
            _ => {}
        }
    }
}

/// Takes the query as it is typed, and Enter as a press of Next.
pub fn apply_search_typing(
    mut controls: ResMut<SearchControls>,
    mut text_entry: ResMut<TextEntry>,
) {
    if let Some(text) = text_entry.text(TextEntryTarget::Search) {
        if controls.query != text {
            controls.query = text.to_owned();
        }
    }
    if text_entry.take_submitted(TextEntryTarget::Search).is_some() && controls.match_count > 0 {
        controls.request = Some(SearchRequest::Next);
    }
}

pub fn update_search_text(
    controls: Res<SearchControls>,
    text_entry: Res<TextEntry>,
    added: Query<(), Added<ViewerUiText>>,
    mut initialized: Local<bool>,
    mut text_query: UiTextQuery,
) {
    if *initialized && !controls.is_changed() && !text_entry.is_changed() && added.is_empty() {
        return;
    }
    *initialized = true;
    let editing = text_entry.before_text(TextEntryTarget::Search);

    for (mut text, text_kind) in &mut text_query {
        let shown = match *text_kind {
            ViewerUiText::SearchSummary => search_summary(&controls),
            ViewerUiText::SearchQuery => match editing {
                Some(before) => before.to_owned(),
                None => query_line(&controls.query, false),
            },
            ViewerUiText::SearchResults => results_line(&controls),
            _ => continue,
        };
        set_text_if_neq(&mut text, shown);
    }
}

pub fn update_search_panels(
    controls: Res<SearchControls>,
    added: Query<(), Added<ViewerUiPanel>>,
    mut initialized: Local<bool>,
    mut panel_query: UiPanelQuery,
) {
    if *initialized && !controls.is_changed() && added.is_empty() {
        return;
    }
    *initialized = true;

    for (mut node, panel) in &mut panel_query {
        match panel {
            ViewerUiPanel::SearchPill => {
                let width = Val::Px(if controls.pill_expanded {
                    EXPANDED_WIDTH
                } else {
                    COLLAPSED_WIDTH
                });
                set_field(&mut node, |node| &mut node.width, width);
            }
            ViewerUiPanel::SearchExpanded => {
                set_field(
                    &mut node,
                    |node| &mut node.display,
                    display_if(controls.pill_expanded),
                );
            }
            _ => {}
        }
    }
}

type AddedSearchControls<'w, 's> =
    Query<'w, 's, (), Or<(Added<ViewerUiButton>, Added<TextEntryBox>)>>;

#[allow(clippy::too_many_arguments)]
pub fn update_search_button_colors(
    controls: Res<SearchControls>,
    text_entry: Res<TextEntry>,
    theme: Res<HudTheme>,
    changed_fields: Query<(), (With<TextEntryBox>, Changed<Interaction>)>,
    added: AddedSearchControls,
    mut initialized: Local<bool>,
    mut keys: Query<(&ViewerUiButton, &mut HudKey)>,
    mut fields: Query<(&TextEntryBox, &Interaction, &mut Outline)>,
) {
    if *initialized
        && !controls.is_changed()
        && !text_entry.is_changed()
        && !theme.is_changed()
        && changed_fields.is_empty()
        && added.is_empty()
    {
        return;
    }
    *initialized = true;

    for (button, key) in &mut keys {
        let disabled = match button {
            ViewerUiButton::SelectSearchMatches => controls.shown_count == 0,
            ViewerUiButton::NextSearchMatch => controls.match_count == 0,
            _ => continue,
        };
        key.map_unchanged(|key| &mut key.disabled)
            .set_if_neq(disabled);
    }
    let editing = text_entry.editing() == Some(TextEntryTarget::Search);
    for (field, interaction, mut outline) in &mut fields {
        if field.0 == TextEntryTarget::Search {
            let width = if editing || *interaction != Interaction::None {
                Val::Px(1.0)
            } else {
                Val::ZERO
            };
            let color = if editing {
                theme.search.domain.accent
            } else {
                LabelInk::Secondary.color(&theme)
            };
            outline.set_if_neq(Outline::new(width, Val::ZERO, ui_color(color)));
        }
    }
}

fn search_summary(controls: &SearchControls) -> String {
    if controls.query.is_empty() {
        "Search".to_owned()
    } else {
        format!("Search: {}", controls.match_count)
    }
}

fn query_line(query: &str, editing: bool) -> String {
    match (editing, query.is_empty()) {
        (true, _) => query.to_owned(),
        (false, true) => "Click to type a file name".to_owned(),
        (false, false) => query.to_owned(),
    }
}

fn results_line(controls: &SearchControls) -> String {
    match (controls.query.is_empty(), controls.match_count) {
        (true, _) => "Finds images by file name.".to_owned(),
        (false, 0) => "No matches".to_owned(),
        (false, count) if controls.shown_count == count => format!("{count} matches"),
        (false, count) => format!(
            "{count} matches, {} in closed folders",
            count - controls.shown_count
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn results_say_how_many_are_hidden_in_folders() {
        let mut controls = SearchControls {
            query: "cat".to_owned(),
            match_count: 5,
            shown_count: 3,
            ..default()
        };
        assert_eq!(results_line(&controls), "5 matches, 2 in closed folders");
        controls.shown_count = 5;
        assert_eq!(results_line(&controls), "5 matches");
        controls.match_count = 0;
        assert_eq!(results_line(&controls), "No matches");
        assert_eq!(search_summary(&controls), "Search: 0");
    }

    #[test]
    fn a_long_query_is_not_truncated_for_scrolling_viewport() {
        let query = "a".repeat(40) + "end";
        assert_eq!(query_line(&query, false), query);
        assert_eq!(query_line(&query, true), query);
        assert_eq!(query_line("", false), "Click to type a file name");
        assert_eq!(query_line("", true), "");
    }
}
