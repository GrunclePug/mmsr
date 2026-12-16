use bevy::{prelude::*, ui::FocusPolicy};

use crate::{
    set_button_color, set_disabled_button_color, spawn_button, spawn_text, ButtonInteractionQuery,
    UiButtonColorQuery, UiTextQuery, ViewerUiButton, ViewerUiText,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScoreNavigationRequest {
    Prev,
    Next,
}

#[derive(Resource, Default)]
pub struct ScoreHudState {
    pub label: Option<String>,
    pub match_count: usize,
    pub current_index: Option<usize>,
    pub has_scores: bool,
    request: Option<ScoreNavigationRequest>,
}

impl ScoreHudState {
    pub fn take_request(&mut self) -> Option<ScoreNavigationRequest> {
        self.request.take()
    }

    fn display(&self) -> Display {
        if self.has_scores {
            Display::Flex
        } else {
            Display::None
        }
    }

    fn navigation_display(&self) -> Display {
        if self.has_scores && self.match_count > 0 {
            Display::Flex
        } else {
            Display::None
        }
    }

    fn counter(&self) -> String {
        match self.current_index {
            Some(index) => format!("{} / {}", index + 1, self.match_count),
            None if self.match_count == 1 => "1 match".to_owned(),
            None => format!("{} matches", self.match_count),
        }
    }
}

#[derive(Component)]
pub struct ScoreHud;

#[derive(Component)]
pub struct ScoreHudNavigation;

#[allow(clippy::disallowed_methods)]
pub(crate) fn spawn_score_hud(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn(Node {
            position_type: PositionType::Absolute,
            top: Val::Px(18.0),
            width: Val::Percent(100.0),
            justify_content: JustifyContent::Center,
            ..default()
        })
        .with_children(|center| {
            center
                .spawn((
                    ScoreHud,
                    Node {
                        display: Display::None,
                        max_width: Val::Px(340.0),
                        padding: UiRect::axes(Val::Px(12.0), Val::Px(5.0)),
                        column_gap: Val::Px(8.0),
                        align_items: AlignItems::Center,
                        border_radius: BorderRadius::all(Val::Px(14.0)),
                        ..default()
                    },
                    FocusPolicy::Pass,
                    Interaction::None,
                    BackgroundColor(Color::srgba(0.08, 0.10, 0.13, 0.94)),
                ))
                .with_children(|pill| {
                    spawn_text(pill, ViewerUiText::ScoreLabel);
                    pill.spawn((
                        ScoreHudNavigation,
                        Node {
                            display: Display::None,
                            flex_shrink: 0.0,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(6.0),
                            ..default()
                        },
                    ))
                    .with_children(|navigation| {
                        spawn_text(navigation, ViewerUiText::ScoreCounter);
                        spawn_button(
                            navigation,
                            ViewerUiButton::NavigateScores(ScoreNavigationRequest::Prev),
                            "Prev",
                        );
                        spawn_button(
                            navigation,
                            ViewerUiButton::NavigateScores(ScoreNavigationRequest::Next),
                            "Next",
                        );
                    });
                });
        });
}

pub fn handle_score_buttons(
    mut hud: ResMut<ScoreHudState>,
    interaction_query: ButtonInteractionQuery,
) {
    if hud.match_count == 0 {
        return;
    }
    for (interaction, button) in &interaction_query {
        if let (Interaction::Pressed, ViewerUiButton::NavigateScores(request)) =
            (interaction, button)
        {
            hud.request = Some(*request);
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn update_score_hud(
    hud: Res<ScoreHudState>,
    changed_interactions: Query<(), (With<ViewerUiButton>, Changed<Interaction>)>,
    added_buttons: Query<(), Added<ViewerUiButton>>,
    mut buttons_initialized: Local<bool>,
    mut panels: Query<&mut Node, (With<ScoreHud>, Without<ScoreHudNavigation>)>,
    mut navigations: Query<&mut Node, (With<ScoreHudNavigation>, Without<ScoreHud>)>,
    mut texts: UiTextQuery,
    mut buttons: UiButtonColorQuery,
) {
    if hud.is_changed() {
        for mut node in &mut panels {
            crate::set_field(&mut node, |node| &mut node.display, hud.display());
        }
        for mut node in &mut navigations {
            crate::set_field(
                &mut node,
                |node| &mut node.display,
                hud.navigation_display(),
            );
        }
        if hud.display() != Display::None {
            for (mut text, kind) in &mut texts {
                match kind {
                    ViewerUiText::ScoreLabel => {
                        let label = hud.label.as_deref().unwrap_or("Scored matches");
                        crate::set_text_if_neq(&mut text, label);
                    }
                    ViewerUiText::ScoreCounter => crate::set_text_if_neq(&mut text, hud.counter()),
                    _ => {}
                }
            }
        }
    }
    if hud.navigation_display() != Display::None
        && (!*buttons_initialized
            || hud.is_changed()
            || !changed_interactions.is_empty()
            || !added_buttons.is_empty())
    {
        *buttons_initialized = true;
        for (button, interaction, color) in &mut buttons {
            if matches!(button, ViewerUiButton::NavigateScores(_)) {
                if hud.match_count == 0 {
                    set_disabled_button_color(color);
                } else {
                    set_button_color(color, false, interaction);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hud_visibility_and_counter_follow_scores_and_label() {
        let mut hud = ScoreHudState::default();
        assert_eq!(hud.display(), Display::None);
        assert_eq!(hud.navigation_display(), Display::None);

        hud.label = Some("Results".to_owned());
        assert_eq!(hud.display(), Display::None);
        assert_eq!(hud.navigation_display(), Display::None);

        hud.has_scores = true;
        assert_eq!(hud.display(), Display::Flex);
        assert_eq!(hud.navigation_display(), Display::None);

        hud.label = None;
        hud.match_count = 3;
        assert_eq!(hud.display(), Display::Flex);
        assert_eq!(hud.navigation_display(), Display::Flex);
        assert_eq!(hud.counter(), "3 matches");
        hud.current_index = Some(0);
        assert_eq!(hud.counter(), "1 / 3");
    }
}
