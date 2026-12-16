use bevy::{prelude::*, ui::FocusPolicy};

use crate::hud_chrome::HudInk;
use crate::hud_frame::{HUD_GAP, HUD_INSET, HUD_MAX_ASPECT};
use crate::hud_style::{floating_drop_shadow, Chassis, LabelInk, TextRole};
use crate::menu_style::spawn_small_key;
use crate::{ButtonInteractionQuery, UiTextQuery, ViewerUiButton, ViewerUiText};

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
pub(crate) struct HudMessage;

#[derive(Component)]
pub struct ScoreHud;

#[derive(Component)]
pub struct ScoreHudNavigation;

/// Stack notices below the scores outside HudPanels so hiding the HUD keeps feedback visible.
pub(crate) fn spawn_hud_messages(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn(Node {
            position_type: PositionType::Absolute,
            top: Val::Px(HUD_INSET),
            width: Val::Percent(100.0),
            max_width: Val::Vh(100.0 * HUD_MAX_ASPECT),
            flex_direction: FlexDirection::Column,
            align_items: AlignItems::Center,
            row_gap: Val::Px(HUD_GAP),
            ..default()
        })
        .with_children(|center| {
            center
                .spawn((
                    ScoreHud,
                    HudMessage,
                    Node {
                        display: Display::None,
                        flex_wrap: FlexWrap::Wrap,
                        justify_content: JustifyContent::Center,
                        padding: UiRect::axes(Val::Px(12.0), Val::Px(5.0)),
                        column_gap: Val::Px(8.0),
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    FocusPolicy::Pass,
                    Interaction::None,
                    Chassis::floating(),
                    floating_drop_shadow(),
                ))
                .with_children(|pill| {
                    pill.spawn((
                        Text::default(),
                        HudInk::new(TextRole::Body, LabelInk::Primary),
                        ViewerUiText::ScoreLabel,
                    ));
                    pill.spawn((
                        ScoreHudNavigation,
                        Node {
                            display: Display::None,
                            flex_wrap: FlexWrap::Wrap,
                            justify_content: JustifyContent::Center,
                            align_items: AlignItems::Center,
                            column_gap: Val::Px(6.0),
                            ..default()
                        },
                    ))
                    .with_children(|navigation| {
                        navigation.spawn((
                            Text::default(),
                            HudInk::new(TextRole::Body, LabelInk::Secondary),
                            ViewerUiText::ScoreCounter,
                        ));
                        spawn_small_key(
                            navigation,
                            ViewerUiButton::NavigateScores(ScoreNavigationRequest::Prev),
                            "Prev",
                        );
                        spawn_small_key(
                            navigation,
                            ViewerUiButton::NavigateScores(ScoreNavigationRequest::Next),
                            "Next",
                        );
                    });
                });
            crate::notices::spawn_viewer_notices(center);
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

pub fn update_score_hud(
    hud: Res<ScoreHudState>,
    visibility: Res<crate::HudVisibility>,
    mut panels: Query<&mut Node, (With<ScoreHud>, Without<ScoreHudNavigation>)>,
    mut navigations: Query<&mut Node, (With<ScoreHudNavigation>, Without<ScoreHud>)>,
    mut texts: UiTextQuery,
) {
    if hud.is_changed() || visibility.is_changed() {
        for mut node in &mut panels {
            crate::set_field(
                &mut node,
                |node| &mut node.display,
                crate::display_if(hud.has_scores && !visibility.hidden),
            );
        }
    }
    if hud.is_changed() {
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
