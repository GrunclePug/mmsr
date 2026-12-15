//! Short messages about something that did not go as asked (a window undo
//! could not bring back), shown at the top of the view for a few seconds.
//! Like the keyboard hint, they show with the interface hidden: they explain
//! what just happened.

use bevy::prelude::*;

use crate::{UiPanelQuery, UiTextQuery, ViewerUiPanel, ViewerUiText};

/// How long a notice stays, from when it first shows.
const NOTICE_SECONDS: f64 = 6.0;

#[derive(Resource, Default)]
pub struct ViewerNotices {
    /// Each message, and the real time it first showed (`None` until then).
    messages: Vec<(String, Option<f64>)>,
}

impl ViewerNotices {
    pub fn post(&mut self, message: impl Into<String>) {
        self.messages.push((message.into(), None));
    }

    /// Starts the clock on new messages and drops the ones whose time is up.
    fn age(&mut self, now: f64) {
        for (_, shown_at) in &mut self.messages {
            shown_at.get_or_insert(now);
        }
        self.messages
            .retain(|(_, shown_at)| shown_at.is_some_and(|at| now - at < NOTICE_SECONDS));
    }

    fn text(&self) -> String {
        self.messages
            .iter()
            .map(|(message, _)| message.as_str())
            .collect::<Vec<_>>()
            .join("\n")
    }
}

#[allow(clippy::disallowed_methods)]
pub(crate) fn spawn_viewer_notices(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                display: Display::None,
                position_type: PositionType::Absolute,
                top: Val::Px(52.0),
                padding: UiRect::axes(Val::Px(12.0), Val::Px(6.0)),
                border: UiRect::all(Val::Px(1.0)),
                border_radius: BorderRadius::all(Val::Px(8.0)),
                ..default()
            },
            BorderColor::all(Color::srgba(0.95, 0.70, 0.30, 0.75)),
            BackgroundColor(Color::srgba(0.035, 0.040, 0.052, 0.92)),
            ViewerUiPanel::Notices,
        ))
        .with_child((
            Text::new(""),
            crate::menu_style::MenuText::font_only(crate::hud_style::TextRole::Body),
            TextColor(Color::srgb(0.98, 0.94, 0.88)),
            ViewerUiText::Notices,
        ));
}

pub fn update_viewer_notices(
    time: Res<Time<Real>>,
    mut notices: ResMut<ViewerNotices>,
    mut text_query: UiTextQuery,
    mut panel_query: UiPanelQuery,
) {
    if notices.messages.is_empty() {
        return;
    }
    notices.age(time.elapsed_secs_f64());
    let text = notices.text();
    for (mut shown, kind) in &mut text_query {
        if matches!(*kind, ViewerUiText::Notices) {
            crate::set_text_if_neq(&mut shown, &text);
        }
    }
    for (mut node, panel) in &mut panel_query {
        if matches!(*panel, ViewerUiPanel::Notices) {
            crate::set_field(
                &mut node,
                |node| &mut node.display,
                crate::display_if(!notices.messages.is_empty()),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_notice_stays_for_its_time_from_when_it_first_shows() {
        let mut notices = ViewerNotices::default();
        notices.post("first");
        notices.age(100.0);
        notices.post("second");
        notices.age(100.0 + NOTICE_SECONDS - 1.0);
        assert_eq!(notices.text(), "first\nsecond");
        notices.age(100.0 + NOTICE_SECONDS + 0.5);
        assert_eq!(notices.text(), "second");
        notices.age(100.0 + 2.0 * NOTICE_SECONDS);
        assert!(notices.messages.is_empty());
    }
}
