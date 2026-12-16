//! An optional quick-access panel. The native viewer owns the scene and
//! resolves button targets. The module never needs to read the collection.

use spatial_viewer_sdk::{
    export_viewer_plugin, host, layout_box,
    scenery::{self, Command, Preset, Status},
    types::{
        InitInfo, LogLevel, NodeId, PanelAnchor, UiSurfaceStyle, UiTextRole, UiTone, ViewerEvent,
    },
    ui, PanelSpecBuilder, UiBuilder, ViewerPlugin,
};

#[derive(Default)]
struct SceneryPlugin {
    shown: Option<Status>,
}

const ROOT: NodeId = 1;
const HINT: NodeId = 2;
const PRESETS: NodeId = 24;
const TOOLS: NodeId = 26;
const CAMERA: NodeId = 28;
const BUTTONS: [(NodeId, &str, Command); 15] = [
    (10, "Lagoon", Command::Lagoon),
    (11, "Sunset", Command::Sunset),
    (12, "Alpine", Command::Alpine),
    (13, "Midnight", Command::Midnight),
    (30, "Blood Moon", Command::BloodMoon),
    (14, "Ignite", Command::Ignite),
    (15, "Douse", Command::Douse),
    (16, "Toss", Command::Toss),
    (17, "Ripple", Command::Ripple),
    (18, "Restore", Command::Restore),
    (19, "Settings", Command::Settings),
    (20, "Turn off", Command::Off),
    (21, "Horizon", Command::Horizon),
    (22, "Overlook", Command::Overlook),
    (23, "Return", Command::ReturnView),
];

fn enabled(command: Command, status: &Status) -> bool {
    match command {
        Command::Off | Command::Restore | Command::Horizon | Command::Overlook => status.enabled,
        Command::ReturnView => status.can_return,
        Command::Ignite | Command::Douse => status.tools,
        Command::Toss => status.tools && status.physics,
        Command::Ripple => status.tools && status.water,
        Command::Settings
        | Command::Lagoon
        | Command::Sunset
        | Command::Alpine
        | Command::Midnight
        | Command::BloodMoon => true,
    }
}

fn active(command: Command, status: &Status) -> bool {
    matches!(
        (command, status.active_preset),
        (Command::Lagoon, Some(Preset::Lagoon))
            | (Command::Sunset, Some(Preset::Sunset))
            | (Command::Alpine, Some(Preset::Alpine))
            | (Command::Midnight, Some(Preset::Midnight))
            | (Command::BloodMoon, Some(Preset::BloodMoon))
    )
}

fn section(ui: &mut UiBuilder, id: NodeId, title: &str) {
    ui.card(
        id,
        Some(ROOT),
        UiSurfaceStyle::Tray,
        layout_box(5., 7., false),
    )
    .text(
        id + 1,
        Some(id),
        title,
        UiTextRole::Label,
        UiTone::Secondary,
    );
}

fn panel(status: &Status) -> UiBuilder {
    let mut ui = UiBuilder::new();
    ui.column(ROOT, None, layout_box(6., 6., false));
    section(&mut ui, PRESETS, "Presets");
    section(&mut ui, TOOLS, "Tools");
    let message = if !status.enabled {
        "Choose a preset or open Settings to add a background."
    } else if !status.tools {
        "Tools pause during a morph or in splat mode."
    } else {
        "Tools use the selection or nearest picture in view. Douse clears burning selection, or all fires."
    };
    ui.text(
        HINT,
        Some(TOOLS),
        message,
        UiTextRole::Body,
        UiTone::Secondary,
    );
    section(&mut ui, CAMERA, "Camera");
    for (parent, row, buttons) in [
        (PRESETS, 3, &BUTTONS[0..5]),
        (TOOLS, 5, &BUTTONS[5..7]),
        (TOOLS, 6, &BUTTONS[7..10]),
        (CAMERA, 8, &BUTTONS[12..]),
        (ROOT, 7, &BUTTONS[10..12]),
    ] {
        ui.row(row, Some(parent), layout_box(6., 0., true));
        for &(id, label, command) in buttons {
            ui.button(
                id,
                Some(row),
                label,
                UiTone::Primary,
                enabled(command, status),
                active(command, status),
            );
        }
    }
    ui
}

impl SceneryPlugin {
    fn refresh(&mut self) -> Result<(), String> {
        let state = scenery::get_status()?;
        if self.shown.as_ref() != Some(&state) {
            panel(&state).apply_to_host()?;
            self.shown = Some(state);
        }
        Ok(())
    }

    fn click(&mut self, id: NodeId) -> Result<(), String> {
        if let Some((_, _, command)) = BUTTONS.iter().find(|(button, _, _)| *button == id) {
            if self
                .shown
                .as_ref()
                .is_some_and(|state| enabled(*command, state))
            {
                scenery::request(*command)?;
            }
        }
        Ok(())
    }
}

impl ViewerPlugin for SceneryPlugin {
    fn init(&mut self, _: InitInfo) -> Result<(), String> {
        ui::set_panel(
            &PanelSpecBuilder::new("Scenery controls", PanelAnchor::RightColumn)
                .width_px(286.)
                .max_height_px(440.)
                .build(),
        )?;
        self.refresh()
    }

    fn on_event(&mut self, event: ViewerEvent) {
        let result = match event {
            ViewerEvent::UiClick(button) => self.click(button),
            _ => Ok(()),
        };
        if let Err(error) = result.and_then(|()| self.refresh()) {
            host::log(LogLevel::Warn, &error);
        }
    }
}

export_viewer_plugin!(SceneryPlugin);

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn panel_has_stable_nodes_and_only_offers_possible_tools() {
        let mut status = Status {
            enabled: false,
            tools: false,
            water: false,
            physics: false,
            can_return: false,
            active_preset: None,
        };
        let ids = |s: &Status| {
            panel(s)
                .nodes()
                .iter()
                .map(|n| n.id)
                .collect::<std::collections::BTreeSet<_>>()
        };
        let original = ids(&status);
        assert_eq!(original.len(), panel(&status).nodes().len());
        assert!(original.len() <= 28);
        assert!(enabled(Command::Lagoon, &status));
        assert!(enabled(Command::BloodMoon, &status));
        assert!(!enabled(Command::Ignite, &status));
        status.enabled = true;
        status.active_preset = Some(Preset::Sunset);
        assert!(active(Command::Sunset, &status));
        assert!(!active(Command::Lagoon, &status));
        status.active_preset = None;
        assert!(!active(Command::Sunset, &status));
        status.tools = true;
        status.water = true;
        assert_eq!(ids(&status), original);
        assert!(enabled(Command::Ripple, &status));
        assert!(!enabled(Command::Toss, &status));
        status.physics = true;
        assert!(enabled(Command::Toss, &status));
    }
}
