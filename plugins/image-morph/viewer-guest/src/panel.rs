//! What the panel shows for each state of the morph.

use spatial_viewer_sdk::morph::{Activity, Framing, Status, Target};
use spatial_viewer_sdk::types::{NodeId, SurfaceId, UiSurfaceStyle, UiTextRole, UiTone};
use spatial_viewer_sdk::{layout_box, UiBuilder};

pub const PREVIEW_SURFACE: SurfaceId = 1;
pub const PREVIEW_SIDE: u32 = 96;

const ROOT: NodeId = 1;
const TARGET_CARD: NodeId = 2;
const PREVIEW: NodeId = 3;
const TARGET_TEXT: NodeId = 4;
const TARGET_NAME: NodeId = 5;
const TARGET_SIZE: NodeId = 6;
const HINT: NodeId = 7;
const CHOOSE_ROW: NodeId = 8;
pub const CHOOSE_BUTTON: NodeId = 9;
pub const USE_SELECTED_BUTTON: NodeId = 10;
pub const FRAMING_SELECT: NodeId = 11;
const ACTION_ROW: NodeId = 12;
pub const START_BUTTON: NodeId = 13;
pub const STOP_BUTTON: NodeId = 14;
pub const RESTORE_BUTTON: NodeId = 15;
const PROGRESS: NodeId = 16;
const LIKENESS: NodeId = 17;
const NOTICE: NodeId = 18;
const TARGET_ROW: NodeId = 19;

#[derive(Clone, Debug, PartialEq)]
pub struct Panel {
    pub status: Option<Status>,
    pub framing: Framing,
}

impl Default for Panel {
    fn default() -> Self {
        Self {
            status: None,
            framing: Framing::Whole,
        }
    }
}

impl Panel {
    pub fn target(&self) -> Option<&Target> {
        self.status.as_ref()?.target.as_ref()
    }

    fn activity(&self) -> Activity {
        self.status
            .as_ref()
            .map_or(Activity::Idle, |status| status.activity)
    }

    /// What is going on, in a few words.
    fn progress(&self) -> Option<String> {
        let status = self.status.as_ref()?;
        let reading = status.sampled_items < status.total_items;
        let colors = || {
            format!(
                "Reading colors: {} of {} images",
                status.sampled_items, status.total_items
            )
        };
        match status.activity {
            Activity::Idle => reading.then(colors),
            Activity::Matching if reading => Some(colors()),
            Activity::Matching => Some("Matching images to places".to_owned()),
            Activity::Refining => Some("Fine-tuning".to_owned()),
            Activity::Holding => Some("Holding this arrangement".to_owned()),
            Activity::Returning => Some("Returning to the layout".to_owned()),
        }
    }

    pub fn build(&self) -> UiBuilder {
        let mut ui = UiBuilder::new();
        ui.column(ROOT, None, layout_box(8.0, 8.0, false));
        match self.target() {
            Some(target) => {
                ui.card(
                    TARGET_CARD,
                    Some(ROOT),
                    UiSurfaceStyle::Sunken,
                    layout_box(0.0, 6.0, false),
                )
                .row(TARGET_ROW, Some(TARGET_CARD), layout_box(10.0, 0.0, false))
                .pixel_canvas(
                    PREVIEW,
                    Some(TARGET_ROW),
                    PREVIEW_SURFACE,
                    PREVIEW_SIDE as f32,
                    PREVIEW_SIDE as f32,
                    false,
                )
                .column(TARGET_TEXT, Some(TARGET_ROW), layout_box(2.0, 0.0, false))
                .text(
                    TARGET_NAME,
                    Some(TARGET_TEXT),
                    &target.label,
                    UiTextRole::Control,
                    UiTone::Primary,
                )
                .text(
                    TARGET_SIZE,
                    Some(TARGET_TEXT),
                    format!("{} × {}", target.width, target.height),
                    UiTextRole::Label,
                    UiTone::Secondary,
                );
            }
            None => {
                ui.text(
                    HINT,
                    Some(ROOT),
                    "Choose the image the catalog turns into: from a file, the selected image, \
                     or by right-clicking one.",
                    UiTextRole::Body,
                    UiTone::Secondary,
                );
            }
        }
        ui.row(CHOOSE_ROW, Some(ROOT), layout_box(6.0, 0.0, true))
            .button(
                CHOOSE_BUTTON,
                Some(CHOOSE_ROW),
                "Choose image…",
                UiTone::Primary,
                true,
                false,
            )
            .button(
                USE_SELECTED_BUTTON,
                Some(CHOOSE_ROW),
                "Use selected",
                UiTone::Primary,
                self.status
                    .as_ref()
                    .is_some_and(|status| status.can_use_selection),
                false,
            )
            .select(
                FRAMING_SELECT,
                Some(ROOT),
                "Show",
                vec!["Whole image".to_owned(), "Fill screen".to_owned()],
                match self.framing {
                    Framing::Whole => 0,
                    Framing::Fill => 1,
                },
                true,
            );

        let activity = self.activity();
        let solving = matches!(activity, Activity::Matching | Activity::Refining);
        ui.row(ACTION_ROW, Some(ROOT), layout_box(6.0, 0.0, true))
            .button(
                START_BUTTON,
                Some(ACTION_ROW),
                if activity == Activity::Idle {
                    "Morph"
                } else {
                    "Morph from here"
                },
                UiTone::AccentSearch,
                self.target().is_some(),
                false,
            );
        if solving {
            ui.button(
                STOP_BUTTON,
                Some(ACTION_ROW),
                "Stop",
                UiTone::Primary,
                true,
                false,
            );
        }
        if activity != Activity::Idle {
            ui.button(
                RESTORE_BUTTON,
                Some(ACTION_ROW),
                "Restore layout",
                UiTone::Primary,
                activity != Activity::Returning,
                false,
            );
        }
        if let Some(progress) = self.progress() {
            ui.text(
                PROGRESS,
                Some(ROOT),
                progress,
                UiTextRole::Label,
                UiTone::Secondary,
            );
        }
        if let Some(status) = &self.status {
            if let Some(likeness) = status.likeness {
                ui.meter(
                    LIKENESS,
                    Some(ROOT),
                    likeness,
                    Some("Likeness".to_owned()),
                    UiTone::AccentMeter,
                );
            }
            if let Some(notice) = &status.notice {
                ui.text(
                    NOTICE,
                    Some(ROOT),
                    notice,
                    UiTextRole::Label,
                    UiTone::StatusWarning,
                );
            }
        }
        ui
    }
}
