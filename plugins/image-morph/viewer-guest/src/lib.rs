//! `builtin:image-morph` WebAssembly viewer plugin entrypoint.

pub mod panel;

use std::collections::BTreeSet;

use spatial_viewer_sdk::morph::{self, Framing};
use spatial_viewer_sdk::types::{
    InitInfo, LogLevel, NodeId, PanelAnchor, SurfaceFilter, ViewerEvent,
};
use spatial_viewer_sdk::{export_viewer_plugin, host, surface, ui, PanelSpecBuilder, ViewerPlugin};

use crate::panel::{
    Panel, CHOOSE_BUTTON, FRAMING_SELECT, PREVIEW_SIDE, PREVIEW_SURFACE, RESTORE_BUTTON,
    START_BUTTON, STOP_BUTTON, USE_SELECTED_BUTTON,
};

#[derive(Default)]
struct ImageMorphPlugin {
    panel: Panel,
    /// The panel as last shown, and the nodes it was made of.
    shown: Option<Panel>,
    shown_nodes: BTreeSet<NodeId>,
    /// Revision of the target in the preview.
    previewed: Option<u32>,
}

impl ImageMorphPlugin {
    fn refresh(&mut self) -> Result<(), String> {
        self.panel.status = Some(morph::get_status()?);
        if self.shown.as_ref() == Some(&self.panel) {
            return Ok(());
        }
        let revision = self.panel.target().map(|target| target.revision);
        if revision != self.previewed {
            morph::draw_preview(PREVIEW_SURFACE)?;
            self.previewed = revision;
        }
        self.panel.build().sync_to_host(&mut self.shown_nodes)?;
        self.shown = Some(self.panel.clone());
        Ok(())
    }

    fn click(&mut self, button: NodeId) -> Result<(), String> {
        match button {
            CHOOSE_BUTTON => morph::choose_target(),
            USE_SELECTED_BUTTON => morph::use_selection(),
            START_BUTTON => morph::start(self.panel.framing),
            STOP_BUTTON => morph::stop(),
            RESTORE_BUTTON => morph::restore(),
            _ => Ok(()),
        }
    }
}

impl ViewerPlugin for ImageMorphPlugin {
    fn init(&mut self, _info: InitInfo) -> Result<(), String> {
        surface::create_surface(
            PREVIEW_SURFACE,
            PREVIEW_SIDE,
            PREVIEW_SIDE,
            SurfaceFilter::Linear,
        )?;
        ui::set_panel(
            &PanelSpecBuilder::new("Image Morph", PanelAnchor::RightColumn)
                .width_px(288.0)
                .max_height_px(420.0)
                .build(),
        )?;
        self.refresh()
    }

    fn on_event(&mut self, event: ViewerEvent) {
        let handled = match event {
            ViewerEvent::UiSelect((FRAMING_SELECT, choice)) => {
                self.panel.framing = if choice == 0 {
                    Framing::Whole
                } else {
                    Framing::Fill
                };
                Ok(())
            }
            ViewerEvent::UiClick(button) => self.click(button),
            _ => Ok(()),
        };
        if let Err(error) = handled.and_then(|()| self.refresh()) {
            host::log(LogLevel::Warn, &error);
        }
    }
}

export_viewer_plugin!(ImageMorphPlugin);
