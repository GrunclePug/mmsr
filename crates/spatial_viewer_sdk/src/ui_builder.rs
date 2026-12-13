//! Ergonomic retained Surface A HUD UI builder helpers.

use std::collections::{BTreeMap, BTreeSet};

use crate::types::{NodeId, PanelAnchor, SurfaceId, UiSurfaceStyle, UiTextRole, UiTone};
use crate::ui::{
    self, BadgeWidget, ButtonWidget, LayoutBox, MeterWidget, PanelSpec, PixelCanvasWidget,
    SelectWidget, SliderWidget, StatWidget, TextInputWidget, TextWidget, ToggleWidget, UiNode,
    UiWidget,
};

/// Creates a `LayoutBox` with explicit gap, padding, and wrap flags.
pub const fn layout_box(gap_px: f32, padding_px: f32, wrap: bool) -> LayoutBox {
    LayoutBox {
        gap_px,
        padding_px,
        wrap,
    }
}

/// Fluent builder for `ui::PanelSpec`.
#[derive(Debug, Clone)]
pub struct PanelSpecBuilder {
    spec: PanelSpec,
}

impl PanelSpecBuilder {
    pub fn new(title: impl Into<String>, anchor: PanelAnchor) -> Self {
        Self {
            spec: PanelSpec {
                title: title.into(),
                anchor,
                width_px: 288.0,
                max_height_px: 520.0,
                collapsible: true,
                expanded: true,
                visible: true,
            },
        }
    }

    pub fn width_px(mut self, width_px: f32) -> Self {
        self.spec.width_px = width_px;
        self
    }

    pub fn max_height_px(mut self, max_height_px: f32) -> Self {
        self.spec.max_height_px = max_height_px;
        self
    }

    pub fn collapsible(mut self, collapsible: bool) -> Self {
        self.spec.collapsible = collapsible;
        self
    }

    pub fn expanded(mut self, expanded: bool) -> Self {
        self.spec.expanded = expanded;
        self
    }

    pub fn visible(mut self, visible: bool) -> Self {
        self.spec.visible = visible;
        self
    }

    pub fn build(self) -> PanelSpec {
        self.spec
    }
}

/// Concise retained Surface A `UiNode` tree builder.
///
/// Assigns deterministic sibling `order` indices per parent container and supports
/// both host submission (`apply_to_host` / `sync_to_host`) and offline unit testing (`nodes`).
#[derive(Debug, Default)]
pub struct UiBuilder {
    nodes: Vec<UiNode>,
    sibling_order: BTreeMap<Option<NodeId>, u32>,
}

impl UiBuilder {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn nodes(&self) -> &[UiNode] {
        &self.nodes
    }

    pub fn into_nodes(self) -> Vec<UiNode> {
        self.nodes
    }

    /// Pushes a node with automatic monotonic sibling ordering under `parent`.
    pub fn push(&mut self, id: NodeId, parent: Option<NodeId>, visible: bool, widget: UiWidget) {
        let order_slot = self.sibling_order.entry(parent).or_insert(0);
        let order = *order_slot;
        *order_slot = order_slot.saturating_add(1);
        self.nodes.push(UiNode {
            id,
            parent,
            order,
            visible,
            widget,
        });
    }

    /// Updates visibility on an already-added node by `id`.
    pub fn set_visible(&mut self, id: NodeId, visible: bool) -> &mut Self {
        if let Some(node) = self.nodes.iter_mut().find(|node| node.id == id) {
            node.visible = visible;
        }
        self
    }

    pub fn column(&mut self, id: NodeId, parent: Option<NodeId>, layout: LayoutBox) -> &mut Self {
        self.push(id, parent, true, UiWidget::Column(layout));
        self
    }

    pub fn row(&mut self, id: NodeId, parent: Option<NodeId>, layout: LayoutBox) -> &mut Self {
        self.push(id, parent, true, UiWidget::Row(layout));
        self
    }

    pub fn card(
        &mut self,
        id: NodeId,
        parent: Option<NodeId>,
        style: UiSurfaceStyle,
        layout: LayoutBox,
    ) -> &mut Self {
        self.push(id, parent, true, UiWidget::Card((style, layout)));
        self
    }

    pub fn text(
        &mut self,
        id: NodeId,
        parent: Option<NodeId>,
        text: impl Into<String>,
        role: UiTextRole,
        tone: UiTone,
    ) -> &mut Self {
        self.push(
            id,
            parent,
            true,
            UiWidget::Text(TextWidget {
                text: text.into(),
                role,
                tone,
            }),
        );
        self
    }

    pub fn badge(
        &mut self,
        id: NodeId,
        parent: Option<NodeId>,
        text: impl Into<String>,
        tone: UiTone,
    ) -> &mut Self {
        self.push(
            id,
            parent,
            true,
            UiWidget::Badge(BadgeWidget {
                text: text.into(),
                tone,
            }),
        );
        self
    }

    pub fn stat(
        &mut self,
        id: NodeId,
        parent: Option<NodeId>,
        label: impl Into<String>,
        value: impl Into<String>,
        tone: UiTone,
    ) -> &mut Self {
        self.push(
            id,
            parent,
            true,
            UiWidget::Stat(StatWidget {
                label: label.into(),
                value: value.into(),
                tone,
            }),
        );
        self
    }

    pub fn button(
        &mut self,
        id: NodeId,
        parent: Option<NodeId>,
        label: impl Into<String>,
        tone: UiTone,
        enabled: bool,
        active: bool,
    ) -> &mut Self {
        self.push(
            id,
            parent,
            true,
            UiWidget::Button(ButtonWidget {
                label: label.into(),
                tone,
                enabled,
                active,
            }),
        );
        self
    }

    pub fn toggle(
        &mut self,
        id: NodeId,
        parent: Option<NodeId>,
        label: impl Into<String>,
        checked: bool,
        enabled: bool,
    ) -> &mut Self {
        self.push(
            id,
            parent,
            true,
            UiWidget::Toggle(ToggleWidget {
                label: label.into(),
                checked,
                enabled,
            }),
        );
        self
    }

    #[allow(clippy::too_many_arguments)]
    pub fn slider(
        &mut self,
        id: NodeId,
        parent: Option<NodeId>,
        label: impl Into<String>,
        value: f32,
        min: f32,
        max: f32,
        step: f32,
        unit: Option<String>,
        enabled: bool,
    ) -> &mut Self {
        self.push(
            id,
            parent,
            true,
            UiWidget::Slider(SliderWidget {
                label: label.into(),
                value,
                min,
                max,
                step,
                unit,
                enabled,
            }),
        );
        self
    }

    pub fn select(
        &mut self,
        id: NodeId,
        parent: Option<NodeId>,
        label: impl Into<String>,
        options: Vec<String>,
        selected: u32,
        enabled: bool,
    ) -> &mut Self {
        self.push(
            id,
            parent,
            true,
            UiWidget::Select(SelectWidget {
                label: label.into(),
                options,
                selected,
                enabled,
            }),
        );
        self
    }

    pub fn text_input(
        &mut self,
        id: NodeId,
        parent: Option<NodeId>,
        placeholder: impl Into<String>,
        value: impl Into<String>,
        max_len: u32,
        enabled: bool,
    ) -> &mut Self {
        self.push(
            id,
            parent,
            true,
            UiWidget::TextInput(TextInputWidget {
                placeholder: placeholder.into(),
                value: value.into(),
                max_len,
                enabled,
            }),
        );
        self
    }

    pub fn meter(
        &mut self,
        id: NodeId,
        parent: Option<NodeId>,
        fraction: f32,
        label: Option<String>,
        tone: UiTone,
    ) -> &mut Self {
        self.push(
            id,
            parent,
            true,
            UiWidget::Meter(MeterWidget {
                fraction: if fraction.is_finite() {
                    fraction.clamp(0.0, 1.0)
                } else {
                    0.0
                },
                label,
                tone,
            }),
        );
        self
    }

    pub fn divider(&mut self, id: NodeId, parent: Option<NodeId>) -> &mut Self {
        self.push(id, parent, true, UiWidget::Divider);
        self
    }

    pub fn pixel_canvas(
        &mut self,
        id: NodeId,
        parent: Option<NodeId>,
        surface: SurfaceId,
        display_width_px: f32,
        display_height_px: f32,
        interactive: bool,
    ) -> &mut Self {
        self.push(
            id,
            parent,
            true,
            UiWidget::PixelCanvas(PixelCanvasWidget {
                surface,
                display_width_px,
                display_height_px,
                interactive,
            }),
        );
        self
    }

    /// Upserts every built node onto the viewer host UI tree.
    pub fn apply_to_host(&self) -> Result<(), String> {
        for node in &self.nodes {
            ui::upsert_node(node)?;
        }
        Ok(())
    }

    /// Removes stale node IDs that are no longer present, upserts current nodes,
    /// and updates `previous_ids` incrementally so partial host errors never drift state.
    pub fn sync_to_host(&self, previous_ids: &mut BTreeSet<NodeId>) -> Result<(), String> {
        let current_ids: BTreeSet<NodeId> = self.nodes.iter().map(|node| node.id).collect();
        let stale: Vec<NodeId> = previous_ids.difference(&current_ids).copied().collect();
        for stale_id in stale {
            ui::remove_node(stale_id);
            previous_ids.remove(&stale_id);
        }
        for node in &self.nodes {
            ui::upsert_node(node)?;
            previous_ids.insert(node.id);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builds_all_surface_a_widgets_with_deterministic_sibling_ordering() {
        let mut ui = UiBuilder::new();
        ui.column(1, None, layout_box(6.0, 8.0, false))
            .card(
                2,
                Some(1),
                UiSurfaceStyle::Sunken,
                layout_box(4.0, 4.0, false),
            )
            .pixel_canvas(3, Some(2), 1, 256.0, 256.0, true)
            .row(4, Some(1), layout_box(8.0, 0.0, true))
            .stat(5, Some(4), "Points", "128", UiTone::Readout)
            .badge(6, Some(4), "LIVE", UiTone::StatusLive)
            .text(
                7,
                Some(1),
                "Controls",
                UiTone::Header.into_role_test(),
                UiTone::Header,
            )
            .button(8, Some(1), "Drop Pin", UiTone::AccentSearch, true, false)
            .toggle(9, Some(1), "3D Bounds", true, true)
            .slider(
                10,
                Some(1),
                "Zoom",
                1.5,
                0.5,
                4.0,
                0.25,
                Some("x".into()),
                true,
            )
            .select(
                11,
                Some(1),
                "Plane",
                vec!["XZ".into(), "XY".into(), "ZY".into()],
                0,
                true,
            )
            .text_input(12, Some(1), "Filter", "", 64, true)
            .meter(13, Some(1), 1.4, Some("Images".into()), UiTone::AccentMeter)
            .divider(14, Some(1))
            .set_visible(12, false);

        let nodes = ui.into_nodes();
        assert_eq!(nodes.len(), 14);
        assert_eq!(nodes[0].id, 1);
        assert_eq!(nodes[0].parent, None);
        assert_eq!(nodes[0].order, 0);

        // Children of node 1 get strictly increasing order indices 0..=9.
        let root_children: Vec<(NodeId, u32)> = nodes
            .iter()
            .filter(|n| n.parent == Some(1))
            .map(|n| (n.id, n.order))
            .collect();
        assert_eq!(
            root_children,
            vec![
                (2, 0),
                (4, 1),
                (7, 2),
                (8, 3),
                (9, 4),
                (10, 5),
                (11, 6),
                (12, 7),
                (13, 8),
                (14, 9),
            ]
        );

        // Children of row 4 start at order 0.
        let row_children: Vec<(NodeId, u32)> = nodes
            .iter()
            .filter(|n| n.parent == Some(4))
            .map(|n| (n.id, n.order))
            .collect();
        assert_eq!(row_children, vec![(5, 0), (6, 1)]);

        // Meter fraction clamped to [0.0, 1.0].
        match &nodes[12].widget {
            UiWidget::Meter(m) => assert_eq!(m.fraction, 1.0),
            other => panic!("expected meter widget, got {other:?}"),
        }

        // Visibility override applied.
        assert!(!nodes[11].visible);
    }

    #[test]
    fn panel_spec_builder_sets_anchor_and_dimensions() {
        let spec = PanelSpecBuilder::new("Minimap", PanelAnchor::LeftStack)
            .width_px(300.0)
            .max_height_px(540.0)
            .collapsible(true)
            .expanded(false)
            .visible(true)
            .build();
        assert_eq!(spec.title, "Minimap");
        assert_eq!(spec.anchor, PanelAnchor::LeftStack);
        assert_eq!(spec.width_px, 300.0);
        assert_eq!(spec.max_height_px, 540.0);
        assert!(spec.collapsible);
        assert!(!spec.expanded);
        assert!(spec.visible);
    }

    trait ToneRoleExt {
        fn into_role_test(self) -> UiTextRole;
    }

    impl ToneRoleExt for UiTone {
        fn into_role_test(self) -> UiTextRole {
            UiTextRole::Label
        }
    }
}
