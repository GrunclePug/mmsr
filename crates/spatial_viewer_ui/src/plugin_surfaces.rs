//! Retained Surface A HUD renderer for sandboxed viewer-side plugin panels.
//!
//! Plugins never spawn arbitrary Bevy UI entities or set [`GlobalZIndex`].
//! Instead, the viewer bridge populates [`PluginUiSurfaces`] with validated,
//! declarative panel trees built from 14 themed widget kinds, and this module
//! diffs them into Bevy UI nodes under [`PluginHudLayer`] (a child of
//! [`HudPanels`] at [`PLUGIN_HUD_Z_INDEX`] = `0`, strictly below all viewer
//! modals).
//!
//! Every plugin panel is wrapped in a mandatory host-drawn
//! `"Plugin · <alias>"` header bar with a host-owned collapse button, clamped
//! to at most `420 × 600` logical pixels, anchored into one of three
//! collision-free HUD slots (`RightColumn`, `LeftStack`, `Floating`), styled
//! with [`HudTheme`] tokens guarded by WCAG contrast checks. Panels remain
//! visible behind the pause menu, which takes all input. Hiding the HUD,
//! opening a context menu, or pointing at a live window hides the panels.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use bevy::ecs::system::SystemParam;
use bevy::input::mouse::{MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::ui::widget::NodeImageMode;
use bevy::ui::{FocusPolicy, RelativeCursorPosition};
use bevy::window::PrimaryWindow;
use spatial_theme::{Gradient, Rgba, Theme};

use crate::hud_chrome::READOUT_WIDTH;
use crate::hud_frame::{
    hud_dock_rect, hud_gizmo_rect, hud_safe_frame, pause_menu_captures_input, HUD_GAP, HUD_INSET,
};
use crate::hud_style::{
    chassis_drop_shadow, set_slider_fraction, ui_color, Chassis, DotMatrix, HudFonts,
    HudInteraction, HudKey, HudKeyLabel, HudTheme, HudToggle, TextRole,
};
use crate::input_bindings::{PluginKeyboardFocus, UiPointerInput};
use crate::text_entry::{
    ActivePluginTextInput, PluginTextEntryBox, TextEntry, TextEntryBox, TextEntryTarget,
    MAX_PLUGIN_SURFACE_CHARS,
};
use crate::text_field_view::{spawn_text_field_viewport, TextFieldBinding};
use crate::{
    cursor_fraction, display_if, set_field, HudVisibility, PauseMenuState, UiInputCapture,
    ViewerUiPanel, PLUGIN_HUD_Z_INDEX,
};

/// Minimum allowed plugin HUD panel width in logical pixels.
pub const MIN_PLUGIN_PANEL_WIDTH_PX: f32 = 120.0;
/// Hard ceiling on plugin HUD panel width in logical pixels.
pub const MAX_PLUGIN_PANEL_WIDTH_PX: f32 = 420.0;
/// Minimum allowed plugin HUD panel height in logical pixels.
pub const MIN_PLUGIN_PANEL_HEIGHT_PX: f32 = 80.0;
/// Hard ceiling on plugin HUD panel height in logical pixels.
pub const MAX_PLUGIN_PANEL_HEIGHT_PX: f32 = 600.0;
/// Maximum retained widget tree depth per panel.
pub const MAX_PLUGIN_UI_DEPTH: usize = 12;
/// Maximum retained widget nodes per panel.
pub const MAX_PLUGIN_UI_NODES_PER_PANEL: usize = 512;
/// Maximum outbound UI events retained before oldest move events are dropped.
pub const MAX_PLUGIN_UI_EVENTS: usize = 256;
/// Default top clearance for `LeftStack` below `ControlPanelPill` + `EditPill`.
const DEFAULT_LEFT_STACK_TOP_PX: f32 = HUD_INSET + 56.0 + HUD_GAP;
/// Maximum layout gap/padding accepted from a plugin layout box.
const MAX_LAYOUT_SPACING_PX: f32 = 32.0;
/// Maximum viewport height fraction a plugin panel may occupy.
const MAX_PANEL_VIEWPORT_HEIGHT_FRACTION: f32 = 0.65;
/// WCAG 2.1 AA minimum contrast for normal-weight text.
const WCAG_NORMAL_TEXT_MIN: f32 = 4.5;
/// WCAG 2.1 AA minimum contrast for large text / supporting badges & icons.
const WCAG_SUPPORTING_MIN: f32 = 3.0;
/// Default max characters for plugin labels and titles.
const MAX_LABEL_CHARS: usize = 160;
const MAX_ALIAS_CHARS: usize = 48;
const MAX_TEXT_CHARS: usize = 1024;
const MAX_SELECT_OPTIONS: usize = 64;
const MIN_CANVAS_DISPLAY_PX: f32 = 16.0;

// ---------------------------------------------------------------------------
// Public Declarative Surface A Contract (Bevy-native, sandbox-independent)
// ---------------------------------------------------------------------------

/// Collision-free HUD anchor slot for a plugin Surface A panel.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PluginPanelAnchor {
    /// Stacked inside `HudRightColumn` (clamped to `READOUT_WIDTH` = 340 px)
    /// above the axis gizmo.
    #[default]
    RightColumn,
    /// Stacked on the left edge below `ControlPanelPill` + `EditPill` and
    /// above the bottom-left dock drawers.
    LeftStack,
    /// Floating inside `hud_safe_frame`, clamped clear of the dock (including
    /// the Pause/Menu cap) and the axis gizmo.
    Floating,
}

/// Semantic theme tone mapped to [`HudTheme`] tokens and WCAG-checked against
/// its enclosing surface.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PluginUiTone {
    #[default]
    Primary,
    Secondary,
    Muted,
    Readout,
    Header,
    Badge,
    AccentHardware,
    AccentSearch,
    AccentMeter,
    StatusLive,
    StatusInfo,
    StatusOk,
    StatusWarning,
    StatusError,
    AxisX,
    AxisY,
    AxisZ,
}

impl PluginUiTone {
    /// Every tone variant, used for exhaustive WCAG verification.
    pub const ALL: [Self; 17] = [
        Self::Primary,
        Self::Secondary,
        Self::Muted,
        Self::Readout,
        Self::Header,
        Self::Badge,
        Self::AccentHardware,
        Self::AccentSearch,
        Self::AccentMeter,
        Self::StatusLive,
        Self::StatusInfo,
        Self::StatusOk,
        Self::StatusWarning,
        Self::StatusError,
        Self::AxisX,
        Self::AxisY,
        Self::AxisZ,
    ];
}

/// Typography role mapped to [`HudFonts`] + [`HudTheme`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PluginUiTextRole {
    #[default]
    Body,
    Control,
    Label,
    Title,
    Display,
    Mono,
}

impl PluginUiTextRole {
    fn as_text_role(self) -> TextRole {
        match self {
            Self::Body => TextRole::Body,
            Self::Control => TextRole::Control,
            Self::Label => TextRole::Label,
            Self::Title => TextRole::Title,
            Self::Display => TextRole::Display,
            Self::Mono => TextRole::Mono,
        }
    }
}

/// Surface container background style mapped to [`Chassis`] tokens.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum PluginUiSurfaceStyle {
    Transparent,
    #[default]
    Chassis,
    Tray,
    Sunken,
    Raised,
}

impl PluginUiSurfaceStyle {
    /// Every surface style variant, used for exhaustive WCAG verification.
    pub const ALL: [Self; 5] = [
        Self::Transparent,
        Self::Chassis,
        Self::Tray,
        Self::Sunken,
        Self::Raised,
    ];
}

/// Flex container spacing parameters for `Column`, `Row`, and `Card`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct PluginLayoutBox {
    pub gap_px: f32,
    pub padding_px: f32,
    pub wrap: bool,
}

impl Default for PluginLayoutBox {
    fn default() -> Self {
        Self {
            gap_px: 6.0,
            padding_px: 0.0,
            wrap: false,
        }
    }
}

impl PluginLayoutBox {
    fn sanitized(self) -> Self {
        Self {
            gap_px: finite_clamped(self.gap_px, 0.0, MAX_LAYOUT_SPACING_PX, 6.0),
            padding_px: finite_clamped(self.padding_px, 0.0, MAX_LAYOUT_SPACING_PX, 0.0),
            wrap: self.wrap,
        }
    }
}

/// Pointer button reported by interactive `PixelCanvas` events.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PluginPointerButton {
    Primary,
    Secondary,
}

/// All 14 declarative Surface A widget kinds.
#[derive(Clone, Debug, PartialEq)]
pub enum PluginUiWidget {
    Column {
        layout: PluginLayoutBox,
        children: Vec<PluginUiNode>,
    },
    Row {
        layout: PluginLayoutBox,
        children: Vec<PluginUiNode>,
    },
    Card {
        style: PluginUiSurfaceStyle,
        layout: PluginLayoutBox,
        children: Vec<PluginUiNode>,
    },
    Text {
        text: String,
        role: PluginUiTextRole,
        tone: PluginUiTone,
    },
    Badge {
        text: String,
        tone: PluginUiTone,
    },
    Stat {
        label: String,
        value: String,
        tone: PluginUiTone,
    },
    Button {
        label: String,
        tone: PluginUiTone,
        enabled: bool,
        active: bool,
    },
    Toggle {
        label: String,
        checked: bool,
        enabled: bool,
    },
    Slider {
        label: String,
        value: f32,
        min: f32,
        max: f32,
        step: f32,
        unit: Option<String>,
        enabled: bool,
    },
    Select {
        label: String,
        options: Vec<String>,
        selected: u32,
        enabled: bool,
    },
    TextInput {
        placeholder: String,
        value: String,
        max_len: u32,
        enabled: bool,
    },
    Meter {
        fraction: f32,
        label: Option<String>,
        tone: PluginUiTone,
    },
    Divider,
    PixelCanvas {
        surface_id: u32,
        image: Handle<Image>,
        width: f32,
        height: f32,
        interactive: bool,
    },
}

/// One node in a retained plugin Surface A widget tree.
#[derive(Clone, Debug, PartialEq)]
pub struct PluginUiNode {
    pub id: String,
    pub visible: bool,
    pub widget: PluginUiWidget,
}

impl PluginUiNode {
    pub fn new(id: impl Into<String>, widget: PluginUiWidget) -> Self {
        Self {
            id: id.into(),
            visible: true,
            widget,
        }
    }

    pub fn with_visible(mut self, visible: bool) -> Self {
        self.visible = visible;
        self
    }

    fn update_surface_image(&mut self, surface_id: u32, image: &Handle<Image>) -> bool {
        match &mut self.widget {
            PluginUiWidget::PixelCanvas {
                surface_id: id,
                image: current,
                ..
            } if *id == surface_id => {
                if current.id() != image.id() {
                    *current = image.clone();
                    return true;
                }
                false
            }
            PluginUiWidget::Column { children, .. }
            | PluginUiWidget::Row { children, .. }
            | PluginUiWidget::Card { children, .. } => {
                let mut changed = false;
                for child in children {
                    changed |= child.update_surface_image(surface_id, image);
                }
                changed
            }
            _ => false,
        }
    }
}

/// Desired retained Surface A panel state for one sandboxed viewer module.
#[derive(Clone, Debug, PartialEq)]
pub struct PluginUiPanelSpec {
    pub module_key: String,
    pub plugin_alias: String,
    pub title: String,
    pub anchor: PluginPanelAnchor,
    /// Desired `(width, max_height)` in logical pixels; clamped strictly to
    /// `120..=420` × `80..=600` (and `<= READOUT_WIDTH` in `RightColumn`).
    pub max_size: Vec2,
    pub collapsible: bool,
    pub expanded: bool,
    pub visible: bool,
    pub root: PluginUiNode,
}

impl PluginUiPanelSpec {
    /// Clamped logical `(width, max_height)` honoring the hard `420 × 600` cap
    /// and right-column width constraint.
    pub fn clamped_size(&self) -> Vec2 {
        let max_w = match self.anchor {
            PluginPanelAnchor::RightColumn => READOUT_WIDTH.min(MAX_PLUGIN_PANEL_WIDTH_PX),
            PluginPanelAnchor::LeftStack | PluginPanelAnchor::Floating => MAX_PLUGIN_PANEL_WIDTH_PX,
        };
        Vec2::new(
            finite_clamped(self.max_size.x, MIN_PLUGIN_PANEL_WIDTH_PX, max_w, 300.0),
            finite_clamped(
                self.max_size.y,
                MIN_PLUGIN_PANEL_HEIGHT_PX,
                MAX_PLUGIN_PANEL_HEIGHT_PX,
                360.0,
            ),
        )
    }

    /// Mandatory host-drawn attribution title: always begins with
    /// `"Plugin · <alias>"` so a sandboxed plugin can never spoof native viewer
    /// dialogs.
    pub fn host_header_text(&self) -> String {
        let alias = sanitize_single_line(&self.plugin_alias, MAX_ALIAS_CHARS);
        let alias = if alias.is_empty() {
            "plugin".to_owned()
        } else {
            alias
        };
        let title = sanitize_single_line(&self.title, MAX_LABEL_CHARS);
        if title.is_empty() || title.eq_ignore_ascii_case(&alias) {
            format!("Plugin \u{00b7} {alias}")
        } else {
            format!("Plugin \u{00b7} {alias} \u{2014} {title}")
        }
    }
}

/// Desired retained Surface A panels across all loaded viewer modules.
#[derive(Resource, Default, Debug)]
pub struct PluginUiSurfaces {
    panels: BTreeMap<String, PluginUiPanelSpec>,
    /// Host-owned user collapse overrides keyed by `module_key`.
    user_collapsed: HashMap<String, bool>,
    /// Optional floating panel positions (logical pixels relative to safe frame).
    floating_positions: HashMap<String, Vec2>,
    revision: u64,
}

impl PluginUiSurfaces {
    /// Inserts or updates a module's panel spec, clamping `max_size` to hard
    /// host ceilings. Only bumps [`Self::revision`] when content actually
    /// changes.
    pub fn upsert_panel(&mut self, mut spec: PluginUiPanelSpec) {
        spec.max_size = spec.clamped_size();
        let key = spec.module_key.clone();
        if self.panels.get(&key) == Some(&spec) {
            return;
        }
        self.panels.insert(key, spec);
        self.revision = self.revision.wrapping_add(1);
    }

    /// Removes a module's panel (used on module unload or fault quarantine).
    pub fn remove_panel(&mut self, module_key: &str) -> bool {
        self.user_collapsed.remove(module_key);
        self.floating_positions.remove(module_key);
        if self.panels.remove(module_key).is_some() {
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }

    /// Clears all panels and user collapse overrides.
    pub fn clear(&mut self) {
        if !self.panels.is_empty() || !self.user_collapsed.is_empty() {
            self.panels.clear();
            self.user_collapsed.clear();
            self.floating_positions.clear();
            self.revision = self.revision.wrapping_add(1);
        }
    }

    pub fn panel(&self, module_key: &str) -> Option<&PluginUiPanelSpec> {
        self.panels.get(module_key)
    }

    pub fn panels(&self) -> &BTreeMap<String, PluginUiPanelSpec> {
        &self.panels
    }

    pub fn revision(&self) -> u64 {
        self.revision
    }

    /// Whether a panel body is currently expanded after applying any host-owned
    /// collapse override.
    pub fn is_panel_expanded(&self, spec: &PluginUiPanelSpec) -> bool {
        match self.user_collapsed.get(&spec.module_key) {
            Some(&collapsed) => !collapsed,
            None => spec.expanded,
        }
    }

    /// Toggles the host-owned collapse override for `module_key`.
    pub fn toggle_user_collapsed(&mut self, module_key: &str) {
        let Some(spec) = self.panels.get(module_key) else {
            return;
        };
        let currently_expanded = self.is_panel_expanded(spec);
        self.user_collapsed
            .insert(module_key.to_owned(), currently_expanded);
        self.revision = self.revision.wrapping_add(1);
    }

    /// Modules whose panel in the right column is expanded and has a key to
    /// expand it again.
    pub(crate) fn expanded_right_column(&self) -> Vec<String> {
        self.panels
            .values()
            .filter(|spec| {
                spec.anchor == PluginPanelAnchor::RightColumn
                    && spec.collapsible
                    && self.is_panel_expanded(spec)
            })
            .map(|spec| spec.module_key.clone())
            .collect()
    }

    /// Sets an explicit host-owned collapse override for `module_key`.
    pub fn set_user_collapsed(&mut self, module_key: &str, collapsed: bool) {
        if self.user_collapsed.insert(module_key.to_owned(), collapsed) != Some(collapsed) {
            self.revision = self.revision.wrapping_add(1);
        }
    }

    /// Sets the preferred floating position (clamped inside safe bounds on layout).
    pub fn set_floating_position(&mut self, module_key: &str, position: Vec2) {
        if position.is_finite() {
            self.floating_positions
                .insert(module_key.to_owned(), position);
            self.revision = self.revision.wrapping_add(1);
        }
    }

    /// Updates every `PixelCanvas` referencing `(module_key, surface_id)` to a
    /// freshly rotated `Handle<Image>` after a Surface B resize.
    pub fn update_surface_image(
        &mut self,
        module_key: &str,
        surface_id: u32,
        image: Handle<Image>,
    ) -> bool {
        let Some(panel) = self.panels.get_mut(module_key) else {
            return false;
        };
        if panel.root.update_surface_image(surface_id, &image) {
            self.revision = self.revision.wrapping_add(1);
            true
        } else {
            false
        }
    }
}

/// Outbound user interaction events produced by rendered Surface A widgets and
/// embedded `PixelCanvas` nodes.
#[derive(Clone, Debug, PartialEq)]
pub enum PluginUiEvent {
    ButtonClick {
        module_key: String,
        node_id: String,
    },
    ToggleChanged {
        module_key: String,
        node_id: String,
        checked: bool,
    },
    SliderChanged {
        module_key: String,
        node_id: String,
        value: f32,
    },
    SelectChanged {
        module_key: String,
        node_id: String,
        selected: u32,
    },
    TextInputChanged {
        module_key: String,
        node_id: String,
        text: String,
    },
    TextInputSubmit {
        module_key: String,
        node_id: String,
        text: String,
    },
    NodeHover {
        module_key: String,
        node_id: String,
        hovered: bool,
    },
    CanvasPointerDown {
        module_key: String,
        node_id: String,
        surface_id: u32,
        uv: Vec2,
        button: PluginPointerButton,
    },
    CanvasPointerMove {
        module_key: String,
        node_id: String,
        surface_id: u32,
        uv: Vec2,
    },
    CanvasPointerUp {
        module_key: String,
        node_id: String,
        surface_id: u32,
        uv: Vec2,
        button: PluginPointerButton,
        /// `true` only when a matching [`Self::CanvasPointerDown`] with the
        /// same button originated on this same `(module_key, surface_id)`.
        paired_click: bool,
    },
    CanvasPointerLeave {
        module_key: String,
        node_id: String,
        surface_id: u32,
    },
    CanvasScroll {
        module_key: String,
        node_id: String,
        surface_id: u32,
        uv: Vec2,
        delta_y: f32,
    },
    FocusChanged {
        module_key: String,
        node_id: Option<String>,
    },
}

/// Bounded outbound event queue drained by the viewer sandbox coordinator.
#[derive(Resource, Default, Debug)]
pub struct PluginUiEvents {
    queue: VecDeque<PluginUiEvent>,
}

impl PluginUiEvents {
    /// Appends an event, coalescing consecutive pointer moves on the same
    /// canvas so discrete clicks and submits are never dropped.
    pub fn push(&mut self, event: PluginUiEvent) {
        if let PluginUiEvent::CanvasPointerMove {
            ref module_key,
            surface_id,
            ..
        } = event
        {
            if let Some(PluginUiEvent::CanvasPointerMove {
                module_key: prev_module,
                surface_id: prev_surface,
                ..
            }) = self.queue.back()
            {
                if prev_module == module_key && *prev_surface == surface_id {
                    self.queue.pop_back();
                }
            }
        }
        if self.queue.len() >= MAX_PLUGIN_UI_EVENTS {
            if let Some(move_pos) = self
                .queue
                .iter()
                .position(|queued| matches!(queued, PluginUiEvent::CanvasPointerMove { .. }))
            {
                self.queue.remove(move_pos);
            } else {
                self.queue.pop_front();
            }
        }
        self.queue.push_back(event);
    }

    pub fn drain(&mut self) -> Vec<PluginUiEvent> {
        self.queue.drain(..).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.queue.is_empty()
    }

    pub fn len(&self) -> usize {
        self.queue.len()
    }
}

// ---------------------------------------------------------------------------
// Text Sanitization & WCAG Contrast Guard
// ---------------------------------------------------------------------------

/// Strips ASCII/Unicode control characters and BiDi override code points from
/// untrusted plugin strings, truncating cleanly to `max_chars`.
pub fn sanitize_plugin_text(input: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for ch in input.chars() {
        if is_forbidden_char(ch) {
            continue;
        }
        if out.chars().count() >= max_chars {
            break;
        }
        out.push(ch);
    }
    out
}

fn sanitize_single_line(input: &str, max_chars: usize) -> String {
    let mut out = String::new();
    for ch in input.chars() {
        if matches!(ch, '\n' | '\r' | '\t') {
            if !out.ends_with(' ') && !out.is_empty() {
                if out.chars().count() >= max_chars {
                    break;
                }
                out.push(' ');
            }
            continue;
        }
        if is_forbidden_char(ch) {
            continue;
        }
        if out.chars().count() >= max_chars {
            break;
        }
        out.push(ch);
    }
    out.trim().to_owned()
}

fn is_forbidden_char(ch: char) -> bool {
    ch.is_control()
        || matches!(
            ch,
            '\u{061C}'
                | '\u{200E}'
                | '\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
        )
}

fn srgb_to_linear(channel: f32) -> f32 {
    let c = channel.clamp(0.0, 1.0);
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

fn relative_luminance([r, g, b]: [f32; 3]) -> f32 {
    0.2126 * srgb_to_linear(r) + 0.7152 * srgb_to_linear(g) + 0.0722 * srgb_to_linear(b)
}

fn composite_over(fg: Rgba, bg_rgb: [f32; 3]) -> [f32; 3] {
    let alpha = fg.0[3].clamp(0.0, 1.0);
    [
        bg_rgb[0] * (1.0 - alpha) + fg.0[0].clamp(0.0, 1.0) * alpha,
        bg_rgb[1] * (1.0 - alpha) + fg.0[1].clamp(0.0, 1.0) * alpha,
        bg_rgb[2] * (1.0 - alpha) + fg.0[2].clamp(0.0, 1.0) * alpha,
    ]
}

/// Computes the WCAG 2.1 contrast ratio between straight-alpha sRGB `fg`
/// composited over opaque sRGB `bg`.
pub fn wcag_contrast_ratio(fg: Rgba, bg: Rgba) -> f32 {
    let bg_rgb = composite_over(bg, [0.0, 0.0, 0.0]);
    let fg_rgb = composite_over(fg, bg_rgb);
    let l1 = relative_luminance(fg_rgb);
    let l2 = relative_luminance(bg_rgb);
    let (bright, dark) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    (bright + 0.05) / (dark + 0.05)
}

fn surface_backdrop_stops(surface: PluginUiSurfaceStyle, theme: &Theme) -> [Rgba; 2] {
    let void_top = composite_over(theme.void.background.top, [0.0, 0.0, 0.0]);
    let void_bottom = composite_over(theme.void.background.bottom, [0.0, 0.0, 0.0]);
    let chassis_over = |grad: Gradient, alpha_scale: f32| {
        let top = composite_over(grad.top.with_alpha(grad.top.0[3] * alpha_scale), void_top);
        let bottom = composite_over(
            grad.bottom.with_alpha(grad.bottom.0[3] * alpha_scale),
            void_bottom,
        );
        [
            Rgba::rgb(top[0], top[1], top[2]),
            Rgba::rgb(bottom[0], bottom[1], bottom[2]),
        ]
    };
    let chassis = chassis_over(theme.surface.chassis, theme.surface.chassis_alpha);
    let overlay_on_chassis = |grad: Gradient| {
        let top = composite_over(
            grad.top,
            [chassis[0].0[0], chassis[0].0[1], chassis[0].0[2]],
        );
        let bottom = composite_over(
            grad.bottom,
            [chassis[1].0[0], chassis[1].0[1], chassis[1].0[2]],
        );
        [
            Rgba::rgb(top[0], top[1], top[2]),
            Rgba::rgb(bottom[0], bottom[1], bottom[2]),
        ]
    };
    match surface {
        PluginUiSurfaceStyle::Transparent | PluginUiSurfaceStyle::Chassis => chassis,
        PluginUiSurfaceStyle::Tray => overlay_on_chassis(theme.surface.tray),
        PluginUiSurfaceStyle::Sunken => overlay_on_chassis(theme.surface.sunken),
        PluginUiSurfaceStyle::Raised => overlay_on_chassis(theme.surface.raised),
    }
}

fn tone_raw_color(tone: PluginUiTone, theme: &Theme) -> Rgba {
    match tone {
        PluginUiTone::Primary => theme.ink.primary,
        PluginUiTone::Secondary => theme.ink.secondary,
        PluginUiTone::Muted => theme.ink.muted,
        PluginUiTone::Readout => theme.meter.matrix.readout,
        PluginUiTone::Header => theme.section.header,
        PluginUiTone::Badge => theme.section.badge,
        PluginUiTone::AccentHardware => theme.hardware.domain.accent,
        PluginUiTone::AccentSearch => theme.search.domain.accent,
        PluginUiTone::AccentMeter => theme.meter.matrix.lit,
        PluginUiTone::StatusLive => theme.status.live,
        PluginUiTone::StatusInfo => theme.status.info,
        PluginUiTone::StatusOk => theme.status.ok,
        PluginUiTone::StatusWarning => theme.status.warning,
        PluginUiTone::StatusError => theme.status.error,
        PluginUiTone::AxisX => theme.axes.labels[0],
        PluginUiTone::AxisY => theme.axes.labels[1],
        PluginUiTone::AxisZ => theme.axes.labels[2],
    }
}

fn tone_min_contrast(tone: PluginUiTone) -> f32 {
    match tone {
        PluginUiTone::Primary | PluginUiTone::Readout | PluginUiTone::Header => {
            WCAG_NORMAL_TEXT_MIN
        }
        _ => WCAG_SUPPORTING_MIN,
    }
}

fn worst_contrast_against(color: Rgba, stops: [Rgba; 2]) -> f32 {
    wcag_contrast_ratio(color, stops[0]).min(wcag_contrast_ratio(color, stops[1]))
}

/// Resolves `tone` against `theme` and guarantees WCAG AA readability on
/// `surface` by lifting low-contrast tones toward readable ink (and falling
/// back to white/black if a custom theme's inks are unreadable).
pub fn resolve_tone_color(
    tone: PluginUiTone,
    surface: PluginUiSurfaceStyle,
    theme: &Theme,
) -> Rgba {
    let raw = tone_raw_color(tone, theme);
    let stops = surface_backdrop_stops(surface, theme);
    let minimum = tone_min_contrast(tone);
    if worst_contrast_against(raw, stops) >= minimum {
        return raw;
    }

    let white = Rgba::rgb(1.0, 1.0, 1.0);
    let black = Rgba::rgb(0.0, 0.0, 0.0);
    let target = [theme.ink.primary, theme.ink.inverse, white, black]
        .into_iter()
        .max_by(|a, b| {
            worst_contrast_against(*a, stops).total_cmp(&worst_contrast_against(*b, stops))
        })
        .unwrap_or(white);

    let mix_toward = |t: f32| {
        let a = raw.0[3].max(target.0[3]).clamp(0.0, 1.0);
        Rgba::new(
            raw.0[0] + (target.0[0] - raw.0[0]) * t,
            raw.0[1] + (target.0[1] - raw.0[1]) * t,
            raw.0[2] + (target.0[2] - raw.0[2]) * t,
            a,
        )
    };
    let mut low = 0.0f32;
    let mut high = 1.0f32;
    for _ in 0..16 {
        let mid = 0.5 * (low + high);
        if worst_contrast_against(mix_toward(mid), stops) >= minimum {
            high = mid;
        } else {
            low = mid;
        }
    }
    let lifted = mix_toward(high);
    if worst_contrast_against(lifted, stops) >= minimum {
        lifted
    } else {
        target
    }
}

// ---------------------------------------------------------------------------
// HUD Container Markers, Modal Suspension & Collision-Free Slot Geometry
// ---------------------------------------------------------------------------

/// Root HUD layer for sandboxed plugin panels (`GlobalZIndex(0)`, child of
/// [`crate::HudPanels`]).
#[derive(Component, Clone, Copy, Debug)]
pub struct PluginHudLayer;

/// Right-column plugin slot mounted inside [`crate::HudRightColumn`].
#[derive(Component, Clone, Copy, Debug)]
pub struct PluginRightColumnHost;

/// Fallback right-column slot inside [`PluginHudLayer`] for standalone tests
/// that spawn [`PluginHudLayer`] without `HudRightColumn`.
#[derive(Component, Clone, Copy, Debug)]
pub struct PluginRightColumnFallback;

/// Left-stack plugin slot positioned below `ControlPanelPill` + `EditPill` and
/// above the bottom-left dock drawers.
#[derive(Component, Clone, Copy, Debug)]
pub struct PluginLeftStackSlot;

/// Full-frame pass-through container for `Floating` plugin panels.
#[derive(Component, Clone, Copy, Debug)]
pub struct PluginFloatingLayer;

/// Marker placed on every interactive plugin surface node (`PluginPanelRoot`,
/// `PluginPixelCanvas`, and interactive plugin widgets) so `PreUpdate` pointer
/// capture detects hover across panels and child buttons alike.
#[derive(Component, Clone, Copy, Debug)]
pub struct PluginSurfaceInteractive;

/// Marks a rendered plugin panel container entity.
#[derive(Component, Clone, Debug)]
pub struct PluginPanelRoot {
    pub module_key: String,
    pub anchor: PluginPanelAnchor,
}

#[derive(Component, Clone, Debug)]
struct PluginPanelCollapseButton {
    module_key: String,
}

#[derive(Component, Clone, Copy, Debug)]
struct PluginPanelBody;

#[derive(Component, Clone, Debug)]
struct PluginButtonControl {
    module_key: String,
    node_id: String,
    enabled: bool,
}

#[derive(Component, Clone, Debug)]
struct PluginToggleControl {
    module_key: String,
    node_id: String,
    checked: bool,
    enabled: bool,
}

#[derive(Component, Clone, Debug)]
struct PluginSliderControl {
    module_key: String,
    node_id: String,
    min: f32,
    max: f32,
    step: f32,
    value: f32,
    enabled: bool,
}

#[derive(Component, Clone, Debug)]
struct PluginSelectControl {
    module_key: String,
    node_id: String,
    option_index: u32,
    enabled: bool,
}

#[derive(Component, Clone, Debug)]
pub struct PluginTextInputControl {
    module_key: String,
    node_id: String,
    value: String,
    placeholder: String,
    max_len: u32,
    enabled: bool,
}

/// Interactive or passive Surface B pixel canvas embedded inside a Surface A
/// HUD panel.
#[derive(Component, Clone, Debug)]
pub struct PluginPixelCanvas {
    pub module_key: String,
    pub node_id: String,
    pub surface_id: u32,
    pub interactive: bool,
}

/// Spawns the `RightColumn` plugin slot inside `HudRightColumn`.
pub(crate) fn spawn_plugin_right_column_host(parent: &mut ChildSpawnerCommands) {
    parent.spawn((
        Node {
            display: Display::None,
            width: Val::Percent(100.0),
            flex_direction: FlexDirection::Column,
            align_items: AlignItems::FlexEnd,
            row_gap: Val::Px(HUD_GAP),
            ..default()
        },
        PluginRightColumnHost,
    ));
}

/// Spawns [`PluginHudLayer`] at [`PLUGIN_HUD_Z_INDEX`] (`0`) inside
/// [`crate::HudPanels`] with collision-free `LeftStack`, `Floating`, and
/// fallback `RightColumn` containers.
pub fn spawn_plugin_hud_layer(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                position_type: PositionType::Absolute,
                left: Val::Px(0.0),
                right: Val::Px(0.0),
                top: Val::Px(0.0),
                bottom: Val::Px(0.0),
                ..default()
            },
            GlobalZIndex(PLUGIN_HUD_Z_INDEX),
            FocusPolicy::Pass,
            PluginHudLayer,
        ))
        .with_children(|layer| {
            layer.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(HUD_INSET),
                    top: Val::Px(DEFAULT_LEFT_STACK_TOP_PX),
                    max_width: Val::Px(MAX_PLUGIN_PANEL_WIDTH_PX),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::FlexStart,
                    row_gap: Val::Px(HUD_GAP),
                    overflow: Overflow::scroll_y(),
                    ..default()
                },
                FocusPolicy::Pass,
                PluginLeftStackSlot,
            ));
            layer.spawn((
                Node {
                    position_type: PositionType::Absolute,
                    left: Val::Px(0.0),
                    right: Val::Px(0.0),
                    top: Val::Px(0.0),
                    bottom: Val::Px(0.0),
                    ..default()
                },
                FocusPolicy::Pass,
                PluginFloatingLayer,
            ));
            layer.spawn((
                Node {
                    display: Display::None,
                    position_type: PositionType::Absolute,
                    top: Val::Px(HUD_INSET),
                    right: Val::Px(HUD_INSET),
                    width: Val::Px(READOUT_WIDTH),
                    flex_direction: FlexDirection::Column,
                    align_items: AlignItems::FlexEnd,
                    row_gap: Val::Px(HUD_GAP),
                    overflow: Overflow::scroll_y(),
                    ..default()
                },
                FocusPolicy::Pass,
                PluginRightColumnFallback,
            ));
        });
}

/// Returns `true` when the HUD is hidden, a context menu is open, or the
/// pointer is over a live window. The pause scrim just dims the panels.
fn plugin_panels_hidden(capture: Option<&UiInputCapture>, hud: Option<&HudVisibility>) -> bool {
    hud.is_some_and(|hud| hud.hidden)
        || capture.is_some_and(|cap| cap.context_menu_open || cap.pointer_over_live_window)
}

/// Returns `true` when panels are hidden or the pause menu owns the input.
/// Plugin input and 3D overlays stay suspended through the closing frame.
pub fn plugin_hud_suspended(
    pause_menu: Option<&PauseMenuState>,
    capture: Option<&UiInputCapture>,
    hud: Option<&HudVisibility>,
) -> bool {
    pause_menu_captures_input(pause_menu, capture) || plugin_panels_hidden(capture, hud)
}

/// Computes a safe `(left, top)` offset inside [`hud_safe_frame`] for a
/// `Floating` plugin panel of `panel_size` so it never overlaps the bottom
/// dock (including the Pause/Menu button) or the bottom-right axis gizmo.
pub fn clamp_floating_panel_position(desired: Vec2, panel_size: Vec2, window_size: Vec2) -> Vec2 {
    let frame = hud_safe_frame(window_size);
    let safe_w = frame.width();
    let safe_h = frame.height();
    let inset = HUD_INSET.min(safe_w * 0.25).min(safe_h * 0.25);

    let dock = hud_dock_rect(window_size);
    let gizmo = hud_gizmo_rect(window_size);

    // Reserve bottom band above both dock and gizmo so floating plugin panels
    // can never obstruct either the Pause/Menu dock button or the axis gizmo.
    let dock_top_local = (dock.min.y - frame.min.y - HUD_GAP).max(inset);
    let gizmo_top_local = gizmo
        .map(|g| (g.min.y - frame.min.y - HUD_GAP).max(inset))
        .unwrap_or(safe_h - inset);
    let max_bottom = dock_top_local.min(gizmo_top_local);

    let max_left = (safe_w - inset - panel_size.x).max(inset);
    let max_top = (max_bottom - panel_size.y).max(inset);

    let x = if desired.x.is_finite() {
        desired.x
    } else {
        max_left
    };
    let y = if desired.y.is_finite() {
        desired.y
    } else {
        inset
    };
    Vec2::new(x.clamp(inset, max_left), y.clamp(inset, max_top))
}

fn default_floating_position(index: usize, panel_size: Vec2, window_size: Vec2) -> Vec2 {
    let frame = hud_safe_frame(window_size);
    let base_x = (frame.width() - HUD_INSET - READOUT_WIDTH - HUD_GAP - panel_size.x)
        .max(HUD_INSET + (index as f32) * 24.0);
    let base_y = DEFAULT_LEFT_STACK_TOP_PX + (index as f32) * 32.0;
    clamp_floating_panel_position(Vec2::new(base_x, base_y), panel_size, window_size)
}

/// Computes the vertical `(top, max_height)` in logical pixels for
/// [`PluginLeftStackSlot`], positioned strictly below the top-left control bar
/// and above the bottom-left dock.
pub fn left_stack_bounds(window_size: Vec2, top_bar_bottom_px: f32) -> (f32, f32) {
    let frame = hud_safe_frame(window_size);
    let top = top_bar_bottom_px.max(DEFAULT_LEFT_STACK_TOP_PX);
    let dock = hud_dock_rect(window_size);
    let bottom_limit = (dock.min.y - frame.min.y - HUD_GAP).max(top);
    let max_height = (bottom_limit - top).clamp(0.0, MAX_PLUGIN_PANEL_HEIGHT_PX);
    (top, max_height)
}

// ---------------------------------------------------------------------------
// Retained Diffing State & ECS Sync Systems
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum WidgetKindTag {
    Column,
    Row,
    Card,
    Text,
    Badge,
    Stat,
    Button,
    Toggle,
    Slider,
    Select,
    TextInput,
    Meter,
    Divider,
    PixelCanvas,
}

impl PluginUiWidget {
    fn kind_tag(&self) -> WidgetKindTag {
        match self {
            Self::Column { .. } => WidgetKindTag::Column,
            Self::Row { .. } => WidgetKindTag::Row,
            Self::Card { .. } => WidgetKindTag::Card,
            Self::Text { .. } => WidgetKindTag::Text,
            Self::Badge { .. } => WidgetKindTag::Badge,
            Self::Stat { .. } => WidgetKindTag::Stat,
            Self::Button { .. } => WidgetKindTag::Button,
            Self::Toggle { .. } => WidgetKindTag::Toggle,
            Self::Slider { .. } => WidgetKindTag::Slider,
            Self::Select { .. } => WidgetKindTag::Select,
            Self::TextInput { .. } => WidgetKindTag::TextInput,
            Self::Meter { .. } => WidgetKindTag::Meter,
            Self::Divider => WidgetKindTag::Divider,
            Self::PixelCanvas { .. } => WidgetKindTag::PixelCanvas,
        }
    }
}

#[derive(Debug)]
enum NodePartEntities {
    Container,
    Text {
        text: Entity,
    },
    Badge {
        text: Entity,
    },
    Stat {
        label: Entity,
        value: Entity,
    },
    Button {
        button: Entity,
        label: Entity,
    },
    Toggle {
        toggle: Entity,
        label: Entity,
    },
    Slider {
        label: Entity,
        readout: Entity,
        track: Entity,
    },
    Select {
        label: Entity,
        option_count: usize,
        option_buttons: Vec<Entity>,
        option_labels: Vec<Entity>,
        value_text: Option<Entity>,
    },
    TextInput {
        button: Entity,
        text: Entity,
    },
    Meter {
        label: Option<Entity>,
        readout: Option<Entity>,
        matrix: Entity,
    },
    Divider,
    PixelCanvas {
        canvas: Entity,
    },
}

#[derive(Debug)]
struct SpawnedNodeRecord {
    root: Entity,
    tag: WidgetKindTag,
    surface: PluginUiSurfaceStyle,
    parts: NodePartEntities,
}

#[derive(Debug)]
struct SpawnedPanelRecord {
    root: Entity,
    header_text: Entity,
    collapse_label: Entity,
    body: Entity,
    anchor: PluginPanelAnchor,
    spec: PluginUiPanelSpec,
    expanded: bool,
    nodes: HashMap<String, SpawnedNodeRecord>,
}

/// Internal retained diffing and interaction state for [`PluginSurfacesPlugin`].
#[derive(Resource, Default, Debug)]
pub struct PluginUiRuntimeState {
    last_revision: Option<u64>,
    last_theme_change_tick: u32,
    panels: HashMap<String, SpawnedPanelRecord>,
    /// Tracks which `(module_key, surface_id, button)` currently has an active
    /// pointer-down originating on that exact surface (for click-gesture
    /// validation on pointer-up).
    active_canvas_presses: HashMap<(String, u32, PluginPointerButton), String>,
    /// Tracks hovered canvas state `(module_key, node_id, surface_id) -> last_uv`.
    hovered_canvases: HashMap<(String, String, u32), Option<Vec2>>,
    /// Tracks hovered generic nodes for `NodeHover` transitions.
    hovered_nodes: HashSet<(String, String)>,
    /// Last synced text-input draft so `TextInputChanged` emits only on real deltas.
    last_text_draft: Option<(String, String, String)>,
    /// Tracks the last known `(module_key, node_id)` holding plugin text entry
    /// so external cancellations (e.g. click-outside clearing
    /// [`ActivePluginTextInput`] before `Update`) still emit `FocusChanged(None)`.
    active_text_owner: Option<(String, String)>,
    /// Tracks which `(module_key, node_id)` currently displays the live typing
    /// caret so blur/submit immediately restores its resting text.
    displayed_text_owner: Option<(String, String)>,
}

/// Update system set for sandboxed plugin HUD widget and canvas input.
///
/// The viewer orders this after `manage_right_drag_cursor` so classified
/// [`crate::WorldRightClick`] messages reach plugin canvases on the same frame.
#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub struct PluginUiInputSystems;

/// Registers Surface A retained plugin HUD resources and systems.
pub struct PluginSurfacesPlugin;

impl Plugin for PluginSurfacesPlugin {
    fn build(&self, app: &mut App) {
        app.add_message::<crate::WorldRightClick>()
            .init_resource::<PluginUiSurfaces>()
            .init_resource::<PluginUiEvents>()
            .init_resource::<ActivePluginTextInput>()
            .init_resource::<PluginKeyboardFocus>()
            .init_resource::<PluginUiRuntimeState>()
            .add_systems(
                PreUpdate,
                update_plugin_surface_pointer_capture.after(crate::update_ui_input_capture),
            )
            .add_systems(
                Update,
                (
                    sync_plugin_hud_visibility,
                    sync_plugin_ui_surfaces,
                    position_plugin_hud_slots,
                    handle_plugin_ui_interactions.in_set(PluginUiInputSystems),
                    sync_active_plugin_text_display,
                )
                    .chain(),
            );
    }
}

/// Updates [`UiInputCapture::pointer_over_plugin_surface`] in `PreUpdate`
/// immediately after [`crate::update_ui_input_capture`] so every `Update`
/// system sees consistent pointer capture across panels, canvases, and child
/// interactive widgets.
pub fn update_plugin_surface_pointer_capture(
    pause_menu: Option<Res<PauseMenuState>>,
    hud: Option<Res<HudVisibility>>,
    mut capture: Option<ResMut<UiInputCapture>>,
    interactive_nodes: Query<&Interaction, With<PluginSurfaceInteractive>>,
) {
    let Some(capture) = capture.as_deref_mut() else {
        return;
    };
    if plugin_hud_suspended(pause_menu.as_deref(), Some(capture), hud.as_deref()) {
        capture.pointer_over_plugin_surface = false;
        return;
    }
    capture.pointer_over_plugin_surface = interactive_nodes
        .iter()
        .any(|interaction| *interaction != Interaction::None);
}

fn clear_module_interaction_state(
    module_key: &str,
    runtime: &mut PluginUiRuntimeState,
    keyboard_focus: Option<&mut PluginKeyboardFocus>,
    active_text: Option<&mut ActivePluginTextInput>,
    text_entry: Option<&mut TextEntry>,
    events: &mut PluginUiEvents,
) {
    runtime
        .active_canvas_presses
        .retain(|(module, _, _), _| module != module_key);
    runtime
        .hovered_canvases
        .retain(|(module, _, _), _| module != module_key);
    runtime
        .hovered_nodes
        .retain(|(module, _)| module != module_key);

    let mut emitted_blur = false;
    if let Some(focus) = keyboard_focus {
        if focus.holder.as_deref() == Some(module_key) {
            focus.holder = None;
            events.push(PluginUiEvent::FocusChanged {
                module_key: module_key.to_owned(),
                node_id: None,
            });
            emitted_blur = true;
        }
    }

    let text_owned_by_module = active_text
        .as_deref()
        .and_then(|active| active.0.as_ref())
        .is_some_and(|(module, _)| module == module_key)
        || runtime
            .active_text_owner
            .as_ref()
            .is_some_and(|(module, _)| module == module_key);
    if text_owned_by_module {
        if let Some(active) = active_text {
            if active
                .0
                .as_ref()
                .is_some_and(|(module, _)| module == module_key)
            {
                active.0 = None;
            }
        }
        if runtime
            .active_text_owner
            .as_ref()
            .is_some_and(|(module, _)| module == module_key)
        {
            runtime.active_text_owner = None;
        }
        if runtime
            .last_text_draft
            .as_ref()
            .is_some_and(|(module, _, _)| module == module_key)
        {
            runtime.last_text_draft = None;
        }
        if let Some(entry) = text_entry {
            if entry.editing() == Some(TextEntryTarget::PluginSurface) {
                entry.cancel();
            }
        }
        if !emitted_blur {
            events.push(PluginUiEvent::FocusChanged {
                module_key: module_key.to_owned(),
                node_id: None,
            });
        }
    }
}

fn active_text_input_is_editable(node: &PluginUiNode, target_id: &str) -> bool {
    if !node.visible {
        return false;
    }
    if node.id == target_id {
        return matches!(node.widget, PluginUiWidget::TextInput { enabled: true, .. });
    }
    match &node.widget {
        PluginUiWidget::Column { children, .. }
        | PluginUiWidget::Row { children, .. }
        | PluginUiWidget::Card { children, .. } => children
            .iter()
            .any(|child| active_text_input_is_editable(child, target_id)),
        _ => false,
    }
}

fn end_active_plugin_text_for_non_text_press(
    active_text: Option<&mut ActivePluginTextInput>,
    text_entry: Option<&mut TextEntry>,
    runtime: &mut PluginUiRuntimeState,
    keyboard_focus: Option<&mut PluginKeyboardFocus>,
    blurred_this_frame: &mut HashSet<String>,
    events: &mut PluginUiEvents,
) {
    let owner = active_text
        .and_then(|active| active.0.take())
        .or_else(|| runtime.active_text_owner.take());
    runtime.active_text_owner = None;
    let mut released_mod: Option<String> = None;
    if let Some((prev_mod, _)) = owner {
        runtime.last_text_draft = None;
        if let Some(entry) = text_entry {
            if entry.editing() == Some(TextEntryTarget::PluginSurface) {
                entry.cancel();
            }
        }
        released_mod = Some(prev_mod);
    }
    if let Some(focus) = keyboard_focus {
        if let Some(prev_holder) = focus.holder.take() {
            if released_mod.is_none() {
                released_mod = Some(prev_holder);
            } else if released_mod.as_deref() != Some(prev_holder.as_str())
                && blurred_this_frame.insert(prev_holder.clone())
            {
                events.push(PluginUiEvent::FocusChanged {
                    module_key: prev_holder,
                    node_id: None,
                });
            }
        }
    }
    if let Some(prev_mod) = released_mod {
        if blurred_this_frame.insert(prev_mod.clone()) {
            events.push(PluginUiEvent::FocusChanged {
                module_key: prev_mod,
                node_id: None,
            });
        }
    }
}

fn switch_keyboard_focus(
    keyboard_focus: Option<&mut PluginKeyboardFocus>,
    blurred_this_frame: &mut HashSet<String>,
    events: &mut PluginUiEvents,
    next_module: &str,
    next_node_id: &str,
) {
    let Some(focus) = keyboard_focus else {
        return;
    };
    if focus.holder.as_deref() == Some(next_module) {
        return;
    }
    if let Some(prev) = focus.holder.replace(next_module.to_owned()) {
        if blurred_this_frame.insert(prev.clone()) {
            events.push(PluginUiEvent::FocusChanged {
                module_key: prev,
                node_id: None,
            });
        }
    }
    events.push(PluginUiEvent::FocusChanged {
        module_key: next_module.to_owned(),
        node_id: Some(next_node_id.to_owned()),
    });
}

/// Sync panel visibility and release focus and presses when input is suspended.
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub fn sync_plugin_hud_visibility(
    pause_menu: Option<Res<PauseMenuState>>,
    hud: Option<Res<HudVisibility>>,
    mut capture: Option<ResMut<UiInputCapture>>,
    surfaces: Res<PluginUiSurfaces>,
    mut runtime: ResMut<PluginUiRuntimeState>,
    mut text_entry: Option<ResMut<TextEntry>>,
    mut active_text: Option<ResMut<ActivePluginTextInput>>,
    mut keyboard_focus: Option<ResMut<PluginKeyboardFocus>>,
    mut events: ResMut<PluginUiEvents>,
    mut interactions: Query<&mut Interaction, With<PluginSurfaceInteractive>>,
    mut layer_q: Query<
        &mut Node,
        (
            With<PluginHudLayer>,
            Without<PluginRightColumnHost>,
            Without<PluginRightColumnFallback>,
        ),
    >,
    mut right_host_q: Query<
        &mut Node,
        (
            With<PluginRightColumnHost>,
            Without<PluginHudLayer>,
            Without<PluginRightColumnFallback>,
        ),
    >,
    mut right_fallback_q: Query<
        &mut Node,
        (
            With<PluginRightColumnFallback>,
            Without<PluginHudLayer>,
            Without<PluginRightColumnHost>,
        ),
    >,
) {
    let suspended = plugin_hud_suspended(pause_menu.as_deref(), capture.as_deref(), hud.as_deref());
    let visible = !plugin_panels_hidden(capture.as_deref(), hud.as_deref());
    let has_right_column_panel = surfaces
        .panels
        .values()
        .any(|panel| panel.visible && panel.anchor == PluginPanelAnchor::RightColumn);
    let has_right_host = !right_host_q.is_empty();

    for mut node in &mut layer_q {
        set_field(&mut node, |n| &mut n.display, display_if(visible));
    }
    for mut node in &mut right_host_q {
        set_field(
            &mut node,
            |n| &mut n.display,
            display_if(visible && has_right_column_panel),
        );
    }
    for mut node in &mut right_fallback_q {
        set_field(
            &mut node,
            |n| &mut n.display,
            display_if(visible && !has_right_host && has_right_column_panel),
        );
    }

    if suspended {
        if let Some(cap) = capture.as_deref_mut() {
            cap.pointer_over_plugin_surface = false;
        }
        // Bevy keeps presses alive under a blocking overlay until release.
        // Cancel them here so a held slider cannot resume its drag.
        for mut interaction in &mut interactions {
            interaction.set_if_neq(Interaction::None);
        }
        runtime.active_canvas_presses.clear();
        runtime.hovered_canvases.clear();
        runtime.hovered_nodes.clear();
        runtime.last_text_draft = None;

        let mut blurred_modules = HashSet::new();
        if let Some(focus) = keyboard_focus.as_deref_mut() {
            if let Some(prev) = focus.holder.take() {
                blurred_modules.insert(prev.clone());
                events.push(PluginUiEvent::FocusChanged {
                    module_key: prev,
                    node_id: None,
                });
            }
        }
        if let Some(entry) = text_entry.as_deref_mut() {
            if entry.editing() == Some(TextEntryTarget::PluginSurface) {
                entry.cancel();
            }
        }
        let text_owner = active_text
            .as_deref_mut()
            .and_then(|active| active.0.take())
            .or_else(|| runtime.active_text_owner.take());
        runtime.active_text_owner = None;
        if let Some((module_key, _)) = text_owner {
            if blurred_modules.insert(module_key.clone()) {
                events.push(PluginUiEvent::FocusChanged {
                    module_key,
                    node_id: None,
                });
            }
        }
    }
}

#[derive(SystemParam)]
pub struct PluginSurfaceSlots<'w, 's> {
    right_host_q: Query<'w, 's, Entity, With<PluginRightColumnHost>>,
    right_fallback_q: Query<'w, 's, Entity, With<PluginRightColumnFallback>>,
    left_slot_q: Query<'w, 's, Entity, With<PluginLeftStackSlot>>,
    floating_layer_q: Query<'w, 's, Entity, With<PluginFloatingLayer>>,
}

#[derive(SystemParam)]
pub struct PluginPatchQueries<'w, 's> {
    nodes_q: Query<'w, 's, &'static mut Node>,
    texts_q: Query<
        'w,
        's,
        (
            &'static mut Text,
            &'static mut TextFont,
            &'static mut TextColor,
        ),
    >,
    keys_q: Query<'w, 's, &'static mut HudKey>,
    toggles_q: Query<'w, 's, &'static mut HudToggle>,
    matrices_q: Query<'w, 's, &'static mut DotMatrix>,
    images_q: Query<'w, 's, &'static mut ImageNode>,
    toggle_controls_q: Query<'w, 's, &'static mut PluginToggleControl>,
    slider_controls_q: Query<'w, 's, &'static mut PluginSliderControl>,
    button_controls_q: Query<'w, 's, &'static mut PluginButtonControl>,
    select_controls_q: Query<'w, 's, &'static mut PluginSelectControl>,
    text_input_controls_q: Query<'w, 's, &'static mut PluginTextInputControl>,
    canvases_q: Query<'w, 's, &'static mut PluginPixelCanvas>,
    backgrounds_q: Query<'w, 's, &'static mut BackgroundColor>,
    borders_q: Query<'w, 's, &'static mut BorderColor>,
}

/// Reconciles [`PluginUiSurfaces`] against live Bevy UI entities, patching
/// props in place whenever the tree structure is unchanged.
#[allow(clippy::too_many_arguments)]
pub fn sync_plugin_ui_surfaces(
    mut commands: Commands,
    surfaces: Res<PluginUiSurfaces>,
    theme: Option<Res<HudTheme>>,
    fonts: Option<Res<HudFonts>>,
    windows: Query<&Window, With<PrimaryWindow>>,
    mut runtime: ResMut<PluginUiRuntimeState>,
    mut text_entry: Option<ResMut<TextEntry>>,
    mut active_text: Option<ResMut<ActivePluginTextInput>>,
    mut keyboard_focus: Option<ResMut<PluginKeyboardFocus>>,
    mut events: ResMut<PluginUiEvents>,
    slots: PluginSurfaceSlots,
    mut patch: PluginPatchQueries,
) {
    let default_theme = Theme::default();
    let resolved_theme: &Theme = theme.as_deref().map_or(&default_theme, |t| &t.0);
    let default_fonts = HudFonts::default();
    let resolved_fonts: &HudFonts = fonts.as_deref().unwrap_or(&default_fonts);
    let theme_changed = theme.as_ref().is_some_and(|t| t.is_changed())
        || fonts.as_ref().is_some_and(|f| f.is_changed());

    if runtime.last_revision == Some(surfaces.revision) && !theme_changed {
        return;
    }

    let window_size = windows
        .single()
        .map(|w| w.resolution.size())
        .unwrap_or(Vec2::new(1600.0, 1000.0));
    let viewport_max_height = (window_size.y * MAX_PANEL_VIEWPORT_HEIGHT_FRACTION)
        .clamp(MIN_PLUGIN_PANEL_HEIGHT_PX, MAX_PLUGIN_PANEL_HEIGHT_PX);

    let right_parent = slots
        .right_host_q
        .iter()
        .next()
        .or_else(|| slots.right_fallback_q.iter().next());
    let left_parent = slots.left_slot_q.iter().next();
    let floating_parent = slots.floating_layer_q.iter().next();

    // Despawn panels that were removed and release all focus/hover/press state.
    let removed_keys: Vec<String> = runtime
        .panels
        .keys()
        .filter(|key| !surfaces.panels.contains_key(*key))
        .cloned()
        .collect();
    for key in removed_keys {
        if let Some(record) = runtime.panels.remove(&key) {
            commands.entity(record.root).despawn();
        }
        if runtime
            .displayed_text_owner
            .as_ref()
            .is_some_and(|(module, _)| module == &key)
        {
            runtime.displayed_text_owner = None;
        }
        clear_module_interaction_state(
            &key,
            &mut runtime,
            keyboard_focus.as_deref_mut(),
            active_text.as_deref_mut(),
            text_entry.as_deref_mut(),
            &mut events,
        );
    }

    let mut floating_index = 0usize;
    for (module_key, spec) in &surfaces.panels {
        let expanded = surfaces.is_panel_expanded(spec);
        let desired_size = spec.clamped_size();
        let clamped_height = desired_size.y.min(viewport_max_height);

        if !spec.visible || !expanded {
            clear_module_interaction_state(
                module_key,
                &mut runtime,
                keyboard_focus.as_deref_mut(),
                active_text.as_deref_mut(),
                text_entry.as_deref_mut(),
                &mut events,
            );
        }

        let target_parent = match spec.anchor {
            PluginPanelAnchor::RightColumn => right_parent,
            PluginPanelAnchor::LeftStack => left_parent,
            PluginPanelAnchor::Floating => floating_parent,
        };
        let Some(parent_entity) = target_parent else {
            continue;
        };

        let floating_pos = if spec.anchor == PluginPanelAnchor::Floating {
            let pos = surfaces
                .floating_positions
                .get(module_key)
                .copied()
                .map(|desired| {
                    clamp_floating_panel_position(
                        desired,
                        Vec2::new(desired_size.x, clamped_height),
                        window_size,
                    )
                })
                .unwrap_or_else(|| {
                    default_floating_position(
                        floating_index,
                        Vec2::new(desired_size.x, clamped_height),
                        window_size,
                    )
                });
            floating_index += 1;
            Some(pos)
        } else {
            None
        };

        let active_text_node = active_text
            .as_deref()
            .and_then(|active| active.0.as_ref())
            .or(runtime.active_text_owner.as_ref())
            .filter(|(module, _)| module == module_key)
            .map(|(_, node_id)| node_id.clone());

        let active_text_still_editable = active_text_node
            .as_deref()
            .is_none_or(|node_id| active_text_input_is_editable(&spec.root, node_id));
        if !active_text_still_editable {
            clear_module_interaction_state(
                module_key,
                &mut runtime,
                keyboard_focus.as_deref_mut(),
                active_text.as_deref_mut(),
                text_entry.as_deref_mut(),
                &mut events,
            );
        }
        let live_active_text_node = if active_text_still_editable {
            active_text_node.as_deref()
        } else {
            None
        };

        let can_patch_in_place = runtime.panels.get(module_key).is_some_and(|existing| {
            existing.anchor == spec.anchor
                && tree_structure_matches(&existing.spec.root, &spec.root)
        });

        if can_patch_in_place {
            let record = runtime.panels.get_mut(module_key).expect("checked above");
            // Update outer shell geometry & visibility.
            if let Ok(mut root_node) = patch.nodes_q.get_mut(record.root) {
                set_field(&mut root_node, |n| &mut n.display, display_if(spec.visible));
                set_field(&mut root_node, |n| &mut n.width, Val::Px(desired_size.x));
                set_field(
                    &mut root_node,
                    |n| &mut n.max_height,
                    Val::Px(clamped_height),
                );
                if let Some(pos) = floating_pos {
                    set_field(&mut root_node, |n| &mut n.left, Val::Px(pos.x));
                    set_field(&mut root_node, |n| &mut n.top, Val::Px(pos.y));
                }
            }
            if let Ok(mut body_node) = patch.nodes_q.get_mut(record.body) {
                set_field(&mut body_node, |n| &mut n.display, display_if(expanded));
            }
            if let Ok((mut text, mut font, mut color)) = patch.texts_q.get_mut(record.header_text) {
                let header = spec.host_header_text();
                if text.0 != header {
                    text.0 = header;
                }
                font.set_if_neq(resolved_fonts.text_font(resolved_theme, TextRole::Label));
                let ink = resolve_tone_color(
                    PluginUiTone::Header,
                    PluginUiSurfaceStyle::Chassis,
                    resolved_theme,
                );
                color.set_if_neq(TextColor(ui_color(ink)));
            }
            if let Ok((mut text, _, _)) = patch.texts_q.get_mut(record.collapse_label) {
                let glyph = if expanded { "\u{2212}" } else { "+" };
                if text.0 != glyph {
                    text.0 = glyph.to_owned();
                }
            }

            patch_node_in_place(
                &spec.root,
                &record.nodes,
                0,
                desired_size.x,
                live_active_text_node,
                resolved_theme,
                resolved_fonts,
                &mut patch,
            );
            record.spec = spec.clone();
            record.expanded = expanded;
        } else {
            if let Some(old) = runtime.panels.remove(module_key) {
                commands.entity(old.root).despawn();
            }
            let record = spawn_panel(
                &mut commands,
                parent_entity,
                spec,
                expanded,
                desired_size.x,
                clamped_height,
                floating_pos,
                resolved_theme,
                resolved_fonts,
            );
            let missing_active_input =
                live_active_text_node.is_some_and(|node_id| !record.nodes.contains_key(node_id));
            runtime.panels.insert(module_key.clone(), record);
            if missing_active_input {
                clear_module_interaction_state(
                    module_key,
                    &mut runtime,
                    keyboard_focus.as_deref_mut(),
                    active_text.as_deref_mut(),
                    text_entry.as_deref_mut(),
                    &mut events,
                );
            }
        }
    }

    runtime.last_revision = Some(surfaces.revision);
    if theme_changed {
        runtime.last_theme_change_tick = runtime.last_theme_change_tick.wrapping_add(1);
    }
}

/// Keeps `LeftStack` positioned strictly below `ControlPanelPill` + `EditPill`
/// and `Floating` panels clamped clear of the dock and axis gizmo on window
/// resizes.
pub fn position_plugin_hud_slots(
    windows: Query<&Window, With<PrimaryWindow>>,
    surfaces: Res<PluginUiSurfaces>,
    control_pills: Query<(&ViewerUiPanel, &ComputedNode)>,
    mut left_slots: Query<&mut Node, (With<PluginLeftStackSlot>, Without<PluginPanelRoot>)>,
    mut floating_panels: Query<(&PluginPanelRoot, &mut Node), Without<PluginLeftStackSlot>>,
) {
    let Ok(window) = windows.single() else {
        return;
    };
    let window_size = window.resolution.size();
    let mut top_bar_height = 56.0f32;
    for (panel, computed) in &control_pills {
        if matches!(
            panel,
            ViewerUiPanel::ControlPanelPill | ViewerUiPanel::EditPill
        ) {
            let h = computed.size().y * computed.inverse_scale_factor();
            if h > 1.0 {
                top_bar_height = top_bar_height.max(h);
            }
        }
    }
    let (left_top, left_max_height) =
        left_stack_bounds(window_size, HUD_INSET + top_bar_height + HUD_GAP);
    for mut node in &mut left_slots {
        set_field(&mut node, |n| &mut n.top, Val::Px(left_top));
        set_field(&mut node, |n| &mut n.max_height, Val::Px(left_max_height));
    }

    let viewport_max_height = (window_size.y * MAX_PANEL_VIEWPORT_HEIGHT_FRACTION)
        .clamp(MIN_PLUGIN_PANEL_HEIGHT_PX, MAX_PLUGIN_PANEL_HEIGHT_PX);
    let mut floating_index = 0usize;
    for (panel_root, mut node) in &mut floating_panels {
        if panel_root.anchor != PluginPanelAnchor::Floating {
            continue;
        }
        let Some(spec) = surfaces.panel(&panel_root.module_key) else {
            continue;
        };
        let size = spec.clamped_size();
        let height = size.y.min(viewport_max_height);
        let pos = surfaces
            .floating_positions
            .get(&panel_root.module_key)
            .copied()
            .map(|desired| {
                clamp_floating_panel_position(desired, Vec2::new(size.x, height), window_size)
            })
            .unwrap_or_else(|| {
                default_floating_position(floating_index, Vec2::new(size.x, height), window_size)
            });
        floating_index += 1;
        set_field(&mut node, |n| &mut n.left, Val::Px(pos.x));
        set_field(&mut node, |n| &mut n.top, Val::Px(pos.y));
        set_field(&mut node, |n| &mut n.max_height, Val::Px(height));
    }
}

#[derive(SystemParam)]
#[allow(clippy::type_complexity)]
pub struct PluginWidgetQueries<'w, 's> {
    interactive: Query<'w, 's, &'static Interaction, With<PluginSurfaceInteractive>>,
    collapse_buttons: Query<
        'w,
        's,
        (&'static Interaction, &'static PluginPanelCollapseButton),
        (Changed<Interaction>, With<Button>),
    >,
    buttons: Query<
        'w,
        's,
        (&'static Interaction, &'static PluginButtonControl),
        (Changed<Interaction>, With<Button>),
    >,
    toggles: Query<
        'w,
        's,
        (&'static Interaction, &'static PluginToggleControl),
        (Changed<Interaction>, With<Button>),
    >,
    sliders: Query<
        'w,
        's,
        (
            &'static Interaction,
            &'static mut PluginSliderControl,
            Option<&'static RelativeCursorPosition>,
        ),
        With<Button>,
    >,
    selects: Query<
        'w,
        's,
        (&'static Interaction, &'static PluginSelectControl),
        (Changed<Interaction>, With<Button>),
    >,
    text_inputs: Query<
        'w,
        's,
        (&'static Interaction, &'static PluginTextInputControl),
        (Changed<Interaction>, With<Button>),
    >,
    canvases: Query<
        'w,
        's,
        (
            &'static PluginPixelCanvas,
            &'static Interaction,
            Option<&'static RelativeCursorPosition>,
        ),
    >,
}

/// Processes interactive Surface A widgets (host collapse toggle, buttons,
/// toggles, sliders, selects, text inputs, and `PixelCanvas` pointer/scroll
/// events) into [`PluginUiEvents`], honoring modal suspension and paired
/// pointer-down/pointer-up click-gesture validation.
#[allow(clippy::too_many_arguments)]
pub fn handle_plugin_ui_interactions(
    pause_menu: Option<Res<PauseMenuState>>,
    hud: Option<Res<HudVisibility>>,
    mut capture: Option<ResMut<UiInputCapture>>,
    pointer: UiPointerInput,
    mut right_clicks: MessageReader<crate::WorldRightClick>,
    mut wheel: MessageReader<MouseWheel>,
    mut surfaces: ResMut<PluginUiSurfaces>,
    mut events: ResMut<PluginUiEvents>,
    mut runtime: ResMut<PluginUiRuntimeState>,
    mut text_entry: Option<ResMut<TextEntry>>,
    mut active_text: Option<ResMut<ActivePluginTextInput>>,
    mut keyboard_focus: Option<ResMut<PluginKeyboardFocus>>,
    mut widgets: PluginWidgetQueries,
) {
    let has_right_click = right_clicks.read().count() > 0
        && !capture.as_deref().is_some_and(|cap| cap.context_menu_open);
    let wheel_delta: f32 = wheel
        .read()
        .map(|ev| match ev.unit {
            MouseScrollUnit::Line => ev.y,
            MouseScrollUnit::Pixel => ev.y / 28.0,
        })
        .sum();

    if plugin_hud_suspended(pause_menu.as_deref(), capture.as_deref(), hud.as_deref()) {
        if let Some(cap) = capture.as_deref_mut() {
            cap.pointer_over_plugin_surface = false;
        }
        return;
    }

    let left_just_pressed = pointer.primary_just_pressed();
    let left_just_released = pointer.primary_just_released();

    // Report pointer ownership across panels, canvases, and every child interactive widget.
    // Preserve 3D plugin surface pointer capture set during `PreUpdate`
    // (`update_plugin_surface_pointer_capture` resets it fresh each frame before
    // `track_plugin_3d_pointer` runs).
    let over_plugin_surface = widgets
        .interactive
        .iter()
        .any(|interaction| *interaction != Interaction::None);
    if let Some(cap) = capture.as_deref_mut() {
        cap.pointer_over_plugin_surface |= over_plugin_surface;
    }

    // Any primary press or classified secondary click outside plugin surfaces
    // (2D HUD or 3D primitives) releases plugin keyboard focus so world
    // movement and shortcuts resume cleanly. Raw right-button presses belong
    // to right-drag camera look and never capture or blur on press.
    let over_any_plugin_surface = over_plugin_surface
        || capture
            .as_deref()
            .is_some_and(|cap| cap.pointer_over_plugin_surface);
    let mut blurred_this_frame: HashSet<String> = HashSet::new();
    if (left_just_pressed || has_right_click) && !over_any_plugin_surface {
        if let Some(focus) = keyboard_focus.as_deref_mut() {
            if let Some(prev) = focus.holder.take() {
                if blurred_this_frame.insert(prev.clone()) {
                    events.push(PluginUiEvent::FocusChanged {
                        module_key: prev,
                        node_id: None,
                    });
                }
            }
        }
    }

    // 0. Process pending TextEntry submits, live typing updates, and external cancels
    //    before widget presses so releasing a TextInput always frees PluginKeyboardFocus
    //    and cross-module clicks from a TextInput never emit duplicate FocusChanged(None).
    if let (Some(entry), Some(active)) = (text_entry.as_deref_mut(), active_text.as_deref_mut()) {
        if let Some(submitted) = entry.take_submitted(TextEntryTarget::PluginSurface) {
            let owner = active.0.take().or_else(|| runtime.active_text_owner.take());
            runtime.active_text_owner = None;
            runtime.last_text_draft = None;
            if let Some((module_key, node_id)) = owner {
                if let Some(focus) = keyboard_focus.as_deref_mut() {
                    if focus.holder.as_deref() == Some(module_key.as_str()) {
                        focus.holder = None;
                    }
                }
                events.push(PluginUiEvent::TextInputSubmit {
                    module_key: module_key.clone(),
                    node_id,
                    text: submitted,
                });
                if blurred_this_frame.insert(module_key.clone()) {
                    events.push(PluginUiEvent::FocusChanged {
                        module_key,
                        node_id: None,
                    });
                }
            }
        } else if let Some((module_key, node_id)) = active.0.clone() {
            if let Some(current) = entry.text(TextEntryTarget::PluginSurface) {
                runtime.active_text_owner = Some((module_key.clone(), node_id.clone()));
                let changed = runtime
                    .last_text_draft
                    .as_ref()
                    .is_none_or(|(m, n, t)| m != &module_key || n != &node_id || t != current);
                if changed {
                    runtime.last_text_draft =
                        Some((module_key.clone(), node_id.clone(), current.to_owned()));
                    events.push(PluginUiEvent::TextInputChanged {
                        module_key,
                        node_id,
                        text: current.to_owned(),
                    });
                }
            } else {
                // External cancel (Esc, click outside, or switching to Search).
                active.0 = None;
                runtime.active_text_owner = None;
                runtime.last_text_draft = None;
                if let Some(focus) = keyboard_focus.as_deref_mut() {
                    if focus.holder.as_deref() == Some(module_key.as_str()) {
                        focus.holder = None;
                    }
                }
                if blurred_this_frame.insert(module_key.clone()) {
                    events.push(PluginUiEvent::FocusChanged {
                        module_key,
                        node_id: None,
                    });
                }
            }
        } else if let Some((module_key, _)) = runtime.active_text_owner.take() {
            // `handle_text_entry_keyboard` already cleared `ActivePluginTextInput.0`
            // on click-outside before this system ran; clear focus and emit blur once.
            runtime.last_text_draft = None;
            if let Some(focus) = keyboard_focus.as_deref_mut() {
                if focus.holder.as_deref() == Some(module_key.as_str()) {
                    focus.holder = None;
                }
            }
            if blurred_this_frame.insert(module_key.clone()) {
                events.push(PluginUiEvent::FocusChanged {
                    module_key,
                    node_id: None,
                });
            }
        }
    }

    // 1. Host-owned collapse toggle button on each panel header.
    for (interaction, collapse) in &widgets.collapse_buttons {
        if *interaction == Interaction::Pressed {
            surfaces.toggle_user_collapsed(&collapse.module_key);
        }
    }

    // 2. Buttons.
    for (interaction, control) in &widgets.buttons {
        let key = (control.module_key.clone(), control.node_id.clone());
        let hovered = *interaction != Interaction::None;
        if hovered && runtime.hovered_nodes.insert(key.clone()) {
            events.push(PluginUiEvent::NodeHover {
                module_key: control.module_key.clone(),
                node_id: control.node_id.clone(),
                hovered: true,
            });
        } else if !hovered && runtime.hovered_nodes.remove(&key) {
            events.push(PluginUiEvent::NodeHover {
                module_key: control.module_key.clone(),
                node_id: control.node_id.clone(),
                hovered: false,
            });
        }
        if *interaction == Interaction::Pressed && control.enabled {
            end_active_plugin_text_for_non_text_press(
                active_text.as_deref_mut(),
                text_entry.as_deref_mut(),
                &mut runtime,
                keyboard_focus.as_deref_mut(),
                &mut blurred_this_frame,
                &mut events,
            );
            events.push(PluginUiEvent::ButtonClick {
                module_key: control.module_key.clone(),
                node_id: control.node_id.clone(),
            });
        }
    }

    // 3. Toggles.
    for (interaction, control) in &widgets.toggles {
        if *interaction == Interaction::Pressed && control.enabled {
            end_active_plugin_text_for_non_text_press(
                active_text.as_deref_mut(),
                text_entry.as_deref_mut(),
                &mut runtime,
                keyboard_focus.as_deref_mut(),
                &mut blurred_this_frame,
                &mut events,
            );
            events.push(PluginUiEvent::ToggleChanged {
                module_key: control.module_key.clone(),
                node_id: control.node_id.clone(),
                checked: !control.checked,
            });
        }
    }

    // 4. Sliders (supports click & continuous drag while primary button held).
    if pointer.primary_pressed() {
        for (interaction, mut slider, cursor) in &mut widgets.sliders {
            if *interaction != Interaction::Pressed || !slider.enabled {
                continue;
            }
            end_active_plugin_text_for_non_text_press(
                active_text.as_deref_mut(),
                text_entry.as_deref_mut(),
                &mut runtime,
                keyboard_focus.as_deref_mut(),
                &mut blurred_this_frame,
                &mut events,
            );
            let Some(pos) = cursor.and_then(cursor_fraction) else {
                continue;
            };
            let next = snap_slider_value(pos.x, slider.min, slider.max, slider.step);
            if (next - slider.value).abs() > 1e-5 {
                slider.value = next;
                events.push(PluginUiEvent::SliderChanged {
                    module_key: slider.module_key.clone(),
                    node_id: slider.node_id.clone(),
                    value: next,
                });
            }
        }
    }

    // 5. Select controls.
    for (interaction, select) in &widgets.selects {
        if *interaction == Interaction::Pressed && select.enabled {
            end_active_plugin_text_for_non_text_press(
                active_text.as_deref_mut(),
                text_entry.as_deref_mut(),
                &mut runtime,
                keyboard_focus.as_deref_mut(),
                &mut blurred_this_frame,
                &mut events,
            );
            events.push(PluginUiEvent::SelectChanged {
                module_key: select.module_key.clone(),
                node_id: select.node_id.clone(),
                selected: select.option_index,
            });
        }
    }

    // 6. TextInput focus acquisition.
    for (interaction, input) in &widgets.text_inputs {
        if *interaction == Interaction::Pressed && input.enabled {
            if let (Some(entry), Some(active)) =
                (text_entry.as_deref_mut(), active_text.as_deref_mut())
            {
                let next_owner = (input.module_key.clone(), input.node_id.clone());
                let prev_owner = active
                    .0
                    .clone()
                    .or_else(|| runtime.active_text_owner.clone());
                if prev_owner.as_ref() != Some(&next_owner)
                    || entry.editing() != Some(TextEntryTarget::PluginSurface)
                {
                    if let Some((prev_mod, _)) = prev_owner {
                        if blurred_this_frame.insert(prev_mod.clone()) {
                            events.push(PluginUiEvent::FocusChanged {
                                module_key: prev_mod,
                                node_id: None,
                            });
                        }
                    }
                    if let Some(focus) = keyboard_focus.as_deref_mut() {
                        if let Some(prev_kb) = focus.holder.replace(next_owner.0.clone()) {
                            if prev_kb != next_owner.0 && blurred_this_frame.insert(prev_kb.clone())
                            {
                                events.push(PluginUiEvent::FocusChanged {
                                    module_key: prev_kb,
                                    node_id: None,
                                });
                            }
                        }
                    }
                    let limit = (input.max_len as usize).clamp(1, MAX_PLUGIN_SURFACE_CHARS);
                    entry.begin_with_limit(TextEntryTarget::PluginSurface, &input.value, limit);
                    active.0 = Some(next_owner.clone());
                    runtime.active_text_owner = Some(next_owner.clone());
                    runtime.last_text_draft = Some((
                        next_owner.0.clone(),
                        next_owner.1.clone(),
                        entry
                            .text(TextEntryTarget::PluginSurface)
                            .unwrap_or_default()
                            .to_owned(),
                    ));
                    events.push(PluginUiEvent::FocusChanged {
                        module_key: next_owner.0,
                        node_id: Some(next_owner.1),
                    });
                }
            }
        }
    }

    // 7. Interactive PixelCanvas pointer-down / move / up (with paired-click tracking) / leave / scroll.
    let mut seen_hovered_canvases = HashSet::new();
    for (canvas, interaction, rel_cursor) in &widgets.canvases {
        if !canvas.interactive {
            continue;
        }
        let uv = rel_cursor
            .and_then(cursor_fraction)
            .map(|p| Vec2::new(p.x.clamp(0.0, 1.0), p.y.clamp(0.0, 1.0)));
        // Rely strictly on `Interaction` so higher-Z `FocusPolicy::Block` occluders
        // and hidden HUD layers cannot leak pointer or scroll events into a canvas.
        let hovered = *interaction != Interaction::None;
        let canvas_key = (
            canvas.module_key.clone(),
            canvas.node_id.clone(),
            canvas.surface_id,
        );

        if hovered {
            seen_hovered_canvases.insert(canvas_key.clone());
            if let Some(pos) = uv {
                let prev = runtime.hovered_canvases.get(&canvas_key).copied().flatten();
                if prev != Some(pos) {
                    runtime
                        .hovered_canvases
                        .insert(canvas_key.clone(), Some(pos));
                    events.push(PluginUiEvent::CanvasPointerMove {
                        module_key: canvas.module_key.clone(),
                        node_id: canvas.node_id.clone(),
                        surface_id: canvas.surface_id,
                        uv: pos,
                    });
                }

                // Secondary clicks arrive on release via `WorldRightClick` only
                // when the right-button gesture stayed below the camera-look
                // drag threshold, matching 3D plugin primitives and live windows.
                for (triggered, button) in [
                    (left_just_pressed, PluginPointerButton::Primary),
                    (has_right_click, PluginPointerButton::Secondary),
                ] {
                    if !triggered {
                        continue;
                    }
                    if button == PluginPointerButton::Primary {
                        runtime.active_canvas_presses.insert(
                            (canvas.module_key.clone(), canvas.surface_id, button),
                            canvas.node_id.clone(),
                        );
                    }
                    end_active_plugin_text_for_non_text_press(
                        active_text.as_deref_mut(),
                        text_entry.as_deref_mut(),
                        &mut runtime,
                        keyboard_focus.as_deref_mut(),
                        &mut blurred_this_frame,
                        &mut events,
                    );
                    switch_keyboard_focus(
                        keyboard_focus.as_deref_mut(),
                        &mut blurred_this_frame,
                        &mut events,
                        &canvas.module_key,
                        &canvas.node_id,
                    );
                    events.push(PluginUiEvent::CanvasPointerDown {
                        module_key: canvas.module_key.clone(),
                        node_id: canvas.node_id.clone(),
                        surface_id: canvas.surface_id,
                        uv: pos,
                        button,
                    });
                    if button == PluginPointerButton::Secondary {
                        events.push(PluginUiEvent::CanvasPointerUp {
                            module_key: canvas.module_key.clone(),
                            node_id: canvas.node_id.clone(),
                            surface_id: canvas.surface_id,
                            uv: pos,
                            button,
                            paired_click: true,
                        });
                    }
                }

                if left_just_released {
                    let button = PluginPointerButton::Primary;
                    let press_key = (canvas.module_key.clone(), canvas.surface_id, button);
                    let paired_click = runtime.active_canvas_presses.remove(&press_key).is_some();
                    events.push(PluginUiEvent::CanvasPointerUp {
                        module_key: canvas.module_key.clone(),
                        node_id: canvas.node_id.clone(),
                        surface_id: canvas.surface_id,
                        uv: pos,
                        button,
                        paired_click,
                    });
                }

                if wheel_delta.abs() > f32::EPSILON {
                    events.push(PluginUiEvent::CanvasScroll {
                        module_key: canvas.module_key.clone(),
                        node_id: canvas.node_id.clone(),
                        surface_id: canvas.surface_id,
                        uv: pos,
                        delta_y: wheel_delta,
                    });
                }
            }
        }
    }

    // Emit pointer-leave for canvases that were hovered last frame and are no longer hovered.
    let left_canvases: Vec<(String, String, u32)> = runtime
        .hovered_canvases
        .keys()
        .filter(|key| !seen_hovered_canvases.contains(*key))
        .cloned()
        .collect();
    for key in left_canvases {
        runtime.hovered_canvases.remove(&key);
        events.push(PluginUiEvent::CanvasPointerLeave {
            module_key: key.0,
            node_id: key.1,
            surface_id: key.2,
        });
    }

    // Clear any remaining active primary canvas presses released off-surface.
    if left_just_released {
        let button = PluginPointerButton::Primary;
        let released_off_surface: Vec<((String, u32, PluginPointerButton), String)> = runtime
            .active_canvas_presses
            .iter()
            .filter(|((_, _, b), _)| *b == button)
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        for (press_key, node_id) in released_off_surface {
            runtime.active_canvas_presses.remove(&press_key);
            events.push(PluginUiEvent::CanvasPointerUp {
                module_key: press_key.0,
                node_id,
                surface_id: press_key.1,
                uv: Vec2::ZERO,
                button: press_key.2,
                paired_click: false,
            });
        }
    }
}

/// Renders the live [`TextEntry`] buffer (with a trailing `|` caret) into the
/// active plugin `TextInput` node each frame, and restores resting value or
/// placeholder text immediately on blur/cancel/submit.
pub fn sync_active_plugin_text_display(
    theme: Option<Res<HudTheme>>,
    text_entry: Option<Res<TextEntry>>,
    active_text: Option<Res<ActivePluginTextInput>>,
    mut runtime: ResMut<PluginUiRuntimeState>,
    controls_q: Query<&PluginTextInputControl>,
    mut texts_q: Query<(&mut Text, &mut TextColor)>,
) {
    let default_theme = Theme::default();
    let resolved_theme: &Theme = theme.as_deref().map_or(&default_theme, |t| &t.0);

    let live_owner = active_text
        .as_deref()
        .and_then(|active| active.0.clone())
        .filter(|_| {
            text_entry
                .as_deref()
                .is_some_and(|entry| entry.text(TextEntryTarget::PluginSurface).is_some())
        });

    if runtime.displayed_text_owner != live_owner {
        if let Some((prev_mod, prev_node)) = runtime.displayed_text_owner.take() {
            if let Some(record) = runtime
                .panels
                .get(&prev_mod)
                .and_then(|panel| panel.nodes.get(&prev_node))
            {
                if let NodePartEntities::TextInput { button, text } = record.parts {
                    if let (Ok(ctrl), Ok((mut t, mut c))) =
                        (controls_q.get(button), texts_q.get_mut(text))
                    {
                        let shown = if ctrl.value.is_empty() {
                            ctrl.placeholder.clone()
                        } else {
                            ctrl.value.clone()
                        };
                        if t.0 != shown {
                            t.0 = shown;
                        }
                        let tone = if ctrl.value.is_empty() {
                            PluginUiTone::Muted
                        } else {
                            PluginUiTone::Primary
                        };
                        let ink = resolve_tone_color(tone, record.surface, resolved_theme);
                        c.set_if_neq(TextColor(ui_color(ink)));
                    }
                }
            }
        }
    }

    if let Some((module_key, node_id)) = live_owner {
        if let Some(before) = text_entry
            .as_deref()
            .and_then(|entry| entry.before_text(TextEntryTarget::PluginSurface))
        {
            if let Some(record) = runtime
                .panels
                .get(&module_key)
                .and_then(|panel| panel.nodes.get(&node_id))
            {
                if let NodePartEntities::TextInput { text, .. } = record.parts {
                    if let Ok((mut t, mut c)) = texts_q.get_mut(text) {
                        if t.0 != before {
                            t.0.clear();
                            t.0.push_str(before);
                        }
                        let ink = resolve_tone_color(
                            PluginUiTone::Primary,
                            record.surface,
                            resolved_theme,
                        );
                        c.set_if_neq(TextColor(ui_color(ink)));
                    }
                }
            }
            runtime.displayed_text_owner = Some((module_key, node_id));
        }
    }
}

// ---------------------------------------------------------------------------
// Tree Structural Matching, Spawning & In-Place Patching
// ---------------------------------------------------------------------------

fn tree_structure_matches(old: &PluginUiNode, new: &PluginUiNode) -> bool {
    if old.id != new.id || old.widget.kind_tag() != new.widget.kind_tag() {
        return false;
    }
    match (&old.widget, &new.widget) {
        (
            PluginUiWidget::Column { children: a, .. },
            PluginUiWidget::Column { children: b, .. },
        )
        | (PluginUiWidget::Row { children: a, .. }, PluginUiWidget::Row { children: b, .. }) => {
            a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|(x, y)| tree_structure_matches(x, y))
        }
        (
            PluginUiWidget::Card {
                style: sa,
                children: a,
                ..
            },
            PluginUiWidget::Card {
                style: sb,
                children: b,
                ..
            },
        ) => {
            sa == sb
                && a.len() == b.len()
                && a.iter()
                    .zip(b.iter())
                    .all(|(x, y)| tree_structure_matches(x, y))
        }
        (PluginUiWidget::Select { options: a, .. }, PluginUiWidget::Select { options: b, .. }) => {
            a.len().min(MAX_SELECT_OPTIONS) == b.len().min(MAX_SELECT_OPTIONS)
        }
        (PluginUiWidget::Meter { label: a, .. }, PluginUiWidget::Meter { label: b, .. }) => {
            a.is_some() == b.is_some()
        }
        _ => true,
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_panel(
    commands: &mut Commands,
    parent: Entity,
    spec: &PluginUiPanelSpec,
    expanded: bool,
    width_px: f32,
    max_height_px: f32,
    floating_pos: Option<Vec2>,
    theme: &Theme,
    fonts: &HudFonts,
) -> SpawnedPanelRecord {
    let mut node_style = Node {
        display: display_if(spec.visible),
        width: Val::Px(width_px),
        max_width: Val::Px(MAX_PLUGIN_PANEL_WIDTH_PX),
        max_height: Val::Px(max_height_px),
        padding: UiRect::all(Val::Px(10.0)),
        flex_direction: FlexDirection::Column,
        row_gap: Val::Px(6.0),
        overflow: Overflow::clip(),
        ..default()
    };
    if let Some(pos) = floating_pos {
        node_style.position_type = PositionType::Absolute;
        node_style.left = Val::Px(pos.x);
        node_style.top = Val::Px(pos.y);
    }

    let mut header_text = Entity::PLACEHOLDER;
    let mut collapse_label = Entity::PLACEHOLDER;
    let mut body = Entity::PLACEHOLDER;
    let mut nodes_map = HashMap::new();
    let mut node_budget = MAX_PLUGIN_UI_NODES_PER_PANEL;

    let root = commands
        .spawn((
            node_style,
            Chassis::panel(),
            chassis_drop_shadow(),
            Interaction::default(),
            FocusPolicy::Block,
            PluginSurfaceInteractive,
            PluginPanelRoot {
                module_key: spec.module_key.clone(),
                anchor: spec.anchor,
            },
        ))
        .with_children(|panel| {
            // Mandatory non-removable host-drawn attribution header bar.
            panel
                .spawn(Node {
                    width: Val::Percent(100.0),
                    min_height: Val::Px(24.0),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::SpaceBetween,
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|header| {
                    let header_ink = resolve_tone_color(
                        PluginUiTone::Header,
                        PluginUiSurfaceStyle::Chassis,
                        theme,
                    );
                    header_text = header
                        .spawn((
                            Text::new(spec.host_header_text()),
                            fonts.text_font(theme, TextRole::Label),
                            TextColor(ui_color(header_ink)),
                            Node {
                                flex_shrink: 1.0,
                                overflow: Overflow::clip_x(),
                                ..default()
                            },
                        ))
                        .id();
                    header
                        .spawn((
                            Button,
                            Node {
                                width: Val::Px(22.0),
                                height: Val::Px(22.0),
                                justify_content: JustifyContent::Center,
                                align_items: AlignItems::Center,
                                flex_shrink: 0.0,
                                ..default()
                            },
                            HudKey::flat(),
                            PluginSurfaceInteractive,
                            PluginPanelCollapseButton {
                                module_key: spec.module_key.clone(),
                            },
                        ))
                        .with_children(|btn| {
                            collapse_label = btn
                                .spawn((
                                    Text::new(if expanded { "\u{2212}" } else { "+" }),
                                    HudKeyLabel,
                                ))
                                .id();
                        });
                });

            // Panel body container holding the plugin's retained widget tree.
            body = panel
                .spawn((
                    Node {
                        display: display_if(expanded),
                        width: Val::Percent(100.0),
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(6.0),
                        overflow: Overflow::scroll_y(),
                        ..default()
                    },
                    PluginPanelBody,
                ))
                .with_children(|body_parent| {
                    spawn_widget_node(
                        body_parent,
                        &spec.module_key,
                        &spec.root,
                        PluginUiSurfaceStyle::Chassis,
                        width_px,
                        0,
                        &mut node_budget,
                        theme,
                        fonts,
                        &mut nodes_map,
                    );
                })
                .id();
        })
        .id();

    commands.entity(parent).add_child(root);

    SpawnedPanelRecord {
        root,
        header_text,
        collapse_label,
        body,
        anchor: spec.anchor,
        spec: spec.clone(),
        expanded,
        nodes: nodes_map,
    }
}

#[allow(clippy::too_many_arguments)]
fn spawn_widget_node(
    parent: &mut ChildSpawnerCommands,
    module_key: &str,
    node: &PluginUiNode,
    enclosing_surface: PluginUiSurfaceStyle,
    panel_width_px: f32,
    depth: usize,
    budget: &mut usize,
    theme: &Theme,
    fonts: &HudFonts,
    records: &mut HashMap<String, SpawnedNodeRecord>,
) {
    if depth > MAX_PLUGIN_UI_DEPTH || *budget == 0 {
        return;
    }
    *budget = budget.saturating_sub(1);
    let tag = node.widget.kind_tag();
    let display = display_if(node.visible);

    match &node.widget {
        PluginUiWidget::Column { layout, children } => {
            let layout = layout.sanitized();
            let root = parent
                .spawn(Node {
                    display,
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(layout.gap_px),
                    padding: UiRect::all(Val::Px(layout.padding_px)),
                    flex_wrap: if layout.wrap {
                        FlexWrap::Wrap
                    } else {
                        FlexWrap::NoWrap
                    },
                    ..default()
                })
                .with_children(|container| {
                    for child in children {
                        spawn_widget_node(
                            container,
                            module_key,
                            child,
                            enclosing_surface,
                            panel_width_px,
                            depth + 1,
                            budget,
                            theme,
                            fonts,
                            records,
                        );
                    }
                })
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: enclosing_surface,
                    parts: NodePartEntities::Container,
                },
            );
        }
        PluginUiWidget::Row { layout, children } => {
            let layout = layout.sanitized();
            let root = parent
                .spawn(Node {
                    display,
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Row,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(layout.gap_px),
                    row_gap: Val::Px(layout.gap_px),
                    padding: UiRect::all(Val::Px(layout.padding_px)),
                    flex_wrap: if layout.wrap {
                        FlexWrap::Wrap
                    } else {
                        FlexWrap::NoWrap
                    },
                    ..default()
                })
                .with_children(|container| {
                    for child in children {
                        spawn_widget_node(
                            container,
                            module_key,
                            child,
                            enclosing_surface,
                            panel_width_px,
                            depth + 1,
                            budget,
                            theme,
                            fonts,
                            records,
                        );
                    }
                })
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: enclosing_surface,
                    parts: NodePartEntities::Container,
                },
            );
        }
        PluginUiWidget::Card {
            style,
            layout,
            children,
        } => {
            let layout = layout.sanitized();
            let child_surface = match style {
                PluginUiSurfaceStyle::Transparent => enclosing_surface,
                other => *other,
            };
            let card_node = Node {
                display,
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(layout.gap_px),
                padding: UiRect::all(Val::Px(layout.padding_px.max(6.0))),
                flex_wrap: if layout.wrap {
                    FlexWrap::Wrap
                } else {
                    FlexWrap::NoWrap
                },
                ..default()
            };
            let mut entity_cmd = parent.spawn(card_node);
            match style {
                PluginUiSurfaceStyle::Transparent => {
                    entity_cmd.insert(BackgroundColor(Color::NONE));
                }
                PluginUiSurfaceStyle::Chassis => {
                    entity_cmd.insert(Chassis::panel().with_chamfer(None).with_glow(false));
                }
                PluginUiSurfaceStyle::Tray => {
                    entity_cmd.insert(Chassis::tray());
                }
                PluginUiSurfaceStyle::Sunken => {
                    entity_cmd.insert(Chassis::well());
                }
                PluginUiSurfaceStyle::Raised => {
                    entity_cmd.insert(Chassis::raised());
                }
            }
            let root = entity_cmd
                .with_children(|container| {
                    for child in children {
                        spawn_widget_node(
                            container,
                            module_key,
                            child,
                            child_surface,
                            panel_width_px,
                            depth + 1,
                            budget,
                            theme,
                            fonts,
                            records,
                        );
                    }
                })
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: child_surface,
                    parts: NodePartEntities::Container,
                },
            );
        }
        PluginUiWidget::Text { text, role, tone } => {
            let color = resolve_tone_color(*tone, enclosing_surface, theme);
            let root = parent
                .spawn((
                    Node {
                        display,
                        max_width: Val::Percent(100.0),
                        ..default()
                    },
                    Text::new(sanitize_plugin_text(text, MAX_TEXT_CHARS)),
                    fonts.text_font(theme, role.as_text_role()),
                    TextColor(ui_color(color)),
                ))
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: enclosing_surface,
                    parts: NodePartEntities::Text { text: root },
                },
            );
        }
        PluginUiWidget::Badge { text, tone } => {
            let color = resolve_tone_color(*tone, PluginUiSurfaceStyle::Sunken, theme);
            let mut text_entity = Entity::PLACEHOLDER;
            let root = parent
                .spawn((
                    Node {
                        display,
                        align_self: AlignSelf::FlexStart,
                        padding: UiRect::axes(Val::Px(7.0), Val::Px(2.0)),
                        border: UiRect::all(Val::Px(1.0)),
                        border_radius: BorderRadius::all(Val::Px(10.0)),
                        ..default()
                    },
                    Chassis::well(),
                    BorderColor::all(ui_color(color.with_alpha(0.45))),
                ))
                .with_children(|badge| {
                    text_entity = badge
                        .spawn((
                            Text::new(sanitize_single_line(text, MAX_LABEL_CHARS)),
                            fonts.text_font(theme, TextRole::Label),
                            TextColor(ui_color(color)),
                        ))
                        .id();
                })
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: PluginUiSurfaceStyle::Sunken,
                    parts: NodePartEntities::Badge { text: text_entity },
                },
            );
        }
        PluginUiWidget::Stat { label, value, tone } => {
            let label_ink = resolve_tone_color(PluginUiTone::Secondary, enclosing_surface, theme);
            let value_ink = resolve_tone_color(*tone, enclosing_surface, theme);
            let mut label_entity = Entity::PLACEHOLDER;
            let mut value_entity = Entity::PLACEHOLDER;
            let root = parent
                .spawn(Node {
                    display,
                    width: Val::Percent(100.0),
                    justify_content: JustifyContent::SpaceBetween,
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|row| {
                    label_entity = row
                        .spawn((
                            Text::new(sanitize_single_line(label, MAX_LABEL_CHARS)),
                            fonts.text_font(theme, TextRole::Label),
                            TextColor(ui_color(label_ink)),
                        ))
                        .id();
                    value_entity = row
                        .spawn((
                            Text::new(sanitize_single_line(value, MAX_LABEL_CHARS)),
                            fonts.text_font(theme, TextRole::Mono),
                            TextColor(ui_color(value_ink)),
                        ))
                        .id();
                })
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: enclosing_surface,
                    parts: NodePartEntities::Stat {
                        label: label_entity,
                        value: value_entity,
                    },
                },
            );
        }
        PluginUiWidget::Button {
            label,
            enabled,
            active,
            ..
        } => {
            let mut label_entity = Entity::PLACEHOLDER;
            let root = parent
                .spawn((
                    Button,
                    Node {
                        display,
                        min_height: Val::Px(26.0),
                        padding: UiRect::horizontal(Val::Px(10.0)),
                        justify_content: JustifyContent::Center,
                        align_items: AlignItems::Center,
                        ..default()
                    },
                    HudKey::raised()
                        .with_selected(*active)
                        .with_disabled(!*enabled),
                    PluginSurfaceInteractive,
                    PluginButtonControl {
                        module_key: module_key.to_owned(),
                        node_id: node.id.clone(),
                        enabled: *enabled,
                    },
                ))
                .with_children(|btn| {
                    label_entity = btn
                        .spawn((
                            Text::new(sanitize_single_line(label, MAX_LABEL_CHARS)),
                            HudKeyLabel,
                        ))
                        .id();
                })
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: PluginUiSurfaceStyle::Raised,
                    parts: NodePartEntities::Button {
                        button: root,
                        label: label_entity,
                    },
                },
            );
        }
        PluginUiWidget::Toggle {
            label,
            checked,
            enabled,
        } => {
            let label_ink = resolve_tone_color(PluginUiTone::Primary, enclosing_surface, theme);
            let mut toggle_entity = Entity::PLACEHOLDER;
            let mut label_entity = Entity::PLACEHOLDER;
            let root = parent
                .spawn(Node {
                    display,
                    width: Val::Percent(100.0),
                    min_height: Val::Px(24.0),
                    align_items: AlignItems::Center,
                    column_gap: Val::Px(8.0),
                    ..default()
                })
                .with_children(|row| {
                    toggle_entity = row
                        .spawn((
                            Button,
                            Node {
                                width: Val::Px(28.0),
                                height: Val::Px(18.0),
                                flex_shrink: 0.0,
                                ..default()
                            },
                            HudToggle {
                                on: *checked,
                                disabled: !*enabled,
                                ..default()
                            },
                            PluginSurfaceInteractive,
                            PluginToggleControl {
                                module_key: module_key.to_owned(),
                                node_id: node.id.clone(),
                                checked: *checked,
                                enabled: *enabled,
                            },
                        ))
                        .id();
                    label_entity = row
                        .spawn((
                            Text::new(sanitize_single_line(label, MAX_LABEL_CHARS)),
                            fonts.text_font(theme, TextRole::Body),
                            TextColor(ui_color(label_ink)),
                        ))
                        .id();
                })
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: enclosing_surface,
                    parts: NodePartEntities::Toggle {
                        toggle: toggle_entity,
                        label: label_entity,
                    },
                },
            );
        }
        PluginUiWidget::Slider {
            label,
            value,
            min,
            max,
            step,
            unit,
            enabled,
        } => {
            let (min, max) = normalized_slider_bounds(*min, *max);
            let clamped = finite_clamped(*value, min, max, min);
            let frac = slider_fraction(clamped, min, max);
            let label_ink = resolve_tone_color(PluginUiTone::Secondary, enclosing_surface, theme);
            let value_ink = resolve_tone_color(PluginUiTone::Primary, enclosing_surface, theme);
            let mut label_entity = Entity::PLACEHOLDER;
            let mut readout_entity = Entity::PLACEHOLDER;
            let mut track_entity = Entity::PLACEHOLDER;
            let root = parent
                .spawn(Node {
                    display,
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(3.0),
                    ..default()
                })
                .with_children(|col| {
                    col.spawn(Node {
                        width: Val::Percent(100.0),
                        justify_content: JustifyContent::SpaceBetween,
                        align_items: AlignItems::Center,
                        ..default()
                    })
                    .with_children(|head| {
                        label_entity = head
                            .spawn((
                                Text::new(sanitize_single_line(label, MAX_LABEL_CHARS)),
                                fonts.text_font(theme, TextRole::Label),
                                TextColor(ui_color(label_ink)),
                            ))
                            .id();
                        readout_entity = head
                            .spawn((
                                Text::new(format_slider_value(clamped, unit.as_deref())),
                                fonts.text_font(theme, TextRole::Mono),
                                TextColor(ui_color(value_ink)),
                            ))
                            .id();
                    });
                    track_entity = col
                        .spawn((
                            Button,
                            Node {
                                width: Val::Percent(100.0),
                                height: Val::Px(26.0),
                                ..default()
                            },
                            RelativeCursorPosition::default(),
                            DotMatrix::slider(frac),
                            HudInteraction::default(),
                            PluginSurfaceInteractive,
                            PluginSliderControl {
                                module_key: module_key.to_owned(),
                                node_id: node.id.clone(),
                                min,
                                max,
                                step: finite_clamped(*step, 0.0, max - min, 0.0),
                                value: clamped,
                                enabled: *enabled,
                            },
                        ))
                        .id();
                })
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: enclosing_surface,
                    parts: NodePartEntities::Slider {
                        label: label_entity,
                        readout: readout_entity,
                        track: track_entity,
                    },
                },
            );
        }
        PluginUiWidget::Select {
            label,
            options,
            selected,
            enabled,
        } => {
            let options_capped = &options[..options.len().min(MAX_SELECT_OPTIONS)];
            let selected_idx = if options_capped.is_empty() {
                0
            } else {
                (*selected as usize).min(options_capped.len() - 1)
            };
            let label_ink = resolve_tone_color(PluginUiTone::Secondary, enclosing_surface, theme);
            let value_ink = resolve_tone_color(PluginUiTone::Primary, enclosing_surface, theme);
            let mut label_entity = Entity::PLACEHOLDER;
            let mut option_buttons = Vec::new();
            let mut option_labels = Vec::new();
            let mut value_text = None;

            let root = parent
                .spawn(Node {
                    display,
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(4.0),
                    ..default()
                })
                .with_children(|col| {
                    label_entity = col
                        .spawn((
                            Text::new(sanitize_single_line(label, MAX_LABEL_CHARS)),
                            fonts.text_font(theme, TextRole::Label),
                            TextColor(ui_color(label_ink)),
                        ))
                        .id();
                    if options_capped.len() <= 3 {
                        col.spawn(Node {
                            width: Val::Percent(100.0),
                            column_gap: Val::Px(4.0),
                            flex_wrap: FlexWrap::Wrap,
                            ..default()
                        })
                        .with_children(|row| {
                            for (idx, opt) in options_capped.iter().enumerate() {
                                let mut opt_label = Entity::PLACEHOLDER;
                                let btn = row
                                    .spawn((
                                        Button,
                                        Node {
                                            min_height: Val::Px(24.0),
                                            padding: UiRect::horizontal(Val::Px(8.0)),
                                            justify_content: JustifyContent::Center,
                                            align_items: AlignItems::Center,
                                            flex_grow: 1.0,
                                            ..default()
                                        },
                                        HudKey::flat()
                                            .with_selected(idx == selected_idx)
                                            .with_disabled(!*enabled),
                                        PluginSurfaceInteractive,
                                        PluginSelectControl {
                                            module_key: module_key.to_owned(),
                                            node_id: node.id.clone(),
                                            option_index: idx as u32,
                                            enabled: *enabled,
                                        },
                                    ))
                                    .with_children(|btn_parent| {
                                        opt_label = btn_parent
                                            .spawn((
                                                Text::new(sanitize_single_line(
                                                    opt,
                                                    MAX_LABEL_CHARS,
                                                )),
                                                HudKeyLabel,
                                            ))
                                            .id();
                                    })
                                    .id();
                                option_buttons.push(btn);
                                option_labels.push(opt_label);
                            }
                        });
                    } else {
                        let prev_idx = if selected_idx == 0 {
                            options_capped.len() - 1
                        } else {
                            selected_idx - 1
                        };
                        let next_idx = (selected_idx + 1) % options_capped.len();
                        col.spawn(Node {
                            width: Val::Percent(100.0),
                            align_items: AlignItems::Center,
                            justify_content: JustifyContent::SpaceBetween,
                            column_gap: Val::Px(4.0),
                            ..default()
                        })
                        .with_children(|row| {
                            let prev_btn = row
                                .spawn((
                                    Button,
                                    Node {
                                        width: Val::Px(24.0),
                                        height: Val::Px(24.0),
                                        justify_content: JustifyContent::Center,
                                        align_items: AlignItems::Center,
                                        ..default()
                                    },
                                    HudKey::raised().with_disabled(!*enabled),
                                    PluginSurfaceInteractive,
                                    PluginSelectControl {
                                        module_key: module_key.to_owned(),
                                        node_id: node.id.clone(),
                                        option_index: prev_idx as u32,
                                        enabled: *enabled,
                                    },
                                ))
                                .with_child((Text::new("<"), HudKeyLabel))
                                .id();
                            option_buttons.push(prev_btn);
                            value_text = Some(
                                row.spawn((
                                    Text::new(sanitize_single_line(
                                        &options_capped[selected_idx],
                                        MAX_LABEL_CHARS,
                                    )),
                                    fonts.text_font(theme, TextRole::Control),
                                    TextColor(ui_color(value_ink)),
                                ))
                                .id(),
                            );
                            let next_btn = row
                                .spawn((
                                    Button,
                                    Node {
                                        width: Val::Px(24.0),
                                        height: Val::Px(24.0),
                                        justify_content: JustifyContent::Center,
                                        align_items: AlignItems::Center,
                                        ..default()
                                    },
                                    HudKey::raised().with_disabled(!*enabled),
                                    PluginSurfaceInteractive,
                                    PluginSelectControl {
                                        module_key: module_key.to_owned(),
                                        node_id: node.id.clone(),
                                        option_index: next_idx as u32,
                                        enabled: *enabled,
                                    },
                                ))
                                .with_child((Text::new(">"), HudKeyLabel))
                                .id();
                            option_buttons.push(next_btn);
                        });
                    }
                })
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: enclosing_surface,
                    parts: NodePartEntities::Select {
                        label: label_entity,
                        option_count: options_capped.len(),
                        option_buttons,
                        option_labels,
                        value_text,
                    },
                },
            );
        }
        PluginUiWidget::TextInput {
            placeholder,
            value,
            max_len,
            enabled,
        } => {
            let clean_val = sanitize_single_line(value, MAX_PLUGIN_SURFACE_CHARS);
            let clean_placeholder = sanitize_single_line(placeholder, MAX_LABEL_CHARS);
            let shown_text = if clean_val.is_empty() {
                clean_placeholder.clone()
            } else {
                clean_val.clone()
            };
            let ink_tone = if clean_val.is_empty() {
                PluginUiTone::Muted
            } else {
                PluginUiTone::Primary
            };
            let ink = resolve_tone_color(ink_tone, PluginUiSurfaceStyle::Sunken, theme);
            let mut text_entity = Entity::PLACEHOLDER;
            let root = parent
                .spawn((
                    Button,
                    Node {
                        display,
                        width: Val::Percent(100.0),
                        min_height: Val::Px(26.0),
                        padding: UiRect::horizontal(Val::Px(8.0)),
                        align_items: AlignItems::Center,
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    Chassis::well(),
                    PluginSurfaceInteractive,
                    TextEntryBox(TextEntryTarget::PluginSurface),
                    PluginTextEntryBox {
                        module_key: module_key.to_owned(),
                        node_id: node.id.clone(),
                    },
                    PluginTextInputControl {
                        module_key: module_key.to_owned(),
                        node_id: node.id.clone(),
                        value: clean_val,
                        placeholder: clean_placeholder,
                        max_len: (*max_len).clamp(1, MAX_PLUGIN_SURFACE_CHARS as u32),
                        enabled: *enabled,
                    },
                ))
                .with_children(|well| {
                    text_entity = spawn_text_field_viewport(
                        well,
                        TextFieldBinding::PluginSurface {
                            module_key: module_key.to_owned(),
                            node_id: node.id.clone(),
                        },
                        (
                            Text::new(shown_text),
                            fonts.text_font(theme, TextRole::Mono),
                            TextColor(ui_color(ink)),
                        ),
                    );
                })
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: PluginUiSurfaceStyle::Sunken,
                    parts: NodePartEntities::TextInput {
                        button: root,
                        text: text_entity,
                    },
                },
            );
        }
        PluginUiWidget::Meter {
            fraction,
            label,
            tone,
        } => {
            let clamped = finite_clamped(*fraction, 0.0, 1.0, 0.0);
            let label_ink = resolve_tone_color(PluginUiTone::Secondary, enclosing_surface, theme);
            let readout_ink = resolve_tone_color(*tone, enclosing_surface, theme);
            let mut label_entity = None;
            let mut readout_entity = None;
            let mut matrix_entity = Entity::PLACEHOLDER;
            let root = parent
                .spawn(Node {
                    display,
                    width: Val::Percent(100.0),
                    flex_direction: FlexDirection::Column,
                    row_gap: Val::Px(3.0),
                    ..default()
                })
                .with_children(|col| {
                    if let Some(label_text) = label {
                        col.spawn(Node {
                            width: Val::Percent(100.0),
                            justify_content: JustifyContent::SpaceBetween,
                            align_items: AlignItems::Center,
                            ..default()
                        })
                        .with_children(|head| {
                            label_entity = Some(
                                head.spawn((
                                    Text::new(sanitize_single_line(label_text, MAX_LABEL_CHARS)),
                                    fonts.text_font(theme, TextRole::Label),
                                    TextColor(ui_color(label_ink)),
                                ))
                                .id(),
                            );
                            readout_entity = Some(
                                head.spawn((
                                    Text::new(format!("{:.0}%", clamped * 100.0)),
                                    fonts.text_font(theme, TextRole::Mono),
                                    TextColor(ui_color(readout_ink)),
                                ))
                                .id(),
                            );
                        });
                    }
                    matrix_entity = col
                        .spawn((
                            Node {
                                width: Val::Percent(100.0),
                                height: Val::Px(20.0),
                                ..default()
                            },
                            DotMatrix::meter(clamped),
                        ))
                        .id();
                })
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: enclosing_surface,
                    parts: NodePartEntities::Meter {
                        label: label_entity,
                        readout: readout_entity,
                        matrix: matrix_entity,
                    },
                },
            );
        }
        PluginUiWidget::Divider => {
            let root = parent
                .spawn((
                    Node {
                        display,
                        width: Val::Percent(100.0),
                        height: Val::Px(1.0),
                        margin: UiRect::vertical(Val::Px(2.0)),
                        ..default()
                    },
                    BackgroundColor(ui_color(theme.border.subtle)),
                ))
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: enclosing_surface,
                    parts: NodePartEntities::Divider,
                },
            );
        }
        PluginUiWidget::PixelCanvas {
            surface_id,
            image,
            width,
            height,
            interactive,
        } => {
            let max_canvas_w = (panel_width_px - 20.0).max(MIN_CANVAS_DISPLAY_PX);
            let w = finite_clamped(*width, MIN_CANVAS_DISPLAY_PX, max_canvas_w, 128.0);
            let h = finite_clamped(
                *height,
                MIN_CANVAS_DISPLAY_PX,
                MAX_PLUGIN_PANEL_HEIGHT_PX - 64.0,
                128.0,
            );
            let root = parent
                .spawn((
                    Node {
                        display,
                        width: Val::Px(w),
                        height: Val::Px(h),
                        flex_shrink: 0.0,
                        ..default()
                    },
                    ImageNode::new(image.clone()).with_mode(NodeImageMode::Stretch),
                    Interaction::default(),
                    FocusPolicy::Block,
                    RelativeCursorPosition::default(),
                    PluginSurfaceInteractive,
                    PluginPixelCanvas {
                        module_key: module_key.to_owned(),
                        node_id: node.id.clone(),
                        surface_id: *surface_id,
                        interactive: *interactive,
                    },
                ))
                .id();
            records.insert(
                node.id.clone(),
                SpawnedNodeRecord {
                    root,
                    tag,
                    surface: enclosing_surface,
                    parts: NodePartEntities::PixelCanvas { canvas: root },
                },
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn patch_node_in_place(
    node: &PluginUiNode,
    records: &HashMap<String, SpawnedNodeRecord>,
    depth: usize,
    panel_width_px: f32,
    active_text_node_id: Option<&str>,
    theme: &Theme,
    fonts: &HudFonts,
    patch: &mut PluginPatchQueries<'_, '_>,
) {
    if depth > MAX_PLUGIN_UI_DEPTH {
        return;
    }
    let Some(record) = records.get(&node.id) else {
        return;
    };
    if record.tag != node.widget.kind_tag() {
        return;
    }
    if let Ok(mut ui_node) = patch.nodes_q.get_mut(record.root) {
        set_field(&mut ui_node, |n| &mut n.display, display_if(node.visible));
    }

    match (&node.widget, &record.parts) {
        (PluginUiWidget::Column { layout, children }, NodePartEntities::Container) => {
            let layout = layout.sanitized();
            if let Ok(mut ui_node) = patch.nodes_q.get_mut(record.root) {
                set_field(&mut ui_node, |n| &mut n.row_gap, Val::Px(layout.gap_px));
                set_field(
                    &mut ui_node,
                    |n| &mut n.padding,
                    UiRect::all(Val::Px(layout.padding_px)),
                );
                let wrap = if layout.wrap {
                    FlexWrap::Wrap
                } else {
                    FlexWrap::NoWrap
                };
                set_field(&mut ui_node, |n| &mut n.flex_wrap, wrap);
            }
            for child in children {
                patch_node_in_place(
                    child,
                    records,
                    depth + 1,
                    panel_width_px,
                    active_text_node_id,
                    theme,
                    fonts,
                    patch,
                );
            }
        }
        (PluginUiWidget::Row { layout, children }, NodePartEntities::Container) => {
            let layout = layout.sanitized();
            if let Ok(mut ui_node) = patch.nodes_q.get_mut(record.root) {
                set_field(&mut ui_node, |n| &mut n.column_gap, Val::Px(layout.gap_px));
                set_field(&mut ui_node, |n| &mut n.row_gap, Val::Px(layout.gap_px));
                set_field(
                    &mut ui_node,
                    |n| &mut n.padding,
                    UiRect::all(Val::Px(layout.padding_px)),
                );
                let wrap = if layout.wrap {
                    FlexWrap::Wrap
                } else {
                    FlexWrap::NoWrap
                };
                set_field(&mut ui_node, |n| &mut n.flex_wrap, wrap);
            }
            for child in children {
                patch_node_in_place(
                    child,
                    records,
                    depth + 1,
                    panel_width_px,
                    active_text_node_id,
                    theme,
                    fonts,
                    patch,
                );
            }
        }
        (
            PluginUiWidget::Card {
                layout, children, ..
            },
            NodePartEntities::Container,
        ) => {
            let layout = layout.sanitized();
            if let Ok(mut ui_node) = patch.nodes_q.get_mut(record.root) {
                set_field(&mut ui_node, |n| &mut n.row_gap, Val::Px(layout.gap_px));
                set_field(
                    &mut ui_node,
                    |n| &mut n.padding,
                    UiRect::all(Val::Px(layout.padding_px.max(6.0))),
                );
                let wrap = if layout.wrap {
                    FlexWrap::Wrap
                } else {
                    FlexWrap::NoWrap
                };
                set_field(&mut ui_node, |n| &mut n.flex_wrap, wrap);
            }
            for child in children {
                patch_node_in_place(
                    child,
                    records,
                    depth + 1,
                    panel_width_px,
                    active_text_node_id,
                    theme,
                    fonts,
                    patch,
                );
            }
        }
        (PluginUiWidget::Text { text, role, tone }, NodePartEntities::Text { text: entity }) => {
            if let Ok((mut t, mut f, mut c)) = patch.texts_q.get_mut(*entity) {
                let next = sanitize_plugin_text(text, MAX_TEXT_CHARS);
                if t.0 != next {
                    t.0 = next;
                }
                f.set_if_neq(fonts.text_font(theme, role.as_text_role()));
                let ink = resolve_tone_color(*tone, record.surface, theme);
                c.set_if_neq(TextColor(ui_color(ink)));
            }
        }
        (PluginUiWidget::Badge { text, tone }, NodePartEntities::Badge { text: entity }) => {
            let ink = resolve_tone_color(*tone, record.surface, theme);
            if let Ok(mut border) = patch.borders_q.get_mut(record.root) {
                border.set_if_neq(BorderColor::all(ui_color(ink.with_alpha(0.45))));
            }
            if let Ok((mut t, mut f, mut c)) = patch.texts_q.get_mut(*entity) {
                let next = sanitize_single_line(text, MAX_LABEL_CHARS);
                if t.0 != next {
                    t.0 = next;
                }
                f.set_if_neq(fonts.text_font(theme, TextRole::Label));
                c.set_if_neq(TextColor(ui_color(ink)));
            }
        }
        (
            PluginUiWidget::Stat { label, value, tone },
            NodePartEntities::Stat {
                label: label_ent,
                value: val_ent,
            },
        ) => {
            if let Ok((mut t, mut f, mut c)) = patch.texts_q.get_mut(*label_ent) {
                let next = sanitize_single_line(label, MAX_LABEL_CHARS);
                if t.0 != next {
                    t.0 = next;
                }
                f.set_if_neq(fonts.text_font(theme, TextRole::Label));
                let ink = resolve_tone_color(PluginUiTone::Secondary, record.surface, theme);
                c.set_if_neq(TextColor(ui_color(ink)));
            }
            if let Ok((mut t, mut f, mut c)) = patch.texts_q.get_mut(*val_ent) {
                let next = sanitize_single_line(value, MAX_LABEL_CHARS);
                if t.0 != next {
                    t.0 = next;
                }
                f.set_if_neq(fonts.text_font(theme, TextRole::Mono));
                let ink = resolve_tone_color(*tone, record.surface, theme);
                c.set_if_neq(TextColor(ui_color(ink)));
            }
        }
        (
            PluginUiWidget::Button {
                label,
                enabled,
                active,
                ..
            },
            NodePartEntities::Button {
                button: btn_ent,
                label: label_ent,
            },
        ) => {
            if let Ok(mut key) = patch.keys_q.get_mut(*btn_ent) {
                let next = key.with_selected(*active).with_disabled(!*enabled);
                key.set_if_neq(next);
            }
            if let Ok(mut ctrl) = patch.button_controls_q.get_mut(*btn_ent) {
                ctrl.enabled = *enabled;
            }
            if let Ok((mut t, _, _)) = patch.texts_q.get_mut(*label_ent) {
                let next = sanitize_single_line(label, MAX_LABEL_CHARS);
                if t.0 != next {
                    t.0 = next;
                }
            }
        }
        (
            PluginUiWidget::Toggle {
                label,
                checked,
                enabled,
            },
            NodePartEntities::Toggle {
                toggle: toggle_ent,
                label: label_ent,
            },
        ) => {
            if let Ok(mut toggle) = patch.toggles_q.get_mut(*toggle_ent) {
                let next = HudToggle {
                    on: *checked,
                    disabled: !*enabled,
                    ..*toggle
                };
                toggle.set_if_neq(next);
            }
            if let Ok(mut ctrl) = patch.toggle_controls_q.get_mut(*toggle_ent) {
                ctrl.checked = *checked;
                ctrl.enabled = *enabled;
            }
            if let Ok((mut t, mut f, mut c)) = patch.texts_q.get_mut(*label_ent) {
                let next = sanitize_single_line(label, MAX_LABEL_CHARS);
                if t.0 != next {
                    t.0 = next;
                }
                f.set_if_neq(fonts.text_font(theme, TextRole::Body));
                let ink = resolve_tone_color(PluginUiTone::Primary, record.surface, theme);
                c.set_if_neq(TextColor(ui_color(ink)));
            }
        }
        (
            PluginUiWidget::Slider {
                label,
                value,
                min,
                max,
                step,
                unit,
                enabled,
            },
            NodePartEntities::Slider {
                label: label_ent,
                readout: readout_ent,
                track: track_ent,
            },
        ) => {
            let (min, max) = normalized_slider_bounds(*min, *max);
            let clamped = finite_clamped(*value, min, max, min);
            let frac = slider_fraction(clamped, min, max);
            if let Ok((mut t, mut f, mut c)) = patch.texts_q.get_mut(*label_ent) {
                let next = sanitize_single_line(label, MAX_LABEL_CHARS);
                if t.0 != next {
                    t.0 = next;
                }
                f.set_if_neq(fonts.text_font(theme, TextRole::Label));
                let ink = resolve_tone_color(PluginUiTone::Secondary, record.surface, theme);
                c.set_if_neq(TextColor(ui_color(ink)));
            }
            if let Ok((mut t, mut f, mut c)) = patch.texts_q.get_mut(*readout_ent) {
                let next = format_slider_value(clamped, unit.as_deref());
                if t.0 != next {
                    t.0 = next;
                }
                f.set_if_neq(fonts.text_font(theme, TextRole::Mono));
                let ink = resolve_tone_color(PluginUiTone::Primary, record.surface, theme);
                c.set_if_neq(TextColor(ui_color(ink)));
            }
            if let Ok(mut matrix) = patch.matrices_q.get_mut(*track_ent) {
                set_slider_fraction(&mut matrix, frac);
            }
            if let Ok(mut ctrl) = patch.slider_controls_q.get_mut(*track_ent) {
                ctrl.min = min;
                ctrl.max = max;
                ctrl.step = finite_clamped(*step, 0.0, max - min, 0.0);
                ctrl.value = clamped;
                ctrl.enabled = *enabled;
            }
        }
        (
            PluginUiWidget::Select {
                label,
                options,
                selected,
                enabled,
            },
            NodePartEntities::Select {
                label: label_ent,
                option_count,
                option_buttons,
                option_labels,
                value_text,
            },
        ) => {
            if let Ok((mut t, mut f, mut c)) = patch.texts_q.get_mut(*label_ent) {
                let next = sanitize_single_line(label, MAX_LABEL_CHARS);
                if t.0 != next {
                    t.0 = next;
                }
                f.set_if_neq(fonts.text_font(theme, TextRole::Label));
                let ink = resolve_tone_color(PluginUiTone::Secondary, record.surface, theme);
                c.set_if_neq(TextColor(ui_color(ink)));
            }
            let options_capped = &options[..options.len().min(MAX_SELECT_OPTIONS)];
            let selected_idx = if *option_count == 0 {
                0
            } else {
                (*selected as usize).min(option_count - 1)
            };
            if *option_count <= 3 {
                for (idx, btn_ent) in option_buttons.iter().enumerate() {
                    if let Ok(mut key) = patch.keys_q.get_mut(*btn_ent) {
                        let next = key
                            .with_selected(idx == selected_idx)
                            .with_disabled(!*enabled);
                        key.set_if_neq(next);
                    }
                    if let Ok(mut ctrl) = patch.select_controls_q.get_mut(*btn_ent) {
                        ctrl.option_index = idx as u32;
                        ctrl.enabled = *enabled;
                    }
                }
                for (idx, lbl_ent) in option_labels.iter().enumerate() {
                    if let Some(opt) = options_capped.get(idx) {
                        if let Ok((mut t, _, _)) = patch.texts_q.get_mut(*lbl_ent) {
                            let next = sanitize_single_line(opt, MAX_LABEL_CHARS);
                            if t.0 != next {
                                t.0 = next;
                            }
                        }
                    }
                }
            } else {
                let prev_idx = if selected_idx == 0 {
                    option_count - 1
                } else {
                    selected_idx - 1
                };
                let next_idx = (selected_idx + 1) % *option_count;
                for (slot, target_idx) in [(0usize, prev_idx), (1usize, next_idx)] {
                    if let Some(&btn_ent) = option_buttons.get(slot) {
                        if let Ok(mut key) = patch.keys_q.get_mut(btn_ent) {
                            let next = key.with_disabled(!*enabled);
                            key.set_if_neq(next);
                        }
                        if let Ok(mut ctrl) = patch.select_controls_q.get_mut(btn_ent) {
                            ctrl.option_index = target_idx as u32;
                            ctrl.enabled = *enabled;
                        }
                    }
                }
                if let Some(val_ent) = value_text {
                    if let Ok((mut t, mut f, mut c)) = patch.texts_q.get_mut(*val_ent) {
                        if let Some(opt) = options_capped.get(selected_idx) {
                            let next = sanitize_single_line(opt, MAX_LABEL_CHARS);
                            if t.0 != next {
                                t.0 = next;
                            }
                        }
                        f.set_if_neq(fonts.text_font(theme, TextRole::Control));
                        let ink = resolve_tone_color(PluginUiTone::Primary, record.surface, theme);
                        c.set_if_neq(TextColor(ui_color(ink)));
                    }
                }
            }
        }
        (
            PluginUiWidget::TextInput {
                placeholder,
                value,
                max_len,
                enabled,
            },
            NodePartEntities::TextInput {
                button: btn_ent,
                text: text_ent,
            },
        ) => {
            let clean_val = sanitize_single_line(value, MAX_PLUGIN_SURFACE_CHARS);
            let clean_placeholder = sanitize_single_line(placeholder, MAX_LABEL_CHARS);
            if let Ok(mut ctrl) = patch.text_input_controls_q.get_mut(*btn_ent) {
                ctrl.value.clone_from(&clean_val);
                ctrl.placeholder.clone_from(&clean_placeholder);
                ctrl.max_len = (*max_len).clamp(1, MAX_PLUGIN_SURFACE_CHARS as u32);
                ctrl.enabled = *enabled;
            }
            let is_editing = active_text_node_id == Some(node.id.as_str());
            if let Ok((mut t, mut f, mut c)) = patch.texts_q.get_mut(*text_ent) {
                f.set_if_neq(fonts.text_font(theme, TextRole::Mono));
                if !is_editing {
                    let is_empty = clean_val.is_empty();
                    let shown = if is_empty {
                        clean_placeholder
                    } else {
                        clean_val
                    };
                    if t.0 != shown {
                        t.0 = shown;
                    }
                    let tone = if is_empty {
                        PluginUiTone::Muted
                    } else {
                        PluginUiTone::Primary
                    };
                    let ink = resolve_tone_color(tone, record.surface, theme);
                    c.set_if_neq(TextColor(ui_color(ink)));
                }
            }
        }
        (
            PluginUiWidget::Meter {
                fraction,
                label,
                tone,
            },
            NodePartEntities::Meter {
                label: label_ent,
                readout: readout_ent,
                matrix: matrix_ent,
            },
        ) => {
            let clamped = finite_clamped(*fraction, 0.0, 1.0, 0.0);
            if let (Some(text), Some(ent)) = (label, label_ent) {
                if let Ok((mut t, mut f, mut c)) = patch.texts_q.get_mut(*ent) {
                    let next = sanitize_single_line(text, MAX_LABEL_CHARS);
                    if t.0 != next {
                        t.0 = next;
                    }
                    f.set_if_neq(fonts.text_font(theme, TextRole::Label));
                    let ink = resolve_tone_color(PluginUiTone::Secondary, record.surface, theme);
                    c.set_if_neq(TextColor(ui_color(ink)));
                }
            }
            if let Some(ent) = readout_ent {
                if let Ok((mut t, mut f, mut c)) = patch.texts_q.get_mut(*ent) {
                    let next = format!("{:.0}%", clamped * 100.0);
                    if t.0 != next {
                        t.0 = next;
                    }
                    f.set_if_neq(fonts.text_font(theme, TextRole::Mono));
                    let ink = resolve_tone_color(*tone, record.surface, theme);
                    c.set_if_neq(TextColor(ui_color(ink)));
                }
            }
            if let Ok(mut matrix) = patch.matrices_q.get_mut(*matrix_ent) {
                matrix.set_if_neq(DotMatrix::meter(clamped));
            }
        }
        (PluginUiWidget::Divider, NodePartEntities::Divider) => {
            if let Ok(mut bg) = patch.backgrounds_q.get_mut(record.root) {
                bg.set_if_neq(BackgroundColor(ui_color(theme.border.subtle)));
            }
        }
        (
            PluginUiWidget::PixelCanvas {
                surface_id,
                image,
                width,
                height,
                interactive,
            },
            NodePartEntities::PixelCanvas { canvas },
        ) => {
            let max_canvas_w = (panel_width_px - 20.0).max(MIN_CANVAS_DISPLAY_PX);
            let w = finite_clamped(*width, MIN_CANVAS_DISPLAY_PX, max_canvas_w, 128.0);
            let h = finite_clamped(
                *height,
                MIN_CANVAS_DISPLAY_PX,
                MAX_PLUGIN_PANEL_HEIGHT_PX - 64.0,
                128.0,
            );
            if let Ok(mut ui_node) = patch.nodes_q.get_mut(*canvas) {
                set_field(&mut ui_node, |n| &mut n.width, Val::Px(w));
                set_field(&mut ui_node, |n| &mut n.height, Val::Px(h));
            }
            if let Ok(mut img) = patch.images_q.get_mut(*canvas) {
                if img.image.id() != image.id() {
                    img.image = image.clone();
                }
                if img.image_mode != NodeImageMode::Stretch {
                    img.image_mode = NodeImageMode::Stretch;
                }
            }
            if let Ok(mut ctrl) = patch.canvases_q.get_mut(*canvas) {
                ctrl.surface_id = *surface_id;
                ctrl.interactive = *interactive;
            }
        }
        _ => {}
    }
}

fn finite_clamped(value: f32, min: f32, max: f32, fallback: f32) -> f32 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        fallback.clamp(min, max)
    }
}

fn normalized_slider_bounds(min: f32, max: f32) -> (f32, f32) {
    if min.is_finite() && max.is_finite() && max > min && (max - min).is_finite() {
        (min, max)
    } else if min.is_finite() && (min + 1.0).is_finite() && min + 1.0 > min {
        (min, min + 1.0)
    } else {
        (0.0, 1.0)
    }
}

fn slider_fraction(value: f32, min: f32, max: f32) -> f32 {
    let span = max - min;
    if !span.is_finite() || span <= 0.0 || !value.is_finite() {
        return 0.0;
    }
    let fraction = (value - min) / span;
    if fraction.is_finite() {
        fraction.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn snap_slider_value(normalized_x: f32, min: f32, max: f32, step: f32) -> f32 {
    let (min, max) = normalized_slider_bounds(min, max);
    let frac = if normalized_x.is_finite() {
        normalized_x.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let raw = min + frac * (max - min);
    let snapped = if step.is_finite() && step > f32::EPSILON {
        min + ((raw - min) / step).round() * step
    } else {
        raw
    };
    if snapped.is_finite() {
        snapped.clamp(min, max)
    } else {
        min
    }
}

fn format_slider_value(value: f32, unit: Option<&str>) -> String {
    let formatted = if (value - value.round()).abs() < 1e-3 {
        format!("{:.0}", value.round())
    } else {
        format!("{value:.2}")
    };
    match unit.map(|u| sanitize_single_line(u, 16)) {
        Some(u) if !u.is_empty() => format!("{formatted} {u}"),
        _ => formatted,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_theme::ThemeRegistry;

    fn test_app() -> App {
        test_app_with_right_column(true)
    }

    fn test_app_with_right_column(with_column: bool) -> App {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .add_message::<MouseWheel>()
            .init_resource::<HudTheme>()
            .init_resource::<HudFonts>()
            .init_resource::<HudVisibility>()
            .init_resource::<PauseMenuState>()
            .init_resource::<UiInputCapture>()
            .init_resource::<TextEntry>()
            .add_plugins(PluginSurfacesPlugin);
        crate::input_bindings::init_test_ui_pointer(&mut app);
        app.world_mut().spawn((
            Window {
                resolution: (1600u32, 1000u32).into(),
                ..default()
            },
            PrimaryWindow,
        ));
        let root = app.world_mut().spawn(Node::default()).id();
        app.world_mut()
            .commands()
            .entity(root)
            .with_children(|parent| {
                if with_column {
                    spawn_plugin_right_column_host(parent);
                }
                spawn_plugin_hud_layer(parent);
            });
        app.world_mut().flush();
        app
    }

    fn all_14_widgets_spec(image: Handle<Image>) -> PluginUiPanelSpec {
        PluginUiPanelSpec {
            module_key: "minimap::radar".to_owned(),
            plugin_alias: "minimap\u{202e}\n".to_owned(),
            title: "Spatial Radar".to_owned(),
            anchor: PluginPanelAnchor::RightColumn,
            max_size: Vec2::new(900.0, 1200.0), // deliberately oversized -> clamped!
            collapsible: true,
            expanded: true,
            visible: true,
            root: PluginUiNode::new(
                "root",
                PluginUiWidget::Column {
                    layout: PluginLayoutBox::default(),
                    children: vec![
                        PluginUiNode::new(
                            "row-1",
                            PluginUiWidget::Row {
                                layout: PluginLayoutBox::default(),
                                children: vec![
                                    PluginUiNode::new(
                                        "badge-1",
                                        PluginUiWidget::Badge {
                                            text: "LIVE".to_owned(),
                                            tone: PluginUiTone::StatusLive,
                                        },
                                    ),
                                    PluginUiNode::new(
                                        "text-1",
                                        PluginUiWidget::Text {
                                            text: "Density map".to_owned(),
                                            role: PluginUiTextRole::Body,
                                            tone: PluginUiTone::Primary,
                                        },
                                    ),
                                ],
                            },
                        ),
                        PluginUiNode::new(
                            "card-1",
                            PluginUiWidget::Card {
                                style: PluginUiSurfaceStyle::Tray,
                                layout: PluginLayoutBox::default(),
                                children: vec![
                                    PluginUiNode::new(
                                        "stat-1",
                                        PluginUiWidget::Stat {
                                            label: "Points".to_owned(),
                                            value: "4,096".to_owned(),
                                            tone: PluginUiTone::Readout,
                                        },
                                    ),
                                    PluginUiNode::new("div-1", PluginUiWidget::Divider),
                                    PluginUiNode::new(
                                        "btn-1",
                                        PluginUiWidget::Button {
                                            label: "Drop pin".to_owned(),
                                            tone: PluginUiTone::AccentHardware,
                                            enabled: true,
                                            active: false,
                                        },
                                    ),
                                    PluginUiNode::new(
                                        "tog-1",
                                        PluginUiWidget::Toggle {
                                            label: "Bounds".to_owned(),
                                            checked: false,
                                            enabled: true,
                                        },
                                    ),
                                    PluginUiNode::new(
                                        "sld-1",
                                        PluginUiWidget::Slider {
                                            label: "Zoom".to_owned(),
                                            value: 2.0,
                                            min: 1.0,
                                            max: 5.0,
                                            step: 0.5,
                                            unit: Some("x".to_owned()),
                                            enabled: true,
                                        },
                                    ),
                                    PluginUiNode::new(
                                        "sel-1",
                                        PluginUiWidget::Select {
                                            label: "Plane".to_owned(),
                                            options: vec![
                                                "XZ".to_owned(),
                                                "XY".to_owned(),
                                                "YZ".to_owned(),
                                            ],
                                            selected: 0,
                                            enabled: true,
                                        },
                                    ),
                                    PluginUiNode::new(
                                        "inp-1",
                                        PluginUiWidget::TextInput {
                                            placeholder: "Filter...".to_owned(),
                                            value: String::new(),
                                            max_len: 32,
                                            enabled: true,
                                        },
                                    ),
                                    PluginUiNode::new(
                                        "mtr-1",
                                        PluginUiWidget::Meter {
                                            fraction: 0.75,
                                            label: Some("Fill".to_owned()),
                                            tone: PluginUiTone::AccentMeter,
                                        },
                                    ),
                                    PluginUiNode::new(
                                        "canvas-1",
                                        PluginUiWidget::PixelCanvas {
                                            surface_id: 7,
                                            image,
                                            width: 256.0,
                                            height: 256.0,
                                            interactive: true,
                                        },
                                    ),
                                ],
                            },
                        ),
                    ],
                },
            ),
        }
    }

    #[test]
    fn all_14_widgets_spawn_with_host_header_clamped_size_and_in_place_diffing() {
        let mut app = test_app();
        let images = Assets::<Image>::default();
        let handle = images.reserve_handle();
        let spec = all_14_widgets_spec(handle.clone());

        assert_eq!(
            spec.host_header_text(),
            "Plugin \u{00b7} minimap \u{2014} Spatial Radar"
        );
        assert!(spec.clamped_size().x <= READOUT_WIDTH);
        assert!(spec.clamped_size().y <= MAX_PLUGIN_PANEL_HEIGHT_PX);

        app.world_mut()
            .resource_mut::<PluginUiSurfaces>()
            .upsert_panel(spec.clone());
        app.update();

        let (panel_root_1, canvas_entity_1) = {
            let runtime = app.world().resource::<PluginUiRuntimeState>();
            let record = runtime.panels.get("minimap::radar").expect("panel spawned");
            assert_eq!(record.nodes.len(), 14, "all 14 widget nodes tracked");
            (record.root, record.nodes["canvas-1"].root)
        };

        // Verify PixelCanvas has explicit Val::Px + NodeImageMode::Stretch.
        let canvas_node = app.world().get::<Node>(canvas_entity_1).unwrap();
        assert_eq!(canvas_node.width, Val::Px(256.0));
        assert_eq!(canvas_node.height, Val::Px(256.0));
        let canvas_img = app.world().get::<ImageNode>(canvas_entity_1).unwrap();
        assert_eq!(canvas_img.image_mode, NodeImageMode::Stretch);
        assert_eq!(canvas_img.image.id(), handle.id());

        // Patch prop values in place without changing structure -> entities must NOT churn.
        let new_handle = images.reserve_handle();
        let mut updated = spec;
        if let PluginUiWidget::Column { children, .. } = &mut updated.root.widget {
            if let PluginUiWidget::Card { children: card, .. } = &mut children[1].widget {
                card[0] = PluginUiNode::new(
                    "stat-1",
                    PluginUiWidget::Stat {
                        label: "Points".to_owned(),
                        value: "8,192".to_owned(),
                        tone: PluginUiTone::Readout,
                    },
                );
            }
        }
        {
            let mut surfaces = app.world_mut().resource_mut::<PluginUiSurfaces>();
            surfaces.upsert_panel(updated);
            assert!(surfaces.update_surface_image("minimap::radar", 7, new_handle.clone()));
        }
        app.update();

        let (panel_root_2, canvas_entity_2, stat_value_entity) = {
            let runtime = app.world().resource::<PluginUiRuntimeState>();
            let record = runtime.panels.get("minimap::radar").unwrap();
            let NodePartEntities::Stat { value, .. } = record.nodes["stat-1"].parts else {
                panic!("expected stat parts");
            };
            (record.root, record.nodes["canvas-1"].root, value)
        };
        assert_eq!(panel_root_1, panel_root_2, "panel root patched in place");
        assert_eq!(
            canvas_entity_1, canvas_entity_2,
            "canvas node patched in place"
        );
        assert_eq!(
            app.world().get::<Text>(stat_value_entity).unwrap().0,
            "8,192"
        );
        assert_eq!(
            app.world()
                .get::<ImageNode>(canvas_entity_2)
                .unwrap()
                .image
                .id(),
            new_handle.id()
        );
    }

    #[test]
    fn wcag_contrast_guard_guarantees_readability_on_all_presets_and_bad_themes() {
        for preset_id in ThemeRegistry::IDS {
            let theme = ThemeRegistry::get(preset_id).expect("preset");
            for surface in PluginUiSurfaceStyle::ALL {
                let stops = surface_backdrop_stops(surface, &theme);
                for tone in PluginUiTone::ALL {
                    let color = resolve_tone_color(tone, surface, &theme);
                    let ratio = worst_contrast_against(color, stops);
                    let min = tone_min_contrast(tone);
                    assert!(
                        ratio >= min - 0.05,
                        "preset={preset_id} surface={surface:?} tone={tone:?} ratio={ratio:.2} < {min}"
                    );
                }
            }
        }

        // Even a deliberately unreadable theme (black text on black chassis) gets lifted.
        let mut hostile = Theme::default();
        hostile.surface.chassis = Gradient::solid(Rgba::rgb(0.05, 0.05, 0.05));
        hostile.ink.primary = Rgba::rgb(0.06, 0.06, 0.06);
        let safe = resolve_tone_color(
            PluginUiTone::Primary,
            PluginUiSurfaceStyle::Chassis,
            &hostile,
        );
        let stops = surface_backdrop_stops(PluginUiSurfaceStyle::Chassis, &hostile);
        assert!(worst_contrast_against(safe, stops) >= WCAG_NORMAL_TEXT_MIN);
    }

    #[test]
    fn pixel_canvas_requires_paired_pointer_down_for_click_gesture() {
        let mut app = test_app();
        let images = Assets::<Image>::default();
        let handle = images.reserve_handle();
        app.world_mut()
            .resource_mut::<PluginUiSurfaces>()
            .upsert_panel(all_14_widgets_spec(handle));
        app.update();

        let canvas_ent = app.world().resource::<PluginUiRuntimeState>().panels["minimap::radar"]
            .nodes["canvas-1"]
            .root;

        // Drive-by pointer-up over canvas WITHOUT prior pointer-down on canvas -> paired_click == false!
        {
            let world = app.world_mut();
            *world.get_mut::<Interaction>(canvas_ent).unwrap() = Interaction::Hovered;
            *world.get_mut::<RelativeCursorPosition>(canvas_ent).unwrap() =
                RelativeCursorPosition {
                    cursor_over: true,
                    normalized: Some(Vec2::new(0.0, 0.0)),
                };
            crate::input_bindings::test_ui_pointer_press_primary(world);
            crate::input_bindings::test_ui_pointer_release_primary(world);
        }
        app.update();
        let drained = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert!(
            drained.iter().any(|ev| matches!(
                ev,
                PluginUiEvent::CanvasPointerUp {
                    surface_id: 7,
                    paired_click: false,
                    ..
                }
            )),
            "unpaired release must report paired_click: false, got {drained:?}"
        );

        // Paired pointer-down followed by pointer-up on the same canvas -> paired_click == true!
        {
            let world = app.world_mut();
            crate::input_bindings::test_ui_pointer_clear(world);
            crate::input_bindings::test_ui_pointer_press_primary(world);
        }
        app.update();
        let down_events = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert!(down_events.iter().any(|ev| matches!(
            ev,
            PluginUiEvent::CanvasPointerDown {
                surface_id: 7,
                button: PluginPointerButton::Primary,
                ..
            }
        )));
        assert_eq!(
            app.world()
                .resource::<PluginKeyboardFocus>()
                .holder
                .as_deref(),
            Some("minimap::radar")
        );

        {
            let world = app.world_mut();
            crate::input_bindings::test_ui_pointer_release_primary(world);
        }
        app.update();
        let up_events = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert!(
            up_events.iter().any(|ev| matches!(
                ev,
                PluginUiEvent::CanvasPointerUp {
                    surface_id: 7,
                    paired_click: true,
                    ..
                }
            )),
            "paired release must report paired_click: true, got {up_events:?}"
        );
    }

    fn display_of<M: Component>(world: &mut World) -> Display {
        let mut nodes = world.query_filtered::<&Node, With<M>>();
        nodes.single(world).unwrap().display
    }

    #[test]
    fn right_column_panel_loaded_while_paused_stays_visible_without_taking_input() {
        for with_column in [true, false] {
            let mut app = test_app_with_right_column(with_column);
            app.add_systems(PreUpdate, crate::update_ui_input_capture);
            let mut menu = app.world_mut().resource_mut::<PauseMenuState>();
            menu.escape_pressed();
            menu.open_plugins();
            app.update();

            let host_display = if with_column {
                display_of::<PluginRightColumnHost>
            } else {
                display_of::<PluginRightColumnFallback>
            };
            assert_eq!(host_display(app.world_mut()), Display::None);
            let images = Assets::<Image>::default();
            app.world_mut()
                .resource_mut::<PluginUiSurfaces>()
                .upsert_panel(all_14_widgets_spec(images.reserve_handle()));
            app.update();
            assert_eq!(host_display(app.world_mut()), Display::Flex);

            app.world_mut().resource_mut::<PauseMenuState>().resume();
            app.update();
            assert_eq!(host_display(app.world_mut()), Display::Flex);

            let world = app.world_mut();
            world.resource_mut::<PauseMenuState>().escape_pressed();
            let mut buttons = world.query_filtered::<&mut Interaction, With<PluginButtonControl>>();
            *buttons.single_mut(world).unwrap() = Interaction::Pressed;
            app.update();
            let world = app.world_mut();
            assert_eq!(host_display(world), Display::Flex);
            let capture = world.resource::<UiInputCapture>();
            assert!(!capture.pointer_over_plugin_surface);
            assert!(world.resource_mut::<PluginUiEvents>().drain().is_empty());
        }
    }

    #[test]
    fn suspension_clears_focus_even_when_panels_stay_visible() {
        let mut app = test_app();
        let images = Assets::<Image>::default();
        app.world_mut()
            .resource_mut::<PluginUiSurfaces>()
            .upsert_panel(all_14_widgets_spec(images.reserve_handle()));
        let check = |app: &mut App, expected| {
            let world = app.world_mut();
            world.resource_mut::<PluginKeyboardFocus>().holder = Some("minimap::radar".to_owned());
            world
                .resource_mut::<TextEntry>()
                .begin(TextEntryTarget::PluginSurface, "abc");
            world.resource_mut::<ActivePluginTextInput>().0 =
                Some(("minimap::radar".to_owned(), "inp-1".to_owned()));
            app.update();
            let world = app.world_mut();
            assert_eq!(display_of::<PluginHudLayer>(world), expected);
            assert_eq!(display_of::<PluginRightColumnHost>(world), expected);
            assert_eq!(world.resource::<PluginKeyboardFocus>().holder, None);
            assert!(!world.resource::<TextEntry>().is_active());
            assert_eq!(world.resource::<ActivePluginTextInput>().0, None);

            world.resource_mut::<PauseMenuState>().resume();
            app.insert_resource(UiInputCapture::default())
                .insert_resource(HudVisibility::default());
            app.update();
            let world = app.world_mut();
            assert_eq!(display_of::<PluginHudLayer>(world), Display::Flex);
            assert_eq!(display_of::<PluginRightColumnHost>(world), Display::Flex);
        };

        // Pause state and the input snapshot differ on the opening and closing frames.
        app.world_mut().resource_mut::<PauseMenuState>().paused = true;
        check(&mut app, Display::Flex);
        app.world_mut().resource_mut::<UiInputCapture>().menu_open = true;
        check(&mut app, Display::Flex);
        app.world_mut()
            .resource_mut::<UiInputCapture>()
            .context_menu_open = true;
        check(&mut app, Display::None);
        app.world_mut()
            .resource_mut::<UiInputCapture>()
            .pointer_over_live_window = true;
        check(&mut app, Display::None);
        app.world_mut().resource_mut::<HudVisibility>().hidden = true;
        app.world_mut().resource_mut::<PauseMenuState>().paused = true;
        check(&mut app, Display::None);
    }

    #[test]
    fn floating_panel_clamping_clears_dock_and_gizmo_on_all_window_sizes() {
        for (w, h) in [(960.0, 540.0), (1600.0, 1000.0), (2560.0, 1080.0)] {
            let window = Vec2::new(w, h);
            let frame = hud_safe_frame(window);
            let panel = Vec2::new(360.0, 300.0);
            let clamped = clamp_floating_panel_position(Vec2::new(9999.0, 9999.0), panel, window);
            let panel_rect = Rect::from_corners(frame.min + clamped, frame.min + clamped + panel);
            let dock = hud_dock_rect(window);
            let gizmo = hud_gizmo_rect(window).unwrap();
            assert!(
                panel_rect.intersect(dock).is_empty(),
                "floating panel {panel_rect:?} overlapped dock {dock:?} at {w}x{h}"
            );
            assert!(
                panel_rect.intersect(gizmo).is_empty(),
                "floating panel {panel_rect:?} overlapped gizmo {gizmo:?} at {w}x{h}"
            );
        }
    }

    #[test]
    fn interactive_button_toggle_slider_and_select_emit_events() {
        let mut app = test_app();
        let images = Assets::<Image>::default();
        app.world_mut()
            .resource_mut::<PluginUiSurfaces>()
            .upsert_panel(all_14_widgets_spec(images.reserve_handle()));
        app.update();

        let (btn_ent, tog_ent, sld_track, sel_opt1) = {
            let record = &app.world().resource::<PluginUiRuntimeState>().panels["minimap::radar"];
            let NodePartEntities::Button { button, .. } = record.nodes["btn-1"].parts else {
                unreachable!()
            };
            let NodePartEntities::Toggle { toggle, .. } = record.nodes["tog-1"].parts else {
                unreachable!()
            };
            let NodePartEntities::Slider { track, .. } = record.nodes["sld-1"].parts else {
                unreachable!()
            };
            let NodePartEntities::Select {
                ref option_buttons, ..
            } = record.nodes["sel-1"].parts
            else {
                unreachable!()
            };
            (button, toggle, track, option_buttons[1])
        };

        {
            let world = app.world_mut();
            *world.get_mut::<Interaction>(btn_ent).unwrap() = Interaction::Pressed;
            *world.get_mut::<Interaction>(tog_ent).unwrap() = Interaction::Pressed;
            *world.get_mut::<Interaction>(sel_opt1).unwrap() = Interaction::Pressed;
            *world.get_mut::<Interaction>(sld_track).unwrap() = Interaction::Pressed;
            *world.get_mut::<RelativeCursorPosition>(sld_track).unwrap() = RelativeCursorPosition {
                cursor_over: true,
                normalized: Some(Vec2::new(0.25, 0.0)), // fraction 0.75 => 4.0
            };
            crate::input_bindings::test_ui_pointer_press_primary(world);
        }
        app.update();

        let drained = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert!(drained.contains(&PluginUiEvent::ButtonClick {
            module_key: "minimap::radar".to_owned(),
            node_id: "btn-1".to_owned(),
        }));
        assert!(drained.contains(&PluginUiEvent::ToggleChanged {
            module_key: "minimap::radar".to_owned(),
            node_id: "tog-1".to_owned(),
            checked: true,
        }));
        assert!(drained.contains(&PluginUiEvent::SelectChanged {
            module_key: "minimap::radar".to_owned(),
            node_id: "sel-1".to_owned(),
            selected: 1,
        }));
        assert!(drained.contains(&PluginUiEvent::SliderChanged {
            module_key: "minimap::radar".to_owned(),
            node_id: "sld-1".to_owned(),
            value: 4.0,
        }));

        // Moving the pointer during pause must not resume a held drag.
        let world = app.world_mut();
        crate::input_bindings::test_ui_pointer_clear(world);
        world.resource_mut::<PauseMenuState>().toggle_controls();
        app.update();
        let world = app.world_mut();
        world.resource_mut::<PluginUiEvents>().drain();
        world
            .get_mut::<RelativeCursorPosition>(sld_track)
            .unwrap()
            .normalized = Some(Vec2::ZERO);
        world.resource_mut::<PauseMenuState>().toggle_controls();
        app.update();
        let world = app.world_mut();
        let events = world.resource_mut::<PluginUiEvents>().drain();
        assert!(events.is_empty(), "drag restarted after pause: {events:?}");
        assert_eq!(world.resource::<PluginKeyboardFocus>().holder, None);
    }

    #[test]
    fn select_stepper_steps_through_4_options_updates_labels_and_disables_in_place() {
        let mut app = test_app();
        let make_spec =
            |sel4: u32, sel3: u32, labels3: [&str; 3], enabled: bool| PluginUiPanelSpec {
                module_key: "mod::sel".to_owned(),
                plugin_alias: "sel".to_owned(),
                title: "Selectors".to_owned(),
                anchor: PluginPanelAnchor::LeftStack,
                max_size: Vec2::new(300.0, 300.0),
                collapsible: true,
                expanded: true,
                visible: true,
                root: PluginUiNode {
                    id: "root".to_owned(),
                    visible: true,
                    widget: PluginUiWidget::Column {
                        layout: PluginLayoutBox::default(),
                        children: vec![
                            PluginUiNode {
                                id: "sel4".to_owned(),
                                visible: true,
                                widget: PluginUiWidget::Select {
                                    label: "Mode".to_owned(),
                                    options: vec![
                                        "One".to_owned(),
                                        "Two".to_owned(),
                                        "Three".to_owned(),
                                        "Four".to_owned(),
                                    ],
                                    selected: sel4,
                                    enabled,
                                },
                            },
                            PluginUiNode {
                                id: "sel3".to_owned(),
                                visible: true,
                                widget: PluginUiWidget::Select {
                                    label: "Preset".to_owned(),
                                    options: labels3.iter().map(|s| (*s).to_owned()).collect(),
                                    selected: sel3,
                                    enabled,
                                },
                            },
                        ],
                    },
                },
            };

        app.world_mut()
            .resource_mut::<PluginUiSurfaces>()
            .upsert_panel(make_spec(0, 0, ["A", "B", "C"], true));
        app.update();

        let (prev_btn, next_btn, sel4_val, sel3_btns, sel3_labels) = {
            let record = &app.world().resource::<PluginUiRuntimeState>().panels["mod::sel"];
            let NodePartEntities::Select {
                ref option_buttons,
                value_text,
                ..
            } = record.nodes["sel4"].parts
            else {
                unreachable!()
            };
            let NodePartEntities::Select {
                option_buttons: ref b3,
                option_labels: ref l3,
                ..
            } = record.nodes["sel3"].parts
            else {
                unreachable!()
            };
            (
                option_buttons[0],
                option_buttons[1],
                value_text.unwrap(),
                b3.clone(),
                l3.clone(),
            )
        };

        // Step 0 -> 1 -> 2 -> 3 using `next_btn` across in-place patches!
        for expected_next in [1u32, 2, 3, 0] {
            *app.world_mut().get_mut::<Interaction>(next_btn).unwrap() = Interaction::Pressed;
            app.update();
            let drained = app.world_mut().resource_mut::<PluginUiEvents>().drain();
            assert!(
                drained.contains(&PluginUiEvent::SelectChanged {
                    module_key: "mod::sel".to_owned(),
                    node_id: "sel4".to_owned(),
                    selected: expected_next,
                }),
                "expected SelectChanged({expected_next}), got {drained:?}"
            );
            *app.world_mut().get_mut::<Interaction>(next_btn).unwrap() = Interaction::None;
            app.world_mut()
                .resource_mut::<PluginUiSurfaces>()
                .upsert_panel(make_spec(expected_next, 0, ["A", "B", "C"], true));
            app.update();
            // Confirm `prev_btn` also tracked the updated index in place.
            let expected_prev = if expected_next == 0 {
                3
            } else {
                expected_next - 1
            };
            assert_eq!(
                app.world()
                    .get::<PluginSelectControl>(prev_btn)
                    .unwrap()
                    .option_index,
                expected_prev
            );
        }
        assert_eq!(app.world().get::<Text>(sel4_val).unwrap().0, "One");

        // Update <=3 option labels AND disable both Select controls in place.
        app.world_mut()
            .resource_mut::<PluginUiSurfaces>()
            .upsert_panel(make_spec(2, 1, ["Alpha", "Beta", "Gamma"], false));
        app.update();
        assert_eq!(app.world().get::<Text>(sel3_labels[0]).unwrap().0, "Alpha");
        assert_eq!(app.world().get::<Text>(sel3_labels[1]).unwrap().0, "Beta");
        assert_eq!(app.world().get::<Text>(sel3_labels[2]).unwrap().0, "Gamma");
        assert!(app.world().get::<HudKey>(next_btn).unwrap().disabled);
        assert!(app.world().get::<HudKey>(prev_btn).unwrap().disabled);
        assert!(app.world().get::<HudKey>(sel3_btns[1]).unwrap().disabled);
        assert!(
            !app.world()
                .get::<PluginSelectControl>(next_btn)
                .unwrap()
                .enabled
        );
        assert!(
            !app.world()
                .get::<PluginSelectControl>(sel3_btns[1])
                .unwrap()
                .enabled
        );

        // Pressing disabled select buttons emits zero events.
        app.world_mut().resource_mut::<PluginUiEvents>().drain();
        *app.world_mut().get_mut::<Interaction>(next_btn).unwrap() = Interaction::Pressed;
        *app.world_mut()
            .get_mut::<Interaction>(sel3_btns[1])
            .unwrap() = Interaction::Pressed;
        app.update();
        let drained = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert!(
            !drained
                .iter()
                .any(|ev| matches!(ev, PluginUiEvent::SelectChanged { .. })),
            "disabled selects must not emit SelectChanged: {drained:?}"
        );
    }

    #[test]
    fn focus_and_text_entry_clean_up_on_remove_hide_collapse_outside_click_and_external_blur() {
        let mut app = test_app();
        let images = Assets::<Image>::default();
        let mut spec_a = all_14_widgets_spec(images.reserve_handle());
        spec_a.module_key = "mod::a".to_owned();
        let mut spec_b = all_14_widgets_spec(images.reserve_handle());
        spec_b.module_key = "mod::b".to_owned();
        spec_b.anchor = PluginPanelAnchor::LeftStack;

        {
            let mut surfaces = app.world_mut().resource_mut::<PluginUiSurfaces>();
            surfaces.upsert_panel(spec_a.clone());
            surfaces.upsert_panel(spec_b.clone());
        }
        app.update();

        let (btn_a, inp_a, btn_b) = {
            let runtime = app.world().resource::<PluginUiRuntimeState>();
            let NodePartEntities::Button { button: ba, .. } =
                runtime.panels["mod::a"].nodes["btn-1"].parts
            else {
                unreachable!()
            };
            let NodePartEntities::TextInput { button: ia, .. } =
                runtime.panels["mod::a"].nodes["inp-1"].parts
            else {
                unreachable!()
            };
            let NodePartEntities::Button { button: bb, .. } =
                runtime.panels["mod::b"].nodes["btn-1"].parts
            else {
                unreachable!()
            };
            (ba, ia, bb)
        };

        // 1. Clicking plain plugin buttons never steals keyboard movement focus.
        *app.world_mut().get_mut::<Interaction>(btn_a).unwrap() = Interaction::Pressed;
        app.update();
        let _ = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert_eq!(
            app.world().resource::<PluginKeyboardFocus>().holder,
            None,
            "Button click must not acquire PluginKeyboardFocus"
        );
        *app.world_mut().get_mut::<Interaction>(btn_a).unwrap() = Interaction::None;
        *app.world_mut().get_mut::<Interaction>(btn_b).unwrap() = Interaction::Pressed;
        app.update();
        let _ = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert_eq!(
            app.world().resource::<PluginKeyboardFocus>().holder,
            None,
            "Clicking another Button must still leave PluginKeyboardFocus clear"
        );

        // 2. Focus TextInput on mod::a, then click outside -> releases PluginKeyboardFocus & emits FocusChanged(None).
        *app.world_mut().get_mut::<Interaction>(btn_b).unwrap() = Interaction::None;
        *app.world_mut().get_mut::<Interaction>(inp_a).unwrap() = Interaction::Pressed;
        app.update();
        let _ = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert_eq!(
            app.world()
                .resource::<PluginKeyboardFocus>()
                .holder
                .as_deref(),
            Some("mod::a")
        );
        *app.world_mut().get_mut::<Interaction>(inp_a).unwrap() = Interaction::None;
        crate::input_bindings::test_ui_pointer_clear(app.world_mut());
        crate::input_bindings::test_ui_pointer_press_primary(app.world_mut());
        app.update();
        let outside_events = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert_eq!(app.world().resource::<PluginKeyboardFocus>().holder, None);
        assert!(outside_events.contains(&PluginUiEvent::FocusChanged {
            module_key: "mod::a".to_owned(),
            node_id: None,
        }));
        crate::input_bindings::test_ui_pointer_clear(app.world_mut());

        // 3. Focus TextInput on mod::a, then simulate external cancellation (e.g. text_entry.rs
        //    clearing ActivePluginTextInput.0 on outside click) -> FocusChanged(None) emits
        //    AND PluginKeyboardFocus is released so world shortcuts resume.
        *app.world_mut().get_mut::<Interaction>(inp_a).unwrap() = Interaction::Pressed;
        app.update();
        let _ = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        *app.world_mut().get_mut::<Interaction>(inp_a).unwrap() = Interaction::None;
        app.world_mut().resource_mut::<TextEntry>().cancel();
        app.world_mut().resource_mut::<ActivePluginTextInput>().0 = None;
        app.update();
        let blur_events = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert_eq!(
            app.world().resource::<PluginKeyboardFocus>().holder,
            None,
            "external text cancel must release PluginKeyboardFocus"
        );
        assert_eq!(
            blur_events
                .iter()
                .filter(|ev| **ev
                    == PluginUiEvent::FocusChanged {
                        module_key: "mod::a".to_owned(),
                        node_id: None,
                    })
                .count(),
            1,
            "external text cancel must emit FocusChanged(None) exactly once: {blur_events:?}"
        );

        // 3b. Enter submit on TextInput releases PluginKeyboardFocus immediately.
        *app.world_mut().get_mut::<Interaction>(inp_a).unwrap() = Interaction::Pressed;
        app.update();
        let _ = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        *app.world_mut().get_mut::<Interaction>(inp_a).unwrap() = Interaction::None;
        app.world_mut()
            .resource_mut::<TextEntry>()
            .submit_for_test();
        app.update();
        let submit_events = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert!(
            submit_events
                .iter()
                .any(|ev| matches!(ev, PluginUiEvent::TextInputSubmit { module_key, node_id, .. } if module_key == "mod::a" && node_id == "inp-1")),
            "Enter must emit TextInputSubmit: {submit_events:?}"
        );
        assert_eq!(
            app.world().resource::<PluginKeyboardFocus>().holder,
            None,
            "TextInput submit must release PluginKeyboardFocus"
        );
        assert_eq!(
            submit_events
                .iter()
                .filter(|ev| **ev
                    == PluginUiEvent::FocusChanged {
                        module_key: "mod::a".to_owned(),
                        node_id: None,
                    })
                .count(),
            1,
            "TextInput submit must emit FocusChanged(None) once: {submit_events:?}"
        );

        // 3c. Cross-module click from an active TextInput emits FocusChanged(mod::a, None) ONCE.
        *app.world_mut().get_mut::<Interaction>(inp_a).unwrap() = Interaction::Pressed;
        app.update();
        let _ = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        *app.world_mut().get_mut::<Interaction>(inp_a).unwrap() = Interaction::None;
        // Simulate handle_text_entry_keyboard cancelling on click-outside while btn_b is pressed.
        app.world_mut().resource_mut::<TextEntry>().cancel();
        app.world_mut().resource_mut::<ActivePluginTextInput>().0 = None;
        *app.world_mut().get_mut::<Interaction>(btn_b).unwrap() = Interaction::Pressed;
        app.update();
        let cross_events = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        *app.world_mut().get_mut::<Interaction>(btn_b).unwrap() = Interaction::None;
        assert_eq!(
            cross_events
                .iter()
                .filter(|ev| **ev
                    == PluginUiEvent::FocusChanged {
                        module_key: "mod::a".to_owned(),
                        node_id: None,
                    })
                .count(),
            1,
            "cross-module click from TextInput must not duplicate FocusChanged(None): {cross_events:?}"
        );
        assert_eq!(
            app.world().resource::<PluginKeyboardFocus>().holder,
            None,
            "clicking a Button in another module must release PluginKeyboardFocus without re-capturing it"
        );

        // 3d. In-place hiding (node or ancestor) or disabling an active TextInput blurs and cancels TextEntry.
        fn mutate_node(
            node: &mut PluginUiNode,
            target_id: &str,
            f: &mut impl FnMut(&mut PluginUiNode),
        ) -> bool {
            if node.id == target_id {
                f(node);
                return true;
            }
            match &mut node.widget {
                PluginUiWidget::Column { children, .. }
                | PluginUiWidget::Row { children, .. }
                | PluginUiWidget::Card { children, .. } => {
                    children.iter_mut().any(|c| mutate_node(c, target_id, f))
                }
                _ => false,
            }
        }
        for patch_mode in ["hide-ancestor", "hide-node", "disable-node"] {
            app.world_mut()
                .resource_mut::<PluginUiSurfaces>()
                .upsert_panel(spec_a.clone());
            app.update();
            let inp_entity = match app.world().resource::<PluginUiRuntimeState>().panels["mod::a"]
                .nodes["inp-1"]
                .parts
            {
                NodePartEntities::TextInput { button, .. } => button,
                _ => unreachable!(),
            };
            *app.world_mut().get_mut::<Interaction>(inp_entity).unwrap() = Interaction::Pressed;
            app.update();
            let _ = app.world_mut().resource_mut::<PluginUiEvents>().drain();
            *app.world_mut().get_mut::<Interaction>(inp_entity).unwrap() = Interaction::None;
            assert!(app.world().resource::<TextEntry>().is_active());

            let mut patched = spec_a.clone();
            match patch_mode {
                "hide-ancestor" => {
                    patched.root.visible = false;
                }
                "hide-node" => {
                    assert!(mutate_node(&mut patched.root, "inp-1", &mut |n| {
                        n.visible = false;
                    }));
                }
                _ => {
                    assert!(mutate_node(&mut patched.root, "inp-1", &mut |n| {
                        let PluginUiWidget::TextInput { enabled, .. } = &mut n.widget else {
                            unreachable!("inp-1 must be a TextInput");
                        };
                        *enabled = false;
                    }));
                }
            }
            app.world_mut()
                .resource_mut::<PluginUiSurfaces>()
                .upsert_panel(patched);
            app.update();
            let patch_evs = app.world_mut().resource_mut::<PluginUiEvents>().drain();
            assert_eq!(
                app.world().resource::<PluginKeyboardFocus>().holder,
                None,
                "{patch_mode} must clear PluginKeyboardFocus"
            );
            assert_eq!(
                app.world().resource::<ActivePluginTextInput>().0,
                None,
                "{patch_mode} must clear ActivePluginTextInput"
            );
            assert!(
                !app.world().resource::<TextEntry>().is_active(),
                "{patch_mode} must cancel TextEntry"
            );
            assert!(
                patch_evs.contains(&PluginUiEvent::FocusChanged {
                    module_key: "mod::a".to_owned(),
                    node_id: None,
                }),
                "{patch_mode} must emit FocusChanged(None): {patch_evs:?}"
            );
        }
        // Restore spec_a and verify Slider press clears existing focus without re-capturing it.
        app.world_mut()
            .resource_mut::<PluginUiSurfaces>()
            .upsert_panel(spec_a.clone());
        app.update();
        let _ = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        {
            let (inp_a_cur, sld_b) = {
                let runtime = app.world().resource::<PluginUiRuntimeState>();
                let NodePartEntities::TextInput { button: ia, .. } =
                    runtime.panels["mod::a"].nodes["inp-1"].parts
                else {
                    unreachable!()
                };
                let NodePartEntities::Slider { track: sb, .. } =
                    runtime.panels["mod::b"].nodes["sld-1"].parts
                else {
                    unreachable!()
                };
                (ia, sb)
            };
            *app.world_mut().get_mut::<Interaction>(inp_a_cur).unwrap() = Interaction::Pressed;
            app.update();
            let _ = app.world_mut().resource_mut::<PluginUiEvents>().drain();
            *app.world_mut().get_mut::<Interaction>(inp_a_cur).unwrap() = Interaction::None;
            *app.world_mut().get_mut::<Interaction>(sld_b).unwrap() = Interaction::Pressed;
            crate::input_bindings::test_ui_pointer_clear(app.world_mut());
            crate::input_bindings::test_ui_pointer_press_primary(app.world_mut());
            app.update();
            let slider_focus_evs = app.world_mut().resource_mut::<PluginUiEvents>().drain();
            *app.world_mut().get_mut::<Interaction>(sld_b).unwrap() = Interaction::None;
            crate::input_bindings::test_ui_pointer_clear(app.world_mut());
            assert_eq!(
                app.world().resource::<PluginKeyboardFocus>().holder,
                None,
                "Slider press must release PluginKeyboardFocus and not steal movement"
            );
            assert!(slider_focus_evs.contains(&PluginUiEvent::FocusChanged {
                module_key: "mod::a".to_owned(),
                node_id: None,
            }));
        }

        // 4. Hiding, collapsing, and removing a panel all clear keyboard + text focus.
        for mode in ["hide", "collapse", "remove"] {
            if mode != "hide" {
                let mut restored = spec_a.clone();
                restored.visible = true;
                let mut surfaces = app.world_mut().resource_mut::<PluginUiSurfaces>();
                surfaces.upsert_panel(restored);
                surfaces.set_user_collapsed("mod::a", false);
                app.update();
            }
            app.world_mut().resource_mut::<PluginKeyboardFocus>().holder =
                Some("mod::a".to_owned());
            app.world_mut()
                .resource_mut::<TextEntry>()
                .begin(TextEntryTarget::PluginSurface, "typed");
            app.world_mut().resource_mut::<ActivePluginTextInput>().0 =
                Some(("mod::a".to_owned(), "inp-1".to_owned()));
            app.world_mut().resource_mut::<PluginUiEvents>().drain();

            match mode {
                "hide" => {
                    let mut hidden = spec_a.clone();
                    hidden.visible = false;
                    app.world_mut()
                        .resource_mut::<PluginUiSurfaces>()
                        .upsert_panel(hidden);
                }
                "collapse" => {
                    app.world_mut()
                        .resource_mut::<PluginUiSurfaces>()
                        .set_user_collapsed("mod::a", true);
                }
                _ => {
                    app.world_mut()
                        .resource_mut::<PluginUiSurfaces>()
                        .remove_panel("mod::a");
                }
            }
            app.update();
            let evs = app.world_mut().resource_mut::<PluginUiEvents>().drain();
            assert_eq!(
                app.world().resource::<PluginKeyboardFocus>().holder,
                None,
                "{mode} must clear PluginKeyboardFocus"
            );
            assert_eq!(
                app.world().resource::<ActivePluginTextInput>().0,
                None,
                "{mode} must clear ActivePluginTextInput"
            );
            assert!(
                !app.world().resource::<TextEntry>().is_active(),
                "{mode} must cancel TextEntry"
            );
            assert!(
                evs.contains(&PluginUiEvent::FocusChanged {
                    module_key: "mod::a".to_owned(),
                    node_id: None,
                }),
                "{mode} must emit FocusChanged(None): {evs:?}"
            );
        }
    }

    #[test]
    fn pixel_canvas_ignores_occluded_cursor_hud_visibility_suspends_and_preupdate_captures_child_buttons(
    ) {
        let mut app = test_app();
        app.add_systems(PreUpdate, crate::update_ui_input_capture);
        let images = Assets::<Image>::default();
        app.world_mut()
            .resource_mut::<PluginUiSurfaces>()
            .upsert_panel(all_14_widgets_spec(images.reserve_handle()));
        app.update();

        let (canvas_ent, btn_ent) = {
            let record = &app.world().resource::<PluginUiRuntimeState>().panels["minimap::radar"];
            let NodePartEntities::Button { button, .. } = record.nodes["btn-1"].parts else {
                unreachable!()
            };
            (record.nodes["canvas-1"].root, button)
        };

        // 1. Occluded canvas: Interaction::None even while RelativeCursorPosition reports cursor_over.
        {
            let world = app.world_mut();
            *world.get_mut::<Interaction>(canvas_ent).unwrap() = Interaction::None;
            *world.get_mut::<RelativeCursorPosition>(canvas_ent).unwrap() =
                RelativeCursorPosition {
                    cursor_over: true,
                    normalized: Some(Vec2::new(0.0, 0.0)),
                };
            crate::input_bindings::test_ui_pointer_clear(world);
            crate::input_bindings::test_ui_pointer_press_primary(world);
            world.write_message(MouseWheel {
                unit: MouseScrollUnit::Line,
                x: 0.0,
                y: 2.0,
                window: Entity::PLACEHOLDER,
            });
        }
        app.update();
        let occluded = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert!(
            occluded.is_empty(),
            "occluded canvas must not emit pointer or scroll events: {occluded:?}"
        );
        crate::input_bindings::test_ui_pointer_clear(app.world_mut());

        // 2. Hovering a child Button (not PluginPanelRoot) sets pointer_over_plugin_surface in PreUpdate.
        *app.world_mut().get_mut::<Interaction>(btn_ent).unwrap() = Interaction::Hovered;
        app.world_mut().run_schedule(PreUpdate);
        assert!(
            app.world()
                .resource::<UiInputCapture>()
                .pointer_over_plugin_surface,
            "PreUpdate must detect hovered child plugin buttons before Update runs"
        );

        // 3. HudVisibility { hidden: true } suspends plugin layer, clears focus, and clears capture.
        app.world_mut().resource_mut::<PluginKeyboardFocus>().holder =
            Some("minimap::radar".to_owned());
        app.world_mut().resource_mut::<HudVisibility>().hidden = true;
        app.update();
        assert_eq!(display_of::<PluginHudLayer>(app.world_mut()), Display::None);
        assert_eq!(
            display_of::<PluginRightColumnHost>(app.world_mut()),
            Display::None
        );
        assert_eq!(app.world().resource::<PluginKeyboardFocus>().holder, None);
        assert!(
            !app.world()
                .resource::<UiInputCapture>()
                .pointer_over_plugin_surface
        );
    }

    #[test]
    fn in_place_patching_updates_canvas_layout_theme_live_caret_and_extreme_slider_bounds() {
        // Extreme slider spans must never yield Inf or NaN.
        assert_eq!(normalized_slider_bounds(-f32::MAX, f32::MAX), (0.0, 1.0));
        let snapped = snap_slider_value(0.5, -f32::MAX, f32::MAX, 1e-30);
        assert!(snapped.is_finite());
        assert!((0.0..=1.0).contains(&snapped));
        assert_eq!(snap_slider_value(f32::NAN, 2.0, 8.0, 1.0), 2.0);
        assert_eq!(slider_fraction(0.0, -f32::MAX, f32::MAX), 0.0);

        let mut app = test_app();
        let images = Assets::<Image>::default();
        let mut spec = all_14_widgets_spec(images.reserve_handle());
        // Request a canvas wider than RightColumn's 320 px inner width (340 - 20 padding).
        fn visit_nodes(node: &mut PluginUiNode, f: &mut impl FnMut(&mut PluginUiNode)) {
            f(node);
            match &mut node.widget {
                PluginUiWidget::Column { children, .. }
                | PluginUiWidget::Row { children, .. }
                | PluginUiWidget::Card { children, .. } => {
                    for child in children {
                        visit_nodes(child, f);
                    }
                }
                _ => {}
            }
        }
        visit_nodes(&mut spec.root, &mut |node| {
            if let PluginUiWidget::PixelCanvas { width, .. } = &mut node.widget {
                *width = 400.0;
            }
        });
        app.world_mut()
            .resource_mut::<PluginUiSurfaces>()
            .upsert_panel(spec.clone());
        app.update();

        let (root_ent, canvas_ent, inp_btn, inp_text, div_ent) = {
            let record = &app.world().resource::<PluginUiRuntimeState>().panels["minimap::radar"];
            let NodePartEntities::TextInput { button, text } = record.nodes["inp-1"].parts else {
                unreachable!()
            };
            (
                record.nodes["root"].root,
                record.nodes["canvas-1"].root,
                button,
                text,
                record.nodes["div-1"].root,
            )
        };
        assert_eq!(
            app.world().get::<Node>(canvas_ent).unwrap().width,
            Val::Px(READOUT_WIDTH - 20.0)
        );

        // Live typing renders `<draft>` into the TextInput node (caret renders
        // in the viewport bar) and restores on cancel.
        *app.world_mut().get_mut::<Interaction>(inp_btn).unwrap() = Interaction::Pressed;
        app.update();
        app.world_mut().resource_mut::<TextEntry>().paste("x");
        *app.world_mut().get_mut::<Interaction>(inp_btn).unwrap() = Interaction::None;
        app.update();
        assert_eq!(app.world().get::<Text>(inp_text).unwrap().0, "x");

        // Patch layout gap, canvas surface_id/interactive, BiDi-only TextInput value, and theme.
        app.world_mut().resource_mut::<TextEntry>().cancel();
        if let PluginUiWidget::Column { layout, .. } = &mut spec.root.widget {
            layout.gap_px = 14.0;
            layout.padding_px = 8.0;
            layout.wrap = true;
        }
        visit_nodes(&mut spec.root, &mut |node| match &mut node.widget {
            PluginUiWidget::PixelCanvas {
                surface_id,
                interactive,
                ..
            } => {
                *surface_id = 42;
                *interactive = false;
            }
            PluginUiWidget::TextInput { value, .. } => {
                *value = "\u{202E}\n".to_owned();
            }
            _ => {}
        });
        let mut custom_theme = Theme::default();
        custom_theme.border.subtle = Rgba::new(0.25, 0.55, 0.85, 1.0);
        let expected_divider_bg = ui_color(custom_theme.border.subtle);
        app.world_mut().resource_mut::<HudTheme>().0 = custom_theme.clone();
        app.world_mut()
            .resource_mut::<PluginUiSurfaces>()
            .upsert_panel(spec);
        app.update();

        let root_node = app.world().get::<Node>(root_ent).unwrap();
        assert_eq!(root_node.row_gap, Val::Px(14.0));
        assert_eq!(root_node.padding, UiRect::all(Val::Px(8.0)));
        assert_eq!(root_node.flex_wrap, FlexWrap::Wrap);

        let canvas_ctrl = app.world().get::<PluginPixelCanvas>(canvas_ent).unwrap();
        assert_eq!(canvas_ctrl.surface_id, 42);
        assert!(!canvas_ctrl.interactive);

        // BiDi-only value sanitizes to empty -> displays placeholder with Muted tone!
        assert_eq!(app.world().get::<Text>(inp_text).unwrap().0, "Filter...");
        let expected_muted = ui_color(resolve_tone_color(
            PluginUiTone::Muted,
            PluginUiSurfaceStyle::Sunken,
            &custom_theme,
        ));
        assert_eq!(
            app.world().get::<TextColor>(inp_text).unwrap().0,
            expected_muted
        );
        assert_eq!(
            app.world().get::<BackgroundColor>(div_ent).unwrap().0,
            expected_divider_bg
        );
    }

    #[test]
    fn interactive_canvas_uses_world_right_click_not_raw_secondary_press() {
        let mut app = test_app();
        let images = Assets::<Image>::default();
        let spec = all_14_widgets_spec(images.reserve_handle());
        let module_key = spec.module_key.clone();
        app.world_mut()
            .resource_mut::<PluginUiSurfaces>()
            .upsert_panel(spec);
        app.update();

        let canvas_ent = app.world().resource::<PluginUiRuntimeState>().panels[&module_key].nodes
            ["canvas-1"]
            .root;
        *app.world_mut().get_mut::<Interaction>(canvas_ent).unwrap() = Interaction::Hovered;
        app.world_mut()
            .entity_mut(canvas_ent)
            .insert(RelativeCursorPosition {
                cursor_over: true,
                normalized: Some(Vec2::ZERO),
            });

        // Raw secondary button press+release (as happens during a right-drag look)
        // must not emit secondary canvas clicks.
        {
            let mut mouse = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mouse.press(MouseButton::Right);
        }
        app.update();
        {
            let mut mouse = app.world_mut().resource_mut::<ButtonInput<MouseButton>>();
            mouse.clear_just_pressed(MouseButton::Right);
            mouse.release(MouseButton::Right);
        }
        app.update();
        let events = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert!(
            !events.iter().any(|ev| matches!(
                ev,
                PluginUiEvent::CanvasPointerDown {
                    button: PluginPointerButton::Secondary,
                    ..
                } | PluginUiEvent::CanvasPointerUp {
                    button: PluginPointerButton::Secondary,
                    ..
                }
            )),
            "raw right button press/release must not reach plugin canvas: {events:?}"
        );

        // Classified `WorldRightClick` delivers a paired secondary click.
        app.world_mut().write_message(crate::WorldRightClick);
        app.update();
        let events = app.world_mut().resource_mut::<PluginUiEvents>().drain();
        assert!(
            events.iter().any(|ev| matches!(
                ev,
                PluginUiEvent::CanvasPointerDown {
                    button: PluginPointerButton::Secondary,
                    ..
                }
            )) && events.iter().any(|ev| matches!(
                ev,
                PluginUiEvent::CanvasPointerUp {
                    button: PluginPointerButton::Secondary,
                    paired_click: true,
                    ..
                }
            )),
            "WorldRightClick must deliver paired secondary click to hovered canvas: {events:?}"
        );
    }
}
