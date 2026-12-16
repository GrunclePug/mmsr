//! Compact themed controls: keys, segmented controls, toggles and status
//! lamps, drawn by one shader.
//!
//! Each control keeps its lasting state (`selected`, `on`, `lit`) in its
//! own component, along with `disabled`, and reads hover and press from
//! [`HudInteraction`], which Bevy's [`Interaction`] drives. Segments select
//! themselves and toggles flip when Bevy reports a press on them, the same
//! frame-start [`Interaction::Pressed`] edge the viewer's own buttons act on.

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::shader::ShaderRef;
use bevy::ui_render::prelude::{MaterialNode, UiMaterial};
use spatial_theme::{Gradient, Rgba, Theme};

use super::cap_button::HudAccent;
use super::chassis::{css_shadow, drop_shadow};
use super::color::{srgb, srgb_lightened, srgb_scaled, srgb_with_alpha, ui_color};
use super::fonts::{HudFonts, TextRole};
use super::interaction::HudInteraction;
use super::material::{HudMaterialOwner, HudMaterialSpec, NodeMetrics};
use super::shape::CornerShape;
use super::theme::HudTheme;

/// Gap between a toggle's knob and its track edge, in logical pixels.
const KNOB_INSET_PX: f32 = 3.0;
/// Opacity of a disabled control.
const DISABLED_OPACITY: f32 = 0.55;

/// How a key sits on its surface.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum KeyStyle {
    /// Printed on the surface; a faint wash on hover. Segments use it.
    #[default]
    Flat,
    /// A raised neutral keycap.
    Raised,
}

/// A rectangular key with a pill outline. Put its label in a child text
/// node marked [`HudKeyLabel`], which takes the key's ink and font.
#[derive(Component, Debug, Clone, Copy, PartialEq, Default)]
#[require(Node, HudInteraction)]
pub struct HudKey {
    /// Flat or raised.
    pub style: KeyStyle,
    /// Accent the key takes when selected.
    pub accent: HudAccent,
    /// Lasting selection: the key glows in its accent's oxide.
    pub selected: bool,
    /// Switched off: dimmed, and hover and press do not show.
    pub disabled: bool,
}

impl HudKey {
    /// An unselected flat key.
    pub const fn flat() -> Self {
        Self {
            style: KeyStyle::Flat,
            accent: HudAccent::Hardware,
            selected: false,
            disabled: false,
        }
    }

    /// An unselected raised key.
    pub const fn raised() -> Self {
        Self {
            style: KeyStyle::Raised,
            accent: HudAccent::Hardware,
            selected: false,
            disabled: false,
        }
    }

    /// The same key in `accent`.
    pub const fn with_accent(mut self, accent: HudAccent) -> Self {
        self.accent = accent;
        self
    }

    /// The same key, selected or not.
    pub const fn with_selected(mut self, selected: bool) -> Self {
        self.selected = selected;
        self
    }

    /// The same key, disabled or not.
    pub const fn with_disabled(mut self, disabled: bool) -> Self {
        self.disabled = disabled;
        self
    }

    /// Ink for the key's label in `state`.
    pub fn ink(&self, theme: &Theme, state: HudInteraction) -> Rgba {
        if self.disabled {
            theme.ink.disabled
        } else if self.selected || self.style == KeyStyle::Raised || state.engaged() {
            theme.ink.primary
        } else {
            theme.ink.secondary
        }
    }
}

/// A text node whose ink and font follow the [`HudKey`] it is a child of.
#[derive(Component, Debug, Clone, Copy, Default)]
#[require(Text)]
pub struct HudKeyLabel;

/// A small lamp inside a key, before its label, lit while the key is
/// selected: vermilion for hardware keys, gold for search keys.
#[derive(Component, Debug, Clone, Copy, Default)]
#[require(StatusLamp)]
pub struct HudKeyPip;

/// A recessed pill holding [`HudKey`] children marked [`HudSegment`]; the
/// segment whose index is `selected` shows as selected. A press on a segment
/// selects it.
#[derive(Component, Debug, Clone, Copy, PartialEq, Default)]
#[require(Node)]
pub struct HudSegmented {
    /// Index of the selected segment.
    pub selected: usize,
    /// Accent of the selected segment.
    pub accent: HudAccent,
    /// Switched off: every segment dims and presses select nothing.
    pub disabled: bool,
}

/// A segment of the [`HudSegmented`] parent, by index.
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq)]
#[require(HudKey)]
pub struct HudSegment(pub usize);

/// An on/off switch: a knob in a recessed track. Size the node about
/// 38 × 20 logical pixels. A press flips `on`.
#[derive(Component, Debug, Clone, Copy, PartialEq, Default)]
#[require(Node, HudInteraction)]
pub struct HudToggle {
    /// Switched on.
    pub on: bool,
    /// Accent of the lit track and knob.
    pub accent: HudAccent,
    /// Switched off: dimmed, unlit, and presses do not flip it.
    pub disabled: bool,
}

/// Color of a [`StatusLamp`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LampTone {
    /// Hardware vermilion.
    #[default]
    Hardware,
    /// Search amber.
    Search,
    /// Selection gold.
    Highlight,
    /// Live activity.
    Live,
    /// Information.
    Info,
    /// Success.
    Ok,
    /// Warning.
    Warning,
    /// Error.
    Error,
}

impl LampTone {
    /// Lit and unlit colors under `theme`.
    pub fn colors(self, theme: &Theme) -> (Rgba, Rgba) {
        let status = &theme.status;
        let dim = |color: Rgba| {
            let [r, g, b, _] = color.0;
            Rgba::new(r * 0.18, g * 0.18, b * 0.18, 1.0)
        };
        match self {
            Self::Hardware => (theme.hardware.domain.accent, theme.hardware.domain.led_off),
            Self::Search => (theme.search.domain.accent, theme.search.domain.led_off),
            Self::Highlight => (theme.search.highlight, theme.search.domain.led_off),
            Self::Live => (status.live, theme.hardware.domain.led_off),
            Self::Info => (status.info, dim(status.info)),
            Self::Ok => (status.ok, dim(status.ok)),
            Self::Warning => (status.warning, dim(status.warning)),
            Self::Error => (status.error, dim(status.error)),
        }
    }
}

/// A small round indicator lamp with a glow when lit. Size the node to the
/// lamp, about 5 logical pixels; the glow is a shadow outside it.
#[derive(Component, Debug, Clone, Copy, PartialEq, Default)]
#[require(Node)]
pub struct StatusLamp {
    /// Color.
    pub tone: LampTone,
    /// Lit.
    pub lit: bool,
}

/// Optional animation mode attached to a [`StatusLamp`] entity.
///
/// Reads `theme.motion.live_pulse` and `theme.motion.pending_blink`. A
/// zero-duration transition (as in reduced-motion presets) renders as
/// [`Self::Static`].
#[derive(Component, Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LampAnimation {
    /// Steady lit or unlit lamp.
    #[default]
    Static,
    /// Smooth pulse driven by `theme.motion.live_pulse`.
    LivePulse,
    /// Two-step blink driven by `theme.motion.pending_blink`.
    PendingBlink,
}

/// Instantaneous opacity / glow intensity factor in `0.0..=1.0` for a lit
/// [`StatusLamp`] under `animation` at `elapsed_secs`.
///
/// Returns `1.0` for [`LampAnimation::Static`] or whenever the corresponding
/// motion transition has a zero duration (reduced-motion presets).
pub fn lamp_animation_factor(animation: LampAnimation, theme: &Theme, elapsed_secs: f32) -> f32 {
    match animation {
        LampAnimation::Static => 1.0,
        LampAnimation::LivePulse => {
            let period = theme.motion.live_pulse.duration.as_secs_f32();
            if period <= 0.0 {
                return 1.0;
            }
            let phase = elapsed_secs.rem_euclid(period) / period;
            let wave = 0.5 * (1.0 + (phase * std::f32::consts::TAU).cos());
            0.42 + 0.58 * wave
        }
        LampAnimation::PendingBlink => {
            let period = theme.motion.pending_blink.duration.as_secs_f32();
            if period <= 0.0 {
                return 1.0;
            }
            let phase = elapsed_secs.rem_euclid(period) / period;
            if phase < 0.5 {
                1.0
            } else {
                0.28
            }
        }
    }
}

fn lamp_glow(lamp: &StatusLamp, theme: &Theme, factor: f32) -> BoxShadow {
    let (lit, _) = lamp.tone.colors(theme);
    BoxShadow(if lamp.lit {
        vec![glow(lit, factor, 5.0), glow(lit, 0.55 * factor, 12.0)]
    } else {
        Vec::new()
    })
}

/// Shader parameters for [`ControlMaterial`]. Colors are sRGB with straight
/// alpha; lengths are logical pixels.
#[derive(ShaderType, Debug, Clone, Default, PartialEq)]
pub struct ControlUniform {
    /// Upper body gradient stop.
    pub fill_top: Vec4,
    /// Lower body gradient stop.
    pub fill_bottom: Vec4,
    /// Inner line along the upper edge.
    pub top_line: Vec4,
    /// Inner line along the lower edge.
    pub bottom_line: Vec4,
    /// Knob stops: center, middle and edge for a radial knob; top, unused
    /// and bottom for a linear one.
    pub knob_stops: [Vec4; 3],
    /// Knob's upper inner highlight.
    pub knob_line: Vec4,
    /// Grain tint.
    pub grain_tint: Vec4,
    /// Corner radius, press offset, inner shadow blur and opacity.
    pub body: Vec4,
    /// Knob center x (negative: no knob), radius, radial (1) or linear (0),
    /// and one reserved channel.
    pub knob: Vec4,
    /// Grain strength, overall opacity, inner shadow offset, scale factor.
    pub params: Vec4,
}

/// UI material for keys, segmented tracks, toggles and lamps.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct ControlMaterial {
    /// Shader parameters.
    #[uniform(0)]
    pub uniform: ControlUniform,
}

impl UiMaterial for ControlMaterial {
    fn fragment_shader() -> ShaderRef {
        "embedded://spatial_viewer_ui/hud_style/shaders/control.wgsl".into()
    }
}

/// A body with a vertical gradient and nothing else, at full opacity.
fn body(fill: Gradient, theme: &Theme, node: NodeMetrics, radius: f32) -> ControlUniform {
    ControlUniform {
        fill_top: srgb(fill.top),
        fill_bottom: srgb(fill.bottom),
        grain_tint: srgb(theme.ink.primary),
        body: Vec4::new(radius, 0.0, 0.0, 0.0),
        knob: Vec4::new(-1.0, 0.0, 0.0, 0.0),
        params: Vec4::new(0.0, 1.0, 0.0, node.scale),
        ..default()
    }
}

/// A recessed well: the sunken gradient under an inner shadow.
fn well(theme: &Theme, node: NodeMetrics, shadow: f32, blur: f32) -> ControlUniform {
    let mut well = body(theme.surface.sunken, theme, node, node.size.y * 0.5);
    well.body.z = blur;
    well.body.w = shadow;
    well.params.z = 2.0;
    well.bottom_line = srgb_with_alpha(theme.border.specular, 0.375);
    well
}

/// A gradient scaled toward white (above 1) or black (below 1).
fn scaled(fill: Gradient, factor: f32) -> Gradient {
    let scale = |color: Rgba| {
        let [r, g, b, a] = color.0;
        Rgba::new(
            (r * factor).min(1.0),
            (g * factor).min(1.0),
            (b * factor).min(1.0),
            a,
        )
    };
    Gradient::new(scale(fill.top), scale(fill.bottom))
}

fn black(alpha: f32) -> Vec4 {
    Vec4::new(0.0, 0.0, 0.0, alpha)
}

/// Map a key and its state onto shader parameters.
pub fn key_uniform(
    key: &HudKey,
    theme: &Theme,
    node: NodeMetrics,
    state: HudInteraction,
) -> ControlUniform {
    let lift = if state.engaged() && !key.disabled {
        1.12
    } else {
        1.0
    };
    let radius = key_shape(theme).fit(node.size).radii[0];
    let mut key_body = if key.selected {
        let mut selected = body(
            scaled(key.accent.domain(theme).cap, lift),
            theme,
            node,
            radius,
        );
        selected.top_line = srgb_with_alpha(key.accent.rim(theme), 0.55);
        selected.bottom_line = black(0.45);
        selected
    } else if key.style == KeyStyle::Raised {
        let mut raised = body(scaled(theme.surface.raised, lift), theme, node, radius);
        let specular = theme.border.specular;
        raised.top_line = srgb_with_alpha(specular, 1.33);
        raised.bottom_line = black(0.5);
        raised
    } else {
        let wash = if state.engaged() && !key.disabled {
            theme.border.specular.with_alpha(0.045)
        } else {
            Rgba::new(0.0, 0.0, 0.0, 0.0)
        };
        body(Gradient::solid(wash), theme, node, radius)
    };
    if key.selected || key.style == KeyStyle::Raised {
        key_body.params.x = theme.surface.grain_strength;
    }
    if state.pressed && !key.disabled {
        key_body.body.y = 1.0;
    }
    if key.disabled {
        key_body.params.y = DISABLED_OPACITY;
    }
    key_body
}

/// Shadows under a key: a drop shadow when raised or selected, and the
/// accent's glow when selected.
pub fn key_shadow(key: &HudKey, theme: &Theme) -> BoxShadow {
    let mut shadows = Vec::new();
    if key.selected && !key.disabled {
        let accent = key.accent.domain(theme).accent;
        shadows.push(css_shadow(ui_color(accent.with_alpha(0.16)), 0.0, 16.0));
    }
    if key.selected || key.style == KeyStyle::Raised {
        shadows.push(drop_shadow(0.5, 2.0, 4.0));
    }
    BoxShadow(shadows)
}

/// Map a segmented control's track onto shader parameters.
pub fn segmented_uniform(theme: &Theme, node: NodeMetrics) -> ControlUniform {
    well(theme, node, 0.85, 5.0)
}

/// Map a toggle and its state onto shader parameters.
pub fn toggle_uniform(
    toggle: &HudToggle,
    theme: &Theme,
    node: NodeMetrics,
    state: HudInteraction,
) -> ControlUniform {
    let domain = toggle.accent.domain(theme);
    let knob_radius = (node.size.y * 0.5 - KNOB_INSET_PX).max(1.0);
    let travel = KNOB_INSET_PX + knob_radius;
    let mut track = well(theme, node, 0.85, 4.0);
    if toggle.on {
        let lit = Gradient::new(scaled(domain.cap, 0.63).bottom, domain.cap.bottom);
        track.fill_top = srgb(lit.top);
        track.fill_bottom = srgb(lit.bottom);
        track.body.w = 0.6;
        track.knob_stops = [
            srgb(toggle.accent.rim(theme)),
            srgb(domain.accent),
            srgb(domain.cap.top),
        ];
        track.knob_line = srgb_lightened(toggle.accent.rim(theme), 0.7, 0.5);
        track.knob = Vec4::new(node.size.x - travel, knob_radius, 1.0, 0.0);
    } else {
        let raised = theme.surface.raised;
        let top = srgb_scaled(raised.top, 1.52);
        track.knob_stops = [top, top, srgb_scaled(raised.bottom, 1.22)];
        let specular = theme.border.specular;
        track.knob_line = srgb_with_alpha(specular, 2.0);
        track.knob = Vec4::new(travel, knob_radius, 0.0, 0.0);
    }
    if state.engaged() && !toggle.disabled {
        for stop in &mut track.knob_stops {
            *stop = (stop.truncate() * 1.12).min(Vec3::ONE).extend(stop.w);
        }
    }
    if toggle.disabled {
        track.params.y = DISABLED_OPACITY;
    }
    track
}

/// A soft colored glow around a node, with CSS blur radius `blur`.
fn glow(color: Rgba, alpha: f32, blur: f32) -> ShadowStyle {
    css_shadow(ui_color(color.with_alpha(color.0[3] * alpha)), 0.0, blur)
}

/// Map a lamp onto shader parameters.
pub fn lamp_uniform(lamp: &StatusLamp, theme: &Theme, node: NodeMetrics) -> ControlUniform {
    let (lit, off) = lamp.tone.colors(theme);
    let radius = node.size.min_element() * 0.5;
    if lamp.lit {
        let mut on = body(Gradient::solid(lit), theme, node, radius);
        let core = srgb_lightened(lit, 0.55, 1.0);
        on.knob_stops = [core, srgb(lit), srgb(lit)];
        on.knob = Vec4::new(node.size.x * 0.5, radius, 1.0, 0.0);
        on
    } else {
        let mut unlit = body(Gradient::solid(off), theme, node, radius);
        unlit.body.z = 1.0;
        unlit.body.w = 0.8;
        unlit.params.z = 1.0;
        unlit
    }
}

impl HudMaterialSpec for HudKey {
    type Material = ControlMaterial;

    fn material(&self, theme: &Theme, node: NodeMetrics, state: HudInteraction) -> ControlMaterial {
        ControlMaterial {
            uniform: key_uniform(self, theme, node, state),
        }
    }

    fn box_shadow(&self, theme: &Theme, _: HudInteraction) -> Option<BoxShadow> {
        Some(key_shadow(self, theme))
    }

    fn border_radius(&self, theme: &Theme) -> Option<BorderRadius> {
        Some(key_shape(theme).border_radius())
    }
}

impl HudMaterialSpec for HudSegmented {
    type Material = ControlMaterial;

    fn material(&self, theme: &Theme, node: NodeMetrics, _: HudInteraction) -> ControlMaterial {
        ControlMaterial {
            uniform: segmented_uniform(theme, node),
        }
    }

    fn border_radius(&self, _theme: &Theme) -> Option<BorderRadius> {
        Some(BorderRadius::MAX)
    }
}

impl HudMaterialSpec for HudToggle {
    type Material = ControlMaterial;

    fn material(&self, theme: &Theme, node: NodeMetrics, state: HudInteraction) -> ControlMaterial {
        ControlMaterial {
            uniform: toggle_uniform(self, theme, node, state),
        }
    }

    fn box_shadow(&self, theme: &Theme, _: HudInteraction) -> Option<BoxShadow> {
        let lit = self.on && !self.disabled;
        let accent = self.accent.domain(theme).accent;
        Some(BoxShadow(if lit {
            vec![glow(accent, 0.32, 10.0)]
        } else {
            Vec::new()
        }))
    }

    fn border_radius(&self, _theme: &Theme) -> Option<BorderRadius> {
        Some(BorderRadius::MAX)
    }
}

impl HudMaterialSpec for StatusLamp {
    type Material = ControlMaterial;

    fn material(&self, theme: &Theme, node: NodeMetrics, _: HudInteraction) -> ControlMaterial {
        ControlMaterial {
            uniform: lamp_uniform(self, theme, node),
        }
    }

    fn box_shadow(&self, theme: &Theme, _: HudInteraction) -> Option<BoxShadow> {
        Some(lamp_glow(self, theme, 1.0))
    }

    fn border_radius(&self, _theme: &Theme) -> Option<BorderRadius> {
        Some(BorderRadius::MAX)
    }
}

fn key_shape(theme: &Theme) -> CornerShape {
    CornerShape::rounded(theme.shape.pill_radius_px.max(0.0))
}

/// Flip pressed toggles and select pressed segments, on the frame Bevy
/// reports the press, as the viewer's own buttons do. Disabled controls
/// ignore presses.
pub fn apply_control_presses(
    mut toggles: Query<(&Interaction, &mut HudToggle), Changed<Interaction>>,
    segments: Query<(&Interaction, &HudSegment, &ChildOf), Changed<Interaction>>,
    mut groups: Query<&mut HudSegmented>,
) {
    for (interaction, mut toggle) in &mut toggles {
        if *interaction == Interaction::Pressed && !toggle.disabled {
            toggle.on = !toggle.on;
        }
    }
    for (interaction, segment, parent) in &segments {
        if *interaction != Interaction::Pressed {
            continue;
        }
        if let Ok(mut group) = groups.get_mut(parent.parent()) {
            if !group.disabled && group.selected != segment.0 {
                group.selected = segment.0;
            }
        }
    }
}

/// Show each group's selection and disabled state on its segments.
pub fn sync_segments(
    groups: Query<&HudSegmented>,
    mut segments: Query<(&HudSegment, &ChildOf, &mut HudKey)>,
) {
    for (segment, parent, mut key) in &mut segments {
        let Ok(group) = groups.get(parent.parent()) else {
            continue;
        };
        let shown = HudKey {
            style: key.style,
            accent: group.accent,
            selected: segment.0 == group.selected,
            disabled: group.disabled,
        };
        key.set_if_neq(shown);
    }
}

/// Light each key pip while its key is selected.
pub fn sync_key_pips(
    keys: Query<&HudKey>,
    mut pips: Query<(&ChildOf, &mut StatusLamp), With<HudKeyPip>>,
) {
    for (parent, mut lamp) in &mut pips {
        let Ok(key) = keys.get(parent.parent()) else {
            continue;
        };
        let tone = match key.accent {
            HudAccent::Hardware => LampTone::Hardware,
            HudAccent::Search => LampTone::Highlight,
        };
        lamp.set_if_neq(StatusLamp {
            tone,
            lit: key.selected,
        });
    }
}

fn is_effectively_visible(
    entity: Entity,
    inherited: Option<&InheritedVisibility>,
    nodes: &Query<&Node>,
    parents: &Query<&ChildOf>,
) -> bool {
    if inherited.is_some_and(|vis| !vis.get()) {
        return false;
    }
    if nodes
        .get(entity)
        .is_ok_and(|node| node.display == Display::None)
    {
        return false;
    }
    for ancestor in parents.iter_ancestors(entity) {
        if nodes
            .get(ancestor)
            .is_ok_and(|node| node.display == Display::None)
        {
            return false;
        }
    }
    true
}

/// Modulates lit [`StatusLamp`] materials and glows that carry a
/// [`LampAnimation`] component, using `theme.motion.live_pulse` and
/// `theme.motion.pending_blink`. Zero-duration motion tokens stay static.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn animate_status_lamps(
    time: Option<Res<Time<Real>>>,
    theme: Res<HudTheme>,
    mut materials: Option<ResMut<Assets<ControlMaterial>>>,
    nodes: Query<&Node>,
    parents: Query<&ChildOf>,
    mut lamps: Query<(
        Entity,
        &StatusLamp,
        &LampAnimation,
        Option<&InheritedVisibility>,
        Option<&MaterialNode<ControlMaterial>>,
        Option<&mut HudMaterialOwner<StatusLamp>>,
        Option<&mut BoxShadow>,
    )>,
) {
    let elapsed = time.as_deref().map_or(0.0, Time::elapsed_secs);
    for (entity, lamp, animation, inherited, material_node, mut owner, mut shadow) in &mut lamps {
        if !is_effectively_visible(entity, inherited, &nodes, &parents) {
            continue;
        }
        let factor = if lamp.lit {
            lamp_animation_factor(*animation, &theme, elapsed)
        } else {
            1.0
        };
        if let Some(handle) = material_node {
            let current = materials
                .as_deref()
                .and_then(|assets| assets.get(handle.id()))
                .map(|mat| mat.uniform.params.y)
                .unwrap_or(1.0);
            if (current - factor).abs() > 1e-4 {
                if let Some(mat) = materials
                    .as_deref_mut()
                    .and_then(|assets| assets.get_mut(handle.id()))
                {
                    mat.uniform.params.y = factor;
                }
            }
        }
        if let Some(shadow) = shadow.as_deref_mut() {
            let next = lamp_glow(lamp, &theme, factor);
            if *shadow != next {
                *shadow = next.clone();
                if let Some(owner) = owner.as_deref_mut() {
                    owner.set_shadow(Some(next));
                }
            }
        }
    }
}

/// Give key labels their enclosing key's ink and the theme's control font.
#[allow(clippy::type_complexity, clippy::too_many_arguments)]
pub fn style_key_labels(
    theme: Res<HudTheme>,
    fonts: Res<HudFonts>,
    parents: Query<&ChildOf>,
    changed_parents: Query<(), Changed<ChildOf>>,
    mut removed_parents: RemovedComponents<ChildOf>,
    keys: Query<(Ref<HudKey>, Ref<HudInteraction>)>,
    changed_keys: Query<(), Or<(Changed<HudKey>, Changed<HudInteraction>)>>,
    added_labels: Query<(), Added<HudKeyLabel>>,
    mut initialized: Local<bool>,
    mut labels: Query<(Entity, Ref<HudKeyLabel>, &mut TextFont, &mut TextColor)>,
    mut icons: Query<(Entity, Ref<HudKeyLabel>, &mut ImageNode)>,
) {
    let parents_changed = !changed_parents.is_empty() || removed_parents.read().count() > 0;
    if *initialized
        && !theme.is_changed()
        && !fonts.is_changed()
        && changed_keys.is_empty()
        && added_labels.is_empty()
        && !parents_changed
    {
        return;
    }
    let first_run = !*initialized;
    *initialized = true;

    for (entity, label, mut font, mut color) in &mut labels {
        let Some((key, state)) = parents
            .iter_ancestors(entity)
            .find_map(|ancestor| keys.get(ancestor).ok())
        else {
            continue;
        };
        let stale = first_run
            || theme.is_changed()
            || fonts.is_changed()
            || label.is_added()
            || parents_changed
            || key.is_changed()
            || state.is_changed();
        if !stale {
            continue;
        }
        font.set_if_neq(fonts.text_font(&theme, TextRole::Control));
        color.set_if_neq(TextColor(ui_color(key.ink(&theme, *state))));
    }
    for (entity, label, mut image) in &mut icons {
        let Some((key, state)) = parents
            .iter_ancestors(entity)
            .find_map(|ancestor| keys.get(ancestor).ok())
        else {
            continue;
        };
        if first_run
            || theme.is_changed()
            || label.is_added()
            || parents_changed
            || key.is_changed()
            || state.is_changed()
        {
            let next = ui_color(key.ink(&theme, *state));
            if image.color != next {
                image.color = next;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_theme::{ThemeRegistry, CLASSIC_PRESET_ID};

    const KEY: NodeMetrics = NodeMetrics {
        size: Vec2::new(80.0, 26.0),
        scale: 2.0,
    };

    fn state(hovered: bool, pressed: bool) -> HudInteraction {
        HudInteraction { hovered, pressed }
    }

    #[test]
    fn keys_show_every_state() {
        let theme = Theme::default();
        let idle = key_uniform(&HudKey::flat(), &theme, KEY, default());
        assert_eq!(idle.fill_top.w, 0.0);
        let hover = key_uniform(&HudKey::flat(), &theme, KEY, state(true, false));
        assert!(hover.fill_top.w > 0.0);
        let press = key_uniform(&HudKey::flat(), &theme, KEY, state(true, true));
        assert_eq!(press.body.y, 1.0);
        let selected = HudKey::flat().with_selected(true);
        let on = key_uniform(&selected, &theme, KEY, default());
        assert_eq!(on.fill_top, srgb(theme.hardware.domain.cap.top));
        let search = selected.with_accent(HudAccent::Search);
        let copper = key_uniform(&search, &theme, KEY, default());
        assert_eq!(copper.fill_top, srgb(theme.search.domain.cap.top));
        let off = key_uniform(
            &selected.with_disabled(true),
            &theme,
            KEY,
            state(true, true),
        );
        assert_eq!(off.body.y, 0.0);
        assert_eq!(off.params.y, DISABLED_OPACITY);
        let raised = key_uniform(&HudKey::raised(), &theme, KEY, default());
        assert_eq!(raised.fill_top, srgb(theme.surface.raised.top));
        assert_eq!(raised.params.w, 2.0);
    }

    #[test]
    fn selection_is_independent_of_the_press() {
        let theme = Theme::default();
        let key = HudKey::flat().with_selected(true);
        let pressed = key_uniform(&key, &theme, KEY, state(true, true));
        // Still selected while pressed, and the press only sinks the face.
        assert_eq!(
            pressed.top_line,
            srgb_with_alpha(theme.hardware.highlight, 0.55)
        );
        assert_eq!(pressed.body.y, 1.0);
    }

    #[test]
    fn key_ink_and_shadows_follow_the_state() {
        let theme = Theme::default();
        let flat = HudKey::flat();
        assert_eq!(flat.ink(&theme, default()), theme.ink.secondary);
        assert_eq!(flat.ink(&theme, state(true, false)), theme.ink.primary);
        assert_eq!(
            flat.with_selected(true)
                .with_disabled(true)
                .ink(&theme, state(true, false)),
            theme.ink.disabled
        );
        assert!(key_shadow(&flat, &theme).is_empty());
        assert_eq!(key_shadow(&flat.with_selected(true), &theme).len(), 2);
        assert_eq!(key_shadow(&HudKey::raised(), &theme).len(), 1);
    }

    #[test]
    fn toggles_move_the_knob_and_light_the_track() {
        let theme = Theme::default();
        let node = NodeMetrics {
            size: Vec2::new(38.0, 20.0),
            scale: 1.0,
        };
        let off = toggle_uniform(&HudToggle::default(), &theme, node, default());
        assert_eq!(off.knob.x, 10.0);
        assert_eq!(off.knob.y, 7.0);
        assert_eq!(off.knob.z, 0.0);
        assert_eq!(off.fill_top, srgb(theme.surface.sunken.top));
        let lit = HudToggle {
            on: true,
            ..default()
        };
        let on = toggle_uniform(&lit, &theme, node, default());
        assert_eq!(on.knob.x, 28.0);
        assert_eq!(on.knob.z, 1.0);
        assert_eq!(on.fill_bottom, srgb(theme.hardware.domain.cap.bottom));
        let off = HudToggle {
            disabled: true,
            ..lit
        };
        let disabled = toggle_uniform(&off, &theme, node, default());
        assert_eq!(disabled.params.y, DISABLED_OPACITY);
    }

    #[test]
    fn lamps_glow_only_when_lit() {
        let theme = ThemeRegistry::get(CLASSIC_PRESET_ID).expect("classic preset");
        let node = NodeMetrics {
            size: Vec2::splat(6.0),
            scale: 1.0,
        };
        let mut lamp = StatusLamp {
            tone: LampTone::Ok,
            lit: false,
        };
        let off = lamp_uniform(&lamp, &theme, node);
        assert!(off.knob.x < 0.0);
        assert!(off.body.w > 0.0);
        assert!(lamp
            .box_shadow(&theme, default())
            .expect("owned")
            .is_empty());
        lamp.lit = true;
        let on = lamp_uniform(&lamp, &theme, node);
        assert_eq!(on.fill_top, srgb(theme.status.ok));
        assert_eq!(lamp.box_shadow(&theme, default()).expect("owned").len(), 2);
    }

    #[test]
    fn nested_key_labels_take_their_enclosing_keys_ink() {
        let mut app = App::new();
        app.add_plugins(MinimalPlugins)
            .init_resource::<HudTheme>()
            .init_resource::<HudFonts>()
            .add_systems(Update, style_key_labels);
        let mut label_entity = Entity::PLACEHOLDER;
        app.world_mut()
            .spawn(HudKey::flat().with_selected(true))
            .with_children(|key| {
                key.spawn(Node::default()).with_children(|wrapper| {
                    label_entity = wrapper.spawn((Text::new("nested"), HudKeyLabel)).id();
                });
            });
        app.update();
        let theme = app.world().resource::<HudTheme>();
        let color = app.world().get::<TextColor>(label_entity).expect("color");
        assert_eq!(color.0, ui_color(theme.ink.primary));
    }

    #[test]
    fn lamp_animation_pulses_blinks_and_honors_zero_duration_reduced_motion() {
        let theme = Theme::default();
        assert_eq!(
            lamp_animation_factor(LampAnimation::Static, &theme, 0.3),
            1.0
        );
        // LivePulse starts at 1.0, dips at half-period (0.8s), returns at full period (1.6s).
        let start = lamp_animation_factor(LampAnimation::LivePulse, &theme, 0.0);
        let mid = lamp_animation_factor(LampAnimation::LivePulse, &theme, 0.8);
        let end = lamp_animation_factor(LampAnimation::LivePulse, &theme, 1.6);
        assert!((start - 1.0).abs() < 1e-5);
        assert!(mid < 0.5 && mid > 0.3);
        assert!((end - 1.0).abs() < 1e-5);

        // PendingBlink is 1.0 in first half (0..0.6s) and dimmed in second half (0.6..1.2s).
        assert_eq!(
            lamp_animation_factor(LampAnimation::PendingBlink, &theme, 0.2),
            1.0
        );
        assert!(lamp_animation_factor(LampAnimation::PendingBlink, &theme, 0.8) < 0.5);

        // Reduced-motion preset (0 ms durations) renders Static (1.0 everywhere).
        let mut reduced = theme.clone();
        reduced.motion.live_pulse.duration = std::time::Duration::ZERO;
        reduced.motion.pending_blink.duration = std::time::Duration::ZERO;
        assert_eq!(
            lamp_animation_factor(LampAnimation::LivePulse, &reduced, 0.8),
            1.0
        );
        assert_eq!(
            lamp_animation_factor(LampAnimation::PendingBlink, &reduced, 0.8),
            1.0
        );
    }

    #[test]
    fn animate_status_lamps_updates_material_opacity_and_respects_unlit() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<ControlMaterial>()
            .init_resource::<HudTheme>()
            .init_resource::<Time<Real>>()
            .add_systems(Update, animate_status_lamps);
        let handle = {
            let mut materials = app.world_mut().resource_mut::<Assets<ControlMaterial>>();
            materials.add(ControlMaterial {
                uniform: lamp_uniform(
                    &StatusLamp {
                        tone: LampTone::Live,
                        lit: true,
                    },
                    &Theme::default(),
                    NodeMetrics {
                        size: Vec2::splat(5.0),
                        scale: 1.0,
                    },
                ),
            })
        };
        let entity = app
            .world_mut()
            .spawn((
                StatusLamp {
                    tone: LampTone::Live,
                    lit: true,
                },
                LampAnimation::PendingBlink,
                InheritedVisibility::VISIBLE,
                MaterialNode(handle.clone()),
                BoxShadow(Vec::new()),
            ))
            .id();
        // Advance Real time to 0.8s (second half of 1200ms pending blink).
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .advance_by(std::time::Duration::from_millis(800));
        app.update();
        let opacity = app
            .world()
            .resource::<Assets<ControlMaterial>>()
            .get(handle.id())
            .unwrap()
            .uniform
            .params
            .y;
        assert!(opacity < 0.5, "expected dimmed blink, got {opacity}");

        // Turning the lamp unlit restores opacity to 1.0 and clears glow shadow.
        app.world_mut().get_mut::<StatusLamp>(entity).unwrap().lit = false;
        app.update();
        let opacity = app
            .world()
            .resource::<Assets<ControlMaterial>>()
            .get(handle.id())
            .unwrap()
            .uniform
            .params
            .y;
        assert_eq!(opacity, 1.0);
        assert!(app.world().get::<BoxShadow>(entity).unwrap().0.is_empty());
    }
}
