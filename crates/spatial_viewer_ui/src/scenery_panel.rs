//! The Scenery screen of the pause menu: the background (off, a simulated
//! sky, a panorama or a plain image), its colors and sun, water, terrain,
//! physics, the tools that act on billboards, and the renderer's status.
//!
//! The screen only edits [`ScenerySettings`] and sends [`SceneryRequest`]s;
//! the renderer owns what they do and reports back through
//! [`SceneryStatus`]. Every enabled, selected and dimmed state is derived
//! from those each frame.

use bevy::prelude::*;
use bevy::ui::RelativeCursorPosition;
use spatial_theme::Rgba;

use crate::ellipsize::{ellipsize_for_fonts, EllipsisMode};
use crate::hover_tip::HoverTip;
use crate::hud_style::{ui_color, HudFonts, HudKey, HudKeyLabel, HudSegmented, HudTheme, TextRole};
use crate::menu_style::{
    key_node, menu_chassis, spawn_key, spawn_key_row, spawn_menu_body, spawn_menu_head,
    spawn_menu_key, spawn_menu_text, spawn_slider_with_head, spawn_small_key_content,
    spawn_toggle_row, spawn_tray, well_row, KeyRow, MenuInk, MenuText, MENU_KEY_HEIGHT,
};
use crate::scenery::{
    Background, Preset, SceneryRequest, ScenerySettings, SceneryStatus, SceneryTool, SceneryView,
    PRESETS,
};
use crate::{
    cursor_fraction, display_if, set_button_color, set_disabled_switch, set_field,
    ButtonInteractionQuery, PauseScreen, UiButtonColorQuery, UiPanelQuery, UiTextQuery,
    ViewerUiButton, ViewerUiPanel, ViewerUiText,
};

/// Width of the Scenery screen's panel.
const PANEL_WIDTH: f32 = 520.0;
/// Opacity of labels and swatches whose control has no effect right now.
const DIMMED_ALPHA: f32 = 0.35;
/// How close, as a share of its range, a slider must come to a detent to
/// snap onto it.
const DETENT_REACH: f32 = 0.015;
/// Narrowest a slider cell gets before its row wraps.
const HALF_CELL: f32 = 180.0;
const THIRD_CELL: f32 = 120.0;
/// Room the chosen file's name has in its well, beside the Choose key.
const FILE_NAME_BUDGET: f32 = 320.0;

/// Shows the Scenery screen and owns its input. The renderer provides the
/// real settings, status and request handling; this plugin only falls back
/// to defaults so the screen also works on its own.
pub struct SceneryPanelPlugin;

impl Plugin for SceneryPanelPlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<ScenerySettings>()
            .init_resource::<SceneryStatus>()
            .init_resource::<SceneryUi>()
            .add_message::<SceneryRequest>()
            .add_systems(
                Update,
                (
                    handle_scenery_input
                        .after(crate::handle_pause_menu_buttons)
                        .before(crate::update_typing_focus),
                    (
                        update_scenery_text,
                        update_scenery_panels,
                        update_scenery_button_colors,
                    )
                        .after(handle_scenery_input),
                ),
            );
    }
}

/// Which color the shared red, green and blue sliders edit.
#[derive(Resource, Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SceneryUi {
    pub swatch: Swatch,
}

/// One of the scene's four independent colors.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Swatch {
    #[default]
    Sky,
    Sun,
    Shadow,
    Sea,
}

impl Swatch {
    pub const ALL: [Self; 4] = [Self::Sky, Self::Sun, Self::Shadow, Self::Sea];

    fn label(self) -> &'static str {
        match self {
            Self::Sky => "Sky",
            Self::Sun => "Sun",
            Self::Shadow => "Shadow",
            Self::Sea => "Sea",
        }
    }

    fn rgb(self, scene: &ScenerySettings) -> [u8; 3] {
        match self {
            Self::Sky => scene.sky,
            Self::Sun => scene.sun,
            Self::Shadow => scene.shadow,
            Self::Sea => scene.sea,
        }
    }

    fn rgb_mut(self, scene: &mut ScenerySettings) -> &mut [u8; 3] {
        match self {
            Self::Sky => &mut scene.sky,
            Self::Sun => &mut scene.sun,
            Self::Shadow => &mut scene.shadow,
            Self::Sea => &mut scene.sea,
        }
    }
}

/// A slider of the Scenery screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Dial {
    Rotation,
    Red,
    Green,
    Blue,
    Azimuth,
    Elevation,
    Sunlight,
    Clouds,
    Tide,
    Waves,
    Gravity,
}

/// Gravity worth landing on exactly, and how its value line names it.
const GRAVITY_NAMES: [(f32, &str); 3] = [(0.0, "floating"), (1.62, "Moon"), (9.81, "Earth")];
const GRAVITY_DETENTS: [f32; 3] = [GRAVITY_NAMES[0].0, GRAVITY_NAMES[1].0, GRAVITY_NAMES[2].0];

impl Dial {
    pub const ALL: [Self; 11] = [
        Self::Rotation,
        Self::Red,
        Self::Green,
        Self::Blue,
        Self::Azimuth,
        Self::Elevation,
        Self::Sunlight,
        Self::Clouds,
        Self::Tide,
        Self::Waves,
        Self::Gravity,
    ];

    /// The bounds [`ScenerySettings::sanitize`] keeps.
    fn range(self) -> (f32, f32) {
        match self {
            Self::Rotation | Self::Azimuth => (0.0, 360.0),
            Self::Red | Self::Green | Self::Blue => (0.0, 255.0),
            Self::Elevation => (0.0, 89.0),
            Self::Sunlight | Self::Waves => (0.0, 2.0),
            Self::Clouds => (0.0, 1.0),
            Self::Tide => (-3.0, 3.0),
            Self::Gravity => (-20.0, 40.0),
        }
    }

    fn step(self) -> f32 {
        match self {
            Self::Rotation
            | Self::Azimuth
            | Self::Elevation
            | Self::Red
            | Self::Green
            | Self::Blue => 1.0,
            Self::Clouds => 0.01,
            Self::Sunlight | Self::Tide | Self::Waves => 0.05,
            Self::Gravity => 0.1,
        }
    }

    fn detents(self) -> &'static [f32] {
        match self {
            Self::Gravity => &GRAVITY_DETENTS,
            Self::Tide => &[0.0],
            _ => &[],
        }
    }

    pub fn get(self, scene: &ScenerySettings, swatch: Swatch) -> f32 {
        match self {
            Self::Red => f32::from(swatch.rgb(scene)[0]),
            Self::Green => f32::from(swatch.rgb(scene)[1]),
            Self::Blue => f32::from(swatch.rgb(scene)[2]),
            Self::Rotation => scene.rotation,
            Self::Azimuth => scene.azimuth,
            Self::Elevation => scene.elevation,
            Self::Sunlight => scene.sunlight,
            Self::Clouds => scene.clouds,
            Self::Tide => scene.tide,
            Self::Waves => scene.waves,
            Self::Gravity => scene.gravity,
        }
    }

    fn set(self, scene: &mut ScenerySettings, swatch: Swatch, value: f32) {
        let (low, high) = self.range();
        let value = value.clamp(low, high);
        let channel = value.round() as u8;
        match self {
            Self::Red => swatch.rgb_mut(scene)[0] = channel,
            Self::Green => swatch.rgb_mut(scene)[1] = channel,
            Self::Blue => swatch.rgb_mut(scene)[2] = channel,
            Self::Rotation => scene.rotation = value,
            Self::Azimuth => scene.azimuth = value,
            Self::Elevation => scene.elevation = value,
            Self::Sunlight => scene.sunlight = value,
            Self::Clouds => scene.clouds = value,
            Self::Tide => scene.tide = value,
            Self::Waves => scene.waves = value,
            Self::Gravity => scene.gravity = value,
        }
    }

    /// The value at `fraction` of the track: on a detent when close to one,
    /// otherwise on the dial's step.
    pub fn value_at(self, fraction: f32) -> f32 {
        let (low, high) = self.range();
        let raw = low + (high - low) * fraction.clamp(0.0, 1.0);
        let reach = (high - low) * DETENT_REACH;
        if let Some(&detent) = self
            .detents()
            .iter()
            .find(|detent| (raw - **detent).abs() <= reach)
        {
            return detent;
        }
        let step = self.step();
        ((raw / step).round() * step).clamp(low, high)
    }

    fn percent(self, value: f32) -> f32 {
        let (low, high) = self.range();
        ((value - low) / (high - low)).clamp(0.0, 1.0) * 100.0
    }

    fn label(self, value: f32) -> String {
        match self {
            Self::Rotation => format!("Panorama rotation {value:.0}°"),
            Self::Red => format!("Red {value:.0}"),
            Self::Green => format!("Green {value:.0}"),
            Self::Blue => format!("Blue {value:.0}"),
            Self::Azimuth => format!("Sun azimuth {value:.0}°"),
            Self::Elevation => format!("Sun elevation {value:.0}°"),
            Self::Sunlight => format!("Sun strength {value:.2}x"),
            Self::Clouds => format!("Clouds {:.0}%", value * 100.0),
            Self::Tide => format!("Tide {value:+.2} picture widths"),
            Self::Waves => format!("Waves {value:.2}"),
            Self::Gravity => {
                let name = GRAVITY_NAMES
                    .iter()
                    .find(|(detent, _)| *detent == value)
                    .map(|(_, name)| *name)
                    .or((value < 0.0).then_some("upward"));
                match name {
                    Some(name) => format!("Gravity {value:.2} u/s² ({name})"),
                    None => format!("Gravity {value:.2} u/s²"),
                }
            }
        }
    }
}

/// An on/off setting of the Scenery screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Switch {
    Shadows,
    Solari,
    BloodMoon,
    Water,
    Terrain,
    Sakura,
    Physics,
    Collisions,
}

impl Switch {
    pub const ALL: [Self; 8] = [
        Self::Shadows,
        Self::Solari,
        Self::BloodMoon,
        Self::Water,
        Self::Terrain,
        Self::Sakura,
        Self::Physics,
        Self::Collisions,
    ];

    fn label(self) -> &'static str {
        match self {
            Self::Shadows => "Cast shadows",
            Self::Solari => "Solari ray-traced lighting",
            Self::BloodMoon => "Blood moon",
            Self::Water => "Water",
            Self::Terrain => "Terrain",
            Self::Sakura => "Cherry blossoms & shrine",
            Self::Physics => "Physics",
            Self::Collisions => "Billboards collide",
        }
    }

    fn slot(self, scene: &mut ScenerySettings) -> &mut bool {
        match self {
            Self::Shadows => &mut scene.shadows,
            Self::Solari => &mut scene.solari,
            Self::BloodMoon => &mut scene.blood_moon,
            Self::Water => &mut scene.water,
            Self::Terrain => &mut scene.terrain,
            Self::Sakura => &mut scene.sakura,
            Self::Physics => &mut scene.physics,
            Self::Collisions => &mut scene.collisions,
        }
    }

    pub fn get(self, scene: &ScenerySettings) -> bool {
        match self {
            Self::Shadows => scene.shadows,
            Self::Solari => scene.solari,
            Self::BloodMoon => scene.blood_moon,
            Self::Water => scene.water,
            Self::Terrain => scene.terrain,
            Self::Sakura => scene.sakura,
            Self::Physics => scene.physics,
            Self::Collisions => scene.collisions,
        }
    }
}

const BACKGROUNDS: [(Background, &str); 4] = [
    (Background::Off, "Off"),
    (Background::Sky, "Sky"),
    (Background::Panorama, "Panorama"),
    (Background::Image, "Image"),
];

const VIEWS: [(SceneryView, &str); 3] = [
    (SceneryView::Horizon, "Horizon"),
    (SceneryView::Overlook, "Overlook"),
    (SceneryView::Return, "Return"),
];

const TOOLS: [(SceneryTool, &str, &str); 5] = [
    (
        SceneryTool::Ignite,
        "Ignite",
        "Set the selected images on fire, or the nearest one in view.",
    ),
    (
        SceneryTool::Douse,
        "Douse",
        "Put out burning selected images, or every fire when none selected are burning.",
    ),
    (
        SceneryTool::Toss,
        "Toss",
        "Throw the selected images, or the nearest one. Needs physics.",
    ),
    (
        SceneryTool::Ripple,
        "Ripple",
        "Send a wave under the selected images, or the nearest one. Needs water.",
    ),
    (
        SceneryTool::Restore,
        "Restore",
        "Restore the layout, stop physics and clear fires and ripples.",
    ),
];

/// A key, switch or slider of the Scenery screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneryControl {
    Background(Background),
    Preset(Preset),
    ChooseImage,
    Swatch(Swatch),
    Slider(Dial),
    Toggle(Switch),
    Tool(SceneryTool),
    View(SceneryView),
}

/// A text of the Scenery screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneryReadout {
    Dial(Dial),
    /// The hidden mark of a switch.
    Mark(Switch),
    /// What the chosen background shows, or the renderer's image status.
    Scene,
    ImageName,
    ChooseLabel,
    /// The color the red, green and blue sliders edit.
    SwatchValue,
    Lighting,
    Simulation,
}

/// A node of the Scenery screen that shows, hides or resizes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SceneryPart {
    /// The chosen file and its Choose key.
    FileRow,
    RotationRow,
    /// The hidden width a slider's display follows.
    Fill(Dial),
}

/// Text that dims while its control has no effect.
#[derive(Component, Clone, Copy, Debug)]
struct SceneryDim(SceneryControl);

/// The color sample on a channel selector.
#[derive(Component, Clone, Copy, Debug)]
struct SwatchChip(Swatch);

/// Whether `control` does anything with the scene as it is.
fn control_enabled(
    control: SceneryControl,
    scene: &ScenerySettings,
    status: &SceneryStatus,
) -> bool {
    let on = scene.enabled();
    match control {
        SceneryControl::Background(_) | SceneryControl::Preset(_) => true,
        SceneryControl::ChooseImage => scene.background.uses_file() && !status.choosing,
        SceneryControl::View(SceneryView::Return) => status.can_return,
        SceneryControl::View(_) => on,
        SceneryControl::Tool(SceneryTool::Restore) => on,
        SceneryControl::Tool(_) if status.tools_paused => false,
        SceneryControl::Slider(Dial::Rotation) => scene.background == Background::Panorama,
        SceneryControl::Slider(Dial::Tide | Dial::Waves)
        | SceneryControl::Tool(SceneryTool::Ripple) => on && scene.water,
        SceneryControl::Slider(Dial::Gravity)
        | SceneryControl::Toggle(Switch::Collisions)
        | SceneryControl::Tool(SceneryTool::Toss) => on && scene.physics,
        SceneryControl::Toggle(Switch::Solari) => on && status.solari_available,
        SceneryControl::Swatch(_)
        | SceneryControl::Slider(_)
        | SceneryControl::Toggle(_)
        | SceneryControl::Tool(_) => on,
    }
}

/// Whether `control` shows as selected.
fn control_active(
    control: SceneryControl,
    scene: &ScenerySettings,
    ui: &SceneryUi,
    active_preset: Option<Preset>,
) -> bool {
    match control {
        SceneryControl::Background(background) => scene.background == background,
        SceneryControl::Preset(preset) => active_preset == Some(preset),
        SceneryControl::Swatch(swatch) => ui.swatch == swatch,
        SceneryControl::Toggle(switch) => switch.get(scene),
        SceneryControl::ChooseImage
        | SceneryControl::Slider(_)
        | SceneryControl::Tool(_)
        | SceneryControl::View(_) => false,
    }
}

/// Switches to `next`. Leaving the simulated sky (or off) for a picture
/// starts from a plain background; returns whether a file must be chosen.
fn choose_background(scene: &mut ScenerySettings, next: Background) -> bool {
    if scene.background == next {
        return false;
    }
    let from_simulation = !scene.background.uses_file();
    scene.background = next;
    if !(next.uses_file() && from_simulation) {
        return false;
    }
    scene.water = false;
    scene.terrain = false;
    scene.physics = false;
    scene.sakura = false;
    scene.image.is_none()
}

/// Applies a pressed key or switch to `scene`, returning the request it
/// sends to the renderer.
fn press(
    control: SceneryControl,
    scene: &mut ScenerySettings,
    status: &SceneryStatus,
) -> Option<SceneryRequest> {
    match control {
        SceneryControl::Background(background) => (choose_background(scene, background)
            && !status.choosing)
            .then_some(SceneryRequest::ChooseImage),
        SceneryControl::Preset(preset) => {
            scene.apply_preset(preset);
            None
        }
        SceneryControl::ChooseImage => Some(SceneryRequest::ChooseImage),
        SceneryControl::View(view) => Some(SceneryRequest::View(view)),
        SceneryControl::Toggle(switch) => {
            let slot = switch.slot(scene);
            *slot = !*slot;
            None
        }
        SceneryControl::Tool(tool) => {
            if tool == SceneryTool::Restore {
                scene.physics = false;
            }
            Some(SceneryRequest::Tool(tool))
        }
        SceneryControl::Swatch(_) | SceneryControl::Slider(_) => None,
    }
}

pub(crate) fn spawn_scenery_screen(overlay: &mut ChildSpawnerCommands) {
    overlay
        .spawn(menu_chassis(ViewerUiPanel::PauseScenery, PANEL_WIDTH))
        .with_children(|screen| {
            spawn_menu_head(screen, "Scenery", &[]);
            spawn_menu_body(screen, PauseScreen::Scenery, |body| {
                spawn_scene_tray(body);
                spawn_light_tray(body);
                spawn_world_tray(body);
                spawn_simulation_tray(body);
            });
            spawn_menu_key(screen, ViewerUiButton::PauseBack, "Back");
        });
}

fn button(control: SceneryControl) -> ViewerUiButton {
    ViewerUiButton::Scenery(control)
}

fn readout(readout: SceneryReadout) -> ViewerUiText {
    ViewerUiText::Scenery(readout)
}

fn part(part: SceneryPart) -> ViewerUiPanel {
    ViewerUiPanel::Scenery(part)
}

fn spawn_scene_tray(body: &mut ChildSpawnerCommands) {
    spawn_tray(body, Some("Scene")).with_children(|tray| {
        spawn_menu_text(tray, readout(SceneryReadout::Scene), MenuInk::SECONDARY);
        let backgrounds = BACKGROUNDS
            .map(|(background, label)| (button(SceneryControl::Background(background)), label));
        spawn_key_row(tray, &backgrounds, KeyRow::Segmented);
        let presets =
            PRESETS.map(|(preset, label)| (button(SceneryControl::Preset(preset)), label));
        spawn_key_row(tray, &presets, KeyRow::Segmented);
        tray.spawn(well_row(part(SceneryPart::FileRow)))
            .with_children(|row| {
                row.spawn((
                    Text::default(),
                    TextLayout::new_with_no_wrap(),
                    MenuText::body(MenuInk::PRIMARY),
                    Node {
                        flex_shrink: 1.0,
                        min_width: Val::Px(0.0),
                        overflow: Overflow::clip(),
                        ..default()
                    },
                    readout(SceneryReadout::ImageName),
                ));
                spawn_small_key_content(
                    row,
                    button(SceneryControl::ChooseImage),
                    (Text::default(), readout(SceneryReadout::ChooseLabel)),
                );
            });
        tray.spawn((
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                ..default()
            },
            part(SceneryPart::RotationRow),
        ))
        .with_children(|row| spawn_dial(row, Dial::Rotation));
        tray.spawn((Text::new("Camera"), MenuText::body(MenuInk::SECONDARY)));
        let views = VIEWS.map(|(view, label)| (button(SceneryControl::View(view)), label));
        spawn_key_row(tray, &views, KeyRow::Raised);
    });
}

fn spawn_light_tray(body: &mut ChildSpawnerCommands) {
    spawn_tray(body, Some("Light & color")).with_children(|tray| {
        spawn_menu_text(tray, readout(SceneryReadout::Lighting), MenuInk::SECONDARY);
        spawn_swatch_row(tray);
        tray.spawn((
            Text::default(),
            MenuText::new(TextRole::Control, MenuInk::PRIMARY),
            readout(SceneryReadout::SwatchValue),
            SceneryDim(SceneryControl::Slider(Dial::Red)),
        ));
        spawn_dials(tray, &[Dial::Red, Dial::Green, Dial::Blue], THIRD_CELL);
        spawn_dials(
            tray,
            &[Dial::Azimuth, Dial::Elevation, Dial::Sunlight, Dial::Clouds],
            HALF_CELL,
        );
        spawn_switch(tray, Switch::BloodMoon);
        spawn_switch(tray, Switch::Shadows);
        spawn_switch(tray, Switch::Solari);
    });
}

fn spawn_world_tray(body: &mut ChildSpawnerCommands) {
    spawn_tray(body, Some("Water & terrain")).with_children(|tray| {
        spawn_switch(tray, Switch::Water);
        spawn_dials(tray, &[Dial::Tide, Dial::Waves], HALF_CELL);
        spawn_switch(tray, Switch::Terrain);
        spawn_switch(tray, Switch::Sakura);
    });
}

fn spawn_simulation_tray(body: &mut ChildSpawnerCommands) {
    spawn_tray(body, Some("Simulation & tools")).with_children(|tray| {
        spawn_menu_text(
            tray,
            readout(SceneryReadout::Simulation),
            MenuInk::SECONDARY,
        );
        spawn_switch(tray, Switch::Physics);
        spawn_dial(tray, Dial::Gravity);
        spawn_switch(tray, Switch::Collisions);
        tray.spawn((
            Text::new("Tools use the selection or nearest picture in view. Douse clears burning selection, or all fires."),
            MenuText::body(MenuInk::MUTED),
        ));
        tray.spawn(Node {
            width: Val::Percent(100.0),
            flex_shrink: 0.0,
            column_gap: Val::Px(6.0),
            ..default()
        })
        .with_children(|row| {
            for (tool, label, tip) in TOOLS {
                spawn_key(
                    row,
                    HudKey::raised(),
                    Node {
                        flex_grow: 1.0,
                        flex_basis: Val::Px(0.0),
                        padding: UiRect::horizontal(Val::Px(6.0)),
                        ..key_node()
                    },
                    (button(SceneryControl::Tool(tool)), HoverTip::new(tip)),
                    Text::new(label),
                );
            }
        });
    });
}

fn spawn_switch(parent: &mut ChildSpawnerCommands, switch: Switch) {
    let control = SceneryControl::Toggle(switch);
    spawn_toggle_row(
        parent,
        button(control),
        readout(SceneryReadout::Mark(switch)),
        switch.label(),
        SceneryDim(control),
    );
}

/// A slider with its value line above it.
fn spawn_dial(parent: &mut ChildSpawnerCommands, dial: Dial) {
    let control = SceneryControl::Slider(dial);
    spawn_slider_with_head(
        parent,
        |column| {
            column.spawn((
                Text::default(),
                MenuText::new(TextRole::Control, MenuInk::SECONDARY),
                readout(SceneryReadout::Dial(dial)),
                SceneryDim(control),
            ));
        },
        button(control),
        part(SceneryPart::Fill(dial)),
    );
}

/// Sliders side by side in cells at least `cell` wide, wrapping when the
/// panel is narrower.
fn spawn_dials(parent: &mut ChildSpawnerCommands, dials: &[Dial], cell: f32) {
    parent
        .spawn(Node {
            width: Val::Percent(100.0),
            flex_wrap: FlexWrap::Wrap,
            column_gap: Val::Px(12.0),
            row_gap: Val::Px(4.0),
            ..default()
        })
        .with_children(|grid| {
            for &dial in dials {
                grid.spawn(Node {
                    flex_grow: 1.0,
                    flex_basis: Val::Px(cell),
                    min_width: Val::Px(0.0),
                    flex_direction: FlexDirection::Column,
                    ..default()
                })
                .with_children(|cell| spawn_dial(cell, dial));
            }
        });
}

/// A segmented track picking the color the sliders edit; each key shows
/// its color.
fn spawn_swatch_row(parent: &mut ChildSpawnerCommands) {
    parent
        .spawn((
            Node {
                width: Val::Percent(100.0),
                flex_shrink: 0.0,
                padding: UiRect::all(Val::Px(3.0)),
                column_gap: Val::Px(2.0),
                ..default()
            },
            HudSegmented::default(),
        ))
        .with_children(|row| {
            for swatch in Swatch::ALL {
                row.spawn((
                    Button,
                    Node {
                        flex_grow: 1.0,
                        flex_basis: Val::Px(0.0),
                        height: Val::Px(MENU_KEY_HEIGHT - 6.0),
                        padding: UiRect::horizontal(Val::Px(8.0)),
                        ..key_node()
                    },
                    HudKey::flat(),
                    button(SceneryControl::Swatch(swatch)),
                ))
                .with_children(|key| {
                    key.spawn(swatch_chip(swatch));
                    key.spawn((Text::new(swatch.label()), HudKeyLabel));
                });
            }
        });
}

fn swatch_chip(swatch: Swatch) -> impl Bundle {
    let size = 10.0;
    (
        Node {
            width: Val::Px(size),
            height: Val::Px(size),
            flex_shrink: 0.0,
            border: UiRect::all(Val::Px(1.0)),
            border_radius: BorderRadius::all(Val::Px(size * 0.3)),
            ..default()
        },
        BackgroundColor::default(),
        BorderColor::default(),
        SwatchChip(swatch),
    )
}

/// Reads the Scenery screen's keys, switches and sliders.
fn handle_scenery_input(
    mut scene: ResMut<ScenerySettings>,
    status: Res<SceneryStatus>,
    mut ui: ResMut<SceneryUi>,
    mut requests: MessageWriter<SceneryRequest>,
    mouse_buttons: Res<ButtonInput<MouseButton>>,
    presses: ButtonInteractionQuery,
    sliders: Query<(&Interaction, &ViewerUiButton, &RelativeCursorPosition), With<Button>>,
) {
    for (interaction, pressed) in &presses {
        let (Interaction::Pressed, ViewerUiButton::Scenery(control)) = (interaction, *pressed)
        else {
            continue;
        };
        if !control_enabled(control, &scene, &status) {
            continue;
        }
        if let SceneryControl::Swatch(swatch) = control {
            ui.set_if_neq(SceneryUi { swatch });
            continue;
        }
        let mut next = scene.clone();
        if let Some(request) = press(control, &mut next, &status) {
            requests.write(request);
        }
        scene.set_if_neq(next);
    }
    if !mouse_buttons.pressed(MouseButton::Left) {
        return;
    }
    for (interaction, held, cursor) in &sliders {
        let (Interaction::Pressed, ViewerUiButton::Scenery(SceneryControl::Slider(dial))) =
            (interaction, *held)
        else {
            continue;
        };
        if !control_enabled(SceneryControl::Slider(dial), &scene, &status) {
            continue;
        }
        let Some(position) = cursor_fraction(cursor) else {
            continue;
        };
        let value = dial.value_at(position.x);
        if dial.get(&scene, ui.swatch) != value {
            dial.set(&mut scene, ui.swatch, value);
        }
    }
}

fn scene_line(scene: &ScenerySettings, status: &SceneryStatus) -> String {
    if scene.background.uses_file() && !status.image.is_empty() {
        return status.image.clone();
    }
    match scene.background {
        Background::Off => "Pick a preset or choose a background.",
        Background::Sky => "A simulated sky and sun around your images.",
        Background::Panorama if scene.image.is_none() => {
            "Choose a 360° equirectangular panorama to surround the scene."
        }
        Background::Image if scene.image.is_none() => "Choose a picture to hang behind the scene.",
        Background::Panorama => "A 360° panorama surrounds the scene.",
        Background::Image => "A picture hangs behind the scene.",
    }
    .to_owned()
}

fn lighting_line(scene: &ScenerySettings, status: &SceneryStatus) -> String {
    if !status.lighting.is_empty() {
        return status.lighting.clone();
    }
    if !scene.enabled() {
        return "The viewer's own lighting while scenery is off.".to_owned();
    }
    if scene.solari && !status.solari_available {
        return "Raster lighting · Solari unavailable on this build or GPU".to_owned();
    }
    "Raster sun and sky lighting.".to_owned()
}

fn simulation_line(scene: &ScenerySettings, status: &SceneryStatus) -> String {
    if !status.simulation.is_empty() {
        return status.simulation.clone();
    }
    if scene.enabled() && scene.physics {
        "Physics is running.".to_owned()
    } else {
        "Enable physics to release the pictures from the layout.".to_owned()
    }
}

fn swatch_line(scene: &ScenerySettings, swatch: Swatch) -> String {
    let [red, green, blue] = swatch.rgb(scene);
    format!("{} color  #{red:02X}{green:02X}{blue:02X}", swatch.label())
}

fn file_name(scene: &ScenerySettings, theme: &HudTheme, fonts: &HudFonts) -> String {
    let Some(path) = scene.image.as_deref() else {
        return "No file chosen".to_owned();
    };
    let name = path
        .file_name()
        .map_or_else(|| path.to_string_lossy(), |name| name.to_string_lossy());
    ellipsize_for_fonts(
        &name,
        FILE_NAME_BUDGET,
        TextRole::Body,
        theme,
        Some(fonts),
        EllipsisMode::Middle,
    )
    .0
}

/// Writes the screen's value lines and status.
fn update_scenery_text(
    scene: Res<ScenerySettings>,
    status: Res<SceneryStatus>,
    ui: Res<SceneryUi>,
    theme: Res<HudTheme>,
    fonts: Res<HudFonts>,
    mut texts: UiTextQuery,
) {
    for (mut text, kind) in &mut texts {
        let ViewerUiText::Scenery(kind) = *kind else {
            continue;
        };
        let next = match kind {
            SceneryReadout::Dial(dial) => dial.label(dial.get(&scene, ui.swatch)),
            SceneryReadout::Mark(switch) => if switch.get(&scene) { "X" } else { "" }.to_owned(),
            SceneryReadout::Scene => scene_line(&scene, &status),
            SceneryReadout::ImageName => file_name(&scene, &theme, &fonts),
            SceneryReadout::ChooseLabel => if status.choosing {
                "Choosing..."
            } else {
                "Choose file"
            }
            .to_owned(),
            SceneryReadout::SwatchValue => swatch_line(&scene, ui.swatch),
            SceneryReadout::Lighting => lighting_line(&scene, &status),
            SceneryReadout::Simulation => simulation_line(&scene, &status),
        };
        if **text != next {
            **text = next;
        }
    }
}

type SwatchChipQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static SwatchChip,
        &'static mut BackgroundColor,
        &'static mut BorderColor,
    ),
>;

/// Shows the rows the background needs, sizes the sliders, paints the
/// swatches and dims what has no effect.
fn update_scenery_panels(
    scene: Res<ScenerySettings>,
    status: Res<SceneryStatus>,
    ui: Res<SceneryUi>,
    theme: Res<HudTheme>,
    mut panels: UiPanelQuery,
    mut chips: SwatchChipQuery,
    mut dimmed: Query<(&SceneryDim, &mut TextColor)>,
) {
    for (mut node, panel) in &mut panels {
        let ViewerUiPanel::Scenery(kind) = *panel else {
            continue;
        };
        match kind {
            SceneryPart::FileRow => {
                set_field(
                    &mut node,
                    |n| &mut n.display,
                    display_if(scene.background.uses_file()),
                );
            }
            SceneryPart::RotationRow => set_field(
                &mut node,
                |n| &mut n.display,
                display_if(scene.background == Background::Panorama),
            ),
            SceneryPart::Fill(dial) => set_field(
                &mut node,
                |n| &mut n.width,
                Val::Percent(dial.percent(dial.get(&scene, ui.swatch))),
            ),
        }
    }
    let alpha_of = |control| {
        if control_enabled(control, &scene, &status) {
            1.0
        } else {
            DIMMED_ALPHA
        }
    };
    let border = ui_color(theme.border.subtle);
    for (chip, mut background, mut edge) in &mut chips {
        let swatch = chip.0;
        let [red, green, blue] = swatch.rgb(&scene).map(|channel| f32::from(channel) / 255.0);
        let alpha = alpha_of(SceneryControl::Swatch(swatch));
        background.set_if_neq(BackgroundColor(ui_color(Rgba::new(
            red, green, blue, alpha,
        ))));
        edge.set_if_neq(BorderColor::all(border.with_alpha(border.alpha() * alpha)));
    }
    for (dim, mut color) in &mut dimmed {
        let alpha = alpha_of(dim.0);
        if color.0.alpha() != alpha {
            color.0.set_alpha(alpha);
        }
    }
}

fn update_scenery_button_colors(
    scene: Res<ScenerySettings>,
    status: Res<SceneryStatus>,
    ui: Res<SceneryUi>,
    mut buttons: UiButtonColorQuery,
) {
    let active_preset = scene.current_preset();
    for (pressed, interaction, face) in &mut buttons {
        let ViewerUiButton::Scenery(control) = *pressed else {
            continue;
        };
        let active = control_active(control, &scene, &ui, active_preset);
        if control_enabled(control, &scene, &status) {
            set_button_color(face, active, interaction);
        } else {
            // A disabled switch still shows the setting it holds.
            set_disabled_switch(face, active);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::hud_style::HudToggle;
    use crate::menu_style::MenuSlider;
    use bevy::ecs::system::RunSystemOnce;
    use std::path::PathBuf;

    fn sky() -> ScenerySettings {
        ScenerySettings {
            background: Background::Sky,
            ..default()
        }
    }

    #[test]
    fn leaving_the_sky_for_a_picture_starts_plain_and_asks_for_a_file() {
        for from in [Background::Off, Background::Sky] {
            for to in [Background::Panorama, Background::Image] {
                let mut scene = ScenerySettings {
                    background: from,
                    physics: true,
                    ..default()
                };
                let request = press(
                    SceneryControl::Background(to),
                    &mut scene,
                    &SceneryStatus::default(),
                );
                assert!(matches!(request, Some(SceneryRequest::ChooseImage)));
                assert_eq!(scene.background, to);
                assert!(!scene.water && !scene.terrain && !scene.physics);
            }
        }
    }

    #[test]
    fn a_remembered_file_or_an_open_dialog_needs_no_new_picker() {
        let mut scene = ScenerySettings {
            image: Some(PathBuf::from("horizon.png")),
            ..sky()
        };
        let request = press(
            SceneryControl::Background(Background::Panorama),
            &mut scene,
            &SceneryStatus::default(),
        );
        assert!(request.is_none());
        assert!(!scene.water && !scene.terrain);

        let mut scene = sky();
        let choosing = SceneryStatus {
            choosing: true,
            ..default()
        };
        let request = press(
            SceneryControl::Background(Background::Image),
            &mut scene,
            &choosing,
        );
        assert!(request.is_none());
        assert!(!control_enabled(
            SceneryControl::ChooseImage,
            &scene,
            &choosing
        ));
    }

    #[test]
    fn switching_between_pictures_keeps_the_rest_of_the_scene() {
        let mut scene = ScenerySettings {
            background: Background::Image,
            water: true,
            physics: true,
            image: Some(PathBuf::from("a.png")),
            ..default()
        };
        let request = press(
            SceneryControl::Background(Background::Panorama),
            &mut scene,
            &SceneryStatus::default(),
        );
        assert!(request.is_none());
        assert!(scene.water && scene.physics);
    }

    #[test]
    fn restore_stops_physics_and_tools_reach_the_renderer() {
        let mut scene = ScenerySettings {
            physics: true,
            ..sky()
        };
        for (tool, _, _) in TOOLS {
            let request = press(
                SceneryControl::Tool(tool),
                &mut scene.clone(),
                &SceneryStatus::default(),
            );
            assert!(matches!(request, Some(SceneryRequest::Tool(sent)) if sent == tool));
        }
        press(
            SceneryControl::Tool(SceneryTool::Restore),
            &mut scene,
            &SceneryStatus::default(),
        );
        assert!(!scene.physics);
    }

    #[test]
    fn off_leaves_only_the_background_and_presets_enabled() {
        let scene = ScenerySettings::default();
        let status = SceneryStatus {
            solari_available: true,
            ..default()
        };
        assert!(!scene.enabled(), "scenery starts off");
        for control in all_controls() {
            let expected = matches!(
                control,
                SceneryControl::Background(_) | SceneryControl::Preset(_)
            );
            assert_eq!(
                control_enabled(control, &scene, &status),
                expected,
                "{control:?}"
            );
        }
    }

    #[test]
    fn suspended_tools_still_offer_a_way_to_restore_the_layout() {
        let mut scene = sky();
        scene.physics = true;
        let status = SceneryStatus {
            tools_paused: true,
            ..default()
        };
        for (tool, _, _) in TOOLS {
            assert_eq!(
                control_enabled(SceneryControl::Tool(tool), &scene, &status),
                tool == SceneryTool::Restore
            );
        }
    }

    #[test]
    fn dependent_controls_follow_what_they_need() {
        let mut scene = sky();
        let status = SceneryStatus::default();
        let solari = SceneryControl::Toggle(Switch::Solari);
        assert!(!control_enabled(solari, &scene, &status));
        let available = SceneryStatus {
            solari_available: true,
            ..default()
        };
        assert!(control_enabled(solari, &scene, &available));

        scene.water = false;
        scene.physics = false;
        for control in [
            SceneryControl::Slider(Dial::Tide),
            SceneryControl::Slider(Dial::Waves),
            SceneryControl::Tool(SceneryTool::Ripple),
            SceneryControl::Slider(Dial::Gravity),
            SceneryControl::Toggle(Switch::Collisions),
            SceneryControl::Tool(SceneryTool::Toss),
            SceneryControl::Slider(Dial::Rotation),
        ] {
            assert!(!control_enabled(control, &scene, &status), "{control:?}");
        }
        scene.background = Background::Panorama;
        assert!(control_enabled(
            SceneryControl::Slider(Dial::Rotation),
            &scene,
            &status
        ));
    }

    #[test]
    fn every_dial_reaches_its_saved_bounds_and_survives_sanitize() {
        for dial in Dial::ALL {
            let (low, high) = dial.range();
            assert_eq!(dial.value_at(0.0), low, "{dial:?}");
            assert_eq!(dial.value_at(1.0), high, "{dial:?}");
            for swatch in Swatch::ALL {
                for step in 0..=40 {
                    let mut scene = sky();
                    let value = dial.value_at(step as f32 / 40.0);
                    dial.set(&mut scene, swatch, value);
                    let mut sanitized = scene.clone();
                    sanitized.sanitize();
                    assert_eq!(sanitized, scene, "{dial:?} at {value}");
                    let shown = dial.get(&scene, swatch);
                    assert!((shown - value).abs() < 0.5 + f32::EPSILON, "{dial:?}");
                    let percent = dial.percent(shown);
                    assert!((0.0..=100.0).contains(&percent));
                }
            }
        }
    }

    #[test]
    fn gravity_snaps_onto_earth_and_the_moon() {
        let fraction = |value: f32| (value + 20.0) / 60.0;
        assert_eq!(Dial::Gravity.value_at(fraction(9.7)), 9.81);
        assert_eq!(Dial::Gravity.value_at(fraction(1.7)), 1.62);
        assert_eq!(Dial::Gravity.value_at(fraction(0.4)), 0.0);
        assert!(Dial::Gravity.label(9.81).contains("Earth"));
        assert!(Dial::Gravity.label(-3.0).contains("upward"));
    }

    #[test]
    fn color_sliders_edit_only_the_chosen_swatch() {
        for swatch in Swatch::ALL {
            let mut scene = sky();
            let before = scene.clone();
            Dial::Green.set(&mut scene, swatch, 7.0);
            for other in Swatch::ALL {
                let expected = if other == swatch {
                    let mut rgb = other.rgb(&before);
                    rgb[1] = 7;
                    rgb
                } else {
                    other.rgb(&before)
                };
                assert_eq!(other.rgb(&scene), expected);
            }
        }
    }

    #[test]
    fn a_preset_shows_selected_until_the_scene_drifts_from_it() {
        let mut scene = ScenerySettings::default();
        for (preset, _) in PRESETS {
            scene.apply_preset(preset);
            assert_eq!(scene.current_preset(), Some(preset));
        }
        scene.clouds = 0.0;
        assert_eq!(scene.current_preset(), None);
    }

    fn all_controls() -> Vec<SceneryControl> {
        let mut controls = vec![SceneryControl::ChooseImage];
        controls.extend(BACKGROUNDS.map(|(b, _)| SceneryControl::Background(b)));
        controls.extend(PRESETS.map(|(p, _)| SceneryControl::Preset(p)));
        controls.extend(VIEWS.map(|(v, _)| SceneryControl::View(v)));
        controls.extend(Swatch::ALL.map(SceneryControl::Swatch));
        controls.extend(Dial::ALL.map(SceneryControl::Slider));
        controls.extend(Switch::ALL.map(SceneryControl::Toggle));
        controls.extend(TOOLS.map(|(t, _, _)| SceneryControl::Tool(t)));
        controls
    }

    fn world(scene: ScenerySettings, status: SceneryStatus) -> World {
        let mut world = World::new();
        world.insert_resource(scene);
        world.insert_resource(status);
        world.init_resource::<SceneryUi>();
        world.init_resource::<Messages<SceneryRequest>>();
        world.init_resource::<HudTheme>();
        world.init_resource::<HudFonts>();
        let mut mouse = ButtonInput::<MouseButton>::default();
        mouse.press(MouseButton::Left);
        world.insert_resource(mouse);
        world
    }

    #[test]
    fn dragging_a_color_slider_edits_the_chosen_swatch_through_the_system() {
        let mut world = world(sky(), SceneryStatus::default());
        world.spawn((
            Button,
            Interaction::Pressed,
            ViewerUiButton::Scenery(SceneryControl::Swatch(Swatch::Sea)),
        ));
        world.spawn((
            Button,
            Interaction::Pressed,
            ViewerUiButton::Scenery(SceneryControl::Slider(Dial::Red)),
            RelativeCursorPosition {
                cursor_over: true,
                normalized: Some(Vec2::new(0.5, 0.0)),
            },
        ));
        world.run_system_once(handle_scenery_input).expect("runs");
        assert_eq!(world.resource::<SceneryUi>().swatch, Swatch::Sea);
        let scene = world.resource::<ScenerySettings>();
        assert_eq!(scene.sea[0], 255);
        assert_eq!(scene.sky, ScenerySettings::default().sky);
    }

    #[test]
    fn disabled_presses_change_nothing_and_send_nothing() {
        let mut world = world(ScenerySettings::default(), SceneryStatus::default());
        world.spawn((
            Button,
            Interaction::Pressed,
            ViewerUiButton::Scenery(SceneryControl::Tool(SceneryTool::Ignite)),
        ));
        world.spawn((
            Button,
            Interaction::Pressed,
            ViewerUiButton::Scenery(SceneryControl::Toggle(Switch::Water)),
        ));
        world.run_system_once(handle_scenery_input).expect("runs");
        assert_eq!(
            *world.resource::<ScenerySettings>(),
            ScenerySettings::default()
        );
        let mut messages = world.resource_mut::<Messages<SceneryRequest>>();
        assert_eq!(messages.drain().count(), 0);
    }

    #[test]
    fn a_tool_press_sends_one_request() {
        let mut world = world(sky(), SceneryStatus::default());
        world.spawn((
            Button,
            Interaction::Pressed,
            ViewerUiButton::Scenery(SceneryControl::Tool(SceneryTool::Douse)),
        ));
        world.run_system_once(handle_scenery_input).expect("runs");
        let mut messages = world.resource_mut::<Messages<SceneryRequest>>();
        let sent: Vec<_> = messages.drain().collect();
        assert!(matches!(
            sent.as_slice(),
            [SceneryRequest::Tool(SceneryTool::Douse)]
        ));
    }

    #[test]
    fn an_unavailable_solari_switch_is_disabled_but_shows_its_saved_setting() {
        let mut world = world(
            ScenerySettings {
                solari: true,
                ..sky()
            },
            SceneryStatus::default(),
        );
        let switch = world
            .spawn((
                Button,
                Interaction::None,
                ViewerUiButton::Scenery(SceneryControl::Toggle(Switch::Solari)),
                HudToggle::default(),
                BackgroundColor::default(),
            ))
            .id();
        let slider = world
            .spawn((
                Button,
                Interaction::None,
                ViewerUiButton::Scenery(SceneryControl::Slider(Dial::Gravity)),
                MenuSlider::default(),
                BackgroundColor::default(),
            ))
            .id();
        world
            .run_system_once(update_scenery_button_colors)
            .expect("runs");
        let shown = *world.get::<HudToggle>(switch).expect("switch");
        assert!(shown.disabled && shown.on);
        assert!(world.get::<MenuSlider>(slider).expect("slider").disabled);
    }

    #[test]
    fn status_lines_prefer_the_renderer_and_stay_readable_without_it() {
        let mut world = world(sky(), SceneryStatus::default());
        let lighting = world
            .spawn((Text::default(), readout(SceneryReadout::Lighting)))
            .id();
        let scene_text = world
            .spawn((Text::default(), readout(SceneryReadout::Scene)))
            .id();
        world.run_system_once(update_scenery_text).expect("runs");
        assert!(!world.get::<Text>(lighting).unwrap().0.is_empty());
        assert!(!world.get::<Text>(scene_text).unwrap().0.is_empty());

        world.resource_mut::<SceneryStatus>().lighting = "Solari: 1 bounce".to_owned();
        world.run_system_once(update_scenery_text).expect("runs");
        assert_eq!(world.get::<Text>(lighting).unwrap().0, "Solari: 1 bounce");
    }
}
