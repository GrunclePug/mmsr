//! HUD style gallery: every themed primitive, in every state, over an
//! animated backdrop.
//!
//! ```sh
//! cargo run -p spatial_viewer_ui --example hud_gallery -- [--preset classic]
//!     [--theme path/to/theme.json] [--scale 2]
//! ```
//!
//! Press `T` to switch presets live. Specimens show fixed states; the
//! "Live" tray and the unpinned dock caps take hover and press from Bevy's
//! `Interaction`, and the live slider sweeps on its own. The layout wraps to
//! the window's logical size and scales down when it still does not fit.

use std::path::PathBuf;

use bevy::prelude::*;
use bevy::window::{PrimaryWindow, WindowResolution};
use spatial_theme::{Theme, ThemeRegistry, CLASSIC_PRESET_ID, DEFAULT_PRESET_ID};
use spatial_viewer_ui::hud_style::{
    chassis_drop_shadow, set_slider_fraction, ui_color, CapButton, CapLed, Chassis, ColumnLevel,
    DotMatrix, EngravedLabel, GrilleSlot, HudAccent, HudFonts, HudInteraction, HudKey, HudKeyLabel,
    HudKeyPip, HudSegment, HudSegmented, HudStateSystems, HudStylePlugin, HudTheme, HudToggle,
    LabelInk, LampTone, StatusLamp, TextRole, NEEDLE_OVERHANG_PX,
};

/// Command-line options.
#[derive(Resource, Debug, Default)]
struct Options {
    preset: Option<String>,
    theme: Option<PathBuf>,
    scale: Option<f32>,
}

impl Options {
    fn parse() -> Self {
        let mut options = Self::default();
        let mut args = std::env::args().skip(1);
        while let Some(flag) = args.next() {
            let value = args.next();
            match (flag.as_str(), value) {
                ("--preset", Some(value)) => options.preset = Some(value),
                ("--theme", Some(value)) => options.theme = Some(value.into()),
                ("--scale", Some(value)) => options.scale = value.parse().ok(),
                (flag, _) => eprintln!("Ignoring unknown or incomplete option {flag}"),
            }
        }
        options
    }
}

/// Text restyled from the theme when it changes.
#[derive(Component, Clone, Copy)]
struct Ink {
    role: TextRole,
    tone: Tone,
}

/// Theme color a text node uses.
#[derive(Clone, Copy)]
enum Tone {
    Primary,
    Secondary,
    Readout,
    Lit,
}

/// A backdrop card that drifts behind the HUD.
#[derive(Component)]
struct Drift {
    origin: Vec2,
    phase: f32,
}

/// A specimen held in one interaction state, whatever the pointer does.
#[derive(Component, Clone, Copy)]
struct Pinned(HudInteraction);

/// The live slider's display and its value readout.
#[derive(Component)]
struct LiveSlider {
    readout: Entity,
}

/// The node holding every panel, measured to fit the window.
#[derive(Component)]
struct GalleryContent;

/// A lamp lit while a live toggle is on.
#[derive(Component)]
struct ToggleLamp(Entity);

/// The UI scale being tried for the current window size.
#[derive(Resource, Default)]
struct Fit {
    window: Vec2,
}

/// Space around the gallery, in logical pixels.
const MARGIN: f32 = 20.0;
/// Smallest UI scale the fit tries.
const MIN_SCALE: f32 = 0.3;
/// Step between the scales the fit tries.
const SCALE_STEP: f32 = 0.05;

fn main() {
    let options = Options::parse();
    let mut resolution = WindowResolution::new(1440, 900);
    if let Some(scale) = options.scale {
        resolution = resolution.with_scale_factor_override(scale);
    }
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "HUD gallery".into(),
                resolution,
                ..default()
            }),
            ..default()
        }))
        .add_plugins(HudStylePlugin {
            user_theme_path: options.theme.clone(),
        })
        .insert_resource(options)
        .init_resource::<Fit>()
        .add_systems(Startup, (apply_preset, spawn_gallery).chain())
        .add_systems(PreUpdate, pin_states.after(HudStateSystems))
        .add_systems(
            Update,
            (
                drift,
                toggle_preset,
                restyle_text,
                fit_gallery,
                engage_caps,
                sweep_live_slider,
                light_toggle_lamps,
            ),
        )
        .run();
}

fn apply_preset(options: Res<Options>, mut theme: ResMut<HudTheme>) {
    let Some(id) = options.preset.as_deref() else {
        return;
    };
    match ThemeRegistry::get(id) {
        Some(preset) => *theme = HudTheme(preset),
        None => eprintln!("Unknown preset {id}"),
    }
}

fn toggle_preset(keys: Res<ButtonInput<KeyCode>>, mut theme: ResMut<HudTheme>) {
    if !keys.just_pressed(KeyCode::KeyT) {
        return;
    }
    let next = if theme.preset_id == DEFAULT_PRESET_ID {
        CLASSIC_PRESET_ID
    } else {
        DEFAULT_PRESET_ID
    };
    if let Some(preset) = ThemeRegistry::get(next) {
        *theme = HudTheme(preset);
    }
}

/// Hold specimens in their pinned state, whatever Bevy reports.
fn pin_states(mut specimens: Query<(&Pinned, &mut HudInteraction)>) {
    for (pinned, mut state) in &mut specimens {
        state.set_if_neq(pinned.0);
    }
}

/// Try smaller UI scales until the gallery fits the window, starting over
/// at full size whenever the window's logical size changes.
fn fit_gallery(
    window: Single<&Window, With<PrimaryWindow>>,
    mut ui_scale: ResMut<UiScale>,
    mut fit: ResMut<Fit>,
    content: Single<(&ComputedNode, &Children), With<GalleryContent>>,
    nodes: Query<&ComputedNode>,
) {
    let size = Vec2::new(window.width(), window.height());
    if size != fit.window {
        fit.window = size;
        ui_scale.0 = 1.0;
        return;
    }
    let (node, children) = *content;
    let units = |node: &ComputedNode| node.size() * node.inverse_scale_factor();
    let available = size / ui_scale.0 - Vec2::splat(2.0 * MARGIN);
    let widest = nodes
        .iter_many(children)
        .map(|child| units(child).x)
        .fold(0.0, f32::max);
    let overflows = units(node).y > available.y + 0.5 || widest > available.x + 0.5;
    if overflows && ui_scale.0 > MIN_SCALE {
        ui_scale.0 = (ui_scale.0 - SCALE_STEP).max(MIN_SCALE);
    }
}

fn tone_color(theme: &Theme, tone: Tone) -> Color {
    ui_color(match tone {
        Tone::Primary => theme.ink.primary,
        Tone::Secondary => theme.ink.secondary,
        Tone::Readout => theme.meter.matrix.readout,
        Tone::Lit => theme.search.highlight,
    })
}

fn restyle_text(
    theme: Res<HudTheme>,
    fonts: Res<HudFonts>,
    mut texts: Query<(Ref<Ink>, &mut TextFont, &mut TextColor)>,
    mut backdrop: Query<&mut BackgroundGradient, Without<Drift>>,
) {
    for (ink, mut font, mut color) in &mut texts {
        if theme.is_changed() || ink.is_added() {
            *font = fonts.text_font(&theme, ink.role);
            color.0 = tone_color(&theme, ink.tone);
        }
    }
    if theme.is_changed() {
        for mut gradient in &mut backdrop {
            *gradient = void_gradient(&theme);
        }
    }
}

/// A live cap switches when Bevy reports a press on it, as the viewer's
/// buttons do.
fn engage_caps(mut caps: Query<(&Interaction, &mut CapButton, Has<Pinned>), Changed<Interaction>>) {
    for (interaction, mut cap, pinned) in &mut caps {
        if *interaction == Interaction::Pressed && !cap.disabled && !pinned {
            cap.engaged = !cap.engaged;
        }
    }
}

/// Sweep the live slider through its range, through the display's setter.
fn sweep_live_slider(
    time: Res<Time>,
    mut sliders: Query<(&LiveSlider, &mut DotMatrix)>,
    mut texts: Query<&mut Text>,
) {
    let fraction = 0.5 + 0.4 * (time.elapsed_secs() * 0.6).sin();
    for (slider, mut display) in &mut sliders {
        if set_slider_fraction(&mut display, fraction) {
            if let Ok(mut text) = texts.get_mut(slider.readout) {
                text.0 = format!("{:.0}", fraction * 100.0);
            }
        }
    }
}

fn light_toggle_lamps(
    toggles: Query<&HudToggle>,
    mut lamps: Query<(&ToggleLamp, &mut StatusLamp)>,
) {
    for (source, mut lamp) in &mut lamps {
        if let Ok(toggle) = toggles.get(source.0) {
            if lamp.lit != toggle.on {
                lamp.lit = toggle.on;
            }
        }
    }
}

fn void_gradient(theme: &Theme) -> BackgroundGradient {
    let void = theme.void.background;
    BackgroundGradient::from(LinearGradient::to_bottom(vec![
        ui_color(void.top).into(),
        ui_color(void.bottom).into(),
    ]))
}

fn text(commands: &mut ChildSpawnerCommands, value: &str, role: TextRole, tone: Tone) {
    text_entity(commands, value, role, tone);
}

fn text_entity(
    commands: &mut ChildSpawnerCommands,
    value: &str,
    role: TextRole,
    tone: Tone,
) -> Entity {
    commands
        .spawn((
            Text::new(value),
            TextFont::default(),
            TextColor::default(),
            Ink { role, tone },
        ))
        .id()
}

fn spawn_gallery(mut commands: Commands, theme: Res<HudTheme>) {
    commands.spawn(Camera2d);
    commands
        .spawn((
            Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                padding: UiRect::all(Val::Px(MARGIN)),
                align_items: AlignItems::FlexEnd,
                ..default()
            },
            void_gradient(&theme),
        ))
        .with_children(|root| {
            spawn_backdrop(root);
            root.spawn((
                Node {
                    width: Val::Percent(100.0),
                    flex_wrap: FlexWrap::Wrap,
                    align_items: AlignItems::FlexEnd,
                    align_content: AlignContent::FlexEnd,
                    column_gap: Val::Px(14.0),
                    row_gap: Val::Px(14.0),
                    ..default()
                },
                GalleryContent,
            ))
            .with_children(|content| {
                content
                    .spawn(Node {
                        flex_direction: FlexDirection::Column,
                        row_gap: Val::Px(14.0),
                        ..default()
                    })
                    .with_children(|stack| {
                        spawn_panel(stack);
                        spawn_dock(stack);
                    });
                spawn_controls_panel(content);
            });
        });
}

#[allow(clippy::disallowed_methods)]
fn spawn_backdrop(root: &mut ChildSpawnerCommands) {
    let cards = [
        (Vec2::new(120.0, 80.0), Color::srgb(0.85, 0.42, 0.36)),
        (Vec2::new(480.0, 260.0), Color::srgb(0.35, 0.75, 0.40)),
        (Vec2::new(820.0, 120.0), Color::srgb(0.45, 0.35, 0.85)),
        (Vec2::new(300.0, 520.0), Color::srgb(0.25, 0.60, 0.90)),
        (Vec2::new(640.0, 600.0), Color::srgb(0.90, 0.75, 0.30)),
        (Vec2::new(1100.0, 420.0), Color::srgb(0.85, 0.35, 0.75)),
    ];
    for (index, (origin, color)) in cards.into_iter().enumerate() {
        root.spawn((
            Node {
                position_type: PositionType::Absolute,
                width: Val::Px(150.0),
                height: Val::Px(110.0),
                border_radius: BorderRadius::all(Val::Px(8.0)),
                ..default()
            },
            BackgroundColor(color),
            Drift {
                origin,
                phase: index as f32 * 1.3,
            },
        ));
    }
}

fn drift(time: Res<Time>, mut cards: Query<(&Drift, &mut Node)>) {
    let t = time.elapsed_secs() * 0.35;
    for (card, mut node) in &mut cards {
        let offset = Vec2::new(
            (t + card.phase).sin() * 160.0,
            (t * 0.8 + card.phase).cos() * 90.0,
        );
        let position = card.origin + offset;
        node.left = Val::Px(position.x);
        node.top = Val::Px(position.y);
    }
}

const PANEL_WIDTH: f32 = 724.0;
const CONTROLS_WIDTH: f32 = 560.0;

/// A panel heading: an engraved title and a grille filling the rest.
fn panel_head(panel: &mut ChildSpawnerCommands, title: &str) {
    panel
        .spawn(Node {
            height: Val::Px(28.0),
            align_items: AlignItems::Center,
            column_gap: Val::Px(14.0),
            padding: UiRect::left(Val::Px(8.0)),
            ..default()
        })
        .with_children(|head| {
            head.spawn(EngravedLabel::new(title));
            head.spawn((
                Node {
                    flex_grow: 1.0,
                    height: Val::Px(14.0),
                    margin: UiRect::right(Val::Px(48.0)),
                    ..default()
                },
                GrilleSlot { edge_fade: 0.15 },
            ));
        });
}

fn panel<'a>(stack: &'a mut ChildSpawnerCommands, width: f32) -> EntityCommands<'a> {
    stack.spawn((
        Node {
            width: Val::Px(width),
            flex_direction: FlexDirection::Column,
            padding: UiRect::new(Val::Px(14.0), Val::Px(14.0), Val::Px(12.0), Val::Px(12.0)),
            row_gap: Val::Px(10.0),
            ..default()
        },
        Chassis::panel(),
        chassis_drop_shadow(),
    ))
}

fn spawn_panel(stack: &mut ChildSpawnerCommands) {
    panel(stack, PANEL_WIDTH).with_children(|panel| {
        panel_head(panel, "Axis & search patchbay");
        panel
            .spawn(Node {
                column_gap: Val::Px(14.0),
                ..default()
            })
            .with_children(|grid| {
                spawn_axes_tray(grid);
                spawn_search_tray(grid);
            });
        panel
            .spawn(Node {
                column_gap: Val::Px(10.0),
                padding: UiRect::left(Val::Px(8.0)),
                ..default()
            })
            .with_children(|foot| {
                text(
                    foot,
                    "Glyphs ↔ é ü 日本 — …",
                    TextRole::Body,
                    Tone::Secondary,
                );
                text(foot, "↔ é ü 日本 — …", TextRole::Mono, Tone::Secondary);
                text(foot, "↔ é ü — 0.9", TextRole::Label, Tone::Secondary);
            });
    });
}

/// A section tray. Trays that grow share their row by `grow` alone; the
/// others keep their content size.
fn tray<'a>(grid: &'a mut ChildSpawnerCommands, grow: f32) -> EntityCommands<'a> {
    let basis = if grow > 0.0 { Val::Px(0.0) } else { Val::Auto };
    grid.spawn((
        Node {
            flex_grow: grow,
            flex_basis: basis,
            flex_direction: FlexDirection::Column,
            padding: UiRect::all(Val::Px(12.0)),
            row_gap: Val::Px(10.0),
            ..default()
        },
        Chassis::tray(),
    ))
}

fn row<'a>(parent: &'a mut ChildSpawnerCommands, gap: f32) -> EntityCommands<'a> {
    parent.spawn(Node {
        column_gap: Val::Px(gap),
        row_gap: Val::Px(gap),
        flex_wrap: FlexWrap::Wrap,
        align_items: AlignItems::Center,
        ..default()
    })
}

fn spawn_axes_tray(grid: &mut ChildSpawnerCommands) {
    tray(grid, 1.2).with_children(|tray| {
        tray.spawn(EngravedLabel::new("Axes").with_ink(LabelInk::Header));
        row(tray, 8.0).with_children(|row| {
            spawn_key(row, "PCA 3D", HudKey::raised(), None);
            row.spawn((
                Node {
                    flex_grow: 1.0,
                    height: Val::Px(30.0),
                    align_items: AlignItems::Center,
                    padding: UiRect::horizontal(Val::Px(12.0)),
                    ..default()
                },
                Chassis::well(),
            ))
            .with_children(|well| text(well, "warm sunlit", TextRole::Body, Tone::Primary));
        });
        labelled_meter(tray, "PC1", DotMatrix::meter(0.243), "24.3%");
        labelled_meter(tray, "VAR", variance_bars(), "51.8%");
        labelled_meter(tray, "LIVE", spark_meter(), "88 ms");
    });
}

fn labelled_meter(tray: &mut ChildSpawnerCommands, label: &str, matrix: DotMatrix, value: &str) {
    row(tray, 10.0).with_children(|row| {
        row.spawn(Node {
            width: Val::Px(40.0),
            ..default()
        })
        .with_children(|cell| text(cell, label, TextRole::Mono, Tone::Primary));
        row.spawn((
            Node {
                flex_grow: 1.0,
                height: Val::Px(18.0),
                ..default()
            },
            matrix,
        ));
        text(row, value, TextRole::Mono, Tone::Readout);
    });
}

/// Three variance segments in the ramp's tones, separated by dark columns.
fn variance_bars() -> DotMatrix {
    let segments = [(0, 12), (1, 8), (2, 6)];
    let mut levels = Vec::new();
    for (tone, width) in segments {
        levels.extend(std::iter::repeat_n(ColumnLevel { level: 1.0, tone }, width));
        levels.push(ColumnLevel { level: 0.0, tone });
    }
    levels.extend(std::iter::repeat_n(
        ColumnLevel {
            level: 0.0,
            tone: 0,
        },
        24,
    ));
    DotMatrix::levels(levels)
}

/// A spark meter: per-column heights.
fn spark_meter() -> DotMatrix {
    let levels = (0..40)
        .map(|column| {
            let x = column as f32 * 0.45;
            let level = 0.5 + 0.35 * x.sin() + 0.15 * (x * 2.7).cos();
            ColumnLevel {
                level,
                tone: if level > 0.8 { 0 } else { 1 },
            }
        })
        .collect();
    DotMatrix::levels(levels)
}

fn spawn_search_tray(grid: &mut ChildSpawnerCommands) {
    tray(grid, 1.0).with_children(|tray| {
        tray.spawn(EngravedLabel::new("Semantic search").with_ink(LabelInk::Header));
        fader(tray, "Cutaway slice", 2.0, 8.0, None);
        let hovered = HudInteraction {
            hovered: true,
            ..default()
        };
        fader(tray, "Top K", 25.0, 50.0, Some(hovered));
    });
}

/// A labelled slider display showing `value` of `0..=max`, with a value
/// readout; pinned to `state` if given. Returns the display and the readout.
fn fader(
    tray: &mut ChildSpawnerCommands,
    label: &str,
    value: f32,
    max: f32,
    state: Option<HudInteraction>,
) -> (Entity, Entity) {
    let mut ids = (Entity::PLACEHOLDER, Entity::PLACEHOLDER);
    tray.spawn(Node {
        flex_direction: FlexDirection::Column,
        row_gap: Val::Px(7.0 - NEEDLE_OVERHANG_PX),
        ..default()
    })
    .with_children(|fader| {
        let head = fader
            .spawn(Node {
                justify_content: JustifyContent::SpaceBetween,
                ..default()
            })
            .id();
        let mut display = fader.spawn((
            Node {
                height: Val::Px(24.0 + 2.0 * NEEDLE_OVERHANG_PX),
                ..default()
            },
            DotMatrix::slider(value / max),
        ));
        pin(&mut display, state);
        ids.0 = display.id();
        fader.commands().entity(head).with_children(|head| {
            text(head, label, TextRole::Control, Tone::Secondary);
            ids.1 = text_entity(head, &format!("{value:.0}"), TextRole::Mono, Tone::Readout);
        });
    });
    ids
}

/// A key with a label, pinned to `state` if given.
fn spawn_key(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    key: HudKey,
    state: Option<HudInteraction>,
) -> Entity {
    spawn_key_with(parent, label, key, state, false)
}

/// A key with a label and, if `pip`, a selection lamp before it.
fn spawn_key_with(
    parent: &mut ChildSpawnerCommands,
    label: &str,
    key: HudKey,
    state: Option<HudInteraction>,
    pip: bool,
) -> Entity {
    let mut entity = parent.spawn((
        Node {
            height: Val::Px(26.0),
            padding: UiRect::horizontal(Val::Px(12.0)),
            column_gap: Val::Px(7.0),
            justify_content: JustifyContent::Center,
            align_items: AlignItems::Center,
            ..default()
        },
        key,
    ));
    entity.with_children(|key| {
        if pip {
            key.spawn((
                Node {
                    width: Val::Px(4.0),
                    height: Val::Px(4.0),
                    ..default()
                },
                HudKeyPip,
            ));
        }
        key.spawn((Text::new(label), HudKeyLabel));
    });
    pin(&mut entity, state);
    entity.id()
}

/// Pin a specimen to `state`, if given.
fn pin(entity: &mut EntityCommands, state: Option<HudInteraction>) {
    if let Some(state) = state {
        entity.insert((Pinned(state), state));
    }
}

/// The states every interactive specimen row shows, with captions: a pinned
/// hover and press, and whether the spec is disabled.
fn states() -> [(&'static str, HudInteraction, bool); 4] {
    let state = |hovered, pressed| HudInteraction { hovered, pressed };
    [
        ("Idle", state(false, false), false),
        ("Hover", state(true, false), false),
        ("Press", state(true, true), false),
        ("Off", state(false, false), true),
    ]
}

fn spawn_controls_panel(content: &mut ChildSpawnerCommands) {
    panel(content, CONTROLS_WIDTH).with_children(|panel| {
        panel_head(panel, "Control primitives");
        tray(panel, 0.0).with_children(|tray| {
            tray.spawn(EngravedLabel::new("Keys").with_ink(LabelInk::Header));
            spawn_key_row(tray, HudKey::flat());
            spawn_key_row(tray, HudKey::raised());
            row(tray, 6.0).with_children(|row| {
                for (accent, name) in [
                    (HudAccent::Hardware, "Select"),
                    (HudAccent::Search, "Copper"),
                ] {
                    let selected = HudKey::flat().with_accent(accent).with_selected(true);
                    for (caption, state, off) in states() {
                        let label = format!("{name} {caption}");
                        if matches!(caption, "Idle" | "Hover" | "Off") {
                            spawn_key(row, &label, selected.with_disabled(off), Some(state));
                        }
                    }
                }
            });
        });
        tray(panel, 0.0).with_children(spawn_switch_tray);
        tray(panel, 0.0).with_children(spawn_live_tray);
    });
}

fn spawn_key_row(tray: &mut ChildSpawnerCommands, key: HudKey) {
    row(tray, 6.0).with_children(|row| {
        for (caption, state, off) in states() {
            spawn_key(row, caption, key.with_disabled(off), Some(state));
        }
    });
}

fn spawn_segmented(
    parent: &mut ChildSpawnerCommands,
    labels: &[&str],
    group: HudSegmented,
) -> Entity {
    parent
        .spawn((
            Node {
                padding: UiRect::all(Val::Px(3.0)),
                column_gap: Val::Px(3.0),
                ..default()
            },
            group,
        ))
        .with_children(|seg| {
            for (index, label) in labels.iter().enumerate() {
                let key = spawn_key_with(seg, label, HudKey::flat(), None, true);
                seg.commands().entity(key).insert(HudSegment(index));
            }
        })
        .id()
}

fn spawn_switch_tray(tray: &mut ChildSpawnerCommands) {
    tray.spawn(EngravedLabel::new("Segments, switches, lamps").with_ink(LabelInk::Header));
    row(tray, 10.0).with_children(|row| {
        spawn_segmented(
            row,
            &["t-SNE 3D", "PCA 3D", "Text Axes"],
            HudSegmented {
                selected: 2,
                accent: HudAccent::Hardware,
                disabled: false,
            },
        );
        spawn_segmented(
            row,
            &["Highlight", "Filter", "Place"],
            HudSegmented {
                selected: 0,
                accent: HudAccent::Search,
                disabled: false,
            },
        );
        spawn_segmented(
            row,
            &["Off", "Gate"],
            HudSegmented {
                selected: 1,
                accent: HudAccent::Hardware,
                disabled: true,
            },
        );
    });
    row(tray, 14.0).with_children(|row| {
        for on in [false, true] {
            for (caption, state, disabled) in states() {
                captioned(row, caption, |cell| {
                    let spec = HudToggle {
                        on,
                        disabled,
                        ..default()
                    };
                    let mut toggle = cell.spawn((toggle_node(), spec));
                    pin(&mut toggle, Some(state));
                });
            }
        }
    });
    row(tray, 12.0).with_children(|row| {
        let tones = [
            (LampTone::Hardware, "HW"),
            (LampTone::Search, "SRCH"),
            (LampTone::Highlight, "SEL"),
            (LampTone::Live, "LIVE"),
            (LampTone::Info, "INFO"),
            (LampTone::Ok, "OK"),
            (LampTone::Warning, "WARN"),
            (LampTone::Error, "ERR"),
        ];
        for (tone, caption) in tones {
            captioned(row, caption, |cell| {
                cell.spawn(Node {
                    column_gap: Val::Px(6.0),
                    ..default()
                })
                .with_children(|pair| {
                    for lit in [true, false] {
                        pair.spawn((lamp_node(), StatusLamp { tone, lit }));
                    }
                });
            });
        }
    });
}

fn toggle_node() -> Node {
    Node {
        width: Val::Px(38.0),
        height: Val::Px(20.0),
        ..default()
    }
}

fn lamp_node() -> Node {
    Node {
        width: Val::Px(6.0),
        height: Val::Px(6.0),
        ..default()
    }
}

/// A specimen above a small engraved caption.
fn captioned(
    row: &mut ChildSpawnerCommands,
    caption: &str,
    specimen: impl FnOnce(&mut ChildSpawnerCommands),
) {
    row.spawn(Node {
        flex_direction: FlexDirection::Column,
        align_items: AlignItems::Center,
        row_gap: Val::Px(6.0),
        ..default()
    })
    .with_children(|cell| {
        specimen(cell);
        cell.spawn(EngravedLabel::new(caption).with_ink(LabelInk::Muted));
    });
}

fn spawn_live_tray(tray: &mut ChildSpawnerCommands) {
    tray.spawn(EngravedLabel::new("Live").with_ink(LabelInk::Header));
    row(tray, 12.0).with_children(|row| {
        spawn_segmented(row, &["One", "Two", "Three"], HudSegmented::default());
        let toggle = row.spawn((toggle_node(), HudToggle::default())).id();
        row.spawn((lamp_node(), StatusLamp::default(), ToggleLamp(toggle)));
        spawn_key(row, "Apply", HudKey::raised(), None);
    });
    let (display, readout) = fader(tray, "Live slider", 40.0, 100.0, None);
    tray.commands()
        .entity(display)
        .insert((LiveSlider { readout }, HudInteraction::default()));
}

fn spawn_dock(stack: &mut ChildSpawnerCommands) {
    stack
        .spawn((
            Node {
                width: Val::Px(PANEL_WIDTH),
                height: Val::Px(96.0),
                align_items: AlignItems::Center,
                padding: UiRect::horizontal(Val::Px(14.0)),
                column_gap: Val::Px(14.0),
                ..default()
            },
            Chassis::dock(),
            chassis_drop_shadow(),
        ))
        .with_children(|dock| {
            spawn_readout(dock);
            dock.spawn((
                Node {
                    width: Val::Px(26.0),
                    height: Val::Px(52.0),
                    ..default()
                },
                GrilleSlot::default(),
            ));
            let hover = HudInteraction {
                hovered: true,
                ..default()
            };
            let cap = |engaged, accent, led| CapButton {
                engaged,
                open: false,
                accent,
                led,
                disabled: false,
            };
            let menu = CapButton {
                open: true,
                ..default()
            };
            let caps = [
                (
                    "Billboards",
                    "#",
                    cap(true, HudAccent::Hardware, Some(CapLed::On)),
                    None,
                ),
                (
                    "Folders",
                    "/",
                    cap(false, HudAccent::Hardware, Some(CapLed::Off)),
                    Some(hover),
                ),
                (
                    "Search",
                    "?",
                    cap(true, HudAccent::Search, Some(CapLed::On)),
                    None,
                ),
                (
                    "Undo",
                    "<",
                    CapButton {
                        disabled: true,
                        ..cap(false, HudAccent::Hardware, None)
                    },
                    Some(HudInteraction::default()),
                ),
                ("Menu", "=", menu, None),
            ];
            for (label, icon, cap, state) in caps {
                spawn_cap(dock, label, icon, cap, state);
            }
        });
}

fn spawn_readout(dock: &mut ChildSpawnerCommands) {
    dock.spawn((
        Node {
            width: Val::Px(240.0),
            height: Val::Px(62.0),
            align_items: AlignItems::Center,
            padding: UiRect::horizontal(Val::Px(16.0)),
            column_gap: Val::Px(12.0),
            ..default()
        },
        Chassis::well().with_radius(22.0),
    ))
    .with_children(|well| {
        text(well, "19.2", TextRole::Display, Tone::Readout);
        well.spawn(Node {
            flex_direction: FlexDirection::Column,
            ..default()
        })
        .with_children(|units| {
            text(units, "u/s", TextRole::Mono, Tone::Primary);
            units.spawn(EngravedLabel::new("Cruise"));
        });
        text(well, "52 fps", TextRole::Mono, Tone::Lit);
    });
}

fn spawn_cap(
    dock: &mut ChildSpawnerCommands,
    label: &str,
    icon: &str,
    cap: CapButton,
    state: Option<HudInteraction>,
) {
    dock.spawn(Node {
        width: Val::Px(66.0),
        flex_direction: FlexDirection::Column,
        align_items: AlignItems::Center,
        row_gap: Val::Px(7.0),
        ..default()
    })
    .with_children(|unit| {
        let mut seat = unit.spawn((
            Node {
                width: Val::Px(52.0),
                height: Val::Px(52.0),
                justify_content: JustifyContent::Center,
                align_items: AlignItems::Center,
                ..default()
            },
            cap,
        ));
        seat.with_children(|seat| text(seat, icon, TextRole::Title, Tone::Primary));
        pin(&mut seat, state);
        text(unit, label, TextRole::Control, Tone::Primary);
    });
}
