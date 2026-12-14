use super::*;
use spatial_api::{
    TargetAxes, TargetDirectionSpec, TargetRunRef, TargetSessionInfo, TargetStateSummary,
};
const MAX_SAVED: usize = 12;

pub struct Editor {
    pub point_key: String,
    pub space: Option<String>,
    pub visible: bool,
    pub show_neighbors: bool,
    pub waiting_for_texture: bool,
    pub info: Option<TargetSessionInfo>,
    pub axes: TargetAxes,
    pub summary: Option<TargetStateSummary>,
    pub rows: Vec<TargetDirectionSpec>,
    pub force: f64,
    pub error: Option<String>,
    pub edited_at: Option<std::time::Instant>,
    next_id: u64,
}
impl Editor {
    pub fn new(point_key: String) -> Self {
        Self {
            point_key,
            space: None,
            visible: true,
            show_neighbors: false,
            waiting_for_texture: false,
            info: None,
            axes: default(),
            summary: None,
            force: 1.,
            rows: vec![TargetDirectionSpec {
                id: 1,
                frame_revision: 1,
                direction_xyz: [1., 0., 0.],
                weight: 1.,
            }],
            next_id: 2,
            error: None,
            edited_at: None,
        }
    }
    pub fn live(&self) -> &TargetDirectionSpec {
        self.rows.last().unwrap()
    }
    pub fn set_direction(&mut self, direction: [f64; 3]) {
        self.rows.last_mut().unwrap().direction_xyz = direction;
        self.error = None;
    }
    pub fn ready(&self) -> bool {
        self.error.is_none()
            && self
                .info
                .as_ref()
                .is_some_and(|i| i.switch_to_image_space.is_none() && self.axes == i.axes)
            && self.summary.as_ref().is_some_and(|s| {
                (s.recipe.force - self.force).abs() < 1e-12
                    && s.recipe.directions.len() == self.rows.len()
                    && s.recipe.directions.iter().zip(&self.rows).all(|(a, b)| {
                        a.id == b.id
                            && a.frame_revision == b.frame_revision
                            && (a.weight - b.weight).abs() < 1e-12
                            && a.direction_xyz
                                .iter()
                                .zip(b.direction_xyz)
                                .all(|(x, y)| (x - y).abs() < 1e-12)
                    })
            })
    }
    fn readout(&self) -> String {
        if let Some(error) = &self.error {
            return ellipsize(error, 80);
        }
        let Some(i) = &self.info else {
            return "Opening image space…".into();
        };
        if i.switch_to_image_space.is_some() {
            return "Select the image encoder to continue.".into();
        }
        if self.waiting_for_texture {
            return "Waiting for seed image…".into();
        }
        let title = format!(
            "{} · {} · mean {:.1}° · rings 1/2/3×",
            i.axes.sampler,
            ellipsize(&i.space_label, 14),
            i.mean_neighbor_angle.to_degrees()
        );
        let Some(s) = &self.summary else { return title };
        let floor = s
            .match_floor
            .map_or("—".into(), |v| format!("{:.1}%", v * 100.));
        let warning = s
            .statuses
            .iter()
            .find_map(|d| d.warning.as_deref())
            .unwrap_or("");
        format!(
            "{title}\n{:.1}° · {:.2}× · floor {floor}  {warning}",
            s.effective_angle_rad.to_degrees(),
            s.effective_force
        )
    }
}
impl Panel {
    pub fn can_target(&self, eligible: bool) -> bool {
        self.available() && self.offer.semantic_target && eligible
    }
    pub fn open_target(&mut self, key: String) {
        self.preview = None;
        self.target = Some(Editor::new(key));
    }
    pub fn target_ref(&self) -> Option<TargetRunRef> {
        let target = self
            .target
            .as_ref()
            .filter(|t| self.can_target(true) && t.ready())?;
        Some(TargetRunRef {
            target_id: target.info.as_ref()?.target_id.clone(),
            revision: target.summary.as_ref()?.target_revision,
        })
    }
    pub fn targeting(&self) -> bool {
        self.can_target(true) && self.target.as_ref().is_some_and(|t| t.visible)
    }
}

#[derive(Component)]
pub struct TargetView;
#[derive(Component)]
pub enum Section {
    Controls,
    Review,
    Weight(usize),
    Saved(usize),
}
#[derive(Component, Clone, Copy, PartialEq, Eq)]
pub enum Slider {
    Axis(usize),
    Weight(usize),
    Force,
}
#[derive(Component)]
pub struct Fill(Slider);
impl Slider {
    fn fraction(self, t: &Editor) -> f64 {
        match self {
            Self::Axis(i) => (t.live().direction_xyz[i] + 1.) * 0.5,
            Self::Force => t.force / 5.,
            Self::Weight(i) => t.rows.get(i).map_or(0., |d| d.weight),
        }
    }
    fn set(self, t: &mut Editor, x: f64) {
        let x = (x.clamp(0., 1.) * 200.).round() / 200.;
        match self {
            Self::Axis(i) => t.rows.last_mut().unwrap().direction_xyz[i] = 2. * x - 1.,
            Self::Force => t.force = x * 5.,
            Self::Weight(i) => t.rows[i].weight = x,
        }
        t.error = None;
    }
    pub(super) fn label(self, t: &Editor) -> String {
        match self {
            Self::Axis(i) => format!("{}   {:+.2}", ["X", "Y", "Z"][i], t.live().direction_xyz[i]),
            Self::Force => format!("Force  {:.2}×", t.force),
            Self::Weight(_) => format!("Weight  {:.2}", self.fraction(t)),
        }
    }
}
fn slider(parent: &mut ChildSpawnerCommands, kind: Slider) {
    parent
        .spawn((
            Node {
                width: Val::Percent(100.),
                height: Val::Px(26.),
                column_gap: Val::Px(8.),
                align_items: AlignItems::Center,
                ..default()
            },
            Section::Weight(match kind {
                Slider::Weight(i) => i,
                _ => usize::MAX,
            }),
        ))
        .with_children(|row| {
            row.spawn((
                Text::default(),
                Label::Value(kind),
                MenuText::body(MenuInk::SECONDARY),
                Node {
                    width: Val::Px(112.),
                    ..default()
                },
            ));
            row.spawn((
                Button,
                kind,
                RelativeCursorPosition::default(),
                Node {
                    flex_grow: 1.,
                    height: Val::Px(18.),
                    ..default()
                },
                BackgroundColor(Color::srgb(0.11, 0.16, 0.19)),
            ))
            .with_child((
                Fill(kind),
                Node {
                    height: Val::Percent(100.),
                    ..default()
                },
                BackgroundColor(Color::srgb(0.23, 0.72, 0.7)),
            ));
        });
}
pub(super) fn spawn(cols: &mut ChildSpawnerCommands) {
    let mut controls = cols.spawn((
        Section::Controls,
        Node {
            display: Display::None,
            width: Val::Percent(46.),
            min_width: Val::Px(0.),
            flex_direction: FlexDirection::Column,
            ..default()
        },
    ));
    controls.with_children(|column| {
        spawn_menu_body(column, PauseScreen::Discover, |body| {
            spawn_tray(body, Some("Live direction")).with_children(|tray| {
                for i in 0..3 {
                    slider(tray, Slider::Axis(i));
                }
                slider(tray, Slider::Force);
                key(tray, Action::Sampler, Label::Sampler);
                spawn_menu_key(tray, ViewerUiButton::Discover(Action::Add), "Add direction");
                for i in 0..3 {
                    tray.spawn(Node {
                        column_gap: Val::Px(5.),
                        width: Val::Percent(100.),
                        ..default()
                    })
                    .with_children(|row| {
                        for j in [i * 2, i * 2 + 1] {
                            spawn_key(
                                row,
                                HudKey::flat(),
                                Node {
                                    min_width: Val::Px(0.),
                                    flex_basis: Val::Px(0.),
                                    flex_grow: 1.,
                                    ..key_node()
                                },
                                (
                                    ViewerUiButton::Discover(Action::Pole(j)),
                                    TextEntryBox(TextEntryTarget::TargetPole(j)),
                                ),
                                (Text::default(), Label::Pole(j)),
                            );
                        }
                    });
                }
                for i in 0..=MAX_SAVED {
                    tray.spawn((
                        Section::Saved(i),
                        Node {
                            width: Val::Percent(100.),
                            flex_direction: FlexDirection::Column,
                            ..default()
                        },
                    ))
                    .with_children(|row| {
                        key(row, Action::Delete(i), Label::Row(i));
                        slider(row, Slider::Weight(i));
                    });
                }
            });
        });
    });
    let mut view = spawn_source_tray(cols, "Target · drag the sphere to aim, outside to orbit");
    view.insert(Section::Controls)
        .entry::<Node>()
        .and_modify(|mut n| {
            n.display = Display::None;
            n.min_width = Val::Px(0.);
        });
    view.with_children(|tray| {
        tray.spawn((
            TargetView,
            ImageNode::default(),
            RelativeCursorPosition::default(),
            Interaction::default(),
            Node {
                width: Val::Percent(100.),
                min_height: Val::Px(0.),
                flex_basis: Val::Px(0.),
                flex_grow: 1.,
                overflow: Overflow::clip(),
                ..default()
            },
        ));
        line(tray, Label::Target);
        key(tray, Action::Switch, Label::Switch);
        spawn_menu_key(tray, ViewerUiButton::Discover(Action::Retry), "Retry");
        key(tray, Action::Neighbors, Label::Neighbors);
        spawn_menu_key(
            tray,
            ViewerUiButton::Discover(Action::Review),
            "Discover from target",
        );
    });
}
pub(super) fn input(panel: &mut Panel, entry: &mut TextEntry, a: Action) {
    let Some(t) = &mut panel.target else { return };
    match a {
        Action::Sampler => {
            if let Some(base) = t.info.as_ref().and_then(|i| i.recipe.frames.first()) {
                entry.cancel();
                t.axes = if t.axes.sampler == "PCA" {
                    base.clone()
                } else {
                    TargetAxes {
                        sampler: "PCA".into(),
                        ..default()
                    }
                };
                t.error = None;
            }
        }
        Action::Retry => t.error = None,
        Action::Pole(i) => entry.begin(TextEntryTarget::TargetPole(i), t.axes.poles()[i]),
        Action::Add => {
            t.rows.push(TargetDirectionSpec {
                id: t.next_id,
                frame_revision: t.live().frame_revision,
                direction_xyz: [0.; 3],
                weight: 1.,
            });
            t.next_id += 1;
        }
        Action::Delete(i) if i + 1 < t.rows.len() => {
            t.rows.remove(i);
            if t.rows.len() == 1 {
                t.rows[0].weight = 1.;
            }
            t.error = None;
        }
        Action::Neighbors => t.show_neighbors = !t.show_neighbors,
        Action::Review => {
            t.visible = false;
            entry.cancel();
        }
        Action::EditTarget => t.visible = true,
        Action::Switch => {
            t.space = t.info.take().and_then(|i| i.switch_to_image_space);
        }
        _ => return,
    }
    panel.preview = None;
}
pub(super) fn show(section: &Section, panel: &Panel) -> bool {
    let count = panel.target.as_ref().map_or(0, |t| t.rows.len());
    match section {
        Section::Review => !panel.targeting(),
        Section::Controls => panel.targeting(),
        Section::Saved(i) => *i < count && count > 1,
        Section::Weight(i) => *i == usize::MAX || (*i < count && count > 1),
    }
}
pub(super) fn enabled(t: &Editor, a: Action) -> bool {
    match a {
        Action::Review => t.ready(),
        Action::Add => t.ready() && t.rows.len() <= MAX_SAVED && t.live().direction_xyz != [0.; 3],
        Action::Delete(i) => i + 1 < t.rows.len(),
        Action::Pole(_) => t
            .info
            .as_ref()
            .is_some_and(|i| i.switch_to_image_space.is_none()),
        _ => true,
    }
}
pub fn sliders(
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    entry: Res<TextEntry>,
    (keys, mouse): (ControlInput, UiPointerInput),
    tracks: Query<(&Slider, &RelativeCursorPosition)>,
    mut fills: Query<(&Fill, &mut Node)>,
    mut focus: Local<Option<Slider>>,
) {
    if !pause.discovering() || !panel.targeting() {
        *focus = None;
        return;
    }
    let t = panel.target.as_mut().unwrap();
    if mouse.primary_just_pressed() {
        *focus = tracks
            .iter()
            .find(|(_, c)| c.cursor_over())
            .map(|(s, _)| *s);
    }
    if let Some(s) = *focus {
        if matches!(s,Slider::Weight(i) if t.rows.len()==1 || i>=t.rows.len()) {
            *focus = None;
        } else if mouse.primary_pressed() {
            if let Some(p) = tracks
                .iter()
                .find(|(k, _)| **k == s)
                .and_then(|(_, c)| cursor_fraction(c))
            {
                s.set(t, p.x.into());
            }
        } else if !entry.is_active() {
            let step = i32::from(keys.just_pressed(crate::Action::StepRight))
                - i32::from(keys.just_pressed(crate::Action::StepLeft));
            if step != 0 {
                s.set(t, s.fraction(t) + f64::from(step) * 0.005);
            }
        }
    }
    for (fill, mut n) in &mut fills {
        n.width = Val::Percent((fill.0.fraction(t) * 100.) as f32);
    }
    if !t.ready() {
        panel.preview = None;
    }
}
pub(super) fn label(t: &Editor, l: &Label) -> String {
    match l {
        Label::Sampler => format!("Sampler · {}  ↔", t.axes.sampler),
        Label::Target => t.readout(),
        Label::Neighbors => format!(
            "[{}] Show neighbors",
            if t.show_neighbors { "x" } else { " " }
        ),
        Label::Switch => format!(
            "Switch to {}",
            t.info
                .as_ref()
                .and_then(|i| i.switch_to_image_space.as_deref())
                .unwrap_or_default()
        ),
        Label::Value(k) => k.label(t),
        Label::Pole(i) => format!(
            "{}  {}",
            ["X−", "X+", "Y−", "Y+", "Z−", "Z+"][*i],
            ellipsize(t.axes.poles()[*i], 14)
        ),
        Label::Row(i) => {
            let Some(row) = t.rows.get(*i) else {
                return String::new();
            };
            let axes = t
                .info
                .as_ref()
                .and_then(|info| info.recipe.frames.get(row.frame_revision as usize - 1))
                .map(|a| a.titles.join(" / "))
                .unwrap_or_default();
            let [x, y, z] = row.direction_xyz;
            format!(
                "{}  {}  ({x:.1}, {y:.1}, {z:.1})",
                if *i + 1 == t.rows.len() { "Live" } else { "×" },
                ellipsize(&axes, 20)
            )
        }
        _ => String::new(),
    }
}

#[test]
fn discovery_sampler_restores_base_poles_and_single_weight() {
    let mut panel = Panel::default();
    panel.open_target("seed".into());
    let base = TargetAxes {
        sampler: "UMAP".into(),
        x_neg: "dog".into(),
        x_pos: "cat".into(),
        ..default()
    };
    let t = panel.target.as_mut().unwrap();
    t.axes = base.clone();
    t.info = Some(TargetSessionInfo {
        axes: base.clone(),
        recipe: spatial_api::TargetRecipe {
            frames: vec![base.clone()],
            ..default()
        },
        ..default()
    });
    let mut entry = TextEntry::default();
    input(&mut panel, &mut entry, Action::Sampler);
    let axes = &panel.target.as_ref().unwrap().axes;
    assert_eq!(axes.sampler, "PCA");
    assert_eq!(axes.poles(), [""; 6]);
    input(&mut panel, &mut entry, Action::Sampler);
    assert_eq!(panel.target.as_ref().unwrap().axes, base);
    input(&mut panel, &mut entry, Action::Add);
    let t = panel.target.as_mut().unwrap();
    Slider::Weight(1).set(t, 0.1);
    t.summary = Some(TargetStateSummary {
        recipe: spatial_api::TargetRecipe {
            directions: t.rows.clone(),
            force: 1.,
            ..default()
        },
        ..default()
    });
    assert!(t.ready());
    input(&mut panel, &mut entry, Action::Delete(0));
    let t = panel.target.as_ref().unwrap();
    assert_eq!(t.live().weight, 1.);
    assert!(!t.ready());
}
