//! The same pause overlay and schema form serve both source management and
//! discovery. Job and candidate state belongs to the host.
use super::*;
mod target;
use target::Section;
pub use target::{sliders, Editor, Slider, TargetView};

use crate::menu_style::MenuText;
use spatial_api::{DiscoveryOffer, DiscoveryPreview, DiscoveryState, ReviewItem};
use std::collections::BTreeSet;
const ROWS: usize = 6;
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Action {
    Add,
    Delete(usize),
    Pole(usize),
    Review,
    Neighbors,
    Switch,
    Sampler,
    Retry,
    EditTarget,
    Open,
    Pool(usize),
    Remove(usize),
    MorePools,
    Query,
    Preview,
    Start,
    Cancel,
    Destination,
    Approve,
    Reject,
    Skip,
    Undo,
}
#[derive(Component)]
pub enum Label {
    Target,
    Value(Slider),
    Row(usize),
    Pole(usize),
    Neighbors,
    Switch,
    Sampler,
    Open,
    Pool(usize),
    Query,
    Preview,
    Status,
    Job,
    Item,
    Destination,
}
#[derive(Component)]
pub struct Thumbnail;
#[derive(Component)]
pub struct PreviewFrame;
#[derive(Component)]
pub struct PoolLine(usize);
pub fn fit_thumbnail(
    mut images: Query<(&mut Node, &ChildOf), With<Thumbnail>>,
    frames: Query<&ComputedNode, With<PreviewFrame>>,
) {
    for (mut image, parent) in &mut images {
        let (Ok(frame), Some(ratio)) = (frames.get(parent.parent()), image.aspect_ratio) else {
            continue;
        };
        let available = frame.size() * frame.inverse_scale_factor();
        let height = available.y.min(available.x / ratio).floor();
        let width = (height * ratio).floor();
        if image.width != Val::Px(width) || image.height != Val::Px(height) {
            image.width = Val::Px(width);
            image.height = Val::Px(height);
        }
    }
}
type ReviewVisibility<'w, 's> = Query<
    'w,
    's,
    (
        &'static ComputedNode,
        &'static bevy::ui::UiGlobalTransform,
        &'static bevy::ui::ComputedUiRenderTargetInfo,
        Option<&'static bevy::ui::CalculatedClip>,
        &'static InheritedVisibility,
    ),
    With<Thumbnail>,
>;
fn on_screen(rect: Rect, screen: Rect, clip: Option<Rect>) -> bool {
    rect.size().min_element() > 0.
        && rect.intersect(screen) == rect
        && clip.is_none_or(|clip| rect.intersect(clip) == rect)
}
fn visible(images: &ReviewVisibility) -> bool {
    images
        .iter()
        .any(|(node, transform, target, clip, visibility)| {
            let rect = Rect::from_center_size(transform.translation, node.size());
            let screen = Rect::from_corners(Vec2::ZERO, target.physical_size().as_vec2());
            visibility.get() && on_screen(rect, screen, clip.map(|c| c.clip))
        })
}
#[derive(Resource, Default)]
pub struct Panel {
    pub target: Option<Editor>,
    pub offer: DiscoveryOffer,
    pub pending: usize,
    pub state: Option<DiscoveryState>,
    pub selected: BTreeSet<String>,
    pub query: String,
    pub preview: Option<DiscoveryPreview>,
    pub status: String,
    pub item: Option<ReviewItem>,
    pub shown: Option<String>,
    pub action: Option<Action>,
    pub busy: bool,
    pub destination: Option<String>,
    pub destination_chosen: bool,
    pub resync_saved_selection: bool,
    pub skipped: Vec<String>,
    page: usize,
}
impl Panel {
    pub fn reset_for_session(&mut self) {
        let destination = self.destination.take();
        let destination_chosen = self.destination_chosen;
        *self = Self::default();
        self.destination = destination;
        self.destination_chosen = destination_chosen;
    }
    pub fn available(&self) -> bool {
        !self.offer.crawlers.is_empty()
    }
    pub fn destination(&self) -> Option<&String> {
        self.destination.as_ref().filter(|d| {
            self.state
                .as_ref()
                .is_some_and(|s| s.destinations.contains(d))
        })
    }
    pub fn refresh(&mut self, state: DiscoveryState) {
        if !self.destination_chosen && self.destination.is_none() {
            self.destination = state.destinations.first().cloned();
            self.destination_chosen = self.destination.is_some();
        }
        if self
            .destination
            .as_ref()
            .is_some_and(|d| !state.destinations.contains(d))
        {
            self.destination = None;
        }
        let resync = std::mem::take(&mut self.resync_saved_selection);
        let changed = resync
            || self
                .state
                .as_ref()
                .is_none_or(|s| s.revision != state.revision);
        let selected = state
            .pools
            .iter()
            .filter(|r| {
                self.offer
                    .crawlers
                    .iter()
                    .any(|c| c.plugin_id == r.pool.entry.plugin_id)
                    && if changed && !r.from_catalog {
                        r.pool.enabled
                    } else {
                        self.selected.contains(&r.pool.entry.entry_id)
                    }
            })
            .map(|r| r.pool.entry.entry_id.clone())
            .collect();
        if changed || self.selected != selected {
            self.preview = None;
        }
        self.selected = selected;
        self.page = self.page.min(state.pools.len().saturating_sub(1) / ROWS);
        self.state = Some(state);
    }
    pub fn pool(&self, index: usize) -> Option<&spatial_api::PoolRow> {
        self.state.as_ref()?.pools.get(self.page * ROWS + index)
    }
    pub fn running(&self) -> Option<&spatial_api::DiscoveryJob> {
        self.state.as_ref()?.jobs.iter().find(|j| !j.finished)
    }
    pub fn enabled(&self, action: Action) -> bool {
        if action == Action::Open {
            return self.available();
        }
        if matches!(
            action,
            Action::Add
                | Action::Delete(_)
                | Action::Pole(_)
                | Action::Review
                | Action::EditTarget
                | Action::Neighbors
                | Action::Sampler
                | Action::Switch
                | Action::Retry
        ) {
            return self
                .target
                .as_ref()
                .is_some_and(|t| target::enabled(t, action));
        }
        if self.busy
            || (matches!(action, Action::Preview | Action::Start)
                && self.target.is_some()
                && self.target_ref().is_none())
        {
            return false;
        }
        match action {
            Action::Pool(i) => self.pool(i).is_some_and(|r| {
                self.offer
                    .crawlers
                    .iter()
                    .any(|c| c.plugin_id == r.pool.entry.plugin_id)
            }),
            Action::Remove(i) => self.pool(i).is_some_and(|r| !r.from_catalog),
            Action::MorePools => self.state.as_ref().is_some_and(|s| s.pools.len() > ROWS),
            Action::Preview => !self.selected.is_empty(),
            Action::Start => {
                self.running().is_none()
                    && self.preview.as_ref().is_some_and(|p| {
                        p.pools
                            .iter()
                            .any(|r| r.disabled_reason.is_none() && !r.resolved_urls.is_empty())
                    })
            }
            Action::Cancel => self.running().is_some(),
            Action::Destination => self.state.as_ref().is_some_and(|s| {
                s.destinations.len() > 1
                    || (!s.destinations.is_empty() && self.destination.is_none())
            }),
            Action::Approve => {
                self.destination().is_some()
                    && self
                        .item
                        .as_ref()
                        .is_some_and(|i| Some(&i.digest) == self.shown.as_ref())
            }
            Action::Reject => self
                .item
                .as_ref()
                .is_some_and(|i| Some(&i.digest) == self.shown.as_ref()),
            Action::Skip => self.item.is_some(),
            Action::Undo => !self.skipped.is_empty(),
            _ => true,
        }
    }
    fn preview_text(&self) -> String {
        let Some(preview) = &self.preview else {
            return "Preview the expanded URLs before starting.".into();
        };
        let mut lines = Vec::new();
        let mut total = 0;
        for pool in &preview.pools {
            let title = self
                .state
                .as_ref()
                .and_then(|s| {
                    s.pools
                        .iter()
                        .find(|r| r.pool.entry.entry_id == pool.pool_id)
                })
                .map_or("Pool", |r| r.label.as_str());
            let urls = pool
                .disabled_reason
                .as_ref()
                .map_or(pool.resolved_urls.as_slice(), std::slice::from_ref);
            total += urls.len();
            for url in urls.iter().take(5 - lines.len()) {
                lines.push(format!("{title}   {url}"));
            }
        }
        if total > lines.len() {
            lines.push(format!("+{} more", total - lines.len()));
        }
        lines.join("\n")
    }

    fn job_text(&self) -> String {
        let Some(j) = self.running().or_else(|| self.state.as_ref()?.jobs.last()) else {
            return String::new();
        };
        let budget = spatial_api::CrawlBudget::default();
        let phase = if j.finished { "Finished" } else { "Searching" };
        let message = j.error.as_ref().unwrap_or(&j.message);
        format!(
            "{phase}   {} / {} pages   {} / {} images   {:.1} / {} MiB\n{} staged   {} skipped   {message}",
            j.usage.pages,budget.pages, j.usage.candidates,budget.candidates, j.usage.bytes as f64 / 1048576.,budget.bytes>>20, j.staged, j.skipped
        )
    }

    fn label(&self, label: &Label) -> String {
        match label {
            Label::Sampler
            | Label::Target
            | Label::Neighbors
            | Label::Value(_)
            | Label::Row(_)
            | Label::Pole(_)
            | Label::Switch => self
                .target
                .as_ref()
                .map(|t| target::label(t, label))
                .unwrap_or_default(),
            Label::Open if self.pending > 0 => format!("Discover images…  ({})", self.pending),
            Label::Open => "Discover images…".into(),
            Label::Pool(i) => self
                .pool(*i)
                .map(|row| {
                    let checked = if self.selected.contains(&row.pool.entry.entry_id) {
                        "[x]"
                    } else {
                        "[ ]"
                    };
                    format!(
                        "{checked}  {}  ·  {}",
                        row.label,
                        describe_source(&row.pool.entry, None)
                    )
                })
                .unwrap_or_default(),
            Label::Query => {
                let query = if self.query.is_empty() {
                    "Type a query…"
                } else {
                    &self.query
                };
                format!("Search for    {query}")
            }
            Label::Preview => self.preview_text(),
            Label::Status if self.target.is_some() && !self.offer.semantic_target => {
                "Target provider unavailable. Waiting to reconnect…".into()
            }
            Label::Status => self.status.clone(),
            Label::Job => self.job_text(),
            Label::Destination => format!(
                "Save to   {}",
                self.destination().map_or(
                    if self
                        .state
                        .as_ref()
                        .is_some_and(|s| !s.destinations.is_empty())
                    {
                        "Choose a folder"
                    } else {
                        "Add a writable local folder in Sources"
                    },
                    String::as_str
                )
            ),
            Label::Item => self
                .item
                .as_ref()
                .map(|item| review_text(item, self.target_ref().as_ref()))
                .unwrap_or_else(|| {
                    if self.pending == 0 {
                        "No images waiting for review.".into()
                    } else if self.skipped.is_empty() {
                        "Loading review…".into()
                    } else {
                        format!("{} skipped", self.pending)
                    }
                }),
        }
    }
}
fn review_text(item: &ReviewItem, active: Option<&spatial_api::TargetRunRef>) -> String {
    let Some(score) = &item.score else {
        let source = if item.perceptual_duplicate {
            "Near duplicate · dHash".into()
        } else {
            ellipsize(&item.source_url, 40)
        };
        return format!(
            "{} × {}   {}   {:.2} MiB\n{source}",
            item.width,
            item.height,
            item.format.to_ascii_uppercase(),
            item.bytes as f64 / 1048576.
        );
    };
    let drift = if score
        .match_floor
        .is_some_and(|floor| score.match_score < floor)
        || score.target_drift > std::f64::consts::FRAC_PI_2
    {
        " · Target drift"
    } else {
        ""
    };
    let mut warnings = Vec::new();
    if item.perceptual_duplicate {
        warnings.push("dHash".to_owned());
    }
    if let Some(cosine) = score.near_duplicate_cosine {
        warnings.push(format!("cosine {cosine:.3}"));
    }
    let note = if warnings.is_empty() {
        ellipsize(&item.source_url, 38)
    } else {
        format!("Near duplicate · {}", warnings.join(" + "))
    };
    if Some(&score.target) != active {
        let context = if active.is_some_and(|t| {
            t.target_id == score.target.target_id && t.revision > score.target.revision
        }) {
            "earlier target"
        } else {
            "another target"
        };
        return format!(
            "Scored for {context} (rev {})\n{note}",
            score.target.revision
        );
    }
    format!(
        "Why this one · Match {:.1}%{drift}\n{:+.1} pp vs seed · Movement {:+.2}\n{note}",
        score.match_score * 100.,
        score.delta * 100.,
        score.movement
    )
}

fn ellipsize(url: &str, limit: usize) -> String {
    match url.char_indices().nth(limit) {
        Some((offset, _)) => format!("{}…", &url[..offset]),
        None => url.to_owned(),
    }
}
pub(crate) fn spawn_entry(row: &mut ChildSpawnerCommands) {
    spawn_key(
        row,
        HudKey::raised(),
        Node {
            display: Display::None,
            margin: UiRect::left(Val::Px(6.)),
            ..key_node()
        },
        ViewerUiButton::Discover(Action::Open),
        (Text::new("Discover images…"), Label::Open),
    );
}
fn line(parent: &mut ChildSpawnerCommands, l: Label) {
    parent.spawn((
        Text::default(),
        MenuText::body(MenuInk::SECONDARY),
        TextLayout::new_with_linebreak(bevy::text::LineBreak::AnyCharacter),
        Node {
            width: Val::Percent(100.),
            max_height: match l {
                Label::Item => Val::Px(64.),
                Label::Status => Val::Px(36.),
                _ => Val::Auto,
            },
            overflow: Overflow::clip(),
            flex_shrink: 0.,
            max_width: Val::Percent(100.),
            ..default()
        },
        l,
    ));
}
fn key(row: &mut ChildSpawnerCommands, a: Action, label: Label) {
    spawn_key(
        row,
        HudKey::raised(),
        Node {
            width: Val::Percent(100.),
            ..key_node()
        },
        ViewerUiButton::Discover(a),
        (Text::default(), label),
    );
}
pub(crate) fn spawn(overlay: &mut ChildSpawnerCommands) {
    use self::Action::*;
    overlay
        .spawn(menu_chassis(ViewerUiPanel::Discover, 1000.))
        .with_children(|menu| {
            spawn_menu_head(menu, "Find & review", &[(ViewerUiButton::PauseResume, "×")]);
            menu.spawn(Node {
                width: Val::Percent(100.),
                height: Val::Vh(74.),
                min_height: Val::Px(0.),
                column_gap: Val::Px(12.),
                ..default()
            })
            .with_children(|cols| {
                target::spawn(cols);
                cols.spawn(Node {
                    width: Val::Percent(48.),
                    min_width: Val::Px(0.),
                    flex_direction: FlexDirection::Column,
                    ..default()
                })
                .insert(Section::Review)
                .with_children(|column| {
                    spawn_menu_body(column, PauseScreen::Discover, |body| {
                        spawn_menu_key(body, ViewerUiButton::Discover(EditTarget), "Edit target");
                        spawn_tray(body, Some("Discovery pools")).with_children(|tray| {
                            for i in 0..ROWS {
                                tray.spawn((
                                    PoolLine(i),
                                    Node {
                                        width: Val::Percent(100.),
                                        column_gap: Val::Px(6.),
                                        ..default()
                                    },
                                ))
                                .with_children(|row| {
                                    spawn_key(
                                        row,
                                        HudKey::raised(),
                                        Node {
                                            flex_grow: 1.,
                                            flex_basis: Val::Px(0.),
                                            min_width: Val::Px(0.),
                                            ..key_node()
                                        },
                                        ViewerUiButton::Discover(Pool(i)),
                                        (Text::default(), Label::Pool(i)),
                                    );
                                    spawn_key(
                                        row,
                                        HudKey::flat(),
                                        Node {
                                            width: Val::Px(34.),
                                            ..key_node()
                                        },
                                        ViewerUiButton::Discover(Remove(i)),
                                        Text::new("×"),
                                    );
                                });
                            }
                            spawn_menu_key(tray, ViewerUiButton::Discover(MorePools), "Next pools");
                            spawn_key(
                                tray,
                                HudKey::flat(),
                                Node {
                                    width: Val::Percent(100.),
                                    ..key_node()
                                },
                                (
                                    ViewerUiButton::Discover(Query),
                                    TextEntryBox(TextEntryTarget::DiscoveryQuery),
                                ),
                                (Text::default(), Label::Query),
                            );
                            spawn_key_row(
                                tray,
                                &[
                                    (ViewerUiButton::Discover(Preview), "Preview"),
                                    (ViewerUiButton::Discover(Start), "Start"),
                                    (ViewerUiButton::Discover(Cancel), "Cancel"),
                                ],
                                KeyRow::Raised,
                            );
                            line(tray, Label::Preview);
                            line(tray, Label::Job);
                        });
                        spawn_tray(body, Some("Add pool"))
                            .with_children(|tray| sources_panel::spawn_form(tray, "Add pool"));
                    })
                });
                let mut review = spawn_source_tray(cols, "Review");
                review
                    .insert(Section::Review)
                    .entry::<Node>()
                    .and_modify(|mut node| {
                        node.min_width = Val::Px(0.);
                        node.overflow = Overflow::clip();
                    });
                review.with_children(|tray| {
                    tray.spawn((
                        PreviewFrame,
                        Node {
                            width: Val::Percent(100.),
                            flex_grow: 1.,
                            flex_basis: Val::Px(0.),
                            min_height: Val::Px(0.),
                            align_items: AlignItems::Center,
                            justify_content: JustifyContent::Center,
                            overflow: Overflow::clip(),
                            ..default()
                        },
                    ))
                    .with_child((
                        ImageNode::default(),
                        Thumbnail,
                        Node {
                            display: Display::None,
                            flex_shrink: 0.,
                            ..default()
                        },
                    ));
                    line(tray, Label::Item);
                    key(tray, Destination, Label::Destination);
                    tray.spawn(Node {
                        width: Val::Percent(100.),
                        flex_shrink: 0.,
                        column_gap: Val::Px(4.),
                        ..default()
                    })
                    .with_children(|row| {
                        for (binding, action, title) in SHORTCUTS {
                            spawn_key(
                                row,
                                HudKey::raised(),
                                Node {
                                    flex_grow: 1.,
                                    padding: UiRect::horizontal(Val::Px(3.)),
                                    ..key_node()
                                },
                                ViewerUiButton::Discover(action),
                                (Text::new(title), Shortcut(binding, title)),
                            );
                        }
                    });
                });
            });
            line(menu, Label::Status);
        });
}
const SHORTCUTS: [(crate::Action, Action, &str); 4] = [
    (crate::Action::DiscoveryApprove, Action::Approve, "Approve"),
    (crate::Action::DiscoveryReject, Action::Reject, "Reject"),
    (crate::Action::DiscoverySkip, Action::Skip, "Skip"),
    (crate::Action::DiscoveryUndo, Action::Undo, "Undo skip"),
];
pub fn input(
    mut panel: ResMut<Panel>,
    mut pause: ResMut<PauseMenuState>,
    mut entry: ResMut<TextEntry>,
    mut controls: ResMut<ControlPanelState>,
    keyboard: ControlInput,
    (combo, images): (Res<MenuCombobox>, ReviewVisibility),
    buttons: ButtonInteractionQuery,
) {
    let mut pressed =
        buttons
            .iter()
            .find_map(|(interaction, button)| match (interaction, button) {
                (Interaction::Pressed, ViewerUiButton::Discover(action)) => Some(*action),
                _ => None,
            });
    if pressed == Some(Action::Open) && panel.available() {
        controls.blur_text();
        entry.cancel();
        pause.open_discovery();
        return;
    }
    if !pause.discovering() {
        if matches!(
            entry.editing(),
            Some(TextEntryTarget::DiscoveryQuery | TextEntryTarget::TargetPole(_))
        ) {
            entry.cancel()
        }
        return;
    }
    if let Some(TextEntryTarget::TargetPole(i)) = entry.editing() {
        if let (Some(t), Some(value)) = (
            &mut panel.target,
            entry.text(TextEntryTarget::TargetPole(i)),
        ) {
            if value != t.axes.poles()[i] {
                *t.axes.pole_mut(i) = value.to_owned();
                t.edited_at = Some(std::time::Instant::now());
                t.error = None;
                panel.preview = None;
            }
        }
    }
    if let Some(q) = entry.text(TextEntryTarget::DiscoveryQuery) {
        if q != panel.query {
            panel.query = q.into();
            panel.preview = None
        }
    }
    if !panel.targeting()
        && !entry.is_active()
        && !combo.is_open()
        && !controls.input_focused()
        && pressed.is_none()
    {
        pressed = SHORTCUTS.into_iter().find_map(|(binding, action, _)| {
            (keyboard.just_pressed(binding)
                && (!matches!(action, Action::Approve | Action::Reject) || visible(&images)))
            .then_some(action)
        });
    }
    let Some(action) = pressed.filter(|a| panel.enabled(*a)) else {
        return;
    };
    match action {
        Action::Add
        | Action::Delete(_)
        | Action::Pole(_)
        | Action::Review
        | Action::EditTarget
        | Action::Sampler
        | Action::Switch
        | Action::Retry
        | Action::Neighbors => target::input(&mut panel, &mut entry, action),
        Action::Query => entry.begin(TextEntryTarget::DiscoveryQuery, &panel.query),
        Action::Destination => {
            let folders = &panel.state.as_ref().unwrap().destinations;
            let next = folders
                .iter()
                .position(|d| Some(d) == panel.destination())
                .map_or(0, |i| (i + 1) % folders.len());
            panel.destination = Some(folders[next].clone());
            panel.destination_chosen = true;
        }
        Action::MorePools => {
            panel.page = (panel.page + 1) % panel.state.as_ref().unwrap().pools.len().div_ceil(ROWS)
        }
        Action::Pool(i) => {
            let row = panel.pool(i).unwrap();
            let id = row.pool.entry.entry_id.clone();
            let derived = row.from_catalog;
            if !panel.selected.remove(&id) {
                panel.selected.insert(id);
            }
            panel.preview = None;
            if !derived {
                panel.action = Some(action)
            }
        }
        _ => panel.action = Some(action),
    }
}
#[derive(Component)]
pub struct Shortcut(crate::Action, &'static str);
pub fn shortcuts(bindings: Res<ControlBindings>, mut labels: Query<(&mut Text, Ref<Shortcut>)>) {
    for (mut text, key) in &mut labels {
        if key.is_added() || bindings.is_changed() {
            **text = format!("{} [{}]", key.1, bindings.label(key.0))
        }
    }
}
type Sections<'w, 's> = Query<
    'w,
    's,
    (&'static mut Node, &'static Section),
    (Without<ViewerUiButton>, Without<PoolLine>),
>;
pub fn display(
    panel: Res<Panel>,
    mut keys: Query<(&mut Node, &mut HudKey, &ViewerUiButton)>,
    mut labels: Query<(&mut Text, &Label)>,
    mut rows: Query<(&mut Node, &PoolLine), Without<ViewerUiButton>>,
    mut sections: Sections,
) {
    if !panel.is_changed() {
        return;
    }
    for (mut node, section) in &mut sections {
        node.display = display_if(target::show(section, &panel));
    }
    for (mut node, row) in &mut rows {
        node.display = display_if(panel.pool(row.0).is_some());
    }
    for (mut node, mut key, button) in &mut keys {
        let ViewerUiButton::Discover(action) = *button else {
            continue;
        };
        key.disabled = !panel.enabled(action);
        match action {
            Action::EditTarget => {
                node.display = display_if(panel.target.is_some() && panel.can_target(true))
            }
            Action::Sampler => {
                node.display = display_if(
                    panel
                        .target
                        .as_ref()
                        .and_then(|t| t.info.as_ref())
                        .and_then(|info| info.recipe.frames.first())
                        .is_some_and(|a| a.sampler != "PCA"),
                )
            }
            Action::Retry => {
                node.display = display_if(panel.target.as_ref().is_some_and(|t| t.error.is_some()))
            }
            Action::Switch => {
                node.display = display_if(
                    panel
                        .target
                        .as_ref()
                        .and_then(|t| t.info.as_ref())
                        .is_some_and(|i| i.switch_to_image_space.is_some()),
                )
            }
            Action::Open => node.display = display_if(panel.available()),
            Action::Remove(i) => {
                node.display = display_if(panel.pool(i).is_some_and(|r| !r.from_catalog))
            }
            Action::Pool(i) => node.display = display_if(panel.pool(i).is_some()),
            Action::MorePools => node.display = display_if(panel.enabled(action)),
            _ => {}
        }
    }
    for (mut text, l) in &mut labels {
        let value = panel.label(l);
        if **text != value {
            **text = value
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn discovery_shortcuts_require_whole_image_inside_clip_and_viewport() {
        let image = Rect::new(10., 10., 210., 210.);
        let screen = Rect::new(0., 0., 960., 540.);
        assert!(on_screen(image, screen, None));
        assert!(!on_screen(
            image,
            screen,
            Some(Rect::new(0., 0., 100., 100.))
        ));
        assert!(!on_screen(Rect::new(0., 2560., 200., 2760.), screen, None));
        assert!(!on_screen(Rect::default(), screen, None));
    }
    #[test]
    fn discovery_score_context_tracks_id_and_revision() {
        let mut item = review_fixture();
        let mut t = spatial_api::TargetRunRef {
            target_id: "A".into(),
            revision: 1,
        };
        item.score = Some(spatial_api::CandidateScore {
            target: t.clone(),
            target_drift: 2.,
            ..default()
        });
        assert!(review_text(&item, Some(&t)).contains("Target drift"));
        t.revision = 2;
        let label = review_text(&item, Some(&t));
        assert!(
            label.contains("earlier target (rev 1)")
                && !label.contains("Match")
                && !label.contains("drift")
        );
        t.target_id = "B".into();
        assert!(review_text(&item, Some(&t)).contains("another target (rev 1)"));
    }
    #[test]
    fn discovery_keyboard_without_thumbnail() {
        let mut app = App::new();
        app.init_resource::<Panel>()
            .init_resource::<PauseMenuState>()
            .init_resource::<TextEntry>()
            .init_resource::<ControlPanelState>()
            .init_resource::<MenuCombobox>()
            .init_resource::<ControlBindings>()
            .init_resource::<ControlInputState>()
            .init_resource::<TypingFocus>()
            .init_resource::<ButtonInput<KeyCode>>()
            .init_resource::<ButtonInput<MouseButton>>()
            .add_systems(Update, input);
        app.world_mut()
            .resource_mut::<PauseMenuState>()
            .open_discovery();
        app.world_mut()
            .resource_mut::<Panel>()
            .skipped
            .push("last".into());
        for (binding, expected) in [
            (crate::Action::DiscoveryUndo, Some(Action::Undo)),
            (crate::Action::DiscoverySkip, Some(Action::Skip)),
            (crate::Action::DiscoveryApprove, None),
            (crate::Action::DiscoveryReject, None),
        ] {
            let w = app.world_mut();
            let crate::Input::Key(key) = w
                .resource::<ControlBindings>()
                .chords(binding)
                .next()
                .unwrap()
                .input
            else {
                panic!("Expected a keyboard shortcut")
            };
            let mut keys = w.resource_mut::<ButtonInput<KeyCode>>();
            keys.reset_all();
            keys.press(key);
            if binding != crate::Action::DiscoveryUndo {
                let mut p = w.resource_mut::<Panel>();
                p.item = Some(review_fixture());
                p.shown = Some("a".into());
                p.destination = Some("dest".into());
                p.state = Some(DiscoveryState {
                    revision: 0,
                    pools: vec![],
                    jobs: vec![],
                    destinations: vec!["dest".into()],
                });
                assert!(p.enabled(Action::Approve) && p.enabled(Action::Reject));
            }
            app.update();
            assert_eq!(
                app.world_mut().resource_mut::<Panel>().action.take(),
                expected
            );
        }
    }
    fn review_fixture() -> ReviewItem {
        ReviewItem {
            digest: "a".into(),
            source_url: String::new(),
            plugin_id: "p".into(),
            width: 10,
            height: 10,
            bytes: 100,
            format: "png".into(),
            score: None,
            dhash: None,
            perceptual_duplicate: false,
        }
    }
    #[test]
    fn discovery_skipped_label_keeps_undo_available() {
        let mut panel = Panel {
            pending: 1,
            ..default()
        };
        panel.skipped.push("digest".into());
        assert_eq!(panel.label(&Label::Item), "1 skipped");
        assert!(panel.enabled(Action::Undo));
    }
    #[test]
    fn discovery_entry_and_preview_gates_headless() {
        let mut app = App::new();
        app.init_resource::<Panel>().add_systems(Update, display);
        app.add_systems(Startup, |mut commands: Commands| {
            commands.spawn_empty().with_children(|row| {
                spawn_entry(row);
                spawn(row);
            });
        });
        app.update();
        let entry = |world: &mut World| {
            world
                .query::<(&ViewerUiButton, &Node)>()
                .iter(world)
                .find(|(a, _)| matches!(**a, ViewerUiButton::Discover(Action::Open)))
                .unwrap()
                .1
                .display
        };
        assert_eq!(entry(app.world_mut()), Display::None);
        let mut panel = app.world_mut().resource_mut::<Panel>();
        panel.offer.crawlers.push(spatial_api::CrawlerOffer {
            generation: (1, 0),
            plugin_id: "test".into(),
            label: "Test".into(),
        });
        panel.pending = 3;
        assert!(!panel.enabled(Action::Start));
        panel.preview = Some(DiscoveryPreview {
            preview_id: "id".into(),
            pools: vec![spatial_api::PoolPreview {
                pool_id: "p".into(),
                resolved_urls: vec!["https://example.org".into()],
                disabled_reason: None,
            }],
        });
        assert!(panel.enabled(Action::Start));
        panel.selected.insert("p".into());
        panel.target = Some(Editor::new("seed".into()));
        assert!(!panel.enabled(Action::Start));
        assert!(!panel.enabled(Action::Preview));
        assert!(panel.label(&Label::Status).contains("unavailable"));
        assert!(panel.label(&Label::Open).contains('3'));
        app.update();
        assert_eq!(entry(app.world_mut()), Display::Flex);
    }
}
