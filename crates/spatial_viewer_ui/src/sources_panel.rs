//! The catalog options screen's sources: the ordered list the next load
//! reads, and a form, drawn from the host's source schemas, that adds to it.
//!
//! Nothing here knows what a source is. The host publishes one schema per
//! source plugin (`GET /sources/schemas`): a label and widgets, some of them
//! shown only while a predicate over their siblings holds ([`VisibleWhen`]).
//! The form edits a draft of the picked schema, asks the host to validate and
//! normalise it on a background thread, and lists the entry it answers with.
//! A local folder is the one source with a native picker, so it has its own
//! key and sits in the same list.
//!
//! The form holds no connection. Keys queue [`SourcesRequest`]s that the
//! viewer runs, and the viewer hands the answers back through the methods of
//! [`SourcesForm`].

use std::collections::{BTreeMap, VecDeque};

use bevy::prelude::*;
use spatial_api::{
    ControlOption, ControlPanel, ControlValue, ControlValues, SourceEntry, SourceSchema,
    SourceValidateResponse,
};

use crate::choice_control::{
    choice_active, choice_form, choice_key_enabled, choice_option_label, choice_press, field_form,
    spawn_choice_parts, ChoiceForm, ChoiceKeys, ComboChoices, ComboOwner, FieldForm, FieldPart,
    KeyState, MenuCombobox, NO_OPTIONS,
};
use crate::hud_style::{Chassis, TextRole};
use crate::menu_style::{
    spawn_key_row, spawn_menu_text, spawn_small_key, well_row, KeyRow, MenuInk, MenuText,
    SMALL_KEY_HEIGHT,
};
use crate::plugins_panel::{config_fields, field_text, stepped, ConfigField, FieldKind};
use crate::text_entry::{TextEntry, TextEntryBox, TextEntryTarget};
use crate::text_field_view::{spawn_text_field_viewport, TextFieldBinding};
use crate::{
    display_if, truncate_path_label, StartMenuState, Step, ViewerUiButton, ViewerUiPanel,
    ViewerUiText,
};

/// The plugin behind a plain local folder.
pub const LOCAL_FS_PLUGIN_ID: &str = "core.local_fs";
/// Config key of a local folder entry's path.
pub const LOCAL_FS_PATH_KEY: &str = "path";
/// Sources listed by name; more are counted below the list.
pub const SOURCE_ROWS: usize = 8;
/// Form fields the screen has room for.
pub const SOURCE_FIELD_ROWS: usize = 12;
const ROW_CHARS: usize = 60;
const VALUE_CHARS: usize = 36;
/// Longest choice a combobox key shows before it is cut short.
const CHOICE_CHARS: usize = 48;
/// What the type picker shows with no type to pick.
const NO_SOURCE_TYPES: &str = "No source types";

/// The entry for the local folder `path`.
pub fn local_folder_entry(path: impl Into<String>) -> SourceEntry {
    SourceEntry {
        plugin_id: LOCAL_FS_PLUGIN_ID.to_owned(),
        entry_id: String::new(),
        config: ControlValues::from([(
            LOCAL_FS_PATH_KEY.to_owned(),
            ControlValue::Text(path.into()),
        )]),
    }
}

/// The folder of a local folder entry.
pub fn local_folder_path(entry: &SourceEntry) -> Option<&str> {
    if entry.plugin_id != LOCAL_FS_PLUGIN_ID {
        return None;
    }
    match entry.config.get(LOCAL_FS_PATH_KEY)? {
        ControlValue::Text(path) if !path.trim().is_empty() => Some(path),
        _ => None,
    }
}

/// What the form asks the viewer to do. The viewer runs each in the
/// background and answers through [`SourcesForm`].
#[derive(Clone, Debug, PartialEq)]
pub enum SourcesRequest {
    /// The source schemas.
    Schemas,
    /// Whether `config` is a valid entry of `plugin_id`, and its normal form.
    Validate {
        ticket: ValidationTicket,
        plugin_id: String,
        config: ControlValues,
    },
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum SchemaState {
    #[default]
    NotAsked,
    Loading,
    Loaded,
    Failed,
}

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum FormPurpose {
    #[default]
    Source,
    Discovery,
}
#[derive(Debug, Default, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct FormKey {
    pub purpose: FormPurpose,
    pub plugin_id: String,
    pub entry_id: String,
}
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct ValidationTicket {
    pub key: FormKey,
    pub generation: u64,
    pub request_id: u64,
}

/// The form: schemas from the host, the draft of the one picked, and the
/// entries the host accepted.
#[derive(Resource, Default)]
pub struct SourcesForm {
    connected: bool,
    state: SchemaState,
    error: Option<String>,
    /// Every schema but the local folder's, which the folder key stands for.
    schemas: Vec<SourceSchema>,
    selected: usize,
    remembered_plugin: BTreeMap<FormPurpose, String>,
    /// The editable fields of the picked schema, visible or not.
    fields: Vec<ConfigField>,
    /// Edits not added yet, by plugin: only the values that differ.
    drafts: BTreeMap<FormKey, ControlValues>,
    pool_drafts: BTreeMap<String, String>,
    purpose: FormPurpose,
    generation: u64,
    request_id: u64,
    editing_field: Option<usize>,
    validating: Option<ValidationTicket>,
    status: String,
    requests: VecDeque<SourcesRequest>,
    accepted: Vec<(ValidationTicket, SourceEntry)>,
}

fn new_pool_id() -> String {
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_nanos();
    format!("pool-{nanos}-{}", NEXT.fetch_add(1, Ordering::Relaxed))
}

impl SourcesForm {
    pub fn purpose(&self) -> FormPurpose {
        self.purpose
    }
    pub fn generation(&self) -> u64 {
        self.generation
    }
    pub fn switch(&mut self, purpose: FormPurpose) {
        if self.purpose == purpose {
            return;
        }
        self.reset_schema();
        self.purpose = purpose;
    }
    pub fn reset_schema(&mut self) {
        if let Some(id) = self.selected_plugin().map(str::to_owned) {
            self.remembered_plugin.insert(self.purpose, id);
        }
        self.generation += 1;
        self.requests.clear();
        self.validating = None;
        self.state = SchemaState::NotAsked;
        self.schemas.clear();
        self.selected = 0;
        self.fields.clear();
        self.editing_field = None;
        self.status.clear();
    }
    fn key(&self, plugin: &str) -> FormKey {
        FormKey {
            purpose: self.purpose,
            plugin_id: plugin.into(),
            entry_id: match self.purpose {
                FormPurpose::Source => String::new(), // Catalog assigns IDs when applying sources.
                FormPurpose::Discovery => self.pool_drafts[plugin].clone(),
            },
        }
    }
    pub fn awaiting(&self, ticket: &ValidationTicket) -> bool {
        self.validating.as_ref() == Some(ticket)
            && ticket.key.purpose == self.purpose
            && ticket.generation == self.generation
    }

    /// Whether the viewer is talking to a host.
    pub fn set_connected(&mut self, connected: bool) {
        if self.connected != connected {
            self.connected = connected;
            if !connected {
                self.reset_schema();
            }
        }
    }

    pub fn connected(&self) -> bool {
        self.connected
    }

    pub(crate) fn editing_field_index(&self) -> Option<usize> {
        self.editing_field
    }

    /// A request is out, or the schemas are not known yet.
    pub fn take_requests(&mut self) -> Vec<SourcesRequest> {
        self.requests.drain(..).collect()
    }

    /// Asks for the schemas when they are not known and a host is there.
    pub fn request_schemas(&mut self) {
        if self.connected && matches!(self.state, SchemaState::NotAsked | SchemaState::Failed) {
            self.state = SchemaState::Loading;
            self.requests.push_back(SourcesRequest::Schemas);
        }
    }

    /// Asks again, whatever the state, so an answer already on its way does
    /// not leave the older schemas in place.
    pub fn refresh_schemas(&mut self) {
        if self.connected && !self.requests.contains(&SourcesRequest::Schemas) {
            self.state = SchemaState::Loading;
            self.requests.push_back(SourcesRequest::Schemas);
        }
    }

    /// The host's schemas arrived.
    pub fn show_schemas(&mut self, schemas: Vec<SourceSchema>) {
        let picked = self
            .selected_plugin()
            .map(str::to_owned)
            .or_else(|| self.remembered_plugin.get(&self.purpose).cloned());
        self.schemas = schemas
            .into_iter()
            .filter(|schema| schema.plugin_id != LOCAL_FS_PLUGIN_ID)
            .collect();
        self.selected = picked
            .and_then(|id| {
                self.schemas
                    .iter()
                    .position(|schema| schema.plugin_id == id)
            })
            .unwrap_or(0);
        if let Some(id) = self.selected_plugin().map(str::to_owned) {
            self.remembered_plugin.insert(self.purpose, id);
        }
        self.state = SchemaState::Loaded;
        self.error = None;
        let known: Vec<&str> = self
            .schemas
            .iter()
            .map(|schema| schema.plugin_id.as_str())
            .collect();
        if self.purpose == FormPurpose::Discovery {
            self.pool_drafts
                .retain(|id, _| known.contains(&id.as_str()));
            for plugin in &known {
                self.pool_drafts
                    .entry((*plugin).to_owned())
                    .or_insert_with(new_pool_id);
            }
        }
        self.drafts
            .retain(|id, _| id.purpose != self.purpose || known.contains(&id.plugin_id.as_str()));
        self.editing_field = None;
        self.refresh_fields();
    }

    /// A request failed.
    pub fn fail(&mut self, message: impl Into<String>) {
        let message = message.into();
        self.validating = None;
        if self.state == SchemaState::Loading {
            self.state = SchemaState::Failed;
            self.error = Some(message);
        } else {
            self.status = message;
        }
    }

    pub fn schemas(&self) -> &[SourceSchema] {
        &self.schemas
    }

    /// The schema of `plugin_id`, for naming the entries of a plugin.
    pub fn schema_of(&self, plugin_id: &str) -> Option<&SourceSchema> {
        self.schemas
            .iter()
            .find(|schema| schema.plugin_id == plugin_id)
    }

    fn selected_schema(&self) -> Option<&SourceSchema> {
        self.schemas.get(self.selected)
    }

    pub fn selected_plugin(&self) -> Option<&str> {
        self.selected_schema()
            .map(|schema| schema.plugin_id.as_str())
    }

    fn refresh_fields(&mut self) {
        self.fields = self
            .selected_schema()
            .map(|schema| {
                config_fields(&ControlPanel {
                    widgets: schema.widgets.clone(),
                    ..ControlPanel::default()
                })
            })
            .unwrap_or_default();
        self.editing_field = None;
    }

    /// Picks schema `index`, unless a check is out or it is already picked.
    pub fn pick_type(&mut self, index: usize) {
        if index >= self.schemas.len() || self.validating.is_some() || index == self.selected {
            return;
        }
        self.selected = index;
        if let Some(id) = self.selected_plugin().map(str::to_owned) {
            self.remembered_plugin.insert(self.purpose, id);
        }
        self.status.clear();
        self.refresh_fields();
    }

    /// Picks the schema of `plugin_id`.
    fn pick_type_value(&mut self, plugin_id: &str) {
        if let Some(index) = self
            .schemas
            .iter()
            .position(|schema| schema.plugin_id == plugin_id)
        {
            self.pick_type(index);
        }
    }

    /// The control the type picker is drawn as: a type is always required.
    pub fn type_form(&self) -> ChoiceForm {
        choice_form(self.schemas.len(), false)
    }

    /// The types as options: each plugin's label, with its description as
    /// the tooltip.
    pub fn type_options(&self) -> Vec<ControlOption> {
        self.schemas
            .iter()
            .map(|schema| ControlOption {
                value: schema.plugin_id.clone(),
                label: schema.label.clone(),
                detail: Some(schema.description.clone()).filter(|detail| !detail.is_empty()),
            })
            .collect()
    }

    /// The form visible field `index` is drawn as.
    pub fn field_form_at(&self, index: usize) -> Option<FieldForm> {
        self.visible_fields().get(index).map(field_form)
    }

    /// A press on choice key `key` of visible field `index`.
    pub fn press_field_choice(&mut self, index: usize, key: usize) {
        let visible = self.visible_fields();
        let Some(field) = visible.get(index).filter(|field| !field.disabled) else {
            return;
        };
        if let Some(next) = choice_press(field, &self.effective(field), key) {
            self.editing_field = None;
            self.set_draft(field, next);
        }
    }

    /// Sets the choice field `index` to the option valued `value`.
    pub fn pick_field_value(&mut self, index: usize, value: String) {
        let visible = self.visible_fields();
        let Some(field) = visible.get(index).filter(|field| !field.disabled) else {
            return;
        };
        let FieldKind::Choice(options) = &field.kind else {
            return;
        };
        if options.iter().any(|option| option.value == value) {
            self.editing_field = None;
            self.set_draft(field, ControlValue::Text(value));
        }
    }

    /// The name, options and value of choice field `index`, for its
    /// combobox.
    pub fn field_choices(&self, index: usize) -> Option<ComboChoices> {
        let visible = self.visible_fields();
        let field = visible.get(index).filter(|field| !field.disabled)?;
        let FieldKind::Choice(options) = &field.kind else {
            return None;
        };
        Some(ComboChoices {
            identity: format!(
                "{}:{}:{}",
                if self.purpose == FormPurpose::Discovery {
                    "discovery"
                } else {
                    "source"
                },
                self.selected_plugin().unwrap_or_default(),
                field.id
            ),
            title: field.label.clone(),
            options: options.clone(),
            selected: self.effective(field).as_text(),
            disabled: Vec::new(),
        })
    }

    /// The type picker's list, for its combobox.
    pub fn type_choices(&self) -> ComboChoices {
        ComboChoices {
            identity: if self.purpose == FormPurpose::Discovery {
                "discovery-type"
            } else {
                "source-type"
            }
            .to_owned(),
            title: "Source type".to_owned(),
            options: self.type_options(),
            selected: self.selected_plugin().unwrap_or_default().to_owned(),
            disabled: Vec::new(),
        }
    }

    /// The draft's values: each field's saved value under its edit.
    fn values(&self) -> ControlValues {
        let plugin = self.selected_plugin().unwrap_or_default();
        let edits = self.drafts.get(&self.key(plugin));
        self.fields
            .iter()
            .map(|field| {
                let value = edits
                    .and_then(|edits| edits.get(&field.id))
                    .cloned()
                    .unwrap_or_else(|| field.saved.clone());
                (field.id.clone(), value)
            })
            .collect()
    }

    /// The fields to show, in order: those whose predicate holds for the
    /// draft's other values. A field with no predicate always shows.
    pub fn visible_fields(&self) -> Vec<ConfigField> {
        let Some(schema) = self.selected_schema() else {
            return Vec::new();
        };
        let values = self.values();
        self.fields
            .iter()
            .filter(|field| {
                schema
                    .visible_when
                    .get(&field.id)
                    .is_none_or(|predicate| predicate.evaluate(&values))
            })
            .cloned()
            .collect()
    }

    fn effective(&self, field: &ConfigField) -> ControlValue {
        let plugin = self.selected_plugin().unwrap_or_default();
        self.drafts
            .get(&self.key(plugin))
            .and_then(|edits| edits.get(&field.id))
            .cloned()
            .unwrap_or_else(|| field.saved.clone())
    }

    fn set_draft(&mut self, field: &ConfigField, value: ControlValue) {
        let Some(plugin) = self.selected_plugin().map(str::to_owned) else {
            return;
        };
        if self.validating.take().is_some() {
            self.generation += 1;
            self.requests
                .retain(|r| matches!(r, SourcesRequest::Schemas));
        }
        let plugin = self.key(&plugin);
        let edits = self.drafts.entry(plugin.clone()).or_default();
        if value == field.saved {
            edits.remove(&field.id);
        } else {
            edits.insert(field.id.clone(), value);
        }
        if edits.is_empty() {
            self.drafts.remove(&plugin);
        }
        self.status.clear();
    }

    /// A step key of the visible field `index`.
    pub fn step_field(&mut self, index: usize, step: Step) {
        let visible = self.visible_fields();
        let Some(field) = visible.get(index).filter(|field| !field.disabled) else {
            return;
        };
        let current = self.effective(field);
        let presets = self
            .selected_schema()
            .and_then(|schema| schema.numeric_presets.get(&field.id));
        let next = presets
            .zip(current.as_number())
            .and_then(|(presets, current)| preset_step(presets, current, step))
            .map(ControlValue::Number)
            .or_else(|| stepped(field, &current, step));
        if let Some(next) = next {
            self.set_draft(field, next);
        }
    }

    /// Sets the text field `index` from what was typed.
    pub fn set_text_field(&mut self, index: usize, text: String) {
        let visible = self.visible_fields();
        let Some(field) = visible
            .get(index)
            .filter(|field| !field.disabled && field.kind == FieldKind::Text)
        else {
            return;
        };
        self.set_draft(field, ControlValue::Text(text));
    }

    fn submit_text_field(&mut self, index: usize, text: String) {
        let valid_text_field = self
            .visible_fields()
            .get(index)
            .is_some_and(|field| !field.disabled && field.kind == FieldKind::Text);
        if !valid_text_field {
            return;
        }
        self.set_text_field(index, text);
        self.begin_add();
    }

    /// The draft's non-empty text fields, as they stand while being typed.
    pub fn typing_preview(&self, index: usize) -> Option<String> {
        let visible = self.visible_fields();
        let field = visible.get(index)?;
        Some(self.effective(field).as_text())
    }

    /// The Add key: sends the visible fields to the host to validate.
    pub fn begin_add(&mut self) {
        if !self.connected || self.validating.is_some() {
            return;
        }
        let Some(plugin_id) = self.selected_plugin().map(str::to_owned) else {
            self.status = "Pick a source type first.".to_owned();
            return;
        };
        let visible = self.visible_fields();
        let config: ControlValues = visible
            .iter()
            .map(|field| (field.id.clone(), self.effective(field)))
            .collect();
        self.status = "Checking...".to_owned();
        self.request_id += 1;
        let ticket = ValidationTicket {
            key: self.key(&plugin_id),
            generation: self.generation,
            request_id: self.request_id,
        };
        self.validating = Some(ticket.clone());
        self.requests.push_back(SourcesRequest::Validate {
            ticket,
            plugin_id,
            config,
        });
    }

    /// The host's verdict on the draft sent for `plugin_id`, with the config
    /// that was sent. A valid one becomes an entry to list, in the host's
    /// normal form when it gave one, and clears the text fields for the next.
    pub fn validated(
        &mut self,
        ticket: &ValidationTicket,
        sent: ControlValues,
        response: SourceValidateResponse,
    ) {
        if !self.awaiting(ticket) {
            return;
        }
        self.validating = None;
        if !response.valid {
            self.status = response
                .error
                .unwrap_or_else(|| "The host did not accept this source.".to_owned());
            return;
        }
        self.accepted.push((
            ticket.clone(),
            SourceEntry {
                plugin_id: ticket.key.plugin_id.clone(),
                entry_id: ticket.key.entry_id.clone(),
                config: response.normalized.unwrap_or(sent),
            },
        ));
        self.status = if self.purpose == FormPurpose::Discovery {
            "Pool validated."
        } else {
            "Source added."
        }
        .to_owned();
        if let Some(edits) = self.drafts.get_mut(&ticket.key) {
            let text_ids: Vec<String> = self
                .fields
                .iter()
                .filter(|field| field.kind == FieldKind::Text)
                .map(|field| field.id.clone())
                .collect();
            for id in text_ids {
                edits.remove(&id);
            }
            if edits.is_empty() {
                self.drafts.remove(&ticket.key);
            }
        }
        if self.purpose == FormPurpose::Discovery {
            let plugin = &ticket.key.plugin_id;
            self.pool_drafts.insert(plugin.clone(), new_pool_id());
            if let Some(edits) = self.drafts.remove(&ticket.key) {
                self.drafts.insert(self.key(plugin), edits);
            }
        }
        self.editing_field = None;
    }

    /// Entries the host accepted since this was last called.
    pub fn take_accepted(&mut self) -> Vec<SourceEntry> {
        self.take_for(FormPurpose::Source)
    }
    pub fn take_for(&mut self, purpose: FormPurpose) -> Vec<SourceEntry> {
        let mut entries = vec![];
        self.accepted.retain(|(ticket, entry)| {
            if ticket.key.purpose == purpose {
                entries.push(entry.clone());
                false
            } else {
                true
            }
        });
        entries
    }

    /// The validation request out, if any.
    pub fn validating(&self) -> bool {
        self.validating.is_some()
    }

    /// The line under the form's keys.
    pub fn status_line(&self) -> String {
        if !self.connected {
            return "Not connected to a server: only folders can be added.".to_owned();
        }
        match self.state {
            SchemaState::NotAsked | SchemaState::Loading => "Loading source types...".to_owned(),
            SchemaState::Failed => format!(
                "Source types unavailable: {}",
                self.error.as_deref().unwrap_or("unknown error")
            ),
            SchemaState::Loaded if self.schemas.is_empty() => {
                "This server offers no other source types.".to_owned()
            }
            SchemaState::Loaded => self.status.clone(),
        }
    }

    fn type_label(&self) -> String {
        match self.selected_schema() {
            Some(schema) => crate::truncate_ui_label(&schema.label, CHOICE_CHARS),
            None => NO_SOURCE_TYPES.to_owned(),
        }
    }

    fn type_detail(&self) -> String {
        self.selected_schema()
            .map(|schema| schema.description.clone())
            .unwrap_or_default()
    }

    fn field_count(&self) -> usize {
        self.visible_fields().len().min(SOURCE_FIELD_ROWS)
    }
}

/// How an entry is listed: its plugin's label (or id) over a line of what it
/// holds.
pub fn describe_source(entry: &SourceEntry, schema: Option<&SourceSchema>) -> String {
    if let Some(path) = local_folder_path(entry) {
        return truncate_path_label(path, ROW_CHARS);
    }
    let title = schema.map_or(entry.plugin_id.as_str(), |schema| schema.label.as_str());
    let fields: Vec<ConfigField> = schema
        .map(|schema| {
            config_fields(&ControlPanel {
                widgets: schema.widgets.clone(),
                ..ControlPanel::default()
            })
        })
        .unwrap_or_default();
    let mut parts: Vec<String> = Vec::new();
    for (key, value) in &entry.config {
        let text = value.as_text();
        if text.is_empty() {
            continue;
        }
        let field = fields.iter().find(|field| &field.id == key);
        let shown = match field {
            Some(field) => field_text(field, value),
            None => text,
        };
        let label = field.map_or(key.as_str(), |field| field.label.as_str());
        let shown = if matches!(value, ControlValue::Text(_)) && parts.is_empty() {
            truncate_path_label(&shown, ROW_CHARS)
        } else {
            format!("{label} {shown}")
        };
        parts.push(shown);
    }
    format!(
        "{title}\n{}",
        truncate_path_label(&parts.join(" | "), ROW_CHARS)
    )
}

// ---------------------------------------------------------------------------
// Screen
// ---------------------------------------------------------------------------

fn preset_step(presets: &[f64], current: f64, step: Step) -> Option<f64> {
    match step {
        Step::Lower => presets
            .iter()
            .rev()
            .find(|&&value| value < current)
            .or(presets.first()),
        Step::Higher => presets
            .iter()
            .find(|&&value| value > current)
            .or(presets.last()),
    }
    .copied()
}

/// The sources tray: the list, and the keys that add a folder or clear.
pub(crate) fn spawn_source_list(parent: &mut ChildSpawnerCommands) {
    for row_index in 0..SOURCE_ROWS {
        spawn_source_row(parent, row_index);
    }
    spawn_menu_text(parent, ViewerUiText::SourcesSummary, MenuInk::MUTED);
    spawn_key_row(
        parent,
        &[
            (ViewerUiButton::StartAddFolder, "Add folder"),
            (ViewerUiButton::StartClearFolders, "Clear all sources"),
        ],
        KeyRow::Raised,
    );
}

fn spawn_source_row(parent: &mut ChildSpawnerCommands, row_index: usize) {
    parent
        .spawn(well_row(ViewerUiPanel::SourceRow(row_index)))
        .with_children(|row| {
            row.spawn((
                Text::default(),
                MenuText::new(TextRole::Mono, MenuInk::PRIMARY),
                Node {
                    flex_shrink: 1.0,
                    overflow: Overflow::clip_x(),
                    ..default()
                },
                ViewerUiText::SourceRowLabel(row_index),
            ));
            row.spawn(Node {
                column_gap: Val::Px(4.0),
                flex_shrink: 0.0,
                ..default()
            })
            .with_children(|keys| {
                spawn_small_key(keys, ViewerUiButton::SourceMoveUp(row_index), "\u{2191}");
                spawn_small_key(keys, ViewerUiButton::SourceRemove(row_index), "\u{00d7}");
            });
        });
}

/// The form tray: the type picker, the schema's fields and the Add key.
pub(crate) fn spawn_source_form(parent: &mut ChildSpawnerCommands) {
    spawn_form(parent, "Add source")
}
pub(crate) fn spawn_form(parent: &mut ChildSpawnerCommands, add_label: &str) {
    parent
        .spawn(Node {
            width: Val::Percent(100.0),
            align_items: AlignItems::Center,
            justify_content: JustifyContent::SpaceBetween,
            column_gap: Val::Px(10.0),
            ..default()
        })
        .with_children(|row| {
            row.spawn((
                Text::new("Source type"),
                MenuText::body(MenuInk::PRIMARY),
                Node {
                    min_width: Val::Px(96.0),
                    flex_shrink: 0.0,
                    ..default()
                },
            ));
            row.spawn(Node {
                flex_grow: 1.0,
                justify_content: JustifyContent::FlexStart,
                align_items: AlignItems::Center,
                column_gap: Val::Px(4.0),
                min_width: Val::Px(0.0),
                flex_shrink: 1.0,
                ..default()
            })
            .with_children(|controls| {
                controls
                    .spawn((
                        Node {
                            display: Display::None,
                            min_width: Val::Px(180.0),
                            min_height: Val::Px(SMALL_KEY_HEIGHT),
                            padding: UiRect::horizontal(Val::Px(10.0)),
                            align_items: AlignItems::Center,
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        Chassis::well(),
                        ViewerUiPanel::SourceTypePart(FieldPart::Well),
                    ))
                    .with_child((
                        Text::default(),
                        MenuText::new(TextRole::Mono, MenuInk::MUTED),
                        ViewerUiText::SourceTypeLabel,
                    ));
                spawn_choice_parts(
                    controls,
                    &ChoiceKeys {
                        pick: &ViewerUiButton::SourceTypePick,
                        open: ViewerUiButton::SourceTypeOpen,
                        part: &ViewerUiPanel::SourceTypePart,
                        option_text: &ViewerUiText::SourceTypeOption,
                        choice_text: ViewerUiText::SourceTypeLabel,
                    },
                );
            });
        });
    spawn_menu_text(parent, ViewerUiText::SourceTypeDetail, MenuInk::MUTED);
    for field_index in 0..SOURCE_FIELD_ROWS {
        spawn_source_field(parent, field_index);
    }
    spawn_menu_text(parent, ViewerUiText::SourceFormStatus, MenuInk::SECONDARY);
    spawn_key_row(
        parent,
        &[(ViewerUiButton::SourceAdd, add_label)],
        KeyRow::Raised,
    );
}

fn spawn_source_field(parent: &mut ChildSpawnerCommands, field_index: usize) {
    parent
        .spawn((
            Node {
                display: Display::None,
                width: Val::Percent(100.0),
                flex_direction: FlexDirection::Column,
                row_gap: Val::Px(2.0),
                ..default()
            },
            ViewerUiPanel::SourceField(field_index),
        ))
        .with_children(|field| {
            field
                .spawn(Node {
                    width: Val::Percent(100.0),
                    align_items: AlignItems::Center,
                    justify_content: JustifyContent::SpaceBetween,
                    column_gap: Val::Px(10.0),
                    ..default()
                })
                .with_children(|row| {
                    row.spawn((
                        Text::default(),
                        MenuText::body(MenuInk::PRIMARY),
                        Node {
                            min_width: Val::Px(96.0),
                            flex_shrink: 0.0,
                            ..default()
                        },
                        ViewerUiText::SourceFieldLabel(field_index),
                    ));
                    row.spawn(Node {
                        flex_grow: 1.0,
                        justify_content: JustifyContent::FlexStart,
                        align_items: AlignItems::Center,
                        column_gap: Val::Px(4.0),
                        min_width: Val::Px(0.0),
                        flex_shrink: 1.0,
                        ..default()
                    })
                    .with_children(|controls| {
                        controls
                            .spawn((
                                Button,
                                Node {
                                    display: Display::None,
                                    flex_grow: 1.0,
                                    min_width: Val::Px(160.0),
                                    flex_shrink: 1.0,
                                    min_height: Val::Px(SMALL_KEY_HEIGHT),
                                    padding: UiRect::horizontal(Val::Px(10.0)),
                                    align_items: AlignItems::Center,
                                    overflow: Overflow::clip(),
                                    ..default()
                                },
                                Chassis::well(),
                                ViewerUiButton::SourceFieldEdit(field_index),
                                TextEntryBox(TextEntryTarget::SourceField),
                                ViewerUiPanel::SourceFieldPart(field_index, FieldPart::Well),
                            ))
                            .with_children(|well| {
                                spawn_text_field_viewport(
                                    well,
                                    TextFieldBinding::SourceField(field_index),
                                    (
                                        Text::default(),
                                        MenuText::new(TextRole::Mono, MenuInk::PRIMARY),
                                        ViewerUiText::SourceFieldValue(field_index),
                                    ),
                                );
                            });
                        controls
                            .spawn((
                                Node {
                                    display: Display::None,
                                    column_gap: Val::Px(4.0),
                                    ..default()
                                },
                                ViewerUiPanel::SourceFieldPart(field_index, FieldPart::Steps),
                            ))
                            .with_children(|steppers| {
                                for (step, label) in
                                    [(Step::Lower, "\u{2212}"), (Step::Higher, "+")]
                                {
                                    spawn_small_key(
                                        steppers,
                                        ViewerUiButton::SourceFieldStep(field_index, step),
                                        label,
                                    );
                                }
                            });
                        spawn_choice_parts(
                            controls,
                            &ChoiceKeys {
                                pick: &|key| ViewerUiButton::SourceFieldPick(field_index, key),
                                open: ViewerUiButton::SourceFieldOpen(field_index),
                                part: &|part| ViewerUiPanel::SourceFieldPart(field_index, part),
                                option_text: &|key| {
                                    ViewerUiText::SourceFieldOption(field_index, key)
                                },
                                choice_text: ViewerUiText::SourceFieldChoice(field_index),
                            },
                        );
                    });
                });
            field.spawn((
                Text::default(),
                MenuText::new(TextRole::Control, MenuInk::MUTED),
                Node {
                    display: Display::None,
                    width: Val::Percent(100.0),
                    ..default()
                },
                ViewerUiText::SourceFieldDetail(field_index),
                ViewerUiPanel::SourceFieldDetail(field_index),
            ));
        });
}

/// Carries the draft and the list through a click on a source key.
pub(crate) fn handle_source_press(
    button: &ViewerUiButton,
    start_menu: &mut StartMenuState,
    form: &mut SourcesForm,
    text_entry: &mut TextEntry,
    combo: &mut MenuCombobox,
) {
    match *button {
        ViewerUiButton::SourceRemove(index) => start_menu.remove_source(index),
        ViewerUiButton::SourceMoveUp(index) => start_menu.move_source_up(index),
        ViewerUiButton::SourceTypePick(index) => form.pick_type(index),
        ViewerUiButton::SourceTypeOpen => {
            if form.type_form() == ChoiceForm::Combobox && !form.validating() {
                text_entry.cancel();
                combo.toggle(ComboOwner::SourceType, form.type_choices());
            }
        }
        ViewerUiButton::SourceFieldPick(index, key) => {
            if form.editing_field.is_some() {
                text_entry.cancel();
            }
            form.press_field_choice(index, key);
        }
        ViewerUiButton::SourceFieldOpen(index) => {
            if let Some(choices) = form.field_choices(index) {
                text_entry.cancel();
                combo.toggle(ComboOwner::SourceField(index), choices);
            }
        }
        ViewerUiButton::MenuComboOption(row) => {
            let current = match combo.owner() {
                Some(ComboOwner::SourceType) => Some(form.type_choices()),
                Some(ComboOwner::SourceField(index)) => form.field_choices(index),
                _ => return,
            };
            if !combo.still_offered(current.as_ref()) {
                combo.close();
                return;
            }
            match combo.pick(row) {
                Some((ComboOwner::SourceType, value)) => form.pick_type_value(&value),
                Some((ComboOwner::SourceField(index), value)) => {
                    form.pick_field_value(index, value);
                }
                _ => {}
            }
        }
        ViewerUiButton::SourceFieldStep(index, step) => {
            let is_text = form
                .visible_fields()
                .get(index)
                .is_some_and(|field| field.kind == FieldKind::Text);
            if is_text {
                begin_text_edit(form, text_entry, index);
            } else {
                form.step_field(index, step);
            }
        }
        ViewerUiButton::SourceFieldEdit(index) => begin_text_edit(form, text_entry, index),
        ViewerUiButton::SourceAdd => form.begin_add(),
        _ => {}
    }
}

fn begin_text_edit(form: &mut SourcesForm, text_entry: &mut TextEntry, index: usize) {
    if form.editing_field == Some(index)
        && text_entry.editing() == Some(TextEntryTarget::SourceField)
    {
        return;
    }
    let visible = form.visible_fields();
    let Some(field) = visible
        .get(index)
        .filter(|field| field.kind == FieldKind::Text && !field.disabled)
    else {
        return;
    };
    let current = form.effective(field).as_text();
    form.editing_field = Some(index);
    text_entry.begin(TextEntryTarget::SourceField, &current);
}

/// Carries what is typed into a field over to the draft as it is typed, so
/// the text survives the click on Add that ends the edit, and takes entries
/// the host accepted into the list.
pub fn apply_source_typing(
    text_entry: Res<TextEntry>,
    mut form: ResMut<SourcesForm>,
    mut start_menu: ResMut<StartMenuState>,
) {
    if let (Some(index), Some(typed)) = (
        form.editing_field,
        text_entry.text(TextEntryTarget::SourceField),
    ) {
        if form.typing_preview(index).as_deref() != Some(typed) {
            form.set_text_field(index, typed.to_owned());
        }
    }
    for entry in form.take_accepted() {
        if !start_menu.add_source(entry) {
            form.status = "That source is already listed.".to_owned();
        }
    }
}

/// Enter commits the field and submits when the schema requests it.
pub(crate) fn finish_source_edit(form: &mut SourcesForm, text_entry: &mut TextEntry) {
    if let Some(typed) = text_entry.take_submitted(TextEntryTarget::SourceField) {
        if let Some(index) = form.editing_field.take() {
            form.submit_text_field(index, typed);
        }
    }
}

/// The form's text for `text_kind`, or `None` for text it does not own.
pub(crate) fn source_form_text(
    text_kind: ViewerUiText,
    start_menu: &StartMenuState,
    form: &SourcesForm,
    text_entry: &TextEntry,
) -> Option<String> {
    Some(match text_kind {
        ViewerUiText::SourcesSummary => {
            let count = start_menu.sources.len();
            if count == 0 {
                "No sources selected".to_owned()
            } else if count > SOURCE_ROWS {
                format!("+{} more sources", count - SOURCE_ROWS)
            } else {
                String::new()
            }
        }
        ViewerUiText::SourceRowLabel(index) => start_menu
            .sources
            .get(index)
            .map(|entry| describe_source(entry, form.schema_of(&entry.plugin_id)))
            .unwrap_or_default(),
        ViewerUiText::SourceTypeLabel => form.type_label(),
        ViewerUiText::SourceTypeOption(index) => form
            .schemas
            .get(index)
            .map(|schema| crate::truncate_ui_label(&schema.label, VALUE_CHARS))
            .unwrap_or_default(),
        ViewerUiText::SourceFieldChoice(index) => {
            let visible = form.visible_fields();
            match visible.get(index) {
                Some(field) => match field_form(field) {
                    FieldForm::Choice(ChoiceForm::Checkbox { .. }) => choice_option_label(field, 0),
                    FieldForm::Choice(ChoiceForm::Combobox) => crate::truncate_ui_label(
                        &field_text(field, &form.effective(field)),
                        CHOICE_CHARS,
                    ),
                    _ => String::new(),
                },
                None => String::new(),
            }
        }
        ViewerUiText::SourceFieldOption(index, key) => form
            .visible_fields()
            .get(index)
            .map(|field| crate::truncate_ui_label(&choice_option_label(field, key), VALUE_CHARS))
            .unwrap_or_default(),
        ViewerUiText::SourceTypeDetail => form.type_detail(),
        ViewerUiText::SourceFormStatus => form.status_line(),
        ViewerUiText::SourceFieldLabel(index) => form
            .visible_fields()
            .get(index)
            .map(|field| field.label.clone())
            .unwrap_or_default(),
        ViewerUiText::SourceFieldDetail(index) => form
            .visible_fields()
            .get(index)
            .map(|field| field.detail.clone())
            .unwrap_or_default(),
        ViewerUiText::SourceFieldValue(index) => {
            let visible = form.visible_fields();
            match visible.get(index) {
                Some(field) if form.editing_field == Some(index) => {
                    match text_entry.before_text(TextEntryTarget::SourceField) {
                        Some(before) => before.to_owned(),
                        None => field_text(field, &form.effective(field)),
                    }
                }
                Some(field) if field_form(field) == FieldForm::Choice(ChoiceForm::Unavailable) => {
                    NO_OPTIONS.to_owned()
                }
                Some(field) => {
                    let text = field_text(field, &form.effective(field));
                    if text.is_empty() && field.kind == FieldKind::Text {
                        field
                            .placeholder
                            .clone()
                            .unwrap_or_else(|| "Type or paste\u{2026}".to_owned())
                    } else if field.kind == FieldKind::Text {
                        text
                    } else {
                        truncate_path_label(&text, VALUE_CHARS)
                    }
                }
                None => String::new(),
            }
        }
        _ => return None,
    })
}

/// Whether `SourceFieldValue(index)` is currently showing muted placeholder copy.
pub(crate) fn source_field_is_placeholder(
    index: usize,
    form: &SourcesForm,
    text_entry: &TextEntry,
) -> bool {
    if form.editing_field == Some(index)
        && text_entry.editing() == Some(TextEntryTarget::SourceField)
    {
        return false;
    }
    form.visible_fields().get(index).is_some_and(|field| {
        field.kind == FieldKind::Text && field_text(field, &form.effective(field)).is_empty()
    })
}

/// Shows the rows with a source to list and the fields that are visible.
pub(crate) fn source_form_panel_display(
    panel: ViewerUiPanel,
    start_menu: &StartMenuState,
    form: &SourcesForm,
) -> Option<Display> {
    match panel {
        ViewerUiPanel::SourceRow(index) => Some(display_if(index < start_menu.sources.len())),
        ViewerUiPanel::SourceField(index) => Some(display_if(index < form.field_count())),
        ViewerUiPanel::SourceFieldDetail(index) => Some(display_if(
            form.visible_fields()
                .get(index)
                .is_some_and(|field| !field.detail.is_empty()),
        )),
        ViewerUiPanel::SourceTypePart(part) => {
            Some(display_if(FieldForm::Choice(form.type_form()).shows(part)))
        }
        ViewerUiPanel::SourceFieldPart(index, part) => Some(display_if(
            form.field_form_at(index)
                .is_some_and(|field_form| field_form.shows(part)),
        )),
        _ => None,
    }
}

/// Whether a source key takes presses now, and whether it shows as
/// selected.
pub(crate) fn source_key_state(
    button: &ViewerUiButton,
    start_menu: &StartMenuState,
    form: &SourcesForm,
) -> Option<KeyState> {
    let field = |index: usize| form.visible_fields().get(index).cloned();
    Some(match *button {
        ViewerUiButton::SourceRemove(_) | ViewerUiButton::SourceMoveUp(_) => {
            KeyState::enabled(!start_menu.picking_folder)
        }
        ViewerUiButton::SourceTypePick(index) => match form.type_form() {
            // A single type is required: shown checked, taking no press.
            ChoiceForm::Checkbox { .. } => KeyState {
                enabled: false,
                active: true,
            },
            _ => KeyState {
                enabled: index < form.schemas.len() && !form.validating(),
                active: index == form.selected,
            },
        },
        ViewerUiButton::SourceTypeOpen => {
            KeyState::enabled(form.type_form() == ChoiceForm::Combobox && !form.validating())
        }
        ViewerUiButton::SourceFieldStep(index, _) => KeyState::enabled(
            field(index)
                .is_some_and(|field| field_form(&field) == FieldForm::Number && !field.disabled),
        ),
        ViewerUiButton::SourceFieldPick(index, key) => match field(index) {
            Some(field) => KeyState {
                enabled: choice_key_enabled(&field, key),
                active: choice_active(&field, &form.effective(&field), key),
            },
            None => KeyState::enabled(false),
        },
        ViewerUiButton::SourceFieldOpen(index) | ViewerUiButton::SourceFieldEdit(index) => {
            KeyState::enabled(field(index).is_some_and(|field| !field.disabled))
        }
        ViewerUiButton::SourceAdd => {
            KeyState::enabled(form.connected && !form.schemas.is_empty() && !form.validating())
        }
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::{ControlWidget, VisibleWhen};

    fn text_widget(id: &str, label: &str, value: &str) -> ControlWidget {
        serde_json::from_value(serde_json::json!({
            "kind": "text", "id": id, "label": label, "value": value
        }))
        .expect("text widget")
    }

    fn number_widget(id: &str, label: &str, value: f64) -> ControlWidget {
        serde_json::from_value(serde_json::json!({
            "kind": "slider", "id": id, "label": label, "value": value,
            "minimum": 1.0, "maximum": 100.0, "step": 1.0
        }))
        .expect("slider widget")
    }

    fn url_schema() -> SourceSchema {
        SourceSchema {
            plugin_id: "builtin:url-catalog".to_owned(),
            alias: "url".to_owned(),
            label: "Web page".to_owned(),
            description: "Media from a web page.".to_owned(),
            widgets: vec![
                text_widget("url", "Address", ""),
                number_widget("first_page", "First page", 1.0),
                number_widget("page_limit", "Most pages", 20.0),
                number_widget("search_depth", "Link depth", 0.0),
            ],
            visible_when: BTreeMap::from([
                (
                    "first_page".to_owned(),
                    VisibleWhen::Contains {
                        field: "url".to_owned(),
                        value: "*".to_owned(),
                    },
                ),
                (
                    "page_limit".to_owned(),
                    VisibleWhen::Contains {
                        field: "url".to_owned(),
                        value: "*".to_owned(),
                    },
                ),
            ]),
            numeric_presets: Default::default(),
            uses_browser_cookies: false,
        }
    }

    fn local_schema() -> SourceSchema {
        SourceSchema {
            plugin_id: LOCAL_FS_PLUGIN_ID.to_owned(),
            alias: "fs".to_owned(),
            label: "Folder".to_owned(),
            description: String::new(),
            widgets: vec![text_widget("path", "Folder", "")],
            visible_when: BTreeMap::new(),
            numeric_presets: Default::default(),
            uses_browser_cookies: false,
        }
    }

    fn ready_form() -> SourcesForm {
        let mut form = SourcesForm::default();
        form.set_connected(true);
        form.request_schemas();
        form.take_requests();
        form.show_schemas(vec![local_schema(), url_schema()]);
        form
    }

    fn visible_ids(form: &SourcesForm) -> Vec<String> {
        form.visible_fields()
            .into_iter()
            .map(|field| field.id)
            .collect()
    }

    fn choice_widget(id: &str, label: &str, value: &str, count: usize) -> ControlWidget {
        let options: Vec<_> = (0..count)
            .map(|index| serde_json::json!({"value": format!("v{index}"), "label": format!("Option {index}")}))
            .collect();
        serde_json::from_value(serde_json::json!({
            "kind": "select", "id": id, "label": label, "value": value, "options": options
        }))
        .expect("select widget")
    }

    fn schema_named(plugin_id: &str, label: &str) -> SourceSchema {
        SourceSchema {
            plugin_id: plugin_id.to_owned(),
            label: label.to_owned(),
            ..url_schema()
        }
    }

    fn spawned_form() -> App {
        let mut app = App::new();
        app.add_systems(Startup, |mut commands: Commands| {
            commands
                .spawn(Node::default())
                .with_children(spawn_source_form);
        });
        app.update();
        app
    }

    /// The parts of the type picker the form shows.
    fn type_parts(app: &mut App, form: &SourcesForm) -> Vec<FieldPart> {
        let start = StartMenuState::default();
        let world = app.world_mut();
        let mut panels = world.query::<&ViewerUiPanel>();
        let mut parts: Vec<_> = panels
            .iter(world)
            .filter_map(|&panel| match panel {
                ViewerUiPanel::SourceTypePart(part)
                    if source_form_panel_display(panel, &start, form) == Some(Display::Flex) =>
                {
                    Some(part)
                }
                _ => None,
            })
            .collect();
        parts.dedup();
        parts
    }

    #[test]
    fn numbered_url_form_renders_all_fields_with_steppers_only_on_numbers() {
        let mut schema = url_schema();
        schema.description = "Collect images, videos, and streams from a web page, with options for paging and following links.".into();
        let description = schema.description.clone();
        schema.widgets.extend([
            number_widget("page_step", "Page step", 1.0),
            number_widget("max_items", "Max items", 10.0),
            text_widget("quality", "Video quality", "720"),
            text_widget("save", "Save videos to disk", ""),
            text_widget("scroll", "Pages load more when scrolled", ""),
            text_widget("cookies", "Browser cookies", ""),
        ]);
        let mut form = ready_form();
        form.show_schemas(vec![schema]);
        form.set_text_field(0, "example.com/*".into());
        assert_eq!(form.visible_fields().len(), 10);

        let mut app = spawned_form();
        let world = app.world_mut();
        let start = StartMenuState::default();
        let mut rows = world.query::<&ViewerUiPanel>();
        let visible = rows
            .iter(world)
            .filter(|&&panel| {
                matches!(panel, ViewerUiPanel::SourceField(_))
                    && source_form_panel_display(panel, &start, &form) == Some(Display::Flex)
            })
            .count();
        assert_eq!(visible, 10);
        for (index, part, expected) in [
            (0, FieldPart::Well, Display::Flex),
            (0, FieldPart::Steps, Display::None),
            (1, FieldPart::Well, Display::Flex),
            (1, FieldPart::Steps, Display::Flex),
            (1, FieldPart::Combo, Display::None),
        ] {
            assert!(rows.iter(world).any(|&panel| {
                matches!(panel, ViewerUiPanel::SourceFieldPart(row, shown) if row == index && shown == part)
                    && source_form_panel_display(panel, &start, &form) == Some(expected)
            }));
        }
        assert_eq!(
            source_form_text(
                ViewerUiText::SourceTypeDetail,
                &start,
                &form,
                &TextEntry::default()
            ),
            Some(description)
        );
        assert_eq!(
            source_form_text(
                ViewerUiText::SourceTypeLabel,
                &start,
                &form,
                &TextEntry::default()
            ),
            Some("Web page".to_owned()),
            "no counter after the type"
        );
        // No arrow keys step through choices any more.
        let mut images = world.query::<&ImageNode>();
        assert!(!images.iter(world).any(|image| {
            image.image == crate::hud_style::HudIcon::ChevronLeft.handle()
                || image.image == crate::hud_style::HudIcon::ChevronRight.handle()
        }));
        assert_eq!(type_parts(&mut app, &form), [FieldPart::Check]);
        assert_eq!(
            source_key_state(&ViewerUiButton::SourceTypePick(0), &start, &form),
            Some(KeyState {
                enabled: false,
                active: true
            })
        );
    }

    #[test]
    fn the_type_picker_adapts_to_the_number_of_types() {
        let mut app = spawned_form();
        let start = StartMenuState::default();
        let mut form = ready_form();

        form.show_schemas(Vec::new());
        assert_eq!(type_parts(&mut app, &form), [FieldPart::Well]);
        assert_eq!(form.type_label(), "No source types");

        form.show_schemas(vec![schema_named("a", "Alpha"), schema_named("b", "Beta")]);
        assert_eq!(type_parts(&mut app, &form), [FieldPart::Segments]);
        assert_eq!(
            source_form_text(
                ViewerUiText::SourceTypeOption(1),
                &start,
                &form,
                &TextEntry::default()
            ),
            Some("Beta".to_owned())
        );
        let mut combo = MenuCombobox::default();
        let mut entry = TextEntry::default();
        let mut start_menu = StartMenuState::default();
        handle_source_press(
            &ViewerUiButton::SourceTypePick(1),
            &mut start_menu,
            &mut form,
            &mut entry,
            &mut combo,
        );
        assert_eq!(form.selected_plugin(), Some("b"));
        assert_eq!(
            source_key_state(&ViewerUiButton::SourceTypePick(1), &start, &form),
            Some(KeyState {
                enabled: true,
                active: true
            })
        );

        form.show_schemas(vec![
            schema_named("a", "Alpha"),
            schema_named("b", "Beta"),
            schema_named("c", "Gamma"),
        ]);
        assert_eq!(type_parts(&mut app, &form), [FieldPart::Combo]);
        handle_source_press(
            &ViewerUiButton::SourceTypeOpen,
            &mut start_menu,
            &mut form,
            &mut entry,
            &mut combo,
        );
        assert_eq!(combo.owner(), Some(ComboOwner::SourceType));
        assert_eq!(combo.options().len(), 3);
        assert_eq!(combo.selected(), "b", "the open list holds the picked type");
        let row = (0..3)
            .find(|&row| {
                combo
                    .row_option(row)
                    .is_some_and(|option| option.value == "c")
            })
            .unwrap();
        handle_source_press(
            &ViewerUiButton::MenuComboOption(row),
            &mut start_menu,
            &mut form,
            &mut entry,
            &mut combo,
        );
        assert_eq!(form.selected_plugin(), Some("c"));
        assert!(!combo.is_open());
    }

    #[test]
    fn choice_fields_pick_by_checkbox_segment_or_combobox() {
        let mut schema = url_schema();
        schema.widgets = vec![
            choice_widget("none", "Nothing", "", 0),
            choice_widget("one", "Optional", "", 1),
            choice_widget("required", "Required", "v0", 1),
            choice_widget("two", "Mode", "v0", 2),
            choice_widget("many", "Shape", "v0", 5),
        ];
        schema.visible_when.clear();
        let mut form = ready_form();
        form.show_schemas(vec![schema]);
        let start = StartMenuState::default();
        let forms: Vec<_> = (0..5)
            .map(|index| form.field_form_at(index).unwrap())
            .collect();
        assert_eq!(
            forms,
            [
                FieldForm::Choice(ChoiceForm::Unavailable),
                FieldForm::Choice(ChoiceForm::Checkbox { clearable: true }),
                FieldForm::Choice(ChoiceForm::Checkbox { clearable: false }),
                FieldForm::Choice(ChoiceForm::Toggle),
                FieldForm::Choice(ChoiceForm::Combobox),
            ]
        );
        let text = |form: &SourcesForm, kind| {
            source_form_text(kind, &start, form, &TextEntry::default()).unwrap()
        };
        assert_eq!(text(&form, ViewerUiText::SourceFieldValue(0)), "No options");
        assert_eq!(text(&form, ViewerUiText::SourceFieldChoice(1)), "Option 0");

        form.press_field_choice(1, 0);
        assert_eq!(form.values()["one"].as_text(), "v0");
        form.press_field_choice(1, 0);
        assert_eq!(
            form.values()["one"].as_text(),
            "",
            "a clearable box unchecks"
        );
        form.press_field_choice(2, 0);
        assert_eq!(
            form.values()["required"].as_text(),
            "v0",
            "a required one stays"
        );
        assert_eq!(
            source_key_state(&ViewerUiButton::SourceFieldPick(2, 0), &start, &form),
            Some(KeyState {
                enabled: false,
                active: true
            })
        );

        form.press_field_choice(3, 1);
        assert_eq!(form.values()["two"].as_text(), "v1");
        assert_eq!(
            text(&form, ViewerUiText::SourceFieldOption(3, 1)),
            "Option 1"
        );

        let mut combo = MenuCombobox::default();
        let mut entry = TextEntry::default();
        let mut start_menu = StartMenuState::default();
        handle_source_press(
            &ViewerUiButton::SourceFieldOpen(4),
            &mut start_menu,
            &mut form,
            &mut entry,
            &mut combo,
        );
        assert_eq!(combo.owner(), Some(ComboOwner::SourceField(4)));
        handle_source_press(
            &ViewerUiButton::MenuComboOption(3),
            &mut start_menu,
            &mut form,
            &mut entry,
            &mut combo,
        );
        assert_eq!(form.values()["many"].as_text(), "v3");
        assert_eq!(text(&form, ViewerUiText::SourceFieldChoice(4)), "Option 3");
        form.pick_field_value(4, "not an option".to_owned());
        assert_eq!(form.values()["many"].as_text(), "v3");
    }

    #[test]
    fn enter_submits_the_current_visible_fields_and_numeric_steps_follow_presets() {
        let mut schema = url_schema();
        schema.widgets[0] = serde_json::from_value(serde_json::json!({
            "kind": "text", "id": "url", "label": "URL", "value": "", "submit_on_enter": true,
        }))
        .unwrap();
        schema
            .numeric_presets
            .insert("page_limit".into(), vec![1., 5., 10., 20., 50.]);
        let mut form = ready_form();
        form.show_schemas(vec![schema]);
        form.set_text_field(0, "example.com/gallery/*".to_owned());
        let index = visible_ids(&form)
            .iter()
            .position(|id| id == "page_limit")
            .unwrap();
        let before = form.values()["page_limit"].as_number().unwrap();
        form.step_field(index, Step::Higher);
        let expected = preset_step(&[1., 5., 10., 20., 50.], before, Step::Higher).unwrap();
        assert_eq!(form.values()["page_limit"].as_number(), Some(expected));
        form.submit_text_field(0, "example.com/gallery/*".to_owned());
        let requests = form.take_requests();
        let [SourcesRequest::Validate { config, .. }] = requests.as_slice() else {
            panic!("Enter should submit validation");
        };
        assert_eq!(config["url"].as_text(), "example.com/gallery/*");
        assert_eq!(config["page_limit"].as_number(), Some(expected));
    }

    #[test]
    fn paging_fields_show_only_once_the_address_has_a_star() {
        let mut form = ready_form();
        assert_eq!(visible_ids(&form), ["url", "search_depth"]);
        form.set_text_field(0, "https://example.com/gallery".to_owned());
        assert_eq!(visible_ids(&form), ["url", "search_depth"]);
        form.set_text_field(0, "https://example.com/gallery/*".to_owned());
        assert_eq!(
            visible_ids(&form),
            ["url", "first_page", "page_limit", "search_depth"]
        );
        form.set_text_field(0, "https://example.com/gallery".to_owned());
        assert_eq!(visible_ids(&form), ["url", "search_depth"]);
    }

    #[test]
    fn the_local_folder_schema_is_left_to_the_folder_key() {
        let form = ready_form();
        assert_eq!(form.schemas().len(), 1);
        assert_eq!(form.selected_plugin(), Some("builtin:url-catalog"));
    }

    #[test]
    fn schemas_are_asked_for_once_per_connection() {
        let mut form = SourcesForm::default();
        form.request_schemas();
        assert!(form.take_requests().is_empty(), "nothing to ask offline");
        form.set_connected(true);
        form.request_schemas();
        form.request_schemas();
        assert_eq!(form.take_requests(), [SourcesRequest::Schemas]);
        form.fail("down");
        assert!(form.status_line().contains("down"));
        form.request_schemas();
        assert_eq!(form.take_requests(), [SourcesRequest::Schemas]);
    }

    #[test]
    fn adding_sends_only_the_visible_fields_and_lists_what_the_host_normalised() {
        let mut form = ready_form();
        form.set_text_field(0, "example.com/g".to_owned());
        form.begin_add();
        let requests = form.take_requests();
        let [SourcesRequest::Validate {
            plugin_id, config, ..
        }] = requests.as_slice()
        else {
            panic!("one validation");
        };
        assert_eq!(plugin_id, "builtin:url-catalog");
        assert!(config.contains_key("url") && config.contains_key("search_depth"));
        assert!(
            !config.contains_key("first_page"),
            "hidden fields are not sent"
        );
        assert!(form.validating());

        // Asking again while the check runs does nothing.
        form.begin_add();
        assert!(form.take_requests().is_empty());

        let normalised = ControlValues::from([(
            "url".to_owned(),
            ControlValue::Text("https://example.com/g".to_owned()),
        )]);
        let ticket = form.validating.clone().unwrap_or_default();
        form.validated(
            &ticket,
            config.clone(),
            SourceValidateResponse {
                valid: true,
                normalized: Some(normalised.clone()),
                error: None,
            },
        );
        let accepted = form.take_accepted();
        assert_eq!(accepted.len(), 1);
        assert_eq!(accepted[0].config, normalised);
        assert_eq!(
            form.typing_preview(0).as_deref(),
            Some(""),
            "the address is cleared for the next one"
        );
    }

    #[test]
    fn a_rejected_draft_shows_the_hosts_reason_and_lists_nothing() {
        let mut form = ready_form();
        form.begin_add();
        form.take_requests();
        let ticket = form.validating.clone().unwrap_or_default();
        form.validated(
            &ticket,
            ControlValues::new(),
            SourceValidateResponse {
                valid: false,
                normalized: None,
                error: Some("Enter an address.".to_owned()),
            },
        );
        assert!(form.take_accepted().is_empty());
        assert_eq!(form.status_line(), "Enter an address.");
        assert!(!form.validating());
    }

    #[test]
    fn a_verdict_for_a_source_no_longer_awaited_is_ignored() {
        let mut form = ready_form();
        let ticket = form.validating.clone().unwrap_or_default();
        form.validated(
            &ticket,
            ControlValues::new(),
            SourceValidateResponse {
                valid: true,
                normalized: None,
                error: None,
            },
        );
        assert!(form.take_accepted().is_empty());
    }

    #[test]
    fn discovery_form_separates_drafts_and_discards_late_replies() {
        let mut form = ready_form();
        form.set_text_field(0, "catalog".into());
        form.begin_add();
        let source = form.validating.clone().unwrap();
        form.switch(FormPurpose::Discovery);
        form.show_schemas(vec![url_schema()]);
        assert_eq!(form.typing_preview(0).as_deref(), Some(""));
        form.set_text_field(0, "pool".into());
        form.begin_add();
        let pool = form.validating.clone().unwrap();
        let ok = SourceValidateResponse {
            valid: true,
            error: None,
            normalized: None,
        };
        form.validated(&source, ControlValues::new(), ok.clone());
        let mut stale = pool.clone();
        stale.request_id += 1;
        form.validated(&stale, ControlValues::new(), ok.clone());
        assert!(form.awaiting(&pool));
        assert!(form.take_for(FormPurpose::Discovery).is_empty());
        form.validated(&pool, ControlValues::new(), ok.clone());
        assert!(form.take_accepted().is_empty());
        let saved = form.take_for(FormPurpose::Discovery);
        assert_eq!(saved.len(), 1);
        assert!(!pool.key.entry_id.is_empty());
        assert_eq!(saved[0].entry_id, pool.key.entry_id);
        assert_ne!(form.key(&pool.key.plugin_id), pool.key);
        form.switch(FormPurpose::Source);
        form.show_schemas(vec![url_schema()]);
        assert_eq!(form.typing_preview(0).as_deref(), Some("catalog"));
        form.begin_add();
        form.validated(&source, ControlValues::new(), ok);
        assert!(form.validating());
        assert!(form.take_accepted().is_empty());
    }
    #[test]
    fn number_fields_step_within_their_range() {
        let mut form = ready_form();
        form.set_text_field(0, "https://example.com/*".to_owned());
        // `first_page` is visible field 1.
        form.step_field(1, Step::Higher);
        assert_eq!(
            form.values().get("first_page"),
            Some(&ControlValue::Number(2.0))
        );
        for _ in 0..10 {
            form.step_field(1, Step::Lower);
        }
        assert_eq!(
            form.values().get("first_page"),
            Some(&ControlValue::Number(1.0))
        );
    }

    #[test]
    fn entries_are_listed_by_what_they_hold() {
        let schema = url_schema();
        let entry = SourceEntry {
            plugin_id: schema.plugin_id.clone(),
            entry_id: String::new(),
            config: ControlValues::from([
                (
                    "url".to_owned(),
                    ControlValue::Text("https://example.com/*".to_owned()),
                ),
                ("page_limit".to_owned(), ControlValue::Number(20.0)),
            ]),
        };
        let described = describe_source(&entry, Some(&schema));
        assert!(described.starts_with("Web page\n"));
        assert!(described.contains("https://example.com/*"));
        assert!(described.contains("Most pages"));
        assert_eq!(
            describe_source(&local_folder_entry("/data/one"), None),
            "/data/one"
        );
        assert!(describe_source(&entry, None).starts_with("builtin:url-catalog\n"));
    }

    #[test]
    fn local_folder_entries_round_trip() {
        let entry = local_folder_entry("/data/one");
        assert_eq!(local_folder_path(&entry), Some("/data/one"));
        assert_eq!(
            local_folder_path(&SourceEntry {
                plugin_id: "other".to_owned(),
                ..entry
            }),
            None
        );
    }

    #[test]
    fn source_path_paste_trims_trailing_newline() {
        let mut form = SourcesForm::default();
        form.set_connected(true);
        form.request_schemas();
        form.take_requests();
        form.show_schemas(vec![SourceSchema {
            plugin_id: "example:plot".to_owned(),
            alias: "plot".to_owned(),
            label: "Plot".to_owned(),
            description: String::new(),
            widgets: vec![text_widget("path", "Folder", "")],
            visible_when: BTreeMap::new(),
            numeric_presets: Default::default(),
            uses_browser_cookies: false,
        }]);
        assert!(!form.visible_fields()[0].submit_on_enter);
        let mut text_entry = TextEntry::default();
        begin_text_edit(&mut form, &mut text_entry, 0);
        text_entry.paste("/x\n");
        assert_eq!(text_entry.text(TextEntryTarget::SourceField), Some("/x"));
    }

    #[test]
    fn sources_form_remembers_picked_type_across_reconnect_and_purpose_switch() {
        let second = SourceSchema {
            plugin_id: "example:second".to_owned(),
            alias: "second".to_owned(),
            label: "Second".to_owned(),
            description: String::new(),
            widgets: vec![text_widget("path", "Folder", "")],
            visible_when: BTreeMap::new(),
            numeric_presets: Default::default(),
            uses_browser_cookies: false,
        };
        let schemas = vec![url_schema(), second];
        let mut form = SourcesForm::default();
        form.set_connected(true);
        form.show_schemas(schemas.clone());
        form.pick_type(1);
        assert_eq!(form.selected_plugin(), Some("example:second"));

        // Disconnect + reconnect preserves the picked Source plugin.
        form.set_connected(false);
        form.set_connected(true);
        form.show_schemas(schemas.clone());
        assert_eq!(form.selected_plugin(), Some("example:second"));

        // Opening Discover and returning to Sources preserves the picked Source plugin.
        form.switch(FormPurpose::Discovery);
        form.show_schemas(vec![url_schema()]);
        form.switch(FormPurpose::Source);
        form.show_schemas(schemas);
        assert_eq!(form.selected_plugin(), Some("example:second"));
    }

    #[test]
    fn enter_in_any_sources_form_text_field_submits_validate_add() {
        let mut form = ready_form();
        form.switch(FormPurpose::Discovery);
        form.show_schemas(vec![url_schema()]);
        assert!(!form.visible_fields()[0].submit_on_enter);

        let mut text_entry = TextEntry::default();
        begin_text_edit(&mut form, &mut text_entry, 0);
        text_entry.paste("https://gallery.example/search?q={query}&page=*");
        text_entry.submit_for_test();
        finish_source_edit(&mut form, &mut text_entry);

        let requests = form.take_requests();
        assert!(
            matches!(
                requests.as_slice(),
                [SourcesRequest::Validate { config, .. }]
                    if config["url"].as_text() == "https://gallery.example/search?q={query}&page=*"
            ),
            "expected Enter to trigger Validate/Add, got {requests:?}"
        );
    }
}
