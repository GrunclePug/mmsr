//! Unified scrollable, selectable text-field viewport, caret rendering, and
//! pointer interaction (click-to-place caret, drag selection, double-click
//! word selection via [`Action::TextSelectWord`], and triple-click select-all).

use bevy::ecs::system::SystemParam;
use bevy::prelude::*;
use bevy::text::{TextBackgroundColor, TextLayoutInfo};
use bevy::ui::{UiGlobalTransform, UiTransform, Val2};
use bevy::window::PrimaryWindow;

use crate::choice_control::{logical_rect, ComboFilterPart, ComboSource, MenuCombobox};
use crate::control_panel::ControlPanelState;
use crate::hud_style::{ui_color, HudTheme};
use crate::input_bindings::{
    Action, BindingEditor, ControlBindings, ControlInputState, Modifier, Modifiers, UiPointerInput,
    DOUBLE_TAP_SECONDS,
};
use crate::plugins_panel::PluginsPanel;
use crate::sources_panel::SourcesForm;
use crate::text_edit::TextEditBuffer;
use crate::text_entry::{ActivePluginTextInput, TextEntry, TextEntryTarget};

/// Width of the vertical text caret bar, in logical pixels.
const CARET_WIDTH_PX: f32 = 1.5;
/// Extra horizontal breathing room kept to the right of the caret so it never
/// clips against the viewport's right edge while typing.
const CARET_RIGHT_MARGIN_PX: f32 = 3.0;
/// Full on+off caret blink cycle duration, in seconds.
const CARET_BLINK_PERIOD_SECS: f32 = 1.06;
/// Maximum pointer travel between clicks that still count as a double- or
/// triple-click inside the same text field.
const MULTI_CLICK_MAX_DISTANCE_PX: f32 = 12.0;

/// Identifies which editable text buffer owns a [`TextFieldViewport`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TextFieldBinding {
    /// A single-instance [`TextEntry`] target (`FolderName`, `Search`,
    /// `ControlsFilter`, `PluginSpec`, `SessionCommand`).
    Entry(TextEntryTarget),
    /// An indexed [`SourcesForm`] text field (`TextEntryTarget::SourceField`).
    SourceField(usize),
    /// An indexed [`PluginsPanel`] text field (`TextEntryTarget::PluginField`).
    PluginField(usize),
    /// A sandboxed plugin Surface A `TextInput` (`TextEntryTarget::PluginSurface`).
    PluginSurface { module_key: String, node_id: String },
    /// A server-described control-panel text widget (`FocusOwner::TextField`).
    ControlPanel(String),
    /// A combobox popup's live type-to-filter input (`MenuCombobox` or
    /// `ControlPanelState`'s open dropdown).
    ComboFilter(ComboSource),
}

/// Clipped viewport wrapping a text field's `Text`, selection spans, and caret.
#[derive(Component, Clone, Debug)]
pub struct TextFieldViewport {
    pub binding: TextFieldBinding,
    pub text: Entity,
    pub selected_span: Entity,
    pub suffix_span: Entity,
    pub caret: Entity,
    pub scroll_x: f32,
    pub scroll_y: f32,
    last_revision: u64,
    caret_blink_secs: f32,
}

/// Marks the primary `Text` node inside a [`TextFieldViewport`].
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct TextFieldText;

/// Marks the highlighted selection `TextSpan` child of a [`TextFieldText`].
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct TextFieldSelectedSpan;

/// Marks the post-caret / post-selection `TextSpan` child of a [`TextFieldText`].
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct TextFieldSuffixSpan;

/// Marks the vertical caret bar inside a [`TextFieldViewport`].
#[derive(Component, Clone, Copy, Debug, Default)]
pub struct TextFieldCaret;

/// Spawns a clipped, scrollable text-field viewport inside a text well and
/// returns the spawned primary `Text` entity.
pub(crate) fn spawn_text_field_viewport(
    well: &mut ChildSpawnerCommands,
    binding: TextFieldBinding,
    text_bundle: impl Bundle,
) -> Entity {
    spawn_text_field_viewport_with_extra(well, binding, text_bundle, |_| {})
}

/// Same as [`spawn_text_field_viewport`], allowing extra sibling nodes (such
/// as a placeholder text node) inside the clipped viewport.
pub(crate) fn spawn_text_field_viewport_with_extra(
    well: &mut ChildSpawnerCommands,
    binding: TextFieldBinding,
    text_bundle: impl Bundle,
    extra: impl FnOnce(&mut ChildSpawnerCommands),
) -> Entity {
    let mut text_entity = Entity::PLACEHOLDER;
    let mut selected_span = Entity::PLACEHOLDER;
    let mut suffix_span = Entity::PLACEHOLDER;
    let mut caret_entity = Entity::PLACEHOLDER;

    let mut viewport_cmd = well.spawn(Node {
        flex_grow: 1.0,
        min_width: Val::Px(0.0),
        align_self: AlignSelf::Stretch,
        align_items: AlignItems::Center,
        overflow: Overflow::clip(),
        ..default()
    });
    viewport_cmd.with_children(|viewport| {
        text_entity = viewport
            .spawn((
                text_bundle,
                TextLayout::new_with_no_wrap(),
                Node {
                    flex_shrink: 0.0,
                    ..default()
                },
                UiTransform::default(),
                TextFieldText,
            ))
            .with_children(|text| {
                selected_span = text
                    .spawn((
                        TextSpan::default(),
                        TextBackgroundColor(Color::NONE),
                        TextFieldSelectedSpan,
                    ))
                    .id();
                suffix_span = text.spawn((TextSpan::default(), TextFieldSuffixSpan)).id();
            })
            .id();
        extra(viewport);
        caret_entity = viewport
            .spawn((
                Node {
                    display: Display::None,
                    position_type: PositionType::Absolute,
                    left: Val::Px(0.0),
                    width: Val::Px(CARET_WIDTH_PX),
                    height: Val::Px(15.0),
                    ..default()
                },
                BackgroundColor(Color::WHITE),
                TextFieldCaret,
            ))
            .id();
    });
    viewport_cmd.insert(TextFieldViewport {
        binding,
        text: text_entity,
        selected_span,
        suffix_span,
        caret: caret_entity,
        scroll_x: 0.0,
        scroll_y: 0.0,
        last_revision: 0,
        caret_blink_secs: 0.0,
    });
    text_entity
}

#[derive(SystemParam)]
pub struct TextFieldReadOwners<'w> {
    text_entry: Option<Res<'w, TextEntry>>,
    control_panel: Option<Res<'w, ControlPanelState>>,
    sources_form: Option<Res<'w, SourcesForm>>,
    plugins_panel: Option<Res<'w, PluginsPanel>>,
    active_plugin: Option<Res<'w, ActivePluginTextInput>>,
    menu_combo: Option<Res<'w, MenuCombobox>>,
}

fn active_buffer<'a>(
    binding: &TextFieldBinding,
    text_entry: Option<&'a TextEntry>,
    control_panel: Option<&'a ControlPanelState>,
    sources_form: Option<&'a SourcesForm>,
    plugins_panel: Option<&'a PluginsPanel>,
    active_plugin: Option<&'a ActivePluginTextInput>,
    menu_combo: Option<&'a MenuCombobox>,
) -> Option<&'a TextEditBuffer> {
    let other_text_active = text_entry.is_some_and(TextEntry::is_active)
        || menu_combo.is_some_and(MenuCombobox::is_open);
    match binding {
        TextFieldBinding::Entry(target) => text_entry.and_then(|entry| entry.buffer_for(*target)),
        TextFieldBinding::SourceField(index) => {
            if sources_form.is_some_and(|form| form.editing_field_index() == Some(*index)) {
                text_entry.and_then(|entry| entry.buffer_for(TextEntryTarget::SourceField))
            } else {
                None
            }
        }
        TextFieldBinding::PluginField(index) => {
            if plugins_panel.is_some_and(|panel| panel.editing_field_index() == Some(*index)) {
                text_entry.and_then(|entry| entry.buffer_for(TextEntryTarget::PluginField))
            } else {
                None
            }
        }
        TextFieldBinding::PluginSurface {
            module_key,
            node_id,
        } => {
            let owns = active_plugin
                .and_then(|active| active.0.as_ref())
                .is_some_and(|(m, n)| m == module_key && n == node_id);
            if owns {
                text_entry.and_then(|entry| entry.buffer_for(TextEntryTarget::PluginSurface))
            } else {
                None
            }
        }
        TextFieldBinding::ControlPanel(control_id) => {
            if other_text_active {
                None
            } else {
                control_panel.and_then(|panel| panel.focused_text_buffer(control_id))
            }
        }
        TextFieldBinding::ComboFilter(ComboSource::Menu) => menu_combo
            .filter(|combo| combo.is_open())
            .map(|combo| combo.list().filter_buffer()),
        TextFieldBinding::ComboFilter(ComboSource::Control) => {
            if other_text_active {
                None
            } else {
                control_panel
                    .filter(|panel| panel.dropdown_active())
                    .map(|panel| panel.combo_list().filter_buffer())
            }
        }
    }
}

fn active_buffer_mut<'a>(
    binding: &TextFieldBinding,
    text_entry: Option<&'a mut TextEntry>,
    control_panel: Option<&'a mut ControlPanelState>,
    sources_form: Option<&SourcesForm>,
    plugins_panel: Option<&PluginsPanel>,
    active_plugin: Option<&ActivePluginTextInput>,
    menu_combo: Option<&'a mut MenuCombobox>,
) -> Option<&'a mut TextEditBuffer> {
    match binding {
        TextFieldBinding::Entry(target) => {
            text_entry.and_then(|entry| entry.buffer_for_mut(*target))
        }
        TextFieldBinding::SourceField(index) => {
            if sources_form.is_some_and(|form| form.editing_field_index() == Some(*index)) {
                text_entry.and_then(|entry| entry.buffer_for_mut(TextEntryTarget::SourceField))
            } else {
                None
            }
        }
        TextFieldBinding::PluginField(index) => {
            if plugins_panel.is_some_and(|panel| panel.editing_field_index() == Some(*index)) {
                text_entry.and_then(|entry| entry.buffer_for_mut(TextEntryTarget::PluginField))
            } else {
                None
            }
        }
        TextFieldBinding::PluginSurface {
            module_key,
            node_id,
        } => {
            let owns = active_plugin
                .and_then(|active| active.0.as_ref())
                .is_some_and(|(m, n)| m == module_key && n == node_id);
            if owns {
                text_entry.and_then(|entry| entry.buffer_for_mut(TextEntryTarget::PluginSurface))
            } else {
                None
            }
        }
        TextFieldBinding::ControlPanel(control_id) => {
            control_panel.and_then(|panel| panel.focused_text_buffer_mut(control_id))
        }
        TextFieldBinding::ComboFilter(ComboSource::Menu) => menu_combo
            .filter(|combo| combo.is_open())
            .map(|combo| combo.list_mut().filter_buffer_mut()),
        TextFieldBinding::ComboFilter(ComboSource::Control) => control_panel
            .filter(|panel| panel.dropdown_active())
            .map(|panel| panel.combo_list_mut().filter_buffer_mut()),
    }
}

/// Computes the 1D viewport scroll offset that keeps `[caret_pos, caret_pos + caret_margin]`
/// inside `[scroll, scroll + viewport_span]` while never leaving dead space
/// past the end of `content_span`.
pub(crate) fn compute_scroll_offset(
    current_scroll: f32,
    caret_pos: f32,
    content_span: f32,
    viewport_span: f32,
    caret_margin: f32,
) -> f32 {
    if viewport_span <= 0.0 {
        return 0.0;
    }
    let max_scroll = (content_span + caret_margin - viewport_span).max(0.0);
    if max_scroll <= 0.0 {
        return 0.0;
    }
    let mut scroll = current_scroll.clamp(0.0, max_scroll);
    if caret_pos < scroll {
        scroll = caret_pos;
    } else if caret_pos + caret_margin > scroll + viewport_span {
        scroll = caret_pos + caret_margin - viewport_span;
    }
    scroll.clamp(0.0, max_scroll)
}

#[derive(Clone, Copy, Debug, PartialEq)]
struct CaretMetrics {
    x: f32,
    top: Option<f32>,
    height: f32,
}

fn caret_metrics(
    buffer: &TextEditBuffer,
    layout: &TextLayoutInfo,
    font_size: f32,
    inv_scale: f32,
) -> CaretMetrics {
    let default_height = (font_size * 1.2).max(12.0);
    let text = buffer.text();
    let cursor = buffer.cursor();
    let is_multiline = text.contains('\n');

    if text.is_empty() || cursor == 0 {
        let top = is_multiline.then_some(0.0);
        return CaretMetrics {
            x: 0.0,
            top,
            height: default_height,
        };
    }

    let trailing_newline = text[..cursor].ends_with('\n');
    let line_height = layout
        .run_geometry
        .first()
        .map(|run| run.bounds.height() * inv_scale)
        .filter(|h| *h > 1.0)
        .unwrap_or(default_height);

    let line_top_for_index = |line_index: usize| -> f32 {
        let line_count = text.split('\n').count();
        let bands = compute_line_bands(line_count, layout);
        bands
            .get(line_index)
            .map_or(line_index as f32 * line_height, |&(min_y, _)| {
                min_y * inv_scale
            })
    };

    if let Some(selection) = buffer.selection() {
        if cursor == selection.start {
            if selection.start == 0 {
                return CaretMetrics {
                    x: 0.0,
                    top: is_multiline.then_some(0.0),
                    height: line_height,
                };
            }
            if let Some(run) = layout.run_geometry.iter().find(|run| run.span_index == 1) {
                return CaretMetrics {
                    x: run.bounds.min.x * inv_scale,
                    top: is_multiline.then_some(run.bounds.min.y * inv_scale),
                    height: (run.bounds.height() * inv_scale).max(default_height * 0.75),
                };
            }
            if !trailing_newline {
                if let Some(run) = layout.run_geometry.iter().rfind(|run| run.span_index == 0) {
                    return CaretMetrics {
                        x: run.bounds.max.x * inv_scale,
                        top: is_multiline.then_some(run.bounds.min.y * inv_scale),
                        height: (run.bounds.height() * inv_scale).max(default_height * 0.75),
                    };
                }
            }
        } else {
            if trailing_newline {
                let line_index = text[..cursor].bytes().filter(|&b| b == b'\n').count();
                return CaretMetrics {
                    x: 0.0,
                    top: Some(line_top_for_index(line_index)),
                    height: line_height,
                };
            }
            if let Some(run) = layout.run_geometry.iter().rfind(|run| run.span_index == 1) {
                return CaretMetrics {
                    x: run.bounds.max.x * inv_scale,
                    top: is_multiline.then_some(run.bounds.min.y * inv_scale),
                    height: (run.bounds.height() * inv_scale).max(default_height * 0.75),
                };
            }
        }
    } else if trailing_newline {
        let line_index = text[..cursor].bytes().filter(|&b| b == b'\n').count();
        return CaretMetrics {
            x: 0.0,
            top: Some(line_top_for_index(line_index)),
            height: line_height,
        };
    } else if let Some(run) = layout.run_geometry.iter().rfind(|run| run.span_index == 0) {
        return CaretMetrics {
            x: run.bounds.max.x * inv_scale,
            top: is_multiline.then_some(run.bounds.min.y * inv_scale),
            height: (run.bounds.height() * inv_scale).max(default_height * 0.75),
        };
    }

    // Fallback before Bevy's text pipeline has laid out the updated runs.
    // `TextLayoutInfo::size` is already in logical pixels (Bevy divides by the
    // node's scale factor in `widget::text_system`).
    let fallback_x = if cursor >= text.len() {
        layout.size.x
    } else {
        0.0
    };
    CaretMetrics {
        x: fallback_x,
        top: is_multiline.then_some(0.0),
        height: line_height,
    }
}

/// Builds full physical-pixel `(min_y, max_y)` vertical bands for every logical
/// line in `0..line_count` from `run_geometry`, interpolating blank lines across
/// the actual vertical gap between neighboring runs (or trailing layout height).
fn compute_line_bands(line_count: usize, layout: &TextLayoutInfo) -> Vec<(f32, f32)> {
    let total_phys_h = layout.size.y * layout.scale_factor.max(1.0);
    let default_line_height = layout
        .run_geometry
        .first()
        .map(|run| run.bounds.height())
        .filter(|h| *h > 1.0)
        .unwrap_or_else(|| (total_phys_h / line_count.max(1) as f32).max(1.0));

    let mut known_bands: Vec<Option<(f32, f32)>> = vec![None; line_count];
    for (line_i, slot) in known_bands.iter_mut().enumerate() {
        if let Some(glyph) = layout.glyphs.iter().find(|g| g.line_index == line_i) {
            let matched_run = layout
                .run_geometry
                .iter()
                .find(|run| {
                    glyph.position.y >= run.bounds.min.y && glyph.position.y <= run.bounds.max.y
                })
                .or_else(|| {
                    layout.run_geometry.iter().min_by(|a, b| {
                        let da = (a.bounds.center().y - glyph.position.y).abs();
                        let db = (b.bounds.center().y - glyph.position.y).abs();
                        da.total_cmp(&db)
                    })
                });
            if let Some(run) = matched_run {
                *slot = Some((run.bounds.min.y, run.bounds.max.y));
            }
        }
    }
    (0..line_count)
        .map(|idx| {
            if let Some(band) = known_bands[idx] {
                return band;
            }
            let prev = (0..idx)
                .rev()
                .find_map(|i| known_bands[i].map(|(_, max_y)| (i, max_y)));
            let next =
                ((idx + 1)..line_count).find_map(|i| known_bands[i].map(|(min_y, _)| (i, min_y)));
            match (prev, next) {
                (Some((pi, prev_max)), Some((ni, next_min))) if next_min > prev_max => {
                    let gap_lines = (ni - pi - 1) as f32;
                    let step = (next_min - prev_max) / gap_lines;
                    let offset = (idx - pi - 1) as f32;
                    (prev_max + offset * step, prev_max + (offset + 1.0) * step)
                }
                (Some((pi, prev_max)), _) => {
                    let trailing_lines = (line_count - 1 - pi) as f32;
                    let step = if total_phys_h > prev_max + 0.5 && trailing_lines > 0.0 {
                        (total_phys_h - prev_max) / trailing_lines
                    } else {
                        default_line_height
                    };
                    let offset = (idx - pi - 1) as f32;
                    (prev_max + offset * step, prev_max + (offset + 1.0) * step)
                }
                (None, Some((ni, next_min))) => {
                    let steps_back = (ni - idx) as f32;
                    let top = next_min - steps_back * default_line_height;
                    (top, top + default_line_height)
                }
                (None, None) => {
                    let top = idx as f32 * default_line_height;
                    (top, top + default_line_height)
                }
            }
        })
        .collect()
}

/// Maps a point in the text block's physical-pixel coordinate space to the
/// nearest UTF-8 byte boundary in `text`.
pub(crate) fn hit_test_byte_index(
    text: &str,
    layout: &TextLayoutInfo,
    content_pos_phys: Vec2,
) -> usize {
    if text.is_empty() {
        return 0;
    }
    // Collect lines as `(start_byte, line_str)` in order.
    let mut lines: Vec<(usize, &str)> = Vec::new();
    let mut offset = 0usize;
    for part in text.split('\n') {
        lines.push((offset, part));
        offset += part.len() + 1;
    }

    let line_bands = compute_line_bands(lines.len(), layout);

    let target_line = if lines.len() <= 1 || content_pos_phys.y < line_bands[0].0 {
        0
    } else {
        let mut chosen = lines.len() - 1;
        for (idx, &(_min_y, max_y)) in line_bands.iter().enumerate() {
            let split_y = if let Some(&(next_min_y, _)) = line_bands.get(idx + 1) {
                0.5 * (max_y + next_min_y)
            } else {
                max_y
            };
            if content_pos_phys.y < split_y {
                chosen = idx;
                break;
            }
        }
        chosen
    };
    let (band_min_y, band_max_y) = line_bands[target_line];

    let (line_start, line_str) = lines[target_line];
    if line_str.is_empty() {
        return line_start;
    }

    let mut line_glyphs: Vec<_> = layout
        .glyphs
        .iter()
        .filter(|glyph| glyph.line_index == target_line)
        .collect();
    if line_glyphs.is_empty() {
        // Fallback if text layout hasn't populated glyphs yet.
        return if content_pos_phys.x <= 0.0 {
            line_start
        } else {
            line_start + line_str.len()
        };
    }
    line_glyphs.sort_by_key(|glyph| glyph.byte_index);

    // Estimate the target line's right edge from run geometry overlapping this
    // line's vertical band (captures trailing spaces without picking up a wider
    // sibling line).
    let line_max_x = layout
        .run_geometry
        .iter()
        .filter(|run| {
            lines.len() <= 1
                || (run.bounds.min.y < band_max_y - 0.5 && run.bounds.max.y > band_min_y + 0.5)
        })
        .map(|run| run.bounds.max.x)
        .fold(0.0f32, f32::max);

    let glyph_left = |glyph: &bevy::text::PositionedGlyph| -> f32 {
        if glyph.size.x > 0.0 {
            glyph.position.x - glyph.size.x * 0.5
        } else {
            glyph.position.x
        }
    };

    for (idx, glyph) in line_glyphs.iter().enumerate() {
        let left = glyph_left(glyph);
        let right = if let Some(next) = line_glyphs.get(idx + 1) {
            glyph_left(next).max(left + glyph.size.x)
        } else {
            line_max_x.max(left + glyph.size.x)
        };
        let midpoint = 0.5 * (left + right);
        if content_pos_phys.x < midpoint {
            let candidate = (line_start + glyph.byte_index).min(text.len());
            return snap_char_boundary(text, candidate);
        }
    }

    snap_char_boundary(text, line_start + line_str.len())
}

fn snap_char_boundary(text: &str, index: usize) -> usize {
    let mut clamped = index.min(text.len());
    while clamped > 0 && !text.is_char_boundary(clamped) {
        clamped -= 1;
    }
    clamped
}

type TextFieldTextQuery<'w, 's> = Query<
    'w,
    's,
    (&'static mut Text, &'static TextFont, &'static TextColor),
    (
        With<TextFieldText>,
        Without<TextFieldSelectedSpan>,
        Without<TextFieldSuffixSpan>,
    ),
>;

type SelectedSpanQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut TextSpan,
        &'static mut TextFont,
        &'static mut TextColor,
        &'static mut TextBackgroundColor,
    ),
    (
        With<TextFieldSelectedSpan>,
        Without<TextFieldText>,
        Without<TextFieldSuffixSpan>,
    ),
>;

type SuffixSpanQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static mut TextSpan,
        &'static mut TextFont,
        &'static mut TextColor,
    ),
    (
        With<TextFieldSuffixSpan>,
        Without<TextFieldText>,
        Without<TextFieldSelectedSpan>,
    ),
>;

/// Syncs every [`TextFieldViewport`]'s 3 text spans (`before`, `selected`,
/// `suffix`), selection background color, span font/ink inheritance, combobox
/// filter prefix/placeholder visibility, and caret visibility before Bevy
/// measures and lays out text.
#[allow(clippy::too_many_arguments)]
pub fn sync_text_field_views(
    theme: Option<Res<HudTheme>>,
    real_time: Option<Res<Time<Real>>>,
    owners: TextFieldReadOwners,
    mut viewports: Query<&mut TextFieldViewport>,
    mut texts: TextFieldTextQuery,
    mut selected_spans: SelectedSpanQuery,
    mut suffix_spans: SuffixSpanQuery,
    mut carets: Query<(&mut Node, &mut BackgroundColor), With<TextFieldCaret>>,
    mut combo_parts: Query<(&ComboFilterPart, &mut Node), Without<TextFieldCaret>>,
) {
    let default_theme = spatial_theme::Theme::default();
    let resolved_theme = theme.as_deref().map_or(&default_theme, |t| &t.0);
    let selection_bg = ui_color(resolved_theme.search.domain.accent.with_alpha(0.38));
    let default_caret_color = ui_color(resolved_theme.ink.primary);
    let dt = real_time.as_deref().map_or(0.0, Time::delta_secs);

    for (part, mut node) in &mut combo_parts {
        let source = match *part {
            ComboFilterPart::Prefix(source) | ComboFilterPart::Placeholder(source) => source,
        };
        let buffer = active_buffer(
            &TextFieldBinding::ComboFilter(source),
            owners.text_entry.as_deref(),
            owners.control_panel.as_deref(),
            owners.sources_form.as_deref(),
            owners.plugins_panel.as_deref(),
            owners.active_plugin.as_deref(),
            owners.menu_combo.as_deref(),
        );
        let has_filter = buffer.is_some_and(|buf| !buf.text().is_empty());
        let desired = match *part {
            ComboFilterPart::Prefix(_) => crate::display_if(has_filter),
            ComboFilterPart::Placeholder(_) => crate::display_if(!has_filter),
        };
        if node.display != desired {
            node.display = desired;
        }
    }

    for mut viewport in &mut viewports {
        let active = active_buffer(
            &viewport.binding,
            owners.text_entry.as_deref(),
            owners.control_panel.as_deref(),
            owners.sources_form.as_deref(),
            owners.plugins_panel.as_deref(),
            owners.active_plugin.as_deref(),
            owners.menu_combo.as_deref(),
        );

        let Ok((mut root_text, root_font, root_color)) = texts.get_mut(viewport.text) else {
            continue;
        };
        let font_clone = root_font.clone();
        let color_copy = *root_color;

        if let Some(buffer) = active {
            let (before, selected, after) = buffer.display_parts();
            if root_text.0 != before {
                root_text.0.clear();
                root_text.0.push_str(before);
            }
            if let Ok((mut span, mut font, mut color, mut bg)) =
                selected_spans.get_mut(viewport.selected_span)
            {
                if span.0 != selected {
                    span.0.clear();
                    span.0.push_str(selected);
                }
                font.set_if_neq(font_clone.clone());
                color.set_if_neq(color_copy);
                let desired_bg = if selected.is_empty() {
                    Color::NONE
                } else {
                    selection_bg
                };
                if bg.0 != desired_bg {
                    bg.0 = desired_bg;
                }
            }
            if let Ok((mut span, mut font, mut color)) = suffix_spans.get_mut(viewport.suffix_span)
            {
                if span.0 != after {
                    span.0.clear();
                    span.0.push_str(after);
                }
                font.set_if_neq(font_clone);
                color.set_if_neq(color_copy);
            }

            let rev = buffer.revision();
            if viewport.last_revision != rev {
                viewport.last_revision = rev;
                viewport.caret_blink_secs = 0.0;
            } else {
                viewport.caret_blink_secs =
                    (viewport.caret_blink_secs + dt) % CARET_BLINK_PERIOD_SECS;
            }
            // Hide the caret in an empty combobox filter so its placeholder
            // prompt reads cleanly until the user starts typing.
            let show_caret = !matches!(viewport.binding, TextFieldBinding::ComboFilter(_))
                || !buffer.text().is_empty();
            let caret_on = show_caret && viewport.caret_blink_secs < CARET_BLINK_PERIOD_SECS * 0.55;
            if let Ok((mut caret_node, mut caret_bg)) = carets.get_mut(viewport.caret) {
                let desired_display = if caret_on {
                    Display::Flex
                } else {
                    Display::None
                };
                if caret_node.display != desired_display {
                    caret_node.display = desired_display;
                }
                let caret_color = if color_copy.0.alpha() > 0.0 {
                    color_copy.0
                } else {
                    default_caret_color
                };
                if caret_bg.0 != caret_color {
                    caret_bg.0 = caret_color;
                }
            }
        } else {
            if matches!(viewport.binding, TextFieldBinding::ComboFilter(_))
                && !root_text.0.is_empty()
            {
                root_text.0.clear();
            }
            if let Ok((mut span, mut font, mut color, mut bg)) =
                selected_spans.get_mut(viewport.selected_span)
            {
                if !span.0.is_empty() {
                    span.0.clear();
                }
                font.set_if_neq(font_clone.clone());
                color.set_if_neq(color_copy);
                if bg.0 != Color::NONE {
                    bg.0 = Color::NONE;
                }
            }
            if let Ok((mut span, mut font, mut color)) = suffix_spans.get_mut(viewport.suffix_span)
            {
                if !span.0.is_empty() {
                    span.0.clear();
                }
                font.set_if_neq(font_clone);
                color.set_if_neq(color_copy);
            }
            if viewport.last_revision != 0 || viewport.caret_blink_secs != 0.0 {
                viewport.last_revision = 0;
                viewport.caret_blink_secs = 0.0;
            }
            if let Ok((mut caret_node, _)) = carets.get_mut(viewport.caret) {
                if caret_node.display != Display::None {
                    caret_node.display = Display::None;
                }
            }
        }
    }
}

type ScrollTextQuery<'w, 's> = Query<
    'w,
    's,
    (
        &'static TextLayoutInfo,
        &'static TextFont,
        &'static mut UiTransform,
    ),
    (With<TextFieldText>, Without<TextFieldCaret>),
>;

/// Updates every [`TextFieldViewport`]'s horizontal (and multiline vertical)
/// scroll transform and caret coordinates from Bevy's freshly computed
/// [`TextLayoutInfo`] so the caret and newly typed text always stay in view.
pub fn sync_text_field_scroll(
    owners: TextFieldReadOwners,
    mut viewports: Query<(&mut TextFieldViewport, &ComputedNode), Without<TextFieldCaret>>,
    mut texts: ScrollTextQuery,
    mut carets: Query<&mut Node, With<TextFieldCaret>>,
) {
    for (mut viewport, viewport_node) in &mut viewports {
        let active = active_buffer(
            &viewport.binding,
            owners.text_entry.as_deref(),
            owners.control_panel.as_deref(),
            owners.sources_form.as_deref(),
            owners.plugins_panel.as_deref(),
            owners.active_plugin.as_deref(),
            owners.menu_combo.as_deref(),
        );
        let Ok((layout, font, mut transform)) = texts.get_mut(viewport.text) else {
            continue;
        };

        let Some(buffer) = active else {
            if viewport.scroll_x != 0.0 || viewport.scroll_y != 0.0 {
                viewport.scroll_x = 0.0;
                viewport.scroll_y = 0.0;
            }
            if transform.translation != Val2::ZERO {
                transform.translation = Val2::ZERO;
            }
            continue;
        };

        let viewport_size = viewport_node.size() * viewport_node.inverse_scale_factor();
        if viewport_size.x <= 1.0 {
            continue;
        }
        let inv_scale = if layout.scale_factor > 0.0 {
            1.0 / layout.scale_factor
        } else {
            viewport_node.inverse_scale_factor()
        };
        // Bevy's `widget::text_system` already converts `TextLayoutInfo::size`
        // into logical pixels, whereas `glyphs` and `run_geometry` remain in
        // physical pixels (`layout.scale_factor`).
        let text_size = layout.size;
        let caret = caret_metrics(buffer, layout, font.font_size, inv_scale);

        let next_scroll_x = compute_scroll_offset(
            viewport.scroll_x,
            caret.x,
            text_size.x,
            viewport_size.x,
            CARET_RIGHT_MARGIN_PX,
        );
        let next_scroll_y = if let Some(caret_top) = caret.top {
            compute_scroll_offset(
                viewport.scroll_y,
                caret_top,
                text_size.y,
                viewport_size.y,
                caret.height,
            )
        } else {
            0.0
        };
        if (viewport.scroll_x - next_scroll_x).abs() > 0.01 {
            viewport.scroll_x = next_scroll_x;
        }
        if (viewport.scroll_y - next_scroll_y).abs() > 0.01 {
            viewport.scroll_y = next_scroll_y;
        }

        let desired_translation = if viewport.scroll_x > 0.0 || viewport.scroll_y > 0.0 {
            Val2::px(-viewport.scroll_x, -viewport.scroll_y)
        } else {
            Val2::ZERO
        };
        if transform.translation != desired_translation {
            transform.translation = desired_translation;
        }

        if let Ok(mut caret_node) = carets.get_mut(viewport.caret) {
            let caret_left = (caret.x - viewport.scroll_x)
                .clamp(0.0, (viewport_size.x - CARET_WIDTH_PX).max(0.0));
            let next_left = Val::Px(caret_left);
            let next_top = match caret.top {
                Some(top) => Val::Px((top - viewport.scroll_y).max(0.0)),
                None => Val::Auto,
            };
            let next_height = Val::Px(caret.height);
            if caret_node.left != next_left {
                caret_node.left = next_left;
            }
            if caret_node.top != next_top {
                caret_node.top = next_top;
            }
            if caret_node.height != next_height {
                caret_node.height = next_height;
            }
        }
    }
}

#[derive(Default)]
pub struct TextFieldPointerState {
    dragging: Option<(TextFieldBinding, usize)>,
    last_click: Option<LastFieldClick>,
}

struct LastFieldClick {
    binding: TextFieldBinding,
    at: f64,
    pos: Vec2,
    click_count: u8,
}

#[derive(SystemParam)]
pub struct TextFieldPointerInput<'w, 's> {
    pause: Option<Res<'w, crate::PauseMenuState>>,
    in_world: Option<Res<'w, crate::DiscoverInWorld>>,
    discover_pointer: Option<Res<'w, crate::DiscoverUiPointer>>,
    real_time: Option<Res<'w, Time<Real>>>,
    bindings: Option<Res<'w, ControlBindings>>,
    keys: Option<Res<'w, ButtonInput<KeyCode>>>,
    pointer: UiPointerInput<'w>,
    input_state: Option<Res<'w, ControlInputState>>,
    editor: Option<Res<'w, BindingEditor>>,
    state: Local<'s, TextFieldPointerState>,
}

#[derive(SystemParam)]
pub struct TextFieldOwners<'w> {
    text_entry: Option<ResMut<'w, TextEntry>>,
    control_panel: Option<ResMut<'w, ControlPanelState>>,
    sources_form: Option<Res<'w, SourcesForm>>,
    plugins_panel: Option<Res<'w, PluginsPanel>>,
    active_plugin: Option<Res<'w, ActivePluginTextInput>>,
    menu_combo: Option<ResMut<'w, MenuCombobox>>,
}

/// Handles click-to-place-caret, drag-selection, `Action::TextSelectWord`
/// (default double-click), and triple-click select-all across all text fields,
/// while keeping a single keyboard owner active.
pub fn handle_text_field_pointer(
    mut input: TextFieldPointerInput,
    windows: Query<&Window, With<PrimaryWindow>>,
    viewports: Query<(
        &TextFieldViewport,
        &ComputedNode,
        &UiGlobalTransform,
        Option<&ChildOf>,
    )>,
    wells: Query<(&ComputedNode, &UiGlobalTransform), Without<TextFieldViewport>>,
    texts: Query<&TextLayoutInfo, With<TextFieldText>>,
    mut owners: TextFieldOwners,
) {
    if input
        .editor
        .as_deref()
        .is_some_and(BindingEditor::holds_input)
    {
        input.state.dragging = None;
        return;
    }

    // Keep a single keyboard owner: if a `TextEntry` or `MenuCombobox` edit
    // began this frame (e.g. clicking Search while an `Enter`-mode control
    // panel field was focused), release the control-panel focus immediately.
    let other_text_active = owners
        .text_entry
        .as_deref()
        .is_some_and(TextEntry::is_active)
        || owners
            .menu_combo
            .as_deref()
            .is_some_and(MenuCombobox::is_open);
    if other_text_active {
        if let Some(control_panel) = owners.control_panel.as_deref_mut() {
            if control_panel.input_focused() {
                control_panel.blur_text();
            }
        }
    }

    let cursor = match input.pause.as_deref() {
        Some(pause) => crate::interface_cursor_position(
            &windows,
            input.in_world.as_deref(),
            input.discover_pointer.as_deref(),
            pause,
        ),
        None => windows.single().ok().and_then(Window::cursor_position),
    };
    let Some(cursor_pos) = cursor else {
        if !input.pointer.primary_pressed() {
            input.state.dragging = None;
        }
        return;
    };

    let default_bindings = ControlBindings::default();
    let bindings = input.bindings.as_deref().unwrap_or(&default_bindings);
    let now = input
        .real_time
        .as_deref()
        .map_or(0.0, Time::elapsed_secs_f64);
    let held_modifiers = input
        .keys
        .as_deref()
        .map_or(Modifiers::NONE, Modifiers::held);
    let primary_just_pressed = input.pointer.primary_just_pressed();
    let primary_pressed = input.pointer.primary_pressed();
    let select_word_chord = bindings.text_pointer_action_match(
        Action::TextSelectWord,
        input.keys.as_deref(),
        input.pointer.buttons(),
        input.input_state.as_deref(),
    );

    if !primary_pressed {
        input.state.dragging = None;
    }

    let viewport_rects =
        |node: &ComputedNode, transform: &UiGlobalTransform, parent: Option<&ChildOf>| {
            let rect = logical_rect(node, transform);
            let hit_rect = parent
                .and_then(|parent| wells.get(parent.parent()).ok())
                .map(|(well_node, well_transform)| logical_rect(well_node, well_transform))
                .unwrap_or(rect);
            (rect, hit_rect)
        };

    let content_pos_for = |viewport: &TextFieldViewport,
                           viewport_node: &ComputedNode,
                           rect: Rect,
                           layout: &TextLayoutInfo| {
        let scale = if layout.scale_factor > 0.0 {
            layout.scale_factor
        } else if viewport_node.inverse_scale_factor() > 0.0 {
            1.0 / viewport_node.inverse_scale_factor()
        } else {
            1.0
        };
        ((cursor_pos - rect.min) + Vec2::new(viewport.scroll_x, viewport.scroll_y)) * scale
    };

    if primary_just_pressed || select_word_chord.is_some() {
        // Choose the active viewport whose hit rect actually contains the pointer.
        let hit_viewport = viewports
            .iter()
            .find_map(|(viewport, node, transform, parent)| {
                let has_buffer = active_buffer(
                    &viewport.binding,
                    owners.text_entry.as_deref(),
                    owners.control_panel.as_deref(),
                    owners.sources_form.as_deref(),
                    owners.plugins_panel.as_deref(),
                    owners.active_plugin.as_deref(),
                    owners.menu_combo.as_deref(),
                )
                .is_some();
                if !has_buffer || node.size().x <= 1.0 || node.size().y <= 1.0 {
                    return None;
                }
                let (rect, hit_rect) = viewport_rects(node, transform, parent);
                hit_rect
                    .contains(cursor_pos)
                    .then_some((viewport, node, rect))
            });

        let Some((viewport, viewport_node, rect)) = hit_viewport else {
            if primary_just_pressed {
                input.state.last_click = None;
                input.state.dragging = None;
            }
            return;
        };

        let Ok(layout) = texts.get(viewport.text) else {
            return;
        };
        let content_pos_phys = content_pos_for(viewport, viewport_node, rect, layout);
        let binding = viewport.binding.clone();
        let Some(buffer) = active_buffer_mut(
            &binding,
            owners.text_entry.as_deref_mut(),
            owners.control_panel.as_deref_mut(),
            owners.sources_form.as_deref(),
            owners.plugins_panel.as_deref(),
            owners.active_plugin.as_deref(),
            owners.menu_combo.as_deref_mut(),
        ) else {
            return;
        };

        let clicked_byte = hit_test_byte_index(buffer.text(), layout, content_pos_phys);
        let prev_close_count = input
            .state
            .last_click
            .as_ref()
            .filter(|prev| {
                prev.binding == binding
                    && now - prev.at <= DOUBLE_TAP_SECONDS
                    && prev.pos.distance(cursor_pos) <= MULTI_CLICK_MAX_DISTANCE_PX
            })
            .map_or(0, |prev| prev.click_count);
        let close_repeat = prev_close_count > 0;
        let next_click_count = if primary_just_pressed {
            prev_close_count.saturating_add(1)
        } else {
            prev_close_count
        };

        // Triple-click selects all text regardless of how `TextSelectWord` is bound.
        if primary_just_pressed && next_click_count >= 3 {
            buffer.select_all();
            input.state.dragging = None;
            input.state.last_click = None;
            return;
        }

        if let Some(chord) = select_word_chord {
            let allow_select_word = !chord.double_tap || close_repeat;
            if allow_select_word {
                buffer.select_word_at(clicked_byte);
                input.state.dragging = None;
                if primary_just_pressed {
                    input.state.last_click = Some(LastFieldClick {
                        binding,
                        at: now,
                        pos: cursor_pos,
                        click_count: next_click_count,
                    });
                }
                return;
            }
        }

        if primary_just_pressed {
            let extend = held_modifiers.contains(Modifier::Shift);
            buffer.set_cursor(clicked_byte, extend);
            let drag_anchor = buffer.anchor().unwrap_or(buffer.cursor());
            input.state.dragging = Some((binding.clone(), drag_anchor));
            input.state.last_click = Some(LastFieldClick {
                binding,
                at: now,
                pos: cursor_pos,
                click_count: next_click_count,
            });
            return;
        }
    }

    if primary_pressed {
        if let Some((drag_binding, drag_anchor)) = input.state.dragging.clone() {
            let dragged_viewport = viewports.iter().find(|(viewport, node, ..)| {
                viewport.binding == drag_binding && node.size().x > 1.0 && node.size().y > 1.0
            });
            if let Some((viewport, viewport_node, viewport_transform, _)) = dragged_viewport {
                if let Ok(layout) = texts.get(viewport.text) {
                    let rect = logical_rect(viewport_node, viewport_transform);
                    let content_pos_phys = content_pos_for(viewport, viewport_node, rect, layout);
                    if let Some(buffer) = active_buffer_mut(
                        &drag_binding,
                        owners.text_entry.as_deref_mut(),
                        owners.control_panel.as_deref_mut(),
                        owners.sources_form.as_deref(),
                        owners.plugins_panel.as_deref(),
                        owners.active_plugin.as_deref(),
                        owners.menu_combo.as_deref_mut(),
                    ) {
                        let dragged_byte =
                            hit_test_byte_index(buffer.text(), layout, content_pos_phys);
                        buffer.drag_select_to(drag_anchor, dragged_byte);
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    use bevy::asset::AssetPlugin;
    use bevy::camera::{ComputedCameraValues, RenderTargetInfo, Viewport};
    use bevy::input::keyboard::{Key, KeyboardInput};
    use bevy::input::mouse::MouseButtonInput;
    use bevy::input::{ButtonState, InputPlugin};
    use bevy::text::TextPlugin;
    use bevy::time::TimeUpdateStrategy;
    use bevy::ui::{UiPlugin, UiSystems};
    use bevy::window::WindowResolution;

    use crate::hud_style::{HudFonts, HudLayoutSystems, HudStylePlugin, TextRole};
    use crate::input_bindings::{
        update_control_input_state, update_typing_focus, Input, TypingFocus, WindowKeyboardFocus,
    };
    use crate::text_edit::TextClipboard;
    use crate::text_entry::{handle_text_entry_keyboard, TextEntryBox};
    use crate::{
        handle_control_keyboard, handle_search_buttons, update_search_text, SearchControls,
        ViewerUiButton,
    };

    fn key_for(bindings: &ControlBindings, action: Action) -> KeyCode {
        bindings
            .chords(action)
            .find_map(|chord| match chord.input {
                Input::Key(code) => Some(code),
                _ => None,
            })
            .expect("keyboard chord")
    }

    fn text_field_app(viewport_width: f32) -> (App, Entity, Entity) {
        text_field_app_with_scale(viewport_width, 1.0)
    }

    fn text_field_app_with_scale(viewport_width: f32, scale_factor: f32) -> (App, Entity, Entity) {
        let logical_size = UVec2::new(640, 240);
        let physical_size = UVec2::new(
            (logical_size.x as f32 * scale_factor).round() as u32,
            (logical_size.y as f32 * scale_factor).round() as u32,
        );
        let mut app = App::new();
        app.add_plugins((
            MinimalPlugins,
            AssetPlugin::default(),
            InputPlugin,
            TransformPlugin,
            TextPlugin,
            UiPlugin,
        ))
        // Clicks are told apart by the time between them, which a busy machine
        // stretches, so only the tests move the clock.
        .insert_resource(TimeUpdateStrategy::ManualDuration(Duration::ZERO))
        .init_asset::<Shader>()
        .init_asset::<Image>()
        .init_asset::<TextureAtlasLayout>()
        .add_plugins((
            bevy::picking::PickingPlugin,
            bevy::picking::InteractionPlugin,
        ))
        .add_plugins(HudStylePlugin {
            user_theme_path: None,
        })
        .init_resource::<ControlBindings>()
        .init_resource::<ControlInputState>()
        .init_resource::<BindingEditor>()
        .init_resource::<WindowKeyboardFocus>()
        .init_resource::<TypingFocus>()
        .init_resource::<ControlPanelState>()
        .init_resource::<MenuCombobox>()
        .init_resource::<TextEntry>()
        .init_resource::<SearchControls>()
        .insert_non_send_resource(TextClipboard::in_memory())
        .add_systems(
            PreUpdate,
            update_control_input_state.after(bevy::input::InputSystems),
        )
        .add_systems(
            Update,
            (
                handle_control_keyboard,
                handle_text_entry_keyboard,
                handle_search_buttons,
                handle_text_field_pointer,
                update_typing_focus,
                update_search_text,
            )
                .chain(),
        )
        .add_systems(
            PostUpdate,
            (
                mark_drawn,
                sync_text_field_views
                    .in_set(HudLayoutSystems)
                    .before(UiSystems::Prepare),
                sync_text_field_scroll.after(UiSystems::PostLayout),
            ),
        );

        app.world_mut()
            .resource_mut::<Time<Real>>()
            .update_with_duration(Duration::ZERO);

        let mut window = Window {
            resolution: WindowResolution::new(physical_size.x, physical_size.y)
                .with_scale_factor_override(scale_factor),
            ..default()
        };
        window.set_cursor_position(None);
        app.world_mut().spawn((window, PrimaryWindow));

        app.world_mut().spawn((
            Camera2d,
            Camera {
                computed: ComputedCameraValues {
                    target_info: Some(RenderTargetInfo {
                        physical_size,
                        scale_factor,
                    }),
                    ..default()
                },
                viewport: Some(Viewport {
                    physical_size,
                    ..default()
                }),
                ..default()
            },
        ));

        let font = app
            .world()
            .resource::<HudFonts>()
            .text_font(app.world().resource::<HudTheme>(), TextRole::Body);

        let mut well_entity = Entity::PLACEHOLDER;
        let mut text_entity = Entity::PLACEHOLDER;
        app.world_mut()
            .commands()
            .spawn(Node {
                width: Val::Percent(100.0),
                height: Val::Percent(100.0),
                align_items: AlignItems::FlexStart,
                justify_content: JustifyContent::FlexStart,
                ..default()
            })
            .with_children(|root| {
                well_entity = root
                    .spawn((
                        Button,
                        Node {
                            width: Val::Px(viewport_width + 16.0),
                            height: Val::Px(28.0),
                            padding: UiRect::horizontal(Val::Px(8.0)),
                            align_items: AlignItems::Center,
                            overflow: Overflow::clip(),
                            ..default()
                        },
                        ViewerUiButton::FocusSearch,
                        TextEntryBox(TextEntryTarget::Search),
                    ))
                    .with_children(|well| {
                        text_entity = spawn_text_field_viewport(
                            well,
                            TextFieldBinding::Entry(TextEntryTarget::Search),
                            (
                                Text::new(""),
                                font.clone(),
                                TextColor(Color::WHITE),
                                crate::ViewerUiText::SearchQuery,
                            ),
                        );
                    })
                    .id();
            });
        app.world_mut().flush();
        // Prime fonts and layout.
        for _ in 0..4 {
            app.update();
        }
        (app, well_entity, text_entity)
    }

    fn mark_drawn(mut nodes: Query<(&Visibility, &mut InheritedVisibility), With<Node>>) {
        for (visibility, mut inherited) in &mut nodes {
            let next = if *visibility == Visibility::Hidden {
                InheritedVisibility::HIDDEN
            } else {
                InheritedVisibility::VISIBLE
            };
            inherited.set_if_neq(next);
        }
    }

    fn settle(app: &mut App) {
        for _ in 0..3 {
            app.update();
        }
    }

    fn send_key(app: &mut App, key_code: KeyCode, logical_key: Key, repeat: bool) {
        app.world_mut()
            .resource_mut::<Messages<KeyboardInput>>()
            .write(KeyboardInput {
                key_code,
                logical_key,
                state: ButtonState::Pressed,
                text: None,
                repeat,
                window: Entity::PLACEHOLDER,
            });
    }

    #[test]
    fn scroll_offset_keeps_caret_visible_and_avoids_dead_space() {
        // Content fits -> scroll stays 0.
        assert_eq!(compute_scroll_offset(0.0, 50.0, 80.0, 120.0, 3.0), 0.0);
        // Caret past right edge -> scrolls right to keep caret + margin inside.
        assert_eq!(compute_scroll_offset(0.0, 150.0, 150.0, 120.0, 3.0), 33.0);
        // Moving left while still inside visible band -> does not jump.
        assert_eq!(compute_scroll_offset(33.0, 100.0, 150.0, 120.0, 3.0), 33.0);
        // Moving past left edge -> scrolls left to caret.
        assert_eq!(compute_scroll_offset(33.0, 20.0, 150.0, 120.0, 3.0), 20.0);
        // Home -> 0.
        assert_eq!(compute_scroll_offset(20.0, 0.0, 150.0, 120.0, 3.0), 0.0);
        // Deleting at end shrinks max_scroll without leaving blank space on right.
        assert_eq!(compute_scroll_offset(80.0, 130.0, 130.0, 120.0, 3.0), 13.0);
    }

    #[test]
    fn typing_past_viewport_scrolls_to_keep_caret_in_view_and_home_end_scroll_back() {
        let (mut app, _well, text_entity) = text_field_app(120.0);
        app.world_mut()
            .resource_mut::<TextEntry>()
            .begin(TextEntryTarget::Search, "short");
        settle(&mut app);

        let (viewport_short, caret_entity) = {
            let mut q = app.world_mut().query::<&TextFieldViewport>();
            let vp = q.single(app.world()).expect("viewport");
            (vp.clone(), vp.caret)
        };
        assert_eq!(viewport_short.scroll_x, 0.0);
        let caret_node = app.world().get::<Node>(caret_entity).expect("caret node");
        assert_eq!(caret_node.display, Display::Flex);

        // Verify caret is vertically centered inside the viewport.
        let vp_entity = {
            let mut q = app
                .world_mut()
                .query_filtered::<Entity, With<TextFieldViewport>>();
            q.single(app.world()).expect("viewport entity")
        };
        let vp_rect = logical_rect(
            app.world().get::<ComputedNode>(vp_entity).unwrap(),
            app.world().get::<UiGlobalTransform>(vp_entity).unwrap(),
        );
        let caret_rect = logical_rect(
            app.world().get::<ComputedNode>(caret_entity).unwrap(),
            app.world().get::<UiGlobalTransform>(caret_entity).unwrap(),
        );
        assert!(
            (caret_rect.center().y - vp_rect.center().y).abs() <= 2.0,
            "caret {caret_rect:?} should be vertically centered in viewport {vp_rect:?}"
        );

        // Now type a long string that clearly overflows 120 px.
        let long_text = "the quick brown fox jumps over the lazy sleeping dog";
        app.world_mut()
            .resource_mut::<TextEntry>()
            .begin(TextEntryTarget::Search, long_text);
        settle(&mut app);

        let scroll_at_end = {
            let mut q = app.world_mut().query::<&TextFieldViewport>();
            q.single(app.world()).unwrap().scroll_x
        };
        assert!(
            scroll_at_end > 80.0,
            "long text must scroll horizontally (got scroll_x={scroll_at_end})"
        );
        let transform = app.world().get::<UiTransform>(text_entity).unwrap();
        assert_eq!(transform.translation, Val2::px(-scroll_at_end, 0.0));
        let Val::Px(caret_left) = app.world().get::<Node>(caret_entity).unwrap().left else {
            panic!("caret left must be Val::Px");
        };
        assert!(
            (0.0..=120.0).contains(&caret_left),
            "caret left {caret_left} must stay inside 120px viewport"
        );
        assert!(
            caret_left >= 110.0,
            "caret at end of overflowing text should sit near right edge (got {caret_left})"
        );

        // Trailing space advances caret further right and keeps scrolling.
        app.world_mut()
            .resource_mut::<TextEntry>()
            .buffer_for_mut(TextEntryTarget::Search)
            .unwrap()
            .insert_char(' ');
        settle(&mut app);
        let scroll_after_space = {
            let mut q = app.world_mut().query::<&TextFieldViewport>();
            q.single(app.world()).unwrap().scroll_x
        };
        assert!(
            scroll_after_space > scroll_at_end,
            "trailing space must advance scroll_x ({scroll_after_space} vs {scroll_at_end})"
        );

        // Press Home -> scrolls all the way back to 0 and places caret at x=0.
        let home_key = key_for(
            app.world().resource::<ControlBindings>(),
            Action::TextMoveLineStart,
        );
        send_key(&mut app, home_key, Key::Home, false);
        settle(&mut app);
        let scroll_at_home = {
            let mut q = app.world_mut().query::<&TextFieldViewport>();
            q.single(app.world()).unwrap().scroll_x
        };
        assert_eq!(scroll_at_home, 0.0);
        assert_eq!(
            app.world().get::<Node>(caret_entity).unwrap().left,
            Val::Px(0.0)
        );

        // Press End -> scrolls back to the end so newest letters are in view.
        let end_key = key_for(
            app.world().resource::<ControlBindings>(),
            Action::TextMoveLineEnd,
        );
        send_key(&mut app, end_key, Key::End, false);
        settle(&mut app);
        let scroll_back_at_end = {
            let mut q = app.world_mut().query::<&TextFieldViewport>();
            q.single(app.world()).unwrap().scroll_x
        };
        assert!((scroll_back_at_end - scroll_after_space).abs() < 0.5);
    }

    #[test]
    fn selection_spans_highlight_and_clipboard_shortcuts_work_end_to_end() {
        let (mut app, _well, _text_entity) = text_field_app(220.0);
        app.world_mut()
            .resource_mut::<TextEntry>()
            .begin(TextEntryTarget::Search, "hello world");
        settle(&mut app);

        let bindings = app.world().resource::<ControlBindings>().clone();
        let ctrl = Modifier::Ctrl.keys()[0];
        let key_a = key_for(&bindings, Action::TextSelectAll);
        let key_c = key_for(&bindings, Action::TextCopy);
        let key_x = key_for(&bindings, Action::TextCut);
        let key_v = key_for(&bindings, Action::TextPaste);
        let key_z = key_for(&bindings, Action::TextUndo);

        // Ctrl+A selects all and lights up TextFieldSelectedSpan with a visible background.
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(ctrl);
        send_key(&mut app, key_a, Key::Character("a".into()), false);
        settle(&mut app);

        let selected_span = {
            let mut q = app.world_mut().query::<&TextFieldViewport>();
            q.single(app.world()).unwrap().selected_span
        };
        assert_eq!(
            app.world().get::<TextSpan>(selected_span).unwrap().0,
            "hello world"
        );
        assert!(
            app.world()
                .get::<TextBackgroundColor>(selected_span)
                .unwrap()
                .0
                .alpha()
                > 0.1,
            "selected span must have visible highlight background"
        );

        // Ctrl+C copies, Ctrl+X cuts, Ctrl+V pastes twice, Ctrl+Z undoes second paste.
        send_key(&mut app, key_c, Key::Character("c".into()), false);
        app.update();
        assert_eq!(
            app.world_mut()
                .non_send_resource_mut::<TextClipboard>()
                .get_text()
                .as_deref(),
            Some("hello world")
        );

        send_key(&mut app, key_x, Key::Character("x".into()), false);
        app.update();
        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .text(TextEntryTarget::Search),
            Some("")
        );

        send_key(&mut app, key_v, Key::Character("v".into()), false);
        app.update();
        send_key(&mut app, key_v, Key::Character("v".into()), false);
        app.update();
        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .text(TextEntryTarget::Search),
            Some("hello worldhello world")
        );

        send_key(&mut app, key_z, Key::Character("z".into()), false);
        app.update();
        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .text(TextEntryTarget::Search),
            Some("hello world")
        );
    }

    #[test]
    fn pointer_click_double_click_triple_click_and_drag_work_on_real_glyphs() {
        let (mut app, _well_entity, text_entity) = text_field_app(260.0);
        app.world_mut()
            .resource_mut::<TextEntry>()
            .begin(TextEntryTarget::Search, "alpha beta gamma");
        settle(&mut app);

        let vp_entity = {
            let mut q = app
                .world_mut()
                .query_filtered::<Entity, With<TextFieldViewport>>();
            q.single(app.world()).unwrap()
        };
        let vp_rect = logical_rect(
            app.world().get::<ComputedNode>(vp_entity).unwrap(),
            app.world().get::<UiGlobalTransform>(vp_entity).unwrap(),
        );
        let layout = app.world().get::<TextLayoutInfo>(text_entity).unwrap();
        let inv_scale = 1.0 / layout.scale_factor.max(1.0);
        let beta_byte = "alpha beta gamma".find("beta").unwrap();
        let beta_glyph = layout
            .glyphs
            .iter()
            .find(|g| g.byte_index == beta_byte + 1)
            .expect("glyph inside beta");
        let click_pos = Vec2::new(
            vp_rect.min.x + beta_glyph.position.x * inv_scale,
            vp_rect.center().y,
        );

        let window_entity = {
            let mut q = app
                .world_mut()
                .query_filtered::<Entity, With<PrimaryWindow>>();
            q.single(app.world()).unwrap()
        };
        let click_at = |app: &mut App, pos: Vec2, dt_secs: f64| {
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .update_with_duration(Duration::from_secs_f64(dt_secs));
            {
                let mut q = app
                    .world_mut()
                    .query_filtered::<&mut Window, With<PrimaryWindow>>();
                q.single_mut(app.world_mut())
                    .unwrap()
                    .set_cursor_position(Some(pos));
            }
            app.world_mut()
                .resource_mut::<Messages<MouseButtonInput>>()
                .write(MouseButtonInput {
                    button: MouseButton::Left,
                    state: ButtonState::Pressed,
                    window: window_entity,
                });
            app.update();
            app.world_mut()
                .resource_mut::<Messages<MouseButtonInput>>()
                .write(MouseButtonInput {
                    button: MouseButton::Left,
                    state: ButtonState::Released,
                    window: window_entity,
                });
            app.update();
        };

        // Click 1 inside "beta": keeps focus and places caret inside "beta".
        click_at(&mut app, click_pos, 0.5);
        {
            let entry = app.world().resource::<TextEntry>();
            let buf = entry
                .buffer_for(TextEntryTarget::Search)
                .expect("still editing after click inside field");
            assert!(
                (beta_byte..=beta_byte + 4).contains(&buf.cursor()),
                "caret {} should land inside 'beta' ({beta_byte}..={})",
                buf.cursor(),
                beta_byte + 4
            );
            assert_eq!(buf.selected_text(), None);
        }

        // Click 2 within double-click window: Action::TextSelectWord selects "beta"!
        click_at(&mut app, click_pos, 0.12);
        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .buffer_for(TextEntryTarget::Search)
                .unwrap()
                .selected_text(),
            Some("beta")
        );

        // Click 3 within double-click window: triple-click selects all!
        click_at(&mut app, click_pos, 0.12);
        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .buffer_for(TextEntryTarget::Search)
                .unwrap()
                .selected_text(),
            Some("alpha beta gamma")
        );

        // Drag from start of "alpha" to end of "beta" selects "alpha beta".
        let gamma_byte = "alpha beta gamma".find("gamma").unwrap();
        let gamma_glyph = app
            .world()
            .get::<TextLayoutInfo>(text_entity)
            .unwrap()
            .glyphs
            .iter()
            .find(|g| g.byte_index == gamma_byte)
            .expect("glyph at gamma");
        let start_pos = Vec2::new(vp_rect.min.x + 1.0, vp_rect.center().y);
        let end_pos = Vec2::new(
            vp_rect.min.x + (gamma_glyph.position.x - gamma_glyph.size.x * 0.5) * inv_scale - 2.0,
            vp_rect.center().y,
        );
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .update_with_duration(Duration::from_secs_f64(1.0));
        {
            let mut q = app
                .world_mut()
                .query_filtered::<&mut Window, With<PrimaryWindow>>();
            q.single_mut(app.world_mut())
                .unwrap()
                .set_cursor_position(Some(start_pos));
        }
        app.world_mut()
            .resource_mut::<Messages<MouseButtonInput>>()
            .write(MouseButtonInput {
                button: MouseButton::Left,
                state: ButtonState::Pressed,
                window: window_entity,
            });
        app.update();
        {
            let mut q = app
                .world_mut()
                .query_filtered::<&mut Window, With<PrimaryWindow>>();
            q.single_mut(app.world_mut())
                .unwrap()
                .set_cursor_position(Some(end_pos));
        }
        app.update();
        let selected = app
            .world()
            .resource::<TextEntry>()
            .buffer_for(TextEntryTarget::Search)
            .unwrap()
            .selected_text()
            .unwrap_or("")
            .to_owned();
        assert!(
            selected.starts_with("alpha beta"),
            "drag from start to before gamma should select 'alpha beta', got {selected:?}"
        );
        app.world_mut()
            .resource_mut::<Messages<MouseButtonInput>>()
            .write(MouseButtonInput {
                button: MouseButton::Left,
                state: ButtonState::Released,
                window: window_entity,
            });
        app.update();

        // Verify UiSystems::PostLayout ordering didn't leave anything stale.
        let _ = UiSystems::PostLayout;
    }

    #[test]
    fn rebinding_text_select_word_and_double_click_proximity_guard_work() {
        use crate::input_bindings::Chord;

        let (mut app, _well_entity, text_entity) = text_field_app(260.0);
        app.world_mut()
            .resource_mut::<TextEntry>()
            .begin(TextEntryTarget::Search, "alpha beta gamma");
        settle(&mut app);

        let vp_entity = {
            let mut q = app
                .world_mut()
                .query_filtered::<Entity, With<TextFieldViewport>>();
            q.single(app.world()).unwrap()
        };
        let vp_rect = logical_rect(
            app.world().get::<ComputedNode>(vp_entity).unwrap(),
            app.world().get::<UiGlobalTransform>(vp_entity).unwrap(),
        );
        let (alpha_pos, gamma_pos, outside_pos) = {
            let layout = app.world().get::<TextLayoutInfo>(text_entity).unwrap();
            let inv_scale = 1.0 / layout.scale_factor.max(1.0);
            let alpha_glyph = layout
                .glyphs
                .iter()
                .find(|g| g.byte_index == 2)
                .expect("glyph in alpha");
            let gamma_byte = "alpha beta gamma".find("gamma").unwrap();
            let gamma_glyph = layout
                .glyphs
                .iter()
                .find(|g| g.byte_index == gamma_byte + 2)
                .expect("glyph in gamma");
            (
                Vec2::new(
                    vp_rect.min.x + alpha_glyph.position.x * inv_scale,
                    vp_rect.center().y,
                ),
                Vec2::new(
                    vp_rect.min.x + gamma_glyph.position.x * inv_scale,
                    vp_rect.center().y,
                ),
                Vec2::new(vp_rect.max.x + 80.0, vp_rect.max.y + 80.0),
            )
        };
        let window_entity = {
            let mut q = app
                .world_mut()
                .query_filtered::<Entity, With<PrimaryWindow>>();
            q.single(app.world()).unwrap()
        };

        let click_button = |app: &mut App, button: MouseButton, pos: Vec2, dt_secs: f64| {
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .update_with_duration(Duration::from_secs_f64(dt_secs));
            {
                let mut q = app
                    .world_mut()
                    .query_filtered::<&mut Window, With<PrimaryWindow>>();
                q.single_mut(app.world_mut())
                    .unwrap()
                    .set_cursor_position(Some(pos));
            }
            app.world_mut()
                .resource_mut::<Messages<MouseButtonInput>>()
                .write(MouseButtonInput {
                    button,
                    state: ButtonState::Pressed,
                    window: window_entity,
                });
            app.update();
            app.world_mut()
                .resource_mut::<Messages<MouseButtonInput>>()
                .write(MouseButtonInput {
                    button,
                    state: ButtonState::Released,
                    window: window_entity,
                });
            app.update();
        };

        // Two fast clicks on DIFFERENT words (> 12px apart) must NOT select a word.
        click_button(&mut app, MouseButton::Left, alpha_pos, 0.5);
        click_button(&mut app, MouseButton::Left, gamma_pos, 0.1);
        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .buffer_for(TextEntryTarget::Search)
                .unwrap()
                .selected_text(),
            None,
            "clicks far apart within double-click window must not trigger word selection"
        );

        // Clicking outside clears last_click so quickly re-clicking inside does not double-click.
        click_button(&mut app, MouseButton::Left, alpha_pos, 0.5);
        click_button(&mut app, MouseButton::Left, outside_pos, 0.08);
        assert!(!app.world().resource::<TextEntry>().is_active());
        app.world_mut()
            .resource_mut::<TextEntry>()
            .begin(TextEntryTarget::Search, "alpha beta gamma");
        settle(&mut app);
        click_button(&mut app, MouseButton::Left, alpha_pos, 0.08);
        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .buffer_for(TextEntryTarget::Search)
                .unwrap()
                .selected_text(),
            None,
            "click outside then quick click inside must not trigger double-click"
        );

        // Rebind TextSelectWord to a single middle-mouse click -> selects word on one click.
        app.world_mut()
            .resource_mut::<ControlBindings>()
            .set_slot(
                Action::TextSelectWord,
                0,
                Some(Chord::plain(Input::Mouse(MouseButton::Middle))),
            )
            .unwrap();
        click_button(&mut app, MouseButton::Middle, gamma_pos, 0.5);
        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .buffer_for(TextEntryTarget::Search)
                .unwrap()
                .selected_text(),
            Some("gamma")
        );

        // Rebind TextSelectWord to a keyboard chord (Ctrl+W) -> selects word around caret.
        let (key_w, ctrl_mods) = {
            let bindings = app.world().resource::<ControlBindings>();
            (
                key_for(bindings, Action::MoveForward),
                bindings.slots(Action::TextSelectAll)[0].unwrap().modifiers,
            )
        };
        app.world_mut()
            .resource_mut::<ControlBindings>()
            .set_slot(
                Action::TextSelectWord,
                0,
                Some(Chord {
                    modifiers: ctrl_mods,
                    input: Input::Key(key_w),
                    double_tap: false,
                }),
            )
            .unwrap();
        click_button(&mut app, MouseButton::Left, alpha_pos, 0.5);
        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .buffer_for(TextEntryTarget::Search)
                .unwrap()
                .selected_text(),
            None
        );
        let ctrl = Modifier::Ctrl.keys()[0];
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(ctrl);
        send_key(&mut app, key_w, Key::Character("w".into()), false);
        app.update();
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(ctrl);
        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .buffer_for(TextEntryTarget::Search)
                .unwrap()
                .selected_text(),
            Some("alpha")
        );
    }

    #[test]
    fn clicking_inside_scrolled_text_field_maps_through_scroll_offset() {
        let (mut app, _well_entity, text_entity) = text_field_app(110.0);
        let text = "first second third fourth fifth sixth seventh eighth";
        app.world_mut()
            .resource_mut::<TextEntry>()
            .begin(TextEntryTarget::Search, text);
        settle(&mut app);

        let (vp_entity, scroll_x) = {
            let mut q = app.world_mut().query::<(Entity, &TextFieldViewport)>();
            let (entity, vp) = q.single(app.world()).unwrap();
            (entity, vp.scroll_x)
        };
        assert!(
            scroll_x > 80.0,
            "expected scrolled text field (got {scroll_x})"
        );

        let vp_rect = logical_rect(
            app.world().get::<ComputedNode>(vp_entity).unwrap(),
            app.world().get::<UiGlobalTransform>(vp_entity).unwrap(),
        );
        let eighth_byte = text.find("eighth").unwrap();
        let click_pos = {
            let layout = app.world().get::<TextLayoutInfo>(text_entity).unwrap();
            let inv_scale = 1.0 / layout.scale_factor.max(1.0);
            let glyph = layout
                .glyphs
                .iter()
                .find(|g| g.byte_index == eighth_byte + 2)
                .expect("glyph inside eighth");
            Vec2::new(
                vp_rect.min.x + glyph.position.x * inv_scale - scroll_x,
                vp_rect.center().y,
            )
        };
        assert!(
            vp_rect.contains(click_pos),
            "target glyph inside 'eighth' should be visible inside scrolled viewport"
        );

        let window_entity = {
            let mut q = app
                .world_mut()
                .query_filtered::<Entity, With<PrimaryWindow>>();
            q.single(app.world()).unwrap()
        };
        for dt in [0.5, 0.1] {
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .update_with_duration(Duration::from_secs_f64(dt));
            {
                let mut q = app
                    .world_mut()
                    .query_filtered::<&mut Window, With<PrimaryWindow>>();
                q.single_mut(app.world_mut())
                    .unwrap()
                    .set_cursor_position(Some(click_pos));
            }
            app.world_mut()
                .resource_mut::<Messages<MouseButtonInput>>()
                .write(MouseButtonInput {
                    button: MouseButton::Left,
                    state: ButtonState::Pressed,
                    window: window_entity,
                });
            app.update();
            app.world_mut()
                .resource_mut::<Messages<MouseButtonInput>>()
                .write(MouseButtonInput {
                    button: MouseButton::Left,
                    state: ButtonState::Released,
                    window: window_entity,
                });
            app.update();
        }

        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .buffer_for(TextEntryTarget::Search)
                .unwrap()
                .selected_text(),
            Some("eighth")
        );
    }

    #[test]
    fn control_panel_text_field_shortcuts_scroll_and_commit_end_to_end() {
        use spatial_api::{
            ControlPanel, ControlPersist, ControlValue, ControlWidget, TextCommitMode,
        };

        let (mut app, _well_entity, _search_text) = text_field_app(120.0);
        let font = app
            .world()
            .resource::<HudFonts>()
            .text_font(app.world().resource::<HudTheme>(), TextRole::Body);

        // Configure a narrow ControlPanel text widget with Keypress commit mode.
        let panel = ControlPanel {
            revision: 1,
            title: "Test".into(),
            summary: String::new(),
            widgets: vec![ControlWidget::Text {
                id: "prompt".into(),
                label: "Prompt".into(),
                detail: None,
                value: String::new(),
                disabled: false,
                submits: false,
                placeholder: None,
                prefix: None,
                clearable: false,
                submit_on_enter: false,
                commit_mode: TextCommitMode::Keypress,
                submit_action: None,
                persist: ControlPersist::default(),
            }],
            stats: vec![],
            error: None,
            ..Default::default()
        };
        app.world_mut()
            .resource_mut::<ControlPanelState>()
            .apply_panel(panel, 0, 0);

        let mut cp_vp = Entity::PLACEHOLDER;
        app.world_mut()
            .commands()
            .spawn(Node {
                position_type: PositionType::Absolute,
                top: Val::Px(60.0),
                left: Val::Px(0.0),
                width: Val::Px(96.0),
                height: Val::Px(28.0),
                padding: UiRect::horizontal(Val::Px(6.0)),
                align_items: AlignItems::Center,
                overflow: Overflow::clip(),
                ..default()
            })
            .with_children(|well| {
                spawn_text_field_viewport(
                    well,
                    TextFieldBinding::ControlPanel("prompt".into()),
                    (Text::new(""), font.clone(), TextColor(Color::WHITE)),
                );
            });
        app.world_mut().flush();
        for (entity, vp) in app
            .world_mut()
            .query::<(Entity, &TextFieldViewport)>()
            .iter(app.world())
        {
            if vp.binding == TextFieldBinding::ControlPanel("prompt".into()) {
                cp_vp = entity;
            }
        }
        assert_ne!(cp_vp, Entity::PLACEHOLDER);

        // Focus field and paste a long string (> 64 old limit, > 96px viewport width).
        app.world_mut()
            .resource_mut::<ControlPanelState>()
            .focus_text("prompt");
        let long_prompt =
            "a very long prompt that exceeds the old sixty four char limit and scrolls cleanly";
        app.world_mut()
            .non_send_resource_mut::<TextClipboard>()
            .set_text(long_prompt);

        let bindings = app.world().resource::<ControlBindings>().clone();
        let ctrl = Modifier::Ctrl.keys()[0];
        let key_a = key_for(&bindings, Action::TextSelectAll);
        let key_c = key_for(&bindings, Action::TextCopy);
        let key_x = key_for(&bindings, Action::TextCut);
        let key_v = key_for(&bindings, Action::TextPaste);
        let key_z = key_for(&bindings, Action::TextUndo);
        let key_bs = key_for(&bindings, Action::TextBackspace);

        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(ctrl);
        send_key(&mut app, key_v, Key::Character("v".into()), false);
        settle(&mut app);

        assert_eq!(
            app.world().resource::<ControlPanelState>().value("prompt"),
            Some(&ControlValue::Text(long_prompt.to_owned())),
            "Ctrl+V must paste full long text and fire Keypress commit"
        );
        let scroll_x = app
            .world()
            .get::<TextFieldViewport>(cp_vp)
            .unwrap()
            .scroll_x;
        assert!(
            scroll_x > 100.0,
            "narrow control-panel field must scroll horizontally (got {scroll_x})"
        );

        // Ctrl+Backspace deletes the last word ("cleanly") and updates committed draft.
        send_key(&mut app, key_bs, Key::Backspace, false);
        app.update();
        let expected_after_word_del =
            "a very long prompt that exceeds the old sixty four char limit and scrolls ";
        assert_eq!(
            app.world().resource::<ControlPanelState>().value("prompt"),
            Some(&ControlValue::Text(expected_after_word_del.to_owned()))
        );

        // Ctrl+A, Ctrl+C, Ctrl+X clears field and updates draft; Ctrl+Z restores it.
        send_key(&mut app, key_a, Key::Character("a".into()), false);
        app.update();
        send_key(&mut app, key_c, Key::Character("c".into()), false);
        app.update();
        send_key(&mut app, key_x, Key::Character("x".into()), false);
        app.update();
        assert_eq!(
            app.world().resource::<ControlPanelState>().value("prompt"),
            Some(&ControlValue::Text(String::new()))
        );
        send_key(&mut app, key_z, Key::Character("z".into()), false);
        app.update();
        assert_eq!(
            app.world().resource::<ControlPanelState>().value("prompt"),
            Some(&ControlValue::Text(expected_after_word_del.to_owned()))
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(ctrl);
    }

    #[test]
    fn menu_combobox_filter_uses_text_shortcuts_and_ignores_unbound_ctrl() {
        use crate::choice_control::{
            handle_menu_combobox_input, ComboChoices, ComboOwner, MenuCombobox,
        };
        use bevy::input::keyboard::KeyboardFocusLost;
        use spatial_api::ControlOption;

        let mut app = App::new();
        app.add_plugins((MinimalPlugins, InputPlugin))
            .init_resource::<ControlBindings>()
            .init_resource::<ControlInputState>()
            .init_resource::<BindingEditor>()
            .init_resource::<MenuCombobox>()
            .insert_non_send_resource(TextClipboard::in_memory())
            .add_message::<bevy::input::mouse::MouseWheel>()
            .add_message::<KeyboardFocusLost>()
            .add_systems(Update, handle_menu_combobox_input);

        app.world_mut().resource_mut::<MenuCombobox>().toggle(
            ComboOwner::SourceField(0),
            ComboChoices {
                identity: "source:model".into(),
                title: "Model".into(),
                options: vec![
                    ControlOption {
                        value: "alpha beta".into(),
                        label: "alpha beta".into(),
                        detail: None,
                    },
                    ControlOption {
                        value: "gamma".into(),
                        label: "gamma".into(),
                        detail: None,
                    },
                ],
                selected: String::new(),
                disabled: Vec::new(),
            },
        );
        app.world_mut()
            .non_send_resource_mut::<TextClipboard>()
            .set_text("alpha beta");

        let bindings = app.world().resource::<ControlBindings>().clone();
        let ctrl = Modifier::Ctrl.keys()[0];
        let key_v = key_for(&bindings, Action::TextPaste);
        let key_bs = key_for(&bindings, Action::TextBackspace);
        // Any non-text-bound letter key (e.g. `FitSelection` = F) to verify Ctrl+F does not insert 'f'.
        let key_f = key_for(&bindings, Action::FitSelection);

        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(ctrl);
        send_key(&mut app, key_v, Key::Character("v".into()), false);
        app.update();
        assert_eq!(
            app.world().resource::<MenuCombobox>().list().filter(),
            "alpha beta"
        );

        // Unbound Ctrl+F must not insert 'f'.
        send_key(&mut app, key_f, Key::Character("f".into()), false);
        app.update();
        assert_eq!(
            app.world().resource::<MenuCombobox>().list().filter(),
            "alpha beta"
        );

        // Ctrl+Backspace removes "beta".
        send_key(&mut app, key_bs, Key::Backspace, false);
        app.update();
        assert_eq!(
            app.world().resource::<MenuCombobox>().list().filter(),
            "alpha "
        );
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(ctrl);
    }

    #[test]
    fn scrolling_and_clicking_work_at_hidpi_scales() {
        let long_text = "the quick brown fox jumps over the lazy sleeping dog";
        let mut baseline_scroll: Option<f32> = None;

        for scale_factor in [1.0f32, 1.25, 2.0] {
            let (mut app, _well, text_entity) = text_field_app_with_scale(120.0, scale_factor);
            app.world_mut()
                .resource_mut::<TextEntry>()
                .begin(TextEntryTarget::Search, long_text);
            settle(&mut app);

            let (vp_entity, scroll_x, vp_width) = {
                let mut q = app
                    .world_mut()
                    .query::<(Entity, &TextFieldViewport, &ComputedNode)>();
                let (entity, vp, node) = q.single(app.world()).unwrap();
                (
                    entity,
                    vp.scroll_x,
                    node.size().x * node.inverse_scale_factor(),
                )
            };
            let layout = app.world().get::<TextLayoutInfo>(text_entity).unwrap();
            let inv_scale = 1.0 / layout.scale_factor;
            let unclamped_caret_x = layout
                .run_geometry
                .iter()
                .map(|r| r.bounds.max.x * inv_scale)
                .fold(0.0f32, f32::max);
            assert!(
                unclamped_caret_x - scroll_x <= vp_width + 0.5,
                "scale={scale_factor}: unclamped caret ({unclamped_caret_x}) - scroll_x ({scroll_x}) exceeded viewport width ({vp_width})"
            );
            assert!(
                unclamped_caret_x - scroll_x >= vp_width - CARET_RIGHT_MARGIN_PX - 2.0,
                "scale={scale_factor}: caret at end should sit near right edge (caret={unclamped_caret_x}, scroll={scroll_x}, vp={vp_width})"
            );
            if let Some(base) = baseline_scroll {
                assert!(
                    (scroll_x - base).abs() <= 6.0,
                    "scale={scale_factor}: logical scroll_x {scroll_x} drifted from 1x baseline {base}"
                );
            } else {
                baseline_scroll = Some(scroll_x);
            }

            // Double-click "dog" at the scrolled right end in logical coordinates.
            let vp_rect = logical_rect(
                app.world().get::<ComputedNode>(vp_entity).unwrap(),
                app.world().get::<UiGlobalTransform>(vp_entity).unwrap(),
            );
            let dog_byte = long_text.find("dog").unwrap();
            let dog_glyph = layout
                .glyphs
                .iter()
                .find(|g| g.byte_index == dog_byte + 1)
                .expect("glyph inside dog");
            let click_pos = Vec2::new(
                vp_rect.min.x + dog_glyph.position.x * inv_scale - scroll_x,
                vp_rect.center().y,
            );
            let window_entity = {
                let mut q = app
                    .world_mut()
                    .query_filtered::<Entity, With<PrimaryWindow>>();
                q.single(app.world()).unwrap()
            };
            for dt in [0.5, 0.1] {
                app.world_mut()
                    .resource_mut::<Time<Real>>()
                    .update_with_duration(Duration::from_secs_f64(dt));
                {
                    let mut q = app
                        .world_mut()
                        .query_filtered::<&mut Window, With<PrimaryWindow>>();
                    q.single_mut(app.world_mut())
                        .unwrap()
                        .set_cursor_position(Some(click_pos));
                }
                app.world_mut()
                    .resource_mut::<Messages<MouseButtonInput>>()
                    .write(MouseButtonInput {
                        button: MouseButton::Left,
                        state: ButtonState::Pressed,
                        window: window_entity,
                    });
                app.update();
                app.world_mut()
                    .resource_mut::<Messages<MouseButtonInput>>()
                    .write(MouseButtonInput {
                        button: MouseButton::Left,
                        state: ButtonState::Released,
                        window: window_entity,
                    });
                app.update();
            }
            assert_eq!(
                app.world()
                    .resource::<TextEntry>()
                    .buffer_for(TextEntryTarget::Search)
                    .unwrap()
                    .selected_text(),
                Some("dog"),
                "scale={scale_factor}: double-click on scrolled word failed"
            );
        }
    }

    #[test]
    fn control_panel_values_over_limit_are_preserved_across_focus_edit_and_refresh() {
        use spatial_api::{
            ControlPanel, ControlPersist, ControlValue, ControlWidget, TextCommitMode,
        };

        let long_600 = "x".repeat(600);
        let make_panel = |value: &str, commit_mode: TextCommitMode| ControlPanel {
            revision: 1,
            title: "Test".into(),
            summary: String::new(),
            widgets: vec![ControlWidget::Text {
                id: "prompt".into(),
                label: "Prompt".into(),
                detail: None,
                value: value.to_owned(),
                disabled: false,
                submits: true,
                placeholder: None,
                prefix: None,
                clearable: false,
                submit_on_enter: false,
                commit_mode,
                submit_action: None,
                persist: ControlPersist::default(),
            }],
            stats: vec![],
            error: None,
            ..Default::default()
        };

        // 1. Focus, then Enter with no edit -> value stays 600 chars.
        let mut state = ControlPanelState::default();
        state.apply_panel(make_panel(&long_600, TextCommitMode::Enter), 0, 0);
        state.focus_text("prompt");
        assert_eq!(
            state.focused_text_buffer("prompt").unwrap().text().len(),
            600
        );
        state.commit_text();
        assert_eq!(
            state.value("prompt"),
            Some(&ControlValue::Text(long_600.clone()))
        );

        // 2. Focus, one Backspace, then blur -> 599 chars (not 511).
        let mut state = ControlPanelState::default();
        state.apply_panel(make_panel(&long_600, TextCommitMode::BlurOrIdle), 0, 0);
        state.focus_text("prompt");
        assert!(state.focused_text_buffer_mut("prompt").unwrap().backspace());
        state.blur_text();
        assert_eq!(
            state.value("prompt"),
            Some(&ControlValue::Text("x".repeat(599)))
        );

        // 3. Focus, server panel refresh arrives, then blur with no edit -> no submit queued!
        let mut state = ControlPanelState::default();
        state.apply_panel(make_panel(&long_600, TextCommitMode::BlurOrIdle), 0, 0);
        state.focus_text("prompt");
        state.apply_panel(make_panel(&long_600, TextCommitMode::BlurOrIdle), 0, 0);
        state.blur_text();
        assert!(
            state.take_pending_submit().is_none(),
            "unedited >512-char value must not submit truncated text on refresh+blur"
        );
        assert_eq!(state.value("prompt"), Some(&ControlValue::Text(long_600)));
    }

    #[test]
    fn clicking_search_releases_enter_mode_control_panel_focus_and_routes_clicks_and_keys() {
        use bevy::ecs::system::RunSystemOnce;
        use spatial_api::{ControlPanel, ControlPersist, ControlWidget, TextCommitMode};

        let (mut app, _search_well, _search_text) = text_field_app(220.0);
        let font = app
            .world()
            .resource::<HudFonts>()
            .text_font(app.world().resource::<HudTheme>(), TextRole::Body);

        // Set up an Enter-mode ControlPanel text field that keeps focus on scene clicks.
        let panel = ControlPanel {
            revision: 1,
            title: "Test".into(),
            summary: String::new(),
            widgets: vec![ControlWidget::Text {
                id: "axis".into(),
                label: "Axis".into(),
                detail: None,
                value: "initial".into(),
                disabled: false,
                submits: false,
                placeholder: None,
                prefix: None,
                clearable: false,
                submit_on_enter: false,
                commit_mode: TextCommitMode::Enter,
                submit_action: None,
                persist: ControlPersist::default(),
            }],
            stats: vec![],
            error: None,
            ..Default::default()
        };
        app.world_mut()
            .resource_mut::<ControlPanelState>()
            .apply_panel(panel, 0, 0);
        app.world_mut()
            .commands()
            .spawn(Node {
                position_type: PositionType::Absolute,
                top: Val::Px(80.0),
                left: Val::Px(0.0),
                width: Val::Px(200.0),
                height: Val::Px(28.0),
                padding: UiRect::horizontal(Val::Px(6.0)),
                align_items: AlignItems::Center,
                overflow: Overflow::clip(),
                ..default()
            })
            .with_children(|well| {
                spawn_text_field_viewport(
                    well,
                    TextFieldBinding::ControlPanel("axis".into()),
                    (Text::new("initial"), font.clone(), TextColor(Color::WHITE)),
                );
            });
        app.world_mut().flush();

        // Populate existing Search query via the real typing sync, then cancel
        // Search and focus the Enter-mode control-panel field.
        app.world_mut()
            .resource_mut::<TextEntry>()
            .begin(TextEntryTarget::Search, "hello world");
        app.world_mut()
            .run_system_once(crate::apply_search_typing)
            .unwrap();
        app.world_mut().resource_mut::<TextEntry>().cancel();
        app.world_mut()
            .resource_mut::<ControlPanelState>()
            .focus_text("axis");
        settle(&mut app);
        assert!(app.world().resource::<ControlPanelState>().input_focused());

        // Click near the left edge of the Search field.
        let search_vp_rect = {
            let mut q = app
                .world_mut()
                .query::<(&TextFieldViewport, &ComputedNode, &UiGlobalTransform)>();
            q.iter(app.world())
                .find(|(vp, ..)| vp.binding == TextFieldBinding::Entry(TextEntryTarget::Search))
                .map(|(_, node, tf)| logical_rect(node, tf))
                .expect("search viewport")
        };
        let click_start = Vec2::new(search_vp_rect.min.x + 1.0, search_vp_rect.center().y);
        let window_entity = {
            let mut q = app
                .world_mut()
                .query_filtered::<Entity, With<PrimaryWindow>>();
            q.single(app.world()).unwrap()
        };
        app.world_mut()
            .resource_mut::<Time<Real>>()
            .update_with_duration(Duration::from_secs_f64(0.5));
        {
            let mut q = app
                .world_mut()
                .query_filtered::<&mut Window, With<PrimaryWindow>>();
            q.single_mut(app.world_mut())
                .unwrap()
                .set_cursor_position(Some(click_start));
        }
        app.world_mut()
            .resource_mut::<Messages<MouseButtonInput>>()
            .write(MouseButtonInput {
                button: MouseButton::Left,
                state: ButtonState::Pressed,
                window: window_entity,
            });
        app.update();
        app.world_mut()
            .resource_mut::<Messages<MouseButtonInput>>()
            .write(MouseButtonInput {
                button: MouseButton::Left,
                state: ButtonState::Released,
                window: window_entity,
            });
        app.update();

        // ControlPanel must have yielded focus; Search caret must land at byte 0.
        assert!(
            !app.world().resource::<ControlPanelState>().input_focused(),
            "Enter-mode control-panel field must blur when Search takes focus"
        );
        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .buffer_for(TextEntryTarget::Search)
                .unwrap()
                .cursor(),
            0,
            "click at start of Search must place caret at byte 0"
        );

        // Typing 'q' goes ONLY to Search (at byte 0), never to the blurred ControlPanel.
        let key_w = key_for(
            app.world().resource::<ControlBindings>(),
            Action::MoveForward,
        );
        send_key(&mut app, key_w, Key::Character("q".into()), false);
        app.update();
        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .text(TextEntryTarget::Search),
            Some("qhello world")
        );
        assert_eq!(
            app.world()
                .resource::<ControlPanelState>()
                .focused_text_buffer("axis"),
            None
        );
    }

    #[test]
    fn multiline_clicks_hit_leading_spaces_punctuation_and_blank_lines() {
        let (mut app, well_entity, text_entity) = text_field_app(260.0);
        // Expand well height so all 4 lines fit without clipping.
        app.world_mut().get_mut::<Node>(well_entity).unwrap().height = Val::Auto;
        let text = "abc\n  def\n\n.ghi";
        app.world_mut()
            .resource_mut::<TextEntry>()
            .begin_multiline(TextEntryTarget::Search, text);
        settle(&mut app);

        let layout = app.world().get::<TextLayoutInfo>(text_entity).unwrap();
        assert_eq!(layout.run_geometry.len(), 3, "three non-empty lines");
        let run1 = layout.run_geometry[1].bounds;
        let run3 = layout.run_geometry[2].bounds;
        let line1_start = text.find("  def").unwrap();
        let blank_line_byte = text.find("\n\n").unwrap() + 1;
        let line3_start = text.find(".ghi").unwrap();

        // Top quarter of line 1 ("  def") must land on line 1, not line 0.
        let hit_line1 = hit_test_byte_index(
            text,
            layout,
            Vec2::new(1.0, run1.min.y + run1.height() * 0.15),
        );
        assert!(
            (line1_start..blank_line_byte).contains(&hit_line1),
            "top of '  def' should land on line 1 ({line1_start}..{blank_line_byte}), got {hit_line1}"
        );

        // Middle of blank line 2 ("") between line 1 and line 3 must land on blank_line_byte.
        let blank_mid_y = 0.5 * (run1.max.y + run3.min.y);
        let hit_blank = hit_test_byte_index(text, layout, Vec2::new(8.0, blank_mid_y));
        assert_eq!(
            hit_blank, blank_line_byte,
            "click on blank line must land on blank line byte {blank_line_byte}, got {hit_blank}"
        );

        // Top quarter of line 3 (".ghi") must land on line 3, not line 2.
        let hit_line3 = hit_test_byte_index(
            text,
            layout,
            Vec2::new(1.0, run3.min.y + run3.height() * 0.15),
        );
        assert!(
            hit_line3 >= line3_start,
            "top of '.ghi' should land on line 3 (>= {line3_start}), got {hit_line3}"
        );

        // Placing caret at start of line 3 (right after the blank line) must
        // match line 3's actual `run_geometry.min.y` rather than `3 * line_h`.
        app.world_mut()
            .resource_mut::<TextEntry>()
            .buffer_for_mut(TextEntryTarget::Search)
            .unwrap()
            .set_cursor(line3_start, false);
        settle(&mut app);
        let caret_entity = {
            let mut q = app.world_mut().query::<&TextFieldViewport>();
            q.single(app.world()).unwrap().caret
        };
        let Val::Px(caret_top) = app.world().get::<Node>(caret_entity).unwrap().top else {
            panic!("multiline caret top must be Val::Px");
        };
        let layout_after = app.world().get::<TextLayoutInfo>(text_entity).unwrap();
        let expected_top = layout_after.run_geometry.last().unwrap().bounds.min.y
            / layout_after.scale_factor.max(1.0);
        assert!(
            (caret_top - expected_top).abs() < 0.5,
            "caret top after blank line should match line 3 min.y ({expected_top}), got {caret_top}"
        );
    }

    #[test]
    fn triple_click_selects_all_even_when_text_select_word_is_unbound() {
        let (mut app, _well_entity, text_entity) = text_field_app(260.0);
        app.world_mut()
            .resource_mut::<ControlBindings>()
            .set_slot(Action::TextSelectWord, 0, None)
            .unwrap();
        app.world_mut()
            .resource_mut::<TextEntry>()
            .begin(TextEntryTarget::Search, "alpha beta gamma");
        settle(&mut app);

        let vp_entity = {
            let mut q = app
                .world_mut()
                .query_filtered::<Entity, With<TextFieldViewport>>();
            q.single(app.world()).unwrap()
        };
        let vp_rect = logical_rect(
            app.world().get::<ComputedNode>(vp_entity).unwrap(),
            app.world().get::<UiGlobalTransform>(vp_entity).unwrap(),
        );
        let click_pos = {
            let layout = app.world().get::<TextLayoutInfo>(text_entity).unwrap();
            let inv_scale = 1.0 / layout.scale_factor.max(1.0);
            let glyph = layout.glyphs.iter().find(|g| g.byte_index == 7).unwrap();
            Vec2::new(
                vp_rect.min.x + glyph.position.x * inv_scale,
                vp_rect.center().y,
            )
        };
        let window_entity = {
            let mut q = app
                .world_mut()
                .query_filtered::<Entity, With<PrimaryWindow>>();
            q.single(app.world()).unwrap()
        };
        for dt in [0.5, 0.1, 0.1] {
            app.world_mut()
                .resource_mut::<Time<Real>>()
                .update_with_duration(Duration::from_secs_f64(dt));
            {
                let mut q = app
                    .world_mut()
                    .query_filtered::<&mut Window, With<PrimaryWindow>>();
                q.single_mut(app.world_mut())
                    .unwrap()
                    .set_cursor_position(Some(click_pos));
            }
            app.world_mut()
                .resource_mut::<Messages<MouseButtonInput>>()
                .write(MouseButtonInput {
                    button: MouseButton::Left,
                    state: ButtonState::Pressed,
                    window: window_entity,
                });
            app.update();
            app.world_mut()
                .resource_mut::<Messages<MouseButtonInput>>()
                .write(MouseButtonInput {
                    button: MouseButton::Left,
                    state: ButtonState::Released,
                    window: window_entity,
                });
            app.update();
        }
        assert_eq!(
            app.world()
                .resource::<TextEntry>()
                .buffer_for(TextEntryTarget::Search)
                .unwrap()
                .selected_text(),
            Some("alpha beta gamma")
        );
    }

    #[test]
    fn combobox_filter_renders_real_caret_and_selection_highlight() {
        use crate::choice_control::{
            handle_menu_combobox_input, spawn_combo_filter_row, ComboChoices, ComboOwner,
        };
        use spatial_api::ControlOption;

        let (mut app, _well_entity, _search_text) = text_field_app(160.0);
        app.add_message::<bevy::input::mouse::MouseWheel>()
            .add_systems(
                Update,
                handle_menu_combobox_input.before(handle_text_field_pointer),
            );
        let font = app
            .world()
            .resource::<HudFonts>()
            .text_font(app.world().resource::<HudTheme>(), TextRole::Label);
        app.world_mut()
            .commands()
            .spawn(Node {
                position_type: PositionType::Absolute,
                top: Val::Px(80.0),
                left: Val::Px(0.0),
                width: Val::Px(220.0),
                flex_direction: FlexDirection::Column,
                ..default()
            })
            .with_children(|popup| {
                spawn_combo_filter_row(
                    popup,
                    ComboSource::Menu,
                    (font.clone(), TextColor(Color::WHITE)),
                    (font.clone(), TextColor(Color::WHITE)),
                    (font.clone(), TextColor(Color::WHITE)),
                );
            });
        app.world_mut().flush();

        app.world_mut().resource_mut::<MenuCombobox>().toggle(
            ComboOwner::SourceField(0),
            ComboChoices {
                identity: "source:model".into(),
                title: "Model".into(),
                options: vec![ControlOption {
                    value: "alpha beta".into(),
                    label: "alpha beta".into(),
                    detail: None,
                }],
                selected: String::new(),
                disabled: Vec::new(),
            },
        );
        settle(&mut app);

        // Empty filter: placeholder shown, prefix and caret hidden.
        for (part, node) in app
            .world_mut()
            .query::<(&ComboFilterPart, &Node)>()
            .iter(app.world())
        {
            match *part {
                ComboFilterPart::Prefix(ComboSource::Menu) => {
                    assert_eq!(node.display, Display::None)
                }
                ComboFilterPart::Placeholder(ComboSource::Menu) => {
                    assert_eq!(node.display, Display::Flex)
                }
                _ => {}
            }
        }

        // Paste filter text, press Ctrl+A -> prefix shown, placeholder hidden, selection highlighted, caret shown.
        app.world_mut()
            .non_send_resource_mut::<TextClipboard>()
            .set_text("alpha");
        let bindings = app.world().resource::<ControlBindings>().clone();
        let ctrl = Modifier::Ctrl.keys()[0];
        let key_v = key_for(&bindings, Action::TextPaste);
        let key_a = key_for(&bindings, Action::TextSelectAll);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(ctrl);
        send_key(&mut app, key_v, Key::Character("v".into()), false);
        app.update();
        send_key(&mut app, key_a, Key::Character("a".into()), false);
        settle(&mut app);
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .release(ctrl);

        for (part, node) in app
            .world_mut()
            .query::<(&ComboFilterPart, &Node)>()
            .iter(app.world())
        {
            match *part {
                ComboFilterPart::Prefix(ComboSource::Menu) => {
                    assert_eq!(node.display, Display::Flex)
                }
                ComboFilterPart::Placeholder(ComboSource::Menu) => {
                    assert_eq!(node.display, Display::None)
                }
                _ => {}
            }
        }
        let (selected_span, caret_entity) = {
            let mut q = app.world_mut().query::<&TextFieldViewport>();
            q.iter(app.world())
                .find(|vp| vp.binding == TextFieldBinding::ComboFilter(ComboSource::Menu))
                .map(|vp| (vp.selected_span, vp.caret))
                .expect("menu combo filter viewport")
        };
        assert_eq!(
            app.world().get::<TextSpan>(selected_span).unwrap().0,
            "alpha"
        );
        assert!(
            app.world()
                .get::<TextBackgroundColor>(selected_span)
                .unwrap()
                .0
                .alpha()
                > 0.1
        );
        assert_eq!(
            app.world().get::<Node>(caret_entity).unwrap().display,
            Display::Flex
        );
    }
}
