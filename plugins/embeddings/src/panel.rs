use std::collections::{BTreeMap, BTreeSet};

use serde_json::{json, Value};
use spatial_pca::PcaFrame;
use spatial_sdk::api::{
    structural_revision, ControlPanel, ControlValue, ControlValues, PanelLayoutHint, TextCommitMode,
};

use crate::manifold::Fitting;
use crate::spaces::{SpaceMix, StoredSpace};

const DIMENSIONS: [(&str, &str); 3] = [("1d", "1D"), ("2d", "2D"), ("3d", "3D")];
const SAMPLERS: [(&str, &str); 4] = [
    ("tsne", "t-SNE"),
    ("umap", "UMAP"),
    ("pacmap", "PaCMAP"),
    ("pca", "PCA"),
];
const APPLY_MODES: [(TextCommitMode, &str); 4] = [
    (TextCommitMode::BlurOrIdle, "On leave or idle"),
    (TextCommitMode::Blur, "On leaving field"),
    (TextCommitMode::Keypress, "On keypress"),
    (TextCommitMode::Enter, "On Enter only"),
];

pub(crate) fn axis_apply_mode(values: &ControlValues) -> anyhow::Result<TextCommitMode> {
    let value = read(values, "axis_apply_mode");
    if value.is_empty() {
        return Ok(TextCommitMode::BlurOrIdle);
    }
    APPLY_MODES
        .iter()
        .find(|(mode, _)| mode.as_wire_str() == value)
        .map(|(mode, _)| *mode)
        .ok_or_else(|| anyhow::anyhow!("Unknown axis apply mode '{value}'."))
}

const SEARCH_MODES: [(&str, &str); 3] = [
    ("highlight", "Highlight"),
    ("filter", "Filter"),
    ("place", "Place"),
];
const AXES: [(&str, &str, &str); 3] = [("x", "X", "red"), ("y", "Y", "green"), ("z", "Z", "blue")];
/// The `space` options beside the stored spaces themselves.
const DEFAULT_SPACE: &str = "default";
const MIXED_SPACES: &str = "mix";
/// The ID of the readout of a running fit, before the number of the fit.
pub(crate) const FITTING: &str = "fitting_";

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Sampler {
    Tsne,
    Umap,
    Pacmap,
    Pca,
}

/// The neighborhood size of a fitted layout: its control, label, default,
/// and range.
struct Neighborhood {
    id: &'static str,
    label: &'static str,
    default: f64,
    range: [f64; 2],
}

impl Sampler {
    #[cfg(unix)]
    pub const ALL: [Self; 4] = [Self::Tsne, Self::Umap, Self::Pacmap, Self::Pca];

    #[cfg(unix)]
    pub fn target_params(self, count: usize) -> Value {
        let max = count.saturating_sub(1) as f64;
        let limit = if self == Self::Tsne { max / 3. } else { max };
        self.params(
            self.neighborhood()
                .map_or(0., |size| size.default.min(limit)),
        )
    }

    pub fn method(self, count: usize, supports_2d: bool) -> Option<&'static str> {
        // A single slot uses the first coordinate of the smallest supported fit.
        match (self, count < 3 && supports_2d) {
            (Sampler::Tsne, true) => Some("tsne_2d"),
            (Sampler::Tsne, false) => Some("tsne_3d"),
            (Sampler::Umap, true) => Some("umap_2d"),
            (Sampler::Umap, false) => Some("umap_3d"),
            (Sampler::Pacmap, true) => Some("pacmap_2d"),
            (Sampler::Pacmap, false) => Some("pacmap_3d"),
            (Sampler::Pca, _) => None,
        }
    }

    fn params(self, neighborhood: f64) -> Value {
        match self {
            Sampler::Tsne => json!({ "perplexity": neighborhood }),
            Sampler::Umap => json!({ "n_neighbors": neighborhood as u32, "min_dist": 0.25 }),
            Sampler::Pacmap => json!({ "n_neighbors": neighborhood as u32 }),
            Sampler::Pca => Value::Null,
        }
    }

    pub fn label(self) -> &'static str {
        SAMPLERS[self as usize].1
    }

    /// The smallest catalog that the daemon can lay out.
    #[cfg(unix)]
    pub fn min_items(self) -> usize {
        if self == Self::Pacmap {
            8
        } else {
            4
        }
    }

    fn neighborhood(self) -> Option<Neighborhood> {
        let (id, label, default, range) = match self {
            Self::Tsne => ("tsne_perplexity", "Perplexity", 30.0, [2.0, 100.0]),
            Self::Umap => ("umap_neighbors", "Neighbors", 40.0, [2.0, 200.0]),
            Self::Pacmap => ("pacmap_neighbors", "Neighbors", 15.0, [2.0, 100.0]),
            Self::Pca => return None,
        };
        Some(Neighborhood {
            id,
            label,
            default,
            range,
        })
    }
}

/// A line that explains the state of the layout beside its controls. The host
/// shortens stat lines, so anything the user has to act on belongs here.
#[derive(Clone)]
pub(crate) struct Note {
    pub id: &'static str,
    pub label: &'static str,
    pub value: String,
}

impl Note {
    fn widget(&self) -> Value {
        info(self.id, self.label, &self.value)
    }
}

/// What the daemon offers to the panel. An older daemon offers nothing here.
#[derive(Clone, Default)]
pub(crate) struct Backend {
    pub fits_manifolds: bool,
    pub fits_manifolds_2d: bool,
    pub takes_instructions: bool,
    /// The stored spaces, when the daemon can mix them.
    pub spaces: Vec<StoredSpace>,
    /// Whether there is a space to select beside the one for new files.
    pub has_choice: bool,
    /// Why the stored spaces are not known.
    pub listing_error: Option<String>,
}

impl Backend {
    /// Reads the selected space or mix. `None` is the space that the daemon
    /// embeds new files in.
    fn read_mix(&self, values: &ControlValues) -> Result<Option<SpaceMix>, String> {
        let selected = read(values, "space");
        if !self.has_choice {
            let is_selected = !matches!(selected.as_str(), "" | DEFAULT_SPACE);
            let error = self.listing_error.as_ref().filter(|_| is_selected);
            return error.map_or(Ok(None), |error| {
                Err(format!("Cannot read the stored spaces: {error}"))
            });
        }
        let weights = self.spaces.iter().map(|space| {
            let weight = match selected.as_str() {
                MIXED_SPACES => space_weight(values, &space.id),
                id if id == space.id => 1.0,
                _ => 0.0,
            };
            (space, weight)
        });
        match selected.as_str() {
            "" | DEFAULT_SPACE => Ok(None),
            MIXED_SPACES => SpaceMix::weighted(weights)
                .map(Some)
                .ok_or_else(|| "Raise the weight of at least one space to mix them.".into()),
            id => SpaceMix::weighted(weights)
                .map(Some)
                .ok_or_else(|| format!("No stored embeddings in {id}.")),
        }
    }
}

fn space_weight_id(space: &str) -> String {
    format!("space_weight:{space}")
}

fn space_weight(values: &ControlValues, space: &str) -> f64 {
    number(values, &space_weight_id(space), 1.0, 0.0, 1.0)
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SearchMode {
    Highlight,
    Filter,
    Place,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) enum Axis {
    Pc(usize),
    Text {
        negative: String,
        positive: String,
        exclude: String,
    },
    Exemplar {
        negative: String,
        positive: String,
    },
}

impl Axis {
    pub fn is_blank(&self) -> bool {
        match self {
            Self::Text {
                negative, positive, ..
            }
            | Self::Exemplar { negative, positive } => negative.is_empty() && positive.is_empty(),
            Self::Pc(_) => false,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum GridOrder {
    Projection,
    TightNeighbors,
}

impl GridOrder {
    pub fn saved(values: &ControlValues) -> Self {
        if read(values, "grid_order") == "tight_neighbors" {
            Self::TightNeighbors
        } else {
            Self::Projection
        }
    }

    pub fn effective(values: &ControlValues) -> Self {
        if flag(values, "even_grid", true) {
            Self::saved(values)
        } else {
            Self::Projection
        }
    }
}

pub(crate) struct Controls {
    pub sampler: Sampler,
    pub dimensions: usize,
    pub axis_apply_mode: TextCommitMode,
    pub place: bool,
    /// Preserve the user's sources even when the sampler fills their blank poles.
    pub axes: [Axis; 3],
    pub scale: f64,
    pub even_grid: bool,
    pub grid_order: GridOrder,
    pub saved_grid_order: GridOrder,
    pub balance_media: bool,
    pub has_mixed_media: bool,
    pub query: String,
    pub search_mode: SearchMode,
    pub threshold: f32,
    pub top_k: usize,
    pub error: Option<String>,
    /// The selected spaces, unless they are the daemon's own.
    pub mix: Option<SpaceMix>,
    mix_error: Option<String>,
    pub notes: Vec<Note>,
    /// Why the examples of an axis are not used as asked.
    pub axis_notes: [Option<String>; 3],
    /// How the daemon should read axis prompts.
    pub instruction: String,
    /// Whether a fitted layout places the items. PCA stands in without one.
    pub shows_manifold: bool,
    pub fitting: Option<Fitting>,
    space: String,
    space_weights: Vec<f64>,
    neighborhood: f64,
    backend: Backend,
}

pub(crate) fn read(values: &ControlValues, id: &str) -> String {
    values
        .get(id)
        .map(ControlValue::as_text)
        .unwrap_or_default()
}

fn read_legacy(values: &ControlValues, id: &str, legacy: &str) -> String {
    if values.contains_key(id) {
        read(values, id)
    } else {
        read(values, legacy)
    }
}

#[cfg(unix)]
pub(crate) fn roots(values: &ControlValues) -> Vec<String> {
    read(values, "roots")
        .lines()
        .map(str::trim)
        .filter(|root| !root.is_empty())
        .map(str::to_owned)
        .collect()
}

pub(crate) fn query(values: &ControlValues) -> String {
    read_legacy(values, "query", "search_query")
        .trim()
        .to_owned()
}

pub(crate) fn number(values: &ControlValues, id: &str, default: f64, min: f64, max: f64) -> f64 {
    values
        .get(id)
        .and_then(ControlValue::as_number)
        .filter(|value| value.is_finite())
        .map_or(default, |value| value.clamp(min, max))
}

pub(crate) fn flag(values: &ControlValues, id: &str, default: bool) -> bool {
    values.get(id).map_or(default, ControlValue::as_bool)
}

/// Number of leading axes whose pole and source fields the old layout hid.
fn hidden_legacy_axes(values: &ControlValues) -> usize {
    if values.contains_key("sampler") {
        return 0;
    }
    match read_legacy(values, "mode", "layout").as_str() {
        "" | "text_axes" => match read(values, "text_plane").as_str() {
            "" | "none" => 0,
            _ => 2,
        },
        _ => 3,
    }
}

/// The host can replay saved fields over the blank panel returned by migration.
/// Keep ignoring those exact values until an edit makes them intentional.
pub(crate) fn suppress_legacy_controls(
    values: &mut ControlValues,
    activated: Option<&str>,
    suppressed: &mut BTreeMap<String, String>,
) {
    fn axis_field(key: &str) -> Option<(&str, &str)> {
        let (letter, part) = key
            .strip_prefix("text_axis_")
            .unwrap_or(key)
            .split_once('_')?;
        (matches!(letter, "x" | "y" | "z")
            && matches!(part, "neg" | "pos" | "source" | "swap" | "exclude"))
        .then_some((letter, part))
    }

    let hidden = hidden_legacy_axes(values);
    if hidden != 0 {
        for (key, value) in values.iter() {
            let Some((letter, "neg" | "pos" | "source" | "exclude")) = axis_field(key) else {
                continue;
            };
            if AXES[..hidden].iter().any(|&(axis, _, _)| axis == letter) {
                let value = value.as_text();
                if !value.is_empty() {
                    suppressed.insert(key.clone(), value);
                }
            }
        }
    }
    let edited = activated.and_then(axis_field).map(|(letter, _)| letter);
    suppressed.retain(|key, saved| {
        if edited.is_some() && axis_field(key).map(|(letter, _)| letter) == edited {
            return false;
        }
        if let Some(value) = values.get(key) {
            if value.as_text() != *saved {
                return false;
            }
            values.remove(key);
        }
        true
    });
}

impl Controls {
    pub fn read(values: &ControlValues, frame: Option<&PcaFrame>, backend: &Backend) -> Self {
        let mut error = None;
        let dimensions = match read(values, "dimensions").as_str() {
            "1d" => 1,
            "2d" => 2,
            "" | "3d" => 3,
            other => {
                error = Some(format!("Unknown dimensions '{other}'."));
                3
            }
        };
        let legacy = !values.contains_key("sampler");
        let mode = read_legacy(values, "mode", "layout");
        let hidden = hidden_legacy_axes(values);
        let legacy_plane = hidden == 2;
        let choice = if !legacy {
            read(values, "sampler")
        } else if legacy_plane {
            read(values, "text_plane")
        } else {
            mode.clone()
        };
        let sampler = match choice.as_str() {
            "" | "tsne" | "tsne_3d" | "tsne_2d" | "text_axes" => Sampler::Tsne,
            "umap" | "umap_3d" | "umap_2d" => Sampler::Umap,
            "pacmap" | "pacmap_3d" | "pacmap_2d" => Sampler::Pacmap,
            "pca" | "pca_3d" | "pick_components" => Sampler::Pca,
            other => {
                error.get_or_insert_with(|| format!("Unknown sampler '{other}'."));
                Sampler::Pca
            }
        };
        let sampler = if backend.fits_manifolds {
            sampler
        } else {
            Sampler::Pca
        };
        let search_mode = match read(values, "search_mode").as_str() {
            "" | "highlight" => SearchMode::Highlight,
            "filter" => SearchMode::Filter,
            "place" => SearchMode::Place,
            other => {
                error.get_or_insert_with(|| format!("Unknown search mode '{other}'."));
                SearchMode::Highlight
            }
        };
        let retained = frame.map_or(0, |frame| frame.explained_variance_ratio.len());
        let axes: [Axis; 3] = std::array::from_fn(|axis| {
            let (letter, name, _) = AXES[axis];
            let blank = || Axis::Text {
                negative: String::new(),
                positive: String::new(),
                exclude: String::new(),
            };
            if axis >= dimensions || (legacy_plane && axis < 2) {
                return blank();
            }
            let field = |part| {
                read_legacy(
                    values,
                    &format!("text_axis_{letter}_{part}"),
                    &format!("{letter}_{part}"),
                )
            };
            let source = field("source");
            if legacy
                && (matches!(mode.as_str(), "pca_3d" | "pick_components")
                    || (mode.is_empty() && source.is_empty() && !legacy_plane))
            {
                let selected =
                    read_legacy(values, &format!("pc_{letter}"), &format!("{letter}_pc"));
                if !selected.is_empty() {
                    if let Ok(index) = selected.parse::<usize>() {
                        if index < retained || index == axis || retained == 0 {
                            return Axis::Pc(index);
                        }
                    }
                    error.get_or_insert_with(|| {
                        format!("Unavailable {name} component '{selected}'.")
                    });
                }
            }
            // Older layouts hid the other mode's controls without clearing them.
            if hidden == 3 {
                return blank();
            }
            if let Some(index) = source
                .strip_prefix("pc:")
                .and_then(|s| s.parse::<usize>().ok())
            {
                if retained > 0 && index >= retained {
                    error.get_or_insert_with(|| format!("Unavailable {name} source '{source}'."));
                }
                return Axis::Pc(index);
            }
            if !matches!(source.as_str(), "" | "text" | "exemplar") {
                error.get_or_insert_with(|| format!("Unavailable {name} source '{source}'."));
            }
            let [negative, positive] = ["neg", "pos"].map(|part| field(part).trim().to_owned());
            if source == "exemplar" {
                Axis::Exemplar { negative, positive }
            } else {
                Axis::Text {
                    negative,
                    positive,
                    exclude: field("exclude").trim().to_owned(),
                }
            }
        });
        // A saved plane without a third source used to be flat.
        let dimensions = if legacy_plane && !values.contains_key("dimensions") && axes[2].is_blank()
        {
            2
        } else {
            dimensions
        };
        let top_k_id = if values.contains_key("top_k") {
            "top_k"
        } else {
            "search_top_k"
        };
        if let Some(value) = values.get(top_k_id) {
            if !value.as_number().is_some_and(f64::is_finite) {
                error.get_or_insert_with(|| "Top matches must be a number.".to_owned());
            }
        }
        let (mix, mix_error) = match backend.read_mix(values) {
            Ok(mix) => (mix, None),
            Err(error) => (None, Some(error)),
        };
        let instruction = if backend.takes_instructions
            && axes[..dimensions]
                .iter()
                .any(|axis| matches!(axis, Axis::Text { .. }))
        {
            read(values, "text_instruction").trim().to_owned()
        } else {
            String::new()
        };
        let query = query(values);
        Self {
            place: search_mode == SearchMode::Place && !query.is_empty(),
            axis_apply_mode: TextCommitMode::BlurOrIdle,
            mix,
            mix_error,
            notes: Vec::new(),
            axis_notes: Default::default(),
            instruction,
            shows_manifold: false,
            fitting: None,
            space: read(values, "space"),
            space_weights: backend
                .spaces
                .iter()
                .map(|space| space_weight(values, &space.id))
                .collect(),
            neighborhood: sampler.neighborhood().map_or(0.0, |size| {
                let [min, max] = size.range;
                number(values, size.id, size.default, min, max).round()
            }),
            backend: backend.clone(),
            dimensions,
            sampler,
            axes,
            scale: number(values, "scale", 1.0, 0.1, 60.0),
            even_grid: flag(values, "even_grid", true),
            grid_order: GridOrder::effective(values),
            saved_grid_order: GridOrder::saved(values),
            balance_media: flag(values, "balance_media", true),
            has_mixed_media: false,
            query,
            search_mode,
            threshold: number(values, "threshold", 0.0, 0.0, 1.0) as f32,
            top_k: number(values, top_k_id, 25.0, 1.0, 500.0).round() as usize,
            error,
        }
    }

    pub fn active_axes(&self) -> &[Axis] {
        &self.axes[..self.dimensions.min(if self.place { 2 } else { 3 })]
    }

    pub fn blank_axes(&self) -> impl Iterator<Item = usize> + '_ {
        self.active_axes()
            .iter()
            .enumerate()
            .filter_map(|(i, axis)| axis.is_blank().then_some(i))
    }

    pub fn active_manifold_method(&self) -> Option<&'static str> {
        let count = self.blank_axes().count();
        if count == 0 {
            return None;
        }
        self.sampler.method(count, self.backend.fits_manifolds_2d)
    }

    pub fn manifold_slots(&self) -> [Option<u8>; 3] {
        let mut slots = [None; 3];
        if self.shows_manifold {
            for (coord, axis) in self.blank_axes().enumerate() {
                slots[axis] = Some(coord as u8);
            }
        }
        slots
    }

    /// Explicit selections reserve their components before any blank slot is filled.
    pub fn components(&self, retained: usize) -> [Option<usize>; 3] {
        let mut components = [None; 3];
        for (axis, source) in self.active_axes().iter().enumerate() {
            if let Axis::Pc(pc) = source {
                components[axis] = (*pc < retained).then_some(*pc);
            }
        }
        if !self.shows_manifold {
            let explicit = components;
            let mut free = (0..retained).filter(|pc| !explicit.contains(&Some(*pc)));
            for axis in self.blank_axes() {
                components[axis] = free.next();
            }
        }
        components
    }

    pub fn uses_pca(&self) -> bool {
        self.active_axes()
            .iter()
            .any(|axis| matches!(axis, Axis::Pc(_)) || (!self.shows_manifold && axis.is_blank()))
    }

    pub fn has_custom_poles(&self) -> bool {
        self.active_axes()
            .iter()
            .any(|axis| !matches!(axis, Axis::Pc(_)) && !axis.is_blank())
    }

    pub fn manifold_params(&self) -> Value {
        self.sampler.params(self.neighborhood)
    }

    pub fn text_axis_prompts(&self) -> [Vec<String>; 2] {
        let mut native = BTreeSet::new();
        let mut cosine = BTreeSet::new();
        for axis in self.active_axes() {
            let Axis::Text {
                negative,
                positive,
                exclude,
            } = axis
            else {
                continue;
            };
            let has_exclude = !exclude.is_empty();
            match (negative.is_empty(), positive.is_empty()) {
                (false, false) => cosine.extend([negative.clone(), positive.clone()]),
                (false, true) if has_exclude => {
                    cosine.insert(negative.clone());
                }
                (true, false) if has_exclude => {
                    cosine.insert(positive.clone());
                }
                (false, true) => {
                    native.insert(negative.clone());
                }
                (true, false) => {
                    native.insert(positive.clone());
                }
                (true, true) => {}
            }
        }
        [native.into_iter().collect(), cosine.into_iter().collect()]
    }

    pub fn label(&self) -> String {
        if self.shows_manifold {
            let suffix = if self.has_custom_poles() {
                " + Text"
            } else if self.uses_pca() {
                " + PCA"
            } else {
                ""
            };
            format!(
                "{} {}D{suffix}",
                self.sampler.label(),
                self.blank_axes().count()
            )
        } else if self.has_custom_poles() {
            "Text Axes".into()
        } else {
            format!("PCA {}D", self.dimensions)
        }
    }

    pub fn sections(
        &self,
        frame: Option<&PcaFrame>,
        hits: usize,
        best_hit: Option<&str>,
    ) -> Vec<Value> {
        let pcs = frame.map_or(&[][..], |frame| frame.explained_variance_ratio.as_slice());
        let samplers = if self.backend.fits_manifolds {
            &SAMPLERS[..]
        } else {
            &SAMPLERS[Sampler::Pca as usize..]
        };
        let is_manifold = self.active_manifold_method().is_some();
        let show_refit = is_manifold || self.uses_pca();
        let dimensions_widget = json!({
            "kind": "segmented", "id": "dimensions", "label": "Dimensions", "accent": "hardware",
            "value": DIMENSIONS[self.dimensions-1].0, "options": options(&DIMENSIONS),
            "submits": true, "persist": "view"
        });
        let mut widgets = if show_refit {
            vec![json!({
                "kind": "row", "id": "dimensions_row", "weights": [1.0, 0.0], "persist": "none",
                "children": [
                    dimensions_widget,
                    { "kind": "button", "id": "refit", "label": if is_manifold { "Refit" } else { "Refit PCA" }, "variant": "ghost",
                      "disabled": frame.is_none() && !is_manifold, "icon": "refresh", "compact": true,
                      "submits": true, "persist": "none" }
                ]
            })]
        } else {
            vec![dimensions_widget]
        };
        for (((letter, name, accent), axis), note) in AXES
            .into_iter()
            .zip(&self.axes)
            .zip(&self.axis_notes)
            .take(self.dimensions)
        {
            let axis_id = format!("text_axis_{letter}");
            let mut sources = options(&[("text", "Text"), ("exemplar", "Examples")]);
            sources.extend(pcs.iter().enumerate().map(|(i, ratio)| {
                json!({
                    "value": format!("pc:{i}"), "label": format!("PC{}", i + 1),
                    "detail": format!("{:.1}%", ratio * 100.0),
                })
            }));
            let negative_id = format!("{axis_id}_neg");
            let positive_id = format!("{axis_id}_pos");
            let (value, poles, exclude) = match axis {
                Axis::Pc(index) => (format!("pc:{index}"), None, None),
                Axis::Text {
                    negative,
                    positive,
                    exclude,
                } => (
                    "text".into(),
                    Some((negative, positive, ["Negative pole", "Positive pole"])),
                    (!exclude.is_empty() && (!negative.is_empty() || !positive.is_empty()))
                        .then_some(exclude.as_str()),
                ),
                Axis::Exemplar { negative, positive } => (
                    "exemplar".into(),
                    Some((negative, positive, ["Paths or IDs", "Paths or IDs"])),
                    None,
                ),
            };
            let mut children = Vec::new();
            if let Some((negative, positive, [negative_hint, positive_hint])) = poles {
                children.push(json!({
                    "kind": "row", "id": format!("{axis_id}_poles"),
                    "weights": [1.0, 0.0, 1.0], "persist": "none",
                    "children": [
                        { "kind": "text", "id": negative_id, "label": format!("{name} negative"),
                          "value": negative, "placeholder": negative_hint, "prefix": "-",
                          "submits": true, "submit_on_enter": true, "commit_mode": self.axis_apply_mode, "persist": "view" },
                        { "kind": "local_action", "id": format!("{axis_id}_swap"),
                          "label": format!("Swap {name} poles"), "icon": "swap", "persist": "none",
                          "action": { "kind": "swap_values", "first": negative_id, "second": positive_id } },
                        { "kind": "text", "id": positive_id, "label": format!("{name} positive"),
                          "value": positive, "placeholder": positive_hint, "prefix": "+",
                          "submits": true, "submit_on_enter": true, "commit_mode": self.axis_apply_mode, "persist": "view" }
                    ]
                }));
            }
            if let Some(excluded) = exclude {
                children.push(json!({
                    "kind": "text", "id": format!("{axis_id}_exclude"), "label": "Exclude",
                    "value": excluded, "placeholder": "Right-click items or enter paths/IDs",
                    "clearable": true, "submits": true, "submit_on_enter": true,
                    "commit_mode": self.axis_apply_mode, "persist": "view"
                }));
            }
            let select = json!({
                "kind": "select", "id": format!("{axis_id}_source"),
                "label": format!("{name} source"), "value": value, "options": sources,
                "submits": true, "compact": true, "persist": "view"
            });
            let note_label = if matches!(axis, Axis::Text { .. }) {
                "Exclude"
            } else {
                "Examples"
            };
            children.extend(
                note.as_ref()
                    .map(|note| info(&format!("{axis_id}_note"), note_label, note)),
            );
            widgets.push(json!({
                "kind": "group", "id": format!("{letter}_axis"), "label": format!("{name} Axis"),
                "style": "card", "accent": accent, "header_widget": select, "children": children,
                "persist": "none"
            }));
        }
        if self.backend.takes_instructions
            && self.axes[..self.dimensions]
                .iter()
                .any(|axis| matches!(axis, Axis::Text { .. }))
        {
            widgets.push(json!({
                "kind": "text", "id": "text_instruction", "label": "Instruction",
                "value": self.instruction, "placeholder": "How to judge axis prompts",
                "clearable": true, "submits": true, "submit_on_enter": true, "commit_mode": self.axis_apply_mode, "persist": "view"
            }));
        }
        widgets.push(json!({
            "kind": "segmented", "id": "sampler", "label": "Sampler",
            "value": SAMPLERS[self.sampler as usize].0, "options": options(samplers),
            "submits": true, "persist": "view"
        }));
        if let Some(size) = self
            .active_manifold_method()
            .and_then(|_| self.sampler.neighborhood())
        {
            let [min, max] = size.range;
            widgets.push(slider(
                size.id,
                size.label,
                self.neighborhood,
                [min, max, 1.0],
                "view",
            ));
        }
        if let Some(fitting) = self.fitting {
            // The host projects again when the value of a control changes, so
            // this readout also brings in the layout once it is fitted. The ID
            // is new for every fit, which keeps a stored value from pinning it.
            let seconds = fitting.seconds();
            widgets.push(json!({
                "kind": "slider", "id": format!("{FITTING}{}", fitting.id),
                "label": format!("Fitting {}", self.sampler.label()), "value": seconds,
                "minimum": 0.0, "maximum": seconds.max(60.0).ceil(), "unit": "s",
                "disabled": true, "submits": true, "persist": "none"
            }));
        }

        widgets.extend(self.notes.iter().map(Note::widget));
        widgets.push(slider(
            "scale",
            "Scale",
            self.scale,
            [0.1, self.scale.max(10.0).ceil().min(60.0), 0.1],
            "view",
        ));
        widgets.push(toggle("even_grid", "Even grid", self.even_grid, "view"));
        let orders = [
            ("projection", "Projection"),
            ("tight_neighbors", "Tight neighbors"),
        ];
        widgets.push(json!({
            "kind": "segmented", "id": "grid_order", "label": "Order",
            "value": orders[self.saved_grid_order as usize].0, "options": options(&orders),
            "disabled": !self.even_grid, "submits": true, "persist": "view"
        }));
        if self.has_mixed_media {
            widgets.push(toggle(
                "balance_media",
                "Balance media types",
                self.balance_media,
                "view",
            ));
        }
        if !pcs.is_empty() && self.uses_pca() {
            let tones = ["primary", "secondary", "tertiary"];
            let segments: Vec<_> = pcs
                .iter()
                .take(3)
                .enumerate()
                .map(|(i, ratio)| {
                    json!({
                        "label": format!("PC{} {:.1}%", i + 1, ratio * 100.0),
                        "fraction": ratio, "tone": tones[i]
                    })
                })
                .collect();
            widgets.push(json!({
                "kind": "meter", "id": "pca_basis_variance", "label": "PCA Top-3 Variance",
                "value_text": format!("{:.1}%", pcs.iter().take(3).sum::<f64>() * 100.0),
                "segments": segments, "style": "matrix", "persist": "none"
            }));
        }
        let mut sections = vec![json!({
            "id": "axes", "label": "Axes", "accent": "hardware",
            "children": widgets
        })];
        sections.extend(self.space_section());
        let mut search = self.search_section(hits);
        if let Some(detail) = best_hit {
            search["children"].as_array_mut().expect("search controls").push(json!({
                "kind": "info", "id": "search_match", "label": "Best unit match", "value": detail
            }));
        }
        sections.push(search);
        sections
    }

    /// The space selector. A catalog with one space has nothing to select.
    fn space_section(&self) -> Option<Value> {
        let spaces = &self.backend.spaces;
        if !self.backend.has_choice && self.mix_error.is_none() {
            return None;
        }
        let mut choices = vec![json!({
            "value": DEFAULT_SPACE, "label": "Default", "detail": "The space new files are embedded in"
        })];
        choices.extend(spaces.iter().map(|space| {
            let text = if space.supports_text {
                ""
            } else {
                " · no text"
            };
            json!({
                "value": space.id, "label": space.id,
                "detail": format!("{} items · {}d{text}", space.count, space.dim)
            })
        }));
        // A selection outlives a moment in which the spaces cannot be read.
        let is_unknown = spaces.is_empty() && self.space != MIXED_SPACES;
        if is_unknown {
            choices.push(json!({ "value": self.space, "label": self.space }));
        }
        if spaces.len() > 1 || self.space == MIXED_SPACES {
            choices.push(json!({
                "value": MIXED_SPACES, "label": "Weighted mix", "detail": "Blend the similarities of several spaces"
            }));
        }
        let is_listed = is_unknown
            || self.space == MIXED_SPACES
            || spaces.iter().any(|space| space.id == self.space);
        let selected = if is_listed {
            &self.space
        } else {
            DEFAULT_SPACE
        };
        let mut widgets = vec![json!({
            "kind": "select", "id": "space", "label": "Embedding space", "value": selected,
            "options": choices, "submits": true, "searchable": spaces.len() > 8, "persist": "view"
        })];
        if self.space == MIXED_SPACES {
            widgets.extend(
                spaces
                    .iter()
                    .zip(&self.space_weights)
                    .map(|(space, weight)| {
                        slider(
                            &space_weight_id(&space.id),
                            &space.id,
                            *weight,
                            [0.0, 1.0, 0.05],
                            "view",
                        )
                    }),
            );
            if let Some(mix) = &self.mix {
                widgets.push(info("space_mix", "Mix", &mix.describe()));
            }
        }
        if let Some(error) = &self.mix_error {
            widgets.push(info("space_error", "Showing the default space", error));
        }
        Some(json!({ "id": "spaces", "label": "Embedding Space", "children": widgets }))
    }

    pub fn search_section(&self, hits: usize) -> Value {
        json!({
            "id": "search", "label": "Semantic Search", "accent": "search",
            "badge": (!self.query.is_empty()).then(|| format!("{hits} hits")), "submit_action": "search_apply",
            "children": [
                { "kind": "row", "id": "search_row", "weights": [1.0, 0.0], "persist": "none",
                  "children": [
                    { "kind": "text", "id": "query", "label": "Query", "value": self.query,
                      "placeholder": "Describe a concept", "clearable": true, "submits": false, "submit_on_enter": true,
                      "persist": "none" },
                    button("search_apply", "Apply")
                  ] },
                { "kind": "segmented", "id": "search_mode", "label": "Search mode", "accent": "search",
                  "value": SEARCH_MODES[self.search_mode as usize].0, "options": options(&SEARCH_MODES),
                  "submits": true, "persist": "none" },
                slider("threshold", "Similarity threshold", f64::from(self.threshold), [0.0, 1.0, 0.01], "none"),
                slider("top_k", "Top K", self.top_k as f64, [1.0, 500.0, 1.0], "none")
            ]
        })
    }
}

fn options(entries: &[(&str, &str)]) -> Vec<Value> {
    entries
        .iter()
        .map(|(value, label)| json!({ "value": value, "label": label }))
        .collect()
}

fn info(id: &str, label: &str, value: &str) -> Value {
    json!({ "kind": "info", "id": id, "label": label, "value": value, "persist": "none" })
}

fn button(id: &str, label: &str) -> Value {
    json!({ "kind": "button", "id": id, "label": label, "submits": true,
            "variant": "primary", "compact": true, "persist": "none" })
}

fn slider(id: &str, label: &str, value: f64, [min, max, step]: [f64; 3], persist: &str) -> Value {
    json!({ "kind": "slider", "id": id, "label": label, "value": value,
            "minimum": min, "maximum": max, "step": step, "submits": true,
            "editable": true, "meter_style": "matrix", "persist": persist })
}

fn toggle(id: &str, label: &str, value: bool, persist: &str) -> Value {
    json!({ "kind": "toggle", "id": id, "label": label, "value": value,
            "submits": true, "persist": persist })
}

/// Build the configuration panel for the host's plugin summary.
pub fn config_panel(settings: &ControlValues) -> ControlPanel {
    let device = read(settings, "device");
    let gpu_contention = read(settings, "gpu_contention");
    let auto_index = read(settings, "auto_index");
    let widgets: Vec<_> = serde_json::from_value(json!([{
        "kind": "sections", "id": "embedding_config",
        "sections": [{
            "id": "layout", "label": "Layout",
            "children": [{
                "kind": "select", "id": "axis_apply_mode", "label": "Apply axis edits",
                "value": axis_apply_mode(settings).unwrap_or(TextCommitMode::BlurOrIdle),
                "options": options(&APPLY_MODES.map(|(mode, label)| (mode.as_wire_str(), label))),
                "persist": "none"
            }]
        }, {
            "id": "media_index", "label": "Media index",
            "children": [
                { "kind": "text", "id": "daemon_command", "label": "Daemon command",
                  "value": read(settings, "daemon_command"), "placeholder": "Connect to an existing daemon",
                  "detail": "Use media-index or a command with {socket} as a separate argument.", "persist": "none" },
                { "kind": "text", "id": "socket_path", "label": "Socket path",
                  "value": read(settings, "socket_path"), "placeholder": "Use the default socket",
                  "persist": "none" },
                { "kind": "select", "id": "device", "label": "Device",
                  "value": if device.is_empty() { "auto" } else { &device },
                  "options": options(&[("auto", "Auto"), ("cpu", "CPU"), ("gpu", "GPU")]), "persist": "none" },
                { "kind": "select", "id": "gpu_contention", "label": "When GPU memory is low",
                  "value": if gpu_contention.is_empty() { "wait" } else { &gpu_contention },
                  "options": options(&[("wait", "Wait"), ("cpu", "Use CPU"), ("borrow_viewer", "Ask viewer to lend")]), "persist": "none" },
                { "kind": "select", "id": "auto_index", "label": "Automatic indexing",
                  "value": if auto_index.is_empty() { "idle" } else { &auto_index },
                  "options": options(&[("idle", "When idle"), ("always", "Always"), ("off", "Off")]), "persist": "none" },
                slider("batch_time_ms", "Batch time (ms)", number(settings, "batch_time_ms", 2000.0, 50.0, 10_000.0),
                       [50.0, 10_000.0, 50.0], "none")
            ]
        }]
    }])).expect("embedding configuration panel is valid");
    ControlPanel {
        revision: structural_revision(&widgets),
        title: "Embeddings".into(),
        layout_hint: PanelLayoutHint::Wide,
        widgets,
        ..ControlPanel::default()
    }
}

/// Why this layout has nothing to arrange, with the way out: the viewer
/// knows how to install and set up `media-index`.
pub(crate) fn absence_section(message: &str) -> Value {
    let mut children = vec![info("media_index_absence", "Status", message)];
    if cfg!(unix) {
        children.push(json!({
            "kind": "local_action", "id": "media_index_setup", "label": "Set up media-index",
            "action": { "kind": "missing_component", "component": "media-index" }
        }));
    }
    json!({ "id": "media_index", "label": "Media index", "children": children })
}

#[cfg(unix)]
pub(crate) fn indexing_section(roots: &[(std::borrow::Cow<'_, str>, String)]) -> Option<Value> {
    (!roots.is_empty()).then(|| {
        json!({
            "id": "indexing", "label": "Media index",
            "children": roots.iter().enumerate().map(|(i, (root, status))| json!({
                "kind": "info", "id": format!("index_root_{i}"), "label": root, "value": status
            })).collect::<Vec<_>>()
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_sources_and_poles_are_released_by_edit_or_axis_swap() {
        for mode in ["tsne_3d", "umap_3d", "pacmap_3d", "pca_3d"] {
            let mut saved: ControlValues = serde_json::from_value(json!({
                "layout": mode, "x_source": "exemplar", "text_axis_x_neg": "one",
                "y_pos": "two", "text_axis_z_source": "pc:2", "z_neg": "three"
            }))
            .unwrap();
            let mut suppressed = BTreeMap::new();
            suppress_legacy_controls(&mut saved.clone(), None, &mut suppressed);
            assert_eq!(suppressed.len(), 5);
            saved.remove("layout");
            saved.insert("sampler".into(), ControlValue::Text("tsne".into()));
            saved.insert("y_pos".into(), ControlValue::Text("changed".into()));
            suppress_legacy_controls(&mut saved, Some("text_axis_x_swap"), &mut suppressed);
            assert_eq!(read(&saved, "x_source"), "exemplar");
            assert_eq!(read(&saved, "text_axis_x_neg"), "one");
            assert_eq!(read(&saved, "y_pos"), "changed");
            assert!(!saved.contains_key("text_axis_z_source"));
            assert!(!saved.contains_key("z_neg"));
            assert_eq!(suppressed.len(), 2);
        }
    }

    #[test]
    fn blank_slots_use_the_smallest_supported_fit_and_skip_reserved_components() {
        for fits_manifolds_2d in [true, false] {
            let backend = Backend {
                fits_manifolds: true,
                fits_manifolds_2d,
                ..Backend::default()
            };
            for (sampler, method2, method3) in [
                ("tsne", "tsne_2d", "tsne_3d"),
                ("umap", "umap_2d", "umap_3d"),
                ("pacmap", "pacmap_2d", "pacmap_3d"),
            ] {
                let mut values = ControlValues::new();
                values.insert("sampler".into(), ControlValue::Text(sampler.into()));
                let read = |values: &ControlValues| Controls::read(values, None, &backend);
                assert_eq!(read(&values).active_manifold_method(), Some(method3));
                values.insert(
                    "text_axis_y_source".into(),
                    ControlValue::Text("pc:0".into()),
                );
                values.insert(
                    "text_axis_z_source".into(),
                    ControlValue::Text("exemplar".into()),
                );
                let mut mixed = read(&values);
                assert_eq!(mixed.components(3), [Some(1), Some(0), Some(2)]);
                let method = if fits_manifolds_2d { method2 } else { method3 };
                assert_eq!(mixed.active_manifold_method(), Some(method));
                mixed.shows_manifold = true;
                assert_eq!(mixed.manifold_slots(), [Some(0), None, Some(1)]);
                assert_eq!(mixed.components(3), [None, Some(0), None]);
                values.insert("text_axis_z_neg".into(), ControlValue::Text("7".into()));
                assert_eq!(read(&values).active_manifold_method(), Some(method));
                values.insert("text_axis_x_pos".into(), ControlValue::Text("sky".into()));
                assert_eq!(read(&values).active_manifold_method(), None);
            }
        }
    }

    #[test]
    fn one_stored_space_leaves_nothing_to_select() {
        let space = |id: &str| StoredSpace {
            id: id.into(),
            dim: 2,
            count: 5,
            supports_text: true,
        };
        for (ids, is_shown) in [(&["a"][..], false), (&["a", "b"], true)] {
            let backend = Backend {
                spaces: ids.iter().map(|id| space(id)).collect(),
                has_choice: is_shown,
                ..Backend::default()
            };
            let controls = Controls::read(&ControlValues::new(), None, &backend);
            assert_eq!(controls.space_section().is_some(), is_shown);
        }
    }

    #[test]
    fn pca_pads_absent_unset_components_and_reports_out_of_range_selection() {
        let vectors = [[1.0_f64, 0.0, 0.0], [0.0, 1.0, 0.0], [-1.0, 0.0, 0.0]];
        let frame = PcaFrame::fit(
            spatial_pca::LayoutSpaceId {
                model_id: "rank2".into(),
                dim: 3,
            },
            &vectors,
        )
        .unwrap();
        assert_eq!(frame.explained_variance_ratio.len(), 2);

        let mut values = ControlValues::new();
        values.insert("mode".into(), ControlValue::Text("pca_3d".into()));
        let default = Controls::read(&values, Some(&frame), &Backend::default());
        assert_eq!(default.error, None);
        assert_eq!(default.components(2), [Some(0), Some(1), None]);

        values.insert("pc_x".into(), ControlValue::Text("0".into()));
        values.insert("pc_y".into(), ControlValue::Text("1".into()));
        values.insert("pc_z".into(), ControlValue::Text("2".into()));
        let echoed = Controls::read(&values, Some(&frame), &Backend::default());
        assert_eq!(echoed.error, None);
        assert_eq!(echoed.components(2), [Some(0), Some(1), None]);

        values.insert("pc_z".into(), ControlValue::Text("5".into()));
        let invalid = Controls::read(&values, Some(&frame), &Backend::default());
        assert_eq!(
            invalid.error.as_deref(),
            Some("Unavailable Z component '5'.")
        );
        assert_eq!(invalid.components(2)[2], None);
    }
}
