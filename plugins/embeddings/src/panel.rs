use std::collections::BTreeSet;

use serde_json::{json, Value};
use spatial_pca::PcaFrame;
use spatial_sdk::api::{
    structural_revision, ControlPanel, ControlValue, ControlValues, PanelLayoutHint,
};

use crate::manifold::Fitting;
use crate::spaces::{SpaceMix, StoredSpace};

const MODES: [(&str, &str); 5] = [
    ("tsne_3d", "t-SNE 3D"),
    ("umap_3d", "UMAP 3D"),
    ("pacmap_3d", "PaCMAP 3D"),
    ("pca_3d", "PCA 3D"),
    ("text_axes", "Text Axes"),
];
const PLANES: [(&str, &str); 4] = [
    ("none", "Independent"),
    ("tsne_2d", "t-SNE 2D (X, Y)"),
    ("umap_2d", "UMAP 2D (X, Y)"),
    ("pacmap_2d", "PaCMAP 2D (X, Y)"),
];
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

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) enum Mode {
    Tsne,
    Umap,
    Pacmap,
    Pca,
    Text,
}

/// Optional 2D manifold filling the X/Y plane inside `Text Axes`, leaving Z
/// free for a custom Text, Examples, or PC axis.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub(crate) enum PlaneMode {
    #[default]
    None,
    Tsne2d,
    Umap2d,
    Pacmap2d,
}

impl PlaneMode {
    pub fn manifold_method(self) -> Option<&'static str> {
        match self {
            Self::None => None,
            Self::Tsne2d => Some("tsne_2d"),
            Self::Umap2d => Some("umap_2d"),
            Self::Pacmap2d => Some("pacmap_2d"),
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::None => "",
            Self::Tsne2d => "t-SNE 2D",
            Self::Umap2d => "UMAP 2D",
            Self::Pacmap2d => "PaCMAP 2D",
        }
    }

    pub fn axis_labels(self) -> Option<[&'static str; 2]> {
        match self {
            Self::None => None,
            Self::Tsne2d => Some(["t-SNE 1", "t-SNE 2"]),
            Self::Umap2d => Some(["UMAP 1", "UMAP 2"]),
            Self::Pacmap2d => Some(["PaCMAP 1", "PaCMAP 2"]),
        }
    }

    pub fn min_items(self) -> usize {
        if self == Self::Pacmap2d {
            8
        } else {
            4
        }
    }

    fn neighborhood(self) -> Option<Neighborhood> {
        match self {
            Self::None => None,
            Self::Tsne2d => Mode::Tsne.neighborhood(),
            Self::Umap2d => Mode::Umap.neighborhood(),
            Self::Pacmap2d => Mode::Pacmap.neighborhood(),
        }
    }
}

/// The neighborhood size of a fitted layout: its control, label, default,
/// and range.
struct Neighborhood {
    id: &'static str,
    label: &'static str,
    default: f64,
    range: [f64; 2],
}

impl Mode {
    /// The daemon's name for a layout that it fits.
    pub fn manifold_method(self) -> Option<&'static str> {
        matches!(self, Self::Tsne | Self::Umap | Self::Pacmap).then(|| MODES[self as usize].0)
    }

    /// The smallest catalog that the daemon can lay out.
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
            Self::Pca | Self::Text => return None,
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
    Pc(Option<usize>),
    Text { negative: String, positive: String },
    Exemplar { negative: String, positive: String },
}

pub(crate) struct Controls {
    pub mode: Mode,
    pub plane: PlaneMode,
    pub axes: [Axis; 3],
    pub scale: f64,
    pub even_grid: bool,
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

impl Controls {
    pub fn read(values: &ControlValues, frame: Option<&PcaFrame>, backend: &Backend) -> Self {
        let mut error = None;
        let fitted = |mode| {
            if backend.fits_manifolds {
                mode
            } else {
                Mode::Pca
            }
        };
        let mode = match read_legacy(values, "mode", "layout").as_str() {
            "" | "tsne_3d" => fitted(Mode::Tsne),
            "umap_3d" => fitted(Mode::Umap),
            "pacmap_3d" => fitted(Mode::Pacmap),
            "pca_3d" | "pick_components" => Mode::Pca,
            "text_axes" => Mode::Text,
            other => {
                error = Some(format!("Unknown layout '{other}'."));
                Mode::Pca
            }
        };
        let plane = if mode == Mode::Text && backend.fits_manifolds_2d {
            match read(values, "text_plane").as_str() {
                "" | "none" => PlaneMode::None,
                "tsne_2d" => PlaneMode::Tsne2d,
                "umap_2d" => PlaneMode::Umap2d,
                "pacmap_2d" => PlaneMode::Pacmap2d,
                other => {
                    error.get_or_insert_with(|| format!("Unknown 2D plane '{other}'."));
                    PlaneMode::None
                }
            }
        } else {
            PlaneMode::None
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
        let axes = std::array::from_fn(|axis| {
            let (letter, name, _) = AXES[axis];
            match mode {
                Mode::Tsne | Mode::Umap | Mode::Pacmap => {
                    Axis::Pc((axis < retained).then_some(axis))
                }
                Mode::Pca => {
                    let selected =
                        read_legacy(values, &format!("pc_{letter}"), &format!("{letter}_pc"));
                    let parsed = selected.parse::<usize>().ok();
                    if selected.is_empty() || parsed == Some(axis) {
                        Axis::Pc((axis < retained).then_some(axis))
                    } else if let Some(index) = parsed.filter(|&index| index < retained) {
                        Axis::Pc(Some(index))
                    } else {
                        if retained > 0 {
                            error.get_or_insert_with(|| {
                                format!("Unavailable {name} component '{selected}'.")
                            });
                        }
                        Axis::Pc((axis < retained).then_some(axis))
                    }
                }
                Mode::Text if plane != PlaneMode::None && axis < 2 => {
                    Axis::Pc((axis < retained).then_some(axis))
                }
                Mode::Text => {
                    let axis_id = format!("text_axis_{letter}");
                    let source = read_legacy(
                        values,
                        &format!("{axis_id}_source"),
                        &format!("{letter}_source"),
                    );
                    if let Some(index) = source
                        .strip_prefix("pc:")
                        .and_then(|index| index.parse::<usize>().ok())
                    {
                        if index < retained {
                            return Axis::Pc(Some(index));
                        }
                        if retained > 0 {
                            error.get_or_insert_with(|| {
                                format!("Unavailable {name} source '{source}'.")
                            });
                        }
                    } else if !matches!(source.as_str(), "" | "text" | "exemplar") {
                        error.get_or_insert_with(|| {
                            format!("Unavailable {name} source '{source}'.")
                        });
                    }
                    let [negative, positive] = ["neg", "pos"].map(|pole| {
                        read_legacy(
                            values,
                            &format!("{axis_id}_{pole}"),
                            &format!("{letter}_{pole}"),
                        )
                        .trim()
                        .to_owned()
                    });
                    if source == "exemplar" {
                        Axis::Exemplar { negative, positive }
                    } else {
                        Axis::Text { negative, positive }
                    }
                }
            }
        });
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
        let instruction = if mode == Mode::Text && backend.takes_instructions {
            read(values, "text_instruction").trim().to_owned()
        } else {
            String::new()
        };
        let active_neighborhood = mode
            .neighborhood()
            .or_else(|| (mode == Mode::Text).then(|| plane.neighborhood()).flatten());
        Self {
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
            neighborhood: active_neighborhood.map_or(0.0, |size| {
                let [min, max] = size.range;
                number(values, size.id, size.default, min, max).round()
            }),
            backend: backend.clone(),
            mode,
            plane,
            axes,
            scale: number(values, "scale", 1.0, 0.1, 10.0),
            even_grid: flag(values, "even_grid", true),
            balance_media: flag(values, "balance_media", true),
            has_mixed_media: false,
            query: query(values),
            search_mode,
            threshold: number(values, "threshold", 0.0, 0.0, 1.0) as f32,
            top_k: number(values, top_k_id, 25.0, 1.0, 500.0).round() as usize,
            error,
        }
    }

    /// The daemon manifold method currently requested (3D mode or 2D plane in Text Axes).
    pub fn active_manifold_method(&self) -> Option<&'static str> {
        self.mode.manifold_method().or_else(|| {
            (self.mode == Mode::Text)
                .then(|| self.plane.manifold_method())
                .flatten()
        })
    }

    pub fn active_manifold_label(&self) -> &'static str {
        if self.mode == Mode::Text && self.plane != PlaneMode::None {
            self.plane.label()
        } else {
            self.mode_label()
        }
    }

    pub fn active_manifold_min_items(&self) -> usize {
        if self.mode == Mode::Text && self.plane != PlaneMode::None {
            self.plane.min_items()
        } else {
            self.mode.min_items()
        }
    }

    fn active_neighborhood(&self) -> Option<Neighborhood> {
        self.mode.neighborhood().or_else(|| {
            (self.mode == Mode::Text)
                .then(|| self.plane.neighborhood())
                .flatten()
        })
    }

    /// Whether the current layout uses any PCA axis (or PCA stand-in while a
    /// manifold is fitting).
    pub fn uses_pca(&self) -> bool {
        match self.mode {
            Mode::Pca => true,
            Mode::Tsne | Mode::Umap | Mode::Pacmap => !self.shows_manifold,
            Mode::Text => {
                (self.plane != PlaneMode::None && !self.shows_manifold)
                    || self.axes.iter().enumerate().any(|(axis, spec)| {
                        !(self.plane != PlaneMode::None && axis < 2) && matches!(spec, Axis::Pc(_))
                    })
            }
        }
    }

    /// The parameters of a fitted layout.
    pub fn manifold_params(&self) -> Value {
        match (self.mode, self.plane) {
            (Mode::Tsne, _) | (Mode::Text, PlaneMode::Tsne2d) => {
                json!({ "perplexity": self.neighborhood })
            }
            (Mode::Umap, _) | (Mode::Text, PlaneMode::Umap2d) => {
                json!({ "n_neighbors": self.neighborhood as u32, "min_dist": 0.25 })
            }
            (Mode::Pacmap, _) | (Mode::Text, PlaneMode::Pacmap2d) => {
                json!({ "n_neighbors": self.neighborhood as u32 })
            }
            (Mode::Pca, _) | (Mode::Text, PlaneMode::None) => Value::Null,
        }
    }

    pub fn text_axis_prompts(&self, values: &ControlValues, place: bool) -> [Vec<String>; 2] {
        let mut native = BTreeSet::new();
        let mut cosine = BTreeSet::new();
        for (axis_index, ((letter, _, _), axis)) in AXES
            .into_iter()
            .zip(&self.axes)
            .take(if place { 2 } else { 3 })
            .enumerate()
        {
            if self.mode == Mode::Text && self.plane != PlaneMode::None && axis_index < 2 {
                continue;
            }
            let Axis::Text { negative, positive } = axis else {
                continue;
            };
            let source = read_legacy(
                values,
                &format!("text_axis_{letter}_source"),
                &format!("{letter}_source"),
            );
            if source.starts_with("pc:") {
                continue;
            }
            match (negative.is_empty(), positive.is_empty()) {
                (false, false) => cosine.extend([negative.clone(), positive.clone()]),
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

    pub fn projection_values(&self, values: &ControlValues) -> Vec<String> {
        let mut projection = Vec::new();
        for (axis_index, (letter, _, _)) in AXES.into_iter().enumerate() {
            match self.mode {
                Mode::Tsne | Mode::Umap | Mode::Pacmap => {
                    projection.push(self.manifold_params().to_string());
                    break;
                }
                Mode::Pca => {
                    for axis in &self.axes {
                        match axis {
                            Axis::Pc(Some(index)) => projection.push(index.to_string()),
                            _ => projection.push(String::new()),
                        }
                    }
                    break;
                }
                Mode::Text => {
                    if self.plane != PlaneMode::None && axis_index < 2 {
                        if axis_index == 0 {
                            projection.push(PLANES[self.plane as usize].0.into());
                            projection.push(self.manifold_params().to_string());
                        }
                        continue;
                    }
                    let read_axis = |part| {
                        read_legacy(
                            values,
                            &format!("text_axis_{letter}_{part}"),
                            &format!("{letter}_{part}"),
                        )
                    };
                    let source = read_axis("source");
                    if source.starts_with("pc:") {
                        projection.push(source);
                    } else {
                        let source = if source == "exemplar" {
                            source
                        } else {
                            "text".into()
                        };
                        projection.extend([
                            source,
                            read_axis("neg").trim().to_owned(),
                            read_axis("pos").trim().to_owned(),
                        ]);
                    }
                }
            }
        }
        if !self.instruction.is_empty() {
            projection.push(self.instruction.clone());
        }
        projection
    }

    /// The layout that the items are shown in.
    pub fn label(&self) -> &'static str {
        if self.mode == Mode::Text && self.plane != PlaneMode::None {
            return if self.shows_manifold {
                self.plane.label()
            } else {
                MODES[Mode::Text as usize].1
            };
        }
        let shown = if self.mode.manifold_method().is_some() && !self.shows_manifold {
            Mode::Pca
        } else {
            self.mode
        };
        MODES[shown as usize].1
    }

    pub fn mode_label(&self) -> &'static str {
        MODES[self.mode as usize].1
    }

    pub fn sections(
        &self,
        frame: Option<&PcaFrame>,
        hits: usize,
        best_hit: Option<&str>,
    ) -> Vec<Value> {
        let pcs = frame.map_or(&[][..], |frame| frame.explained_variance_ratio.as_slice());
        let modes = if self.backend.fits_manifolds {
            &MODES[..]
        } else {
            &MODES[Mode::Pca as usize..]
        };
        let is_manifold = self.active_manifold_method().is_some();
        let show_refit = is_manifold || self.uses_pca();
        let mode_widget = json!({
            "kind": "segmented", "id": "mode", "label": "Layout", "accent": "hardware",
            "value": MODES[self.mode as usize].0, "options": options(modes),
            "submits": true, "persist": "view"
        });
        let mut widgets = if show_refit {
            vec![json!({
                "kind": "row", "id": "mode_row", "weights": [1.0, 0.0], "persist": "none",
                "children": [
                    mode_widget,
                    { "kind": "button", "id": "refit", "label": if is_manifold { "Refit" } else { "Refit PCA" }, "variant": "ghost",
                      "disabled": frame.is_none() && !is_manifold, "icon": "refresh", "compact": true,
                      "submits": true, "persist": "none" }
                ]
            })]
        } else {
            vec![mode_widget]
        };
        widgets.extend(self.notes.iter().map(Note::widget));
        if self.mode == Mode::Text && self.backend.fits_manifolds_2d {
            widgets.push(json!({
                "kind": "select", "id": "text_plane", "label": "2D plane",
                "value": PLANES[self.plane as usize].0, "options": options(&PLANES),
                "submits": true, "persist": "view"
            }));
        }
        if let Some(size) = self.active_neighborhood() {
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
                "label": format!("Fitting {}", self.active_manifold_label()), "value": seconds,
                "minimum": 0.0, "maximum": seconds.max(60.0).ceil(), "unit": "s",
                "disabled": true, "submits": true, "persist": "none"
            }));
        }

        for (axis_index, (((letter, name, accent), axis), note)) in AXES
            .into_iter()
            .zip(&self.axes)
            .zip(&self.axis_notes)
            .enumerate()
        {
            if self.mode == Mode::Text && self.plane != PlaneMode::None && axis_index < 2 {
                continue;
            }
            let component_options = |prefix: &str| -> Vec<Value> {
                pcs.iter()
                    .enumerate()
                    .map(|(i, ratio)| {
                        json!({
                            "value": format!("{prefix}{i}"),
                            "label": format!("PC{}", i + 1),
                            "detail": format!("{:.1}%", ratio * 100.0),
                        })
                    })
                    .collect()
            };
            let axis_id = format!("text_axis_{letter}");
            let (select, mut children) = match (self.mode, axis) {
                (Mode::Tsne | Mode::Umap | Mode::Pacmap, _) => continue,
                (Mode::Pca, axis) => {
                    let current = match axis {
                        Axis::Pc(Some(index)) => index.to_string(),
                        _ => String::new(),
                    };
                    (
                        json!({
                            "kind": "select", "id": format!("pc_{letter}"), "label": format!("{name} component"),
                            "value": current, "options": component_options(""), "disabled": pcs.is_empty(),
                            "submits": true, "searchable": true, "compact": true, "persist": "view"
                        }),
                        Vec::new(),
                    )
                }
                (Mode::Text, axis) => {
                    let mut sources = options(&[("text", "Text"), ("exemplar", "Examples")]);
                    sources.extend(component_options("pc:"));
                    let negative_id = format!("{axis_id}_neg");
                    let positive_id = format!("{axis_id}_pos");
                    let (value, poles) = match axis {
                        Axis::Pc(Some(index)) => (format!("pc:{index}"), None),
                        Axis::Text { negative, positive } => (
                            "text".into(),
                            Some((negative, positive, ["Negative pole", "Positive pole"])),
                        ),
                        Axis::Exemplar { negative, positive } => (
                            "exemplar".into(),
                            Some((negative, positive, ["Paths or IDs", "Paths or IDs"])),
                        ),
                        Axis::Pc(None) => unreachable!("Text Axes selects a retained PC or poles"),
                    };
                    let children = poles
                        .map(|(negative, positive, [negative_hint, positive_hint])| {
                            json!({
                                "kind": "row", "id": format!("{axis_id}_poles"),
                                "weights": [1.0, 0.0, 1.0], "persist": "none",
                                "children": [
                                    { "kind": "text", "id": negative_id, "label": format!("{name} negative"),
                                      "value": negative, "placeholder": negative_hint, "prefix": "-",
                                      "submits": false, "submit_on_enter": true, "persist": "view" },
                                    { "kind": "local_action", "id": format!("{axis_id}_swap"),
                                      "label": format!("Swap {name} poles"), "icon": "swap", "persist": "none",
                                      "action": { "kind": "swap_values", "first": negative_id, "second": positive_id } },
                                    { "kind": "text", "id": positive_id, "label": format!("{name} positive"),
                                      "value": positive, "placeholder": positive_hint, "prefix": "+",
                                      "submits": false, "submit_on_enter": true, "persist": "view" }
                                ]
                            })
                        })
                        .into_iter()
                        .collect();
                    (
                        json!({
                            "kind": "select", "id": format!("{axis_id}_source"),
                            "label": format!("{name} source"), "value": value, "options": sources,
                            "submits": true, "compact": true, "persist": "view"
                        }),
                        children,
                    )
                }
            };
            children.extend(
                note.as_ref()
                    .map(|note| info(&format!("{axis_id}_note"), "Examples", note)),
            );
            widgets.push(json!({
                "kind": "group", "id": format!("{letter}_axis"), "label": format!("{name} Axis"),
                "style": "card", "accent": accent, "header_widget": select, "children": children,
                "persist": "none"
            }));
        }
        let visible_axes = self.axes.iter().enumerate().filter(|&(axis, _)| {
            !(self.mode == Mode::Text && self.plane != PlaneMode::None && axis < 2)
        });
        let apply_axes = self.mode == Mode::Text
            && visible_axes
                .clone()
                .any(|(_, axis)| matches!(axis, Axis::Text { .. } | Axis::Exemplar { .. }));
        if self.mode == Mode::Text
            && self.backend.takes_instructions
            && visible_axes
                .clone()
                .any(|(_, axis)| matches!(axis, Axis::Text { .. }))
        {
            widgets.push(json!({
                "kind": "text", "id": "text_instruction", "label": "Instruction",
                "value": self.instruction, "placeholder": "How to judge axis prompts",
                "clearable": true, "submits": false, "submit_on_enter": true, "persist": "view"
            }));
        }
        if apply_axes {
            widgets.push(button("apply_axes", "Apply axes"));
        }
        widgets.push(slider(
            "scale",
            "Scale",
            self.scale,
            [0.1, 10.0, 0.1],
            "view",
        ));
        widgets.push(toggle("even_grid", "Even grid", self.even_grid, "view"));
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
            "submit_action": apply_axes.then_some("apply_axes"), "children": widgets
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
        assert!(matches!(default.axes[0], Axis::Pc(Some(0))));
        assert!(matches!(default.axes[1], Axis::Pc(Some(1))));
        assert!(matches!(default.axes[2], Axis::Pc(None)));

        values.insert("pc_x".into(), ControlValue::Text("0".into()));
        values.insert("pc_y".into(), ControlValue::Text("1".into()));
        values.insert("pc_z".into(), ControlValue::Text("2".into()));
        let echoed = Controls::read(&values, Some(&frame), &Backend::default());
        assert_eq!(echoed.error, None);
        assert!(matches!(echoed.axes[0], Axis::Pc(Some(0))));
        assert!(matches!(echoed.axes[1], Axis::Pc(Some(1))));
        assert!(matches!(echoed.axes[2], Axis::Pc(None)));

        values.insert("pc_z".into(), ControlValue::Text("5".into()));
        let invalid = Controls::read(&values, Some(&frame), &Backend::default());
        assert_eq!(
            invalid.error.as_deref(),
            Some("Unavailable Z component '5'.")
        );
        assert!(matches!(invalid.axes[2], Axis::Pc(None)));
    }
}
