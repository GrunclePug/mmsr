//! The bundled layout for a grid over catalog facets and score channels.

mod facets;
mod panel;

use std::cmp::Reverse;
use std::collections::{BTreeMap, VecDeque};
use std::sync::{Arc, Mutex};

use anyhow::ensure;
use sha2::{Digest, Sha256};
use spatial_geometry::SlotGrid;
use spatial_sdk::api::{PanelLayoutHint, PointGroup, StatLine};
use spatial_sdk::protocol::{
    LayoutPointOutput, LayoutProjectParams, LayoutProjectResult, LayoutUnprojectParams,
    LayoutUnprojectResult, RpcError, ScoreAxisPolicy, UnprojectAxisKind, UnprojectDimensionAxis,
    UnprojectDimensionsResult, UnprojectNeighbor, MAX_UNPROJECT_K,
};
use spatial_sdk::{
    rpc_failure, AttachmentMap, CancelToken, LayoutHandler, PluginContext, PluginLifecycle, Result,
};

use crate::facets::{format_iso_day_ordinal, missing_label, Axis, Facets, NumericScale, NONE};
use crate::panel::{Controls, Packing, AXIS_ALIASES, AXIS_IDS, AXIS_LABELS};

const CACHED_FRAMES: usize = 8;
const MAX_ABS_SLOT_RANK: i64 = 1_000_000;
const KNN_WEIGHT_EPS: f32 = 0.25;

#[derive(Clone, Default)]
pub struct Dimensions {
    frames: Arc<Mutex<VecDeque<CachedDimensionsFrame>>>,
}

impl Dimensions {
    pub fn new() -> Self {
        Self::default()
    }

    /// Projects `params` and updates the bounded full-cohort frame cache.
    pub fn project_and_cache(
        &self,
        params: &LayoutProjectParams,
        attachments: &AttachmentMap,
        cancel: &CancelToken,
    ) -> Result<LayoutProjectResult> {
        ensure!(
            params.layout_id == "dimensions",
            "unknown Dimensions layout"
        );
        cancel.check()?;

        // When serving a subsequent slice (`offset > 0`) of an already-cached
        // projection sequence, slice directly from the cached full cohort.
        if params.offset > 0 && params.projection_seq != 0 {
            if let Some(sliced) = self.try_slice_cached(params) {
                return Ok(sliced);
            }
        }

        let (result, cached) = compute_projection(params, attachments, cancel)?;
        if let Some(frame) = cached {
            // Cache the full cohort on `offset == 0` (or if no frame exists yet
            // for this `(session, frame_id, projection_seq)`), never evicting
            // earlier full frames with slice-only entries.
            if params.offset == 0
                || !self.has_frame(params.session, &frame.frame_id, params.projection_seq)
            {
                self.insert_frame(frame);
            }
        }
        Ok(result)
    }

    /// Unprojects a cube coordinate (or viewer `slot_hint`) against the cached
    /// frame for `(params.session, params.frame_id)`.
    pub fn unproject_query(
        &self,
        params: &LayoutUnprojectParams,
        cancel: &CancelToken,
    ) -> Result<LayoutUnprojectResult> {
        if params.layout_id != "dimensions" {
            return Err(rpc_failure(
                RpcError::INVALID_PARAMS,
                format!("unknown Dimensions layout '{}'", params.layout_id),
            ));
        }
        if !params.position_cube.iter().all(|v| v.is_finite()) {
            return Err(rpc_failure(
                RpcError::INVALID_PARAMS,
                "position_cube must contain only finite floats",
            ));
        }
        if let Some(hint) = &params.hint {
            if let Some(slot) = hint.slot {
                if slot
                    .iter()
                    .any(|&r| !(-MAX_ABS_SLOT_RANK..=MAX_ABS_SLOT_RANK).contains(&r))
                {
                    return Err(rpc_failure(
                        RpcError::INVALID_PARAMS,
                        "hint.slot rank exceeds valid bounds",
                    ));
                }
            }
            if let Some(frac) = hint.slot_fraction {
                if !frac.iter().all(|v| v.is_finite()) {
                    return Err(rpc_failure(
                        RpcError::INVALID_PARAMS,
                        "hint.slot_fraction must contain only finite floats",
                    ));
                }
            }
        }
        cancel.check()?;

        let frame = self.lookup_frame(params.session, &params.frame_id, params.projection_seq)?;
        unproject_frame(&frame, params, cancel)
    }

    fn has_frame(&self, session: u64, frame_id: &str, projection_seq: u64) -> bool {
        let frames = self.frames.lock().unwrap();
        frames.iter().any(|f| {
            f.session == session
                && f.frame_id == frame_id
                && (projection_seq == 0 || f.projection_seq == projection_seq)
        })
    }

    fn try_slice_cached(&self, params: &LayoutProjectParams) -> Option<LayoutProjectResult> {
        let frames = self.frames.lock().unwrap();
        let frame = frames
            .iter()
            .rev()
            .find(|f| f.session == params.session && f.projection_seq == params.projection_seq)?;
        let points: Vec<LayoutPointOutput> = frame
            .all_points
            .iter()
            .skip(params.offset)
            .take(params.limit)
            .cloned()
            .collect();
        let mut res = frame.base_result.clone();
        if let Some(shown_stat) = res.stats.iter_mut().find(|s| s.label == "shown") {
            shown_stat.value = format!("{} / {}", points.len(), frame.total_items);
        }
        res.points = points;
        Some(res)
    }

    fn insert_frame(&self, frame: CachedDimensionsFrame) {
        let mut frames = self.frames.lock().unwrap();
        if let Some(pos) = frames.iter().position(|existing| {
            existing.session == frame.session
                && existing.frame_id == frame.frame_id
                && (frame.projection_seq == 0 || existing.projection_seq == frame.projection_seq)
        }) {
            frames.remove(pos);
        } else if frames.len() >= CACHED_FRAMES {
            frames.pop_front();
        }
        frames.push_back(frame);
    }

    fn lookup_frame(
        &self,
        session: u64,
        frame_id: &str,
        projection_seq: u64,
    ) -> Result<CachedDimensionsFrame> {
        let mut frames = self.frames.lock().unwrap();
        if projection_seq != 0 {
            if let Some(pos) = frames.iter().rposition(|f| {
                f.session == session
                    && f.frame_id == frame_id
                    && (f.projection_seq == projection_seq || f.projection_seq == 0)
            }) {
                let frame = frames.remove(pos).expect("matched frame");
                frames.push_back(frame.clone());
                return Ok(frame);
            }
            // Same `(session, frame_id)` exists but with a different `projection_seq` -> stale!
            if frames
                .iter()
                .any(|f| f.session == session && f.frame_id == frame_id)
            {
                return Err(rpc_failure(
                    RpcError::STALE_COORD_REVISION,
                    format!("stale projection_seq {projection_seq} for frame {frame_id}"),
                ));
            }
            return Err(rpc_failure(
                RpcError::FRAME_NOT_CACHED,
                format!("dimensions frame '{frame_id}' is not cached"),
            ));
        }

        if let Some(pos) = frames
            .iter()
            .rposition(|f| f.session == session && f.frame_id == frame_id)
        {
            let frame = frames.remove(pos).expect("matched frame");
            frames.push_back(frame.clone());
            return Ok(frame);
        }

        Err(rpc_failure(
            RpcError::FRAME_NOT_CACHED,
            format!("dimensions frame '{frame_id}' is not cached"),
        ))
    }
}

impl PluginLifecycle for Dimensions {
    fn plugin_version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn capabilities(&self) -> Vec<String> {
        vec!["layout".into(), "layout_unproject".into()]
    }
}

impl LayoutHandler for Dimensions {
    fn project(
        &self,
        _ctx: &PluginContext,
        cancel: &CancelToken,
        params: LayoutProjectParams,
        attachments: AttachmentMap,
    ) -> Result<LayoutProjectResult> {
        self.project_and_cache(&params, &attachments, cancel)
    }

    fn unproject(
        &self,
        _ctx: &PluginContext,
        cancel: &CancelToken,
        params: LayoutUnprojectParams,
    ) -> Result<LayoutUnprojectResult> {
        self.unproject_query(&params, cancel)
    }
}

/// Stateless projection entry point retained for direct unit tests and callers.
pub fn project_layout(
    params: &LayoutProjectParams,
    attachments: &AttachmentMap,
    cancel: &CancelToken,
) -> Result<LayoutProjectResult> {
    let (result, _) = compute_projection(params, attachments, cancel)?;
    Ok(result)
}

#[derive(Clone)]
struct CachedDimensionsFrame {
    session: u64,
    frame_id: String,
    projection_seq: u64,
    keys: [String; 3],
    axes: [CachedAxis; 3],
    grid: SlotGrid,
    cells: BTreeMap<[u32; 3], CachedCell>,
    items: Vec<CachedItem>,
    all_points: Vec<LayoutPointOutput>,
    base_result: LayoutProjectResult,
    total_items: usize,
}

#[derive(Clone)]
struct CachedAxis {
    key: String,
    label: String,
    kind: UnprojectAxisKind,
    ranks: Vec<CachedRank>,
    numeric: Option<NumericScale>,
}

#[derive(Clone)]
struct CachedRank {
    label: Option<String>,
    tokens: Vec<String>,
    is_missing_slot: bool,
    bin_bounds: Option<[Option<f64>; 2]>,
    day_ordinal: Option<i64>,
}

#[derive(Clone)]
struct CachedCell {
    item_count: usize,
}

#[derive(Clone)]
struct CachedItem {
    item_id: u64,
    ranks: [u32; 3],
    position_cube: [f32; 3],
}

fn build_cached_axis(key: &str, display_label: String, axis: &Axis) -> CachedAxis {
    let ranks = axis
        .labels
        .iter()
        .enumerate()
        .map(|(idx, raw_label)| {
            let is_missing_slot = axis.kind != UnprojectAxisKind::None && raw_label.is_none();
            let tokens = if axis.is_list {
                raw_label
                    .as_deref()
                    .map(|text| {
                        text.split(" / ")
                            .map(str::trim)
                            .filter(|seg| !seg.is_empty())
                            .map(str::to_owned)
                            .collect()
                    })
                    .unwrap_or_default()
            } else {
                Vec::new()
            };
            CachedRank {
                label: raw_label.clone(),
                tokens,
                is_missing_slot,
                bin_bounds: axis.rank_bounds.get(idx).copied().flatten(),
                day_ordinal: axis.day_ordinals.get(idx).copied().flatten(),
            }
        })
        .collect();
    CachedAxis {
        key: key.to_owned(),
        label: display_label,
        kind: axis.kind,
        ranks,
        numeric: axis.numeric_scale,
    }
}

fn compute_projection(
    params: &LayoutProjectParams,
    attachments: &AttachmentMap,
    cancel: &CancelToken,
) -> Result<(LayoutProjectResult, Option<CachedDimensionsFrame>)> {
    ensure!(
        params.layout_id == "dimensions",
        "unknown Dimensions layout"
    );
    cancel.check()?;
    let facets = Facets::new(&params.facet_columns, attachments, params.item_ids.len());
    let (mut controls, error) = Controls::read(&params.control_values, &facets);
    let activated = params.activated.as_deref();
    let axis_activated =
        activated.is_some_and(|id| AXIS_IDS.contains(&id) || AXIS_ALIASES.contains(&id));
    let mut cleared = Vec::new();
    for (index, label) in AXIS_LABELS.into_iter().enumerate() {
        let key = &controls.axes[index];
        if key != NONE {
            if let Some(first) = controls.axes[..index].iter().position(|axis| axis == key) {
                cleared.push(format!(
                    "Cleared {label} because {} already uses {}.",
                    AXIS_LABELS[first],
                    facets.display_name(key)
                ));
                controls.axes[index] = NONE.into();
            }
        }
    }
    let place_score = params.place_score_channel.as_deref();
    let section = |options| {
        serde_json::to_value(
            controls.section(options, place_score.map(|key| facets.display_name(key))),
        )
    };
    if axis_activated && !cleared.is_empty() {
        let error = "Each axis needs its own dimension.".to_owned();
        let (options, _) = facets.options(&controls.axes, place_score, controls.bucket_count);
        return Ok((
            LayoutProjectResult {
                projection_seq: params.projection_seq,
                error: Some(error.clone()),
                stats: vec![StatLine {
                    label: "Dimensions axes".into(),
                    value: error,
                }],
                score_axis: ScoreAxisPolicy::Axis,
                layout_hint: PanelLayoutHint::Compact,
                sections: vec![section(options)?],
                ..Default::default()
            },
            None,
        ));
    }
    if let Some(error) = activated.and_then(|id| {
        error.or_else(|| {
            (!Controls::accepts_activation(id))
                .then(|| format!("Unknown Dimensions control '{id}'."))
        })
    }) {
        return Ok((
            LayoutProjectResult {
                projection_seq: params.projection_seq,
                error: Some(error),
                ..Default::default()
            },
            None,
        ));
    }
    let mut keys = controls.axes.each_ref().map(String::as_str);
    if let Some(channel) = place_score {
        keys[2] = channel;
    }
    let axes = [
        facets.axis(keys[0], controls.bucket_count)?,
        facets.axis(keys[1], controls.bucket_count)?,
        facets.axis(keys[2], controls.bucket_count)?,
    ];
    let axis_labels = keys.map(|key| (key != NONE).then(|| facets.display_name(key)));

    let mut reasons = BTreeMap::new();
    let mut cell_counts = BTreeMap::<[u32; 3], usize>::new();
    let mut items = Vec::with_capacity(params.item_ids.len());
    for (row, &id) in params.item_ids.iter().enumerate() {
        if row % 1024 == 0 {
            cancel.check()?;
        }
        let index = axes.each_ref().map(|axis| axis.ranks[row]);
        if controls.unmapped_missing {
            let missing =
                (0..3).find(|&axis| keys[axis] != NONE && axes[axis].label(index[axis]).is_none());
            if let Some(axis) = missing {
                reasons.insert(
                    id,
                    format!(
                        "Missing {}",
                        axis_labels[axis].as_deref().unwrap_or(keys[axis])
                    ),
                );
                continue;
            }
        }

        let size = cell_counts.entry(index).or_default();
        items.push((id, index, *size));
        *size += 1;
    }
    let mut hash = Sha256::new();
    hash.update(serde_json::to_vec(&keys)?);
    hash.update(controls.packing.id());
    hash.update(controls.spacing.to_le_bytes());
    if keys.iter().any(|key| facets.uses_numeric_buckets(key)) {
        hash.update(controls.bucket_count.to_le_bytes());
    }
    hash.update([u8::from(controls.unmapped_missing)]);
    let cells = cell_counts
        .into_iter()
        .map(|(index, size)| {
            let raw_labels = std::array::from_fn::<_, 3, _>(|axis| axes[axis].label(index[axis]));
            // The values, including null, identify a group across projected pages.
            let key = serde_json::to_string(&(keys, raw_labels))?;
            let labels = std::array::from_fn(|axis| {
                (keys[axis] != NONE).then(|| {
                    raw_labels[axis]
                        .unwrap_or_else(|| missing_label(keys[axis]))
                        .to_owned()
                })
            });
            let block = Block::holding(size, controls.packing);
            Ok((
                index,
                Cell {
                    block,
                    key,
                    labels,
                    size,
                },
            ))
        })
        .collect::<Result<BTreeMap<_, _>>>()?;
    let grid = SlotGrid::pack(cells.iter().map(|(&index, cell)| {
        (
            index,
            cell.block
                .extent
                .map(|span| 1.0 + (span - 1) as f32 * controls.spacing)
                .into(),
        )
    }));

    let mut all_points = Vec::with_capacity(items.len());
    let mut cached_items = Vec::with_capacity(items.len());
    for &(item_id, index, slot) in &items {
        let cell = &cells[&index];
        let offset = cell.block.offset(slot).map(|axis| axis * controls.spacing);
        let center = grid.center(index);
        let position = std::array::from_fn(|axis| center[axis] + offset[axis]);
        cached_items.push(CachedItem {
            item_id,
            ranks: index,
            position_cube: position,
        });
        all_points.push(LayoutPointOutput {
            item_id,
            position,
            metric_position: None,
            group: Some(PointGroup {
                key: cell.key.clone(),
                index,
                offset,
            }),
            coordinate_labels: cell.labels.clone(),
            semantic_target_eligible: false,
            mutable_position: false,
        });
    }
    let points: Vec<LayoutPointOutput> = all_points
        .iter()
        .skip(params.offset)
        .take(params.limit)
        .cloned()
        .collect();
    cancel.check()?;

    let (options, total_coordinates) =
        facets.options(&controls.axes, place_score, controls.bucket_count);
    let counts = axes.each_ref().map(|axis| axis.coordinate_count());
    let cell_count = axes
        .each_ref()
        .map(|axis| axis.labels.len().max(1) as f64)
        .into_iter()
        .product::<f64>();
    let total = params.item_ids.len();
    let mut stats: Vec<_> = AXIS_LABELS
        .into_iter()
        .enumerate()
        .map(|(index, label)| {
            let Some(axis) = &axis_labels[index] else {
                return StatLine {
                    label: label.into(),
                    value: "--".into(),
                };
            };
            let count = counts[index];
            let share = 100.0 * count as f64 / total_coordinates.max(1) as f64;
            StatLine {
                label: format!("{label} {axis}"),
                value: format!("{count} / {share:.1}%"),
            }
        })
        .collect();
    stats.extend([
        StatLine {
            label: "groups".into(),
            value: cells.len().to_string(),
        },
        StatLine {
            label: "items".into(),
            value: format!("{} / {total}", items.len()),
        },
        StatLine {
            label: "shown".into(),
            value: format!("{} / {total}", points.len()),
        },
        StatLine {
            label: "per cell".into(),
            value: format!("{:.4}", total as f64 / cell_count),
        },
    ]);
    if !cleared.is_empty() {
        stats.push(StatLine {
            label: "Dimensions axes".into(),
            value: cleared.join(" "),
        });
    }
    let frame_id = format!("dimensions:{}", hex::encode(hash.finalize()));
    let result = LayoutProjectResult {
        frame_id: frame_id.clone(),
        projection_seq: params.projection_seq,
        axis_labels: axis_labels.clone(),
        points,
        unmapped_reasons: reasons,
        score_axis: ScoreAxisPolicy::Axis,
        summary: format!("{} groups · {} items", cells.len(), items.len()),
        stats,
        layout_hint: PanelLayoutHint::Compact,
        sections: vec![section(options)?],
        clear_drafts: params.activated.is_some(),
        ..Default::default()
    };

    let cached_axes = std::array::from_fn(|a| {
        let display = axis_labels[a]
            .clone()
            .unwrap_or_else(|| facets.display_name(keys[a]));
        build_cached_axis(keys[a], display, &axes[a])
    });
    let cached_cells = cells
        .iter()
        .map(|(&idx, cell)| {
            (
                idx,
                CachedCell {
                    item_count: cell.size,
                },
            )
        })
        .collect();
    let mut base_result = result.clone();
    base_result.points = Vec::new();
    let cached = CachedDimensionsFrame {
        session: params.session,
        frame_id,
        projection_seq: params.projection_seq,
        keys: keys.map(str::to_owned),
        axes: cached_axes,
        grid,
        cells: cached_cells,
        items: cached_items,
        all_points,
        base_result,
        total_items: total,
    };

    Ok((result, Some(cached)))
}

fn unproject_frame(
    frame: &CachedDimensionsFrame,
    params: &LayoutUnprojectParams,
    cancel: &CancelToken,
) -> Result<LayoutUnprojectResult> {
    let hint_slot = params.hint.as_ref().and_then(|h| h.slot);
    let hint_fraction = params.hint.as_ref().and_then(|h| h.slot_fraction);

    let mut cell_ranks = [0i64; 3];
    let mut fractions = [0.0f32; 3];
    let mut query_server = [0.0f32; 3];

    for axis in 0..3 {
        if frame.axes[axis].kind == UnprojectAxisKind::None {
            cell_ranks[axis] = 0;
            fractions[axis] = 0.0;
            query_server[axis] = if hint_slot.is_some() {
                frame.grid.slot_center(axis, 0)
            } else {
                params.position_cube[axis]
            };
            continue;
        }
        if let Some(slots) = hint_slot {
            let rank = slots[axis];
            let frac = hint_fraction.map_or(0.0, |f| f[axis].clamp(-0.5, 0.5));
            let (lo, hi) = frame.grid.slot_bounds(axis, rank);
            let width = (hi - lo).max(1.0);
            let center = (lo + hi) * 0.5;
            cell_ranks[axis] = rank;
            fractions[axis] = frac;
            query_server[axis] = center + frac * width;
        } else {
            let coord = params.position_cube[axis];
            let rank = frame.grid.rank_at(axis, coord);
            let (lo, hi) = frame.grid.slot_bounds(axis, rank);
            let width = (hi - lo).max(1.0);
            let center = (lo + hi) * 0.5;
            let frac = ((coord - center) / width).clamp(-0.5, 0.5);
            cell_ranks[axis] = rank;
            fractions[axis] = frac;
            query_server[axis] = coord;
        }
    }

    let cell_center_cube =
        std::array::from_fn(|axis| frame.grid.slot_center(axis, cell_ranks[axis]));
    let unprojected_axes: [UnprojectDimensionAxis; 3] = std::array::from_fn(|axis| {
        unproject_axis(&frame.axes[axis], cell_ranks[axis], fractions[axis])
    });

    let all_in_bounds = unprojected_axes.iter().all(|a| a.in_bounds);
    let in_bounds_cell_index: Option<[u32; 3]> = if all_in_bounds {
        let mut idx = [0u32; 3];
        let mut ok = true;
        for axis in 0..3 {
            if frame.axes[axis].kind == UnprojectAxisKind::None {
                idx[axis] = 0;
            } else if let Ok(r) = u32::try_from(cell_ranks[axis]) {
                if (r as usize) < frame.axes[axis].ranks.len() {
                    idx[axis] = r;
                } else {
                    ok = false;
                }
            } else {
                ok = false;
            }
        }
        ok.then_some(idx)
    } else {
        None
    };

    // Rank-shift consistency check: if caller supplied `anchor_group_key` for an
    // in-bounds slot, verify the slot still maps to that exact group key!
    let suggested_group = if let Some(index) = in_bounds_cell_index {
        let raw_labels: [Option<&str>; 3] = std::array::from_fn(|axis| {
            if frame.axes[axis].kind == UnprojectAxisKind::None {
                None
            } else {
                frame.axes[axis]
                    .ranks
                    .get(index[axis] as usize)
                    .and_then(|r| r.label.as_deref())
            }
        });
        let keys_ref = frame.keys.each_ref().map(String::as_str);
        let group_key = serde_json::to_string(&(keys_ref, raw_labels))?;
        if let Some(expected_key) = params
            .hint
            .as_ref()
            .and_then(|h| h.anchor_group_key.as_deref())
        {
            if expected_key != group_key {
                return Err(rpc_failure(
                    RpcError::STALE_COORD_REVISION,
                    "dimensions slot ranks shifted since hint was computed",
                ));
            }
        }
        Some(PointGroup {
            key: group_key,
            index,
            offset: [0.0; 3],
        })
    } else {
        if params
            .hint
            .as_ref()
            .and_then(|h| h.anchor_group_key.as_deref())
            .is_some()
        {
            return Err(rpc_failure(
                RpcError::STALE_COORD_REVISION,
                "dimensions slot shifted out of bounds since hint was computed",
            ));
        }
        None
    };

    let (cell_occupied, cell_item_count) = in_bounds_cell_index
        .and_then(|idx| frame.cells.get(&idx))
        .map_or((false, 0), |cell| (cell.item_count > 0, cell.item_count));

    let coordinate_labels = std::array::from_fn(|axis| {
        if frame.axes[axis].kind == UnprojectAxisKind::None {
            None
        } else {
            unprojected_axes[axis]
                .value
                .clone()
                .or_else(|| Some(missing_label(&frame.keys[axis]).to_owned()))
        }
    });

    // Weighted kNN selection over the full cached cohort.
    let k = params.k.min(MAX_UNPROJECT_K) as usize;
    let neighbors = if k == 0 || frame.items.is_empty() {
        Vec::new()
    } else {
        let mut scored: Vec<(f32, usize, [bool; 3], &CachedItem)> =
            Vec::with_capacity(frame.items.len());
        for (idx, item) in frame.items.iter().enumerate() {
            if idx % 2048 == 0 {
                cancel.check()?;
            }
            let dx = f64::from(item.position_cube[0]) - f64::from(query_server[0]);
            let dy = f64::from(item.position_cube[1]) - f64::from(query_server[1]);
            let dz = f64::from(item.position_cube[2]) - f64::from(query_server[2]);
            let dist_f64 = (dx * dx + dy * dy + dz * dz).sqrt();
            let dist = dist_f64.min(f64::from(f32::MAX)) as f32;
            let matched = std::array::from_fn(|axis| {
                frame.axes[axis].kind == UnprojectAxisKind::None
                    || i64::from(item.ranks[axis]) == cell_ranks[axis]
            });
            let matched_count = matched.iter().filter(|&&m| m).count();
            scored.push((dist, matched_count, matched, item));
        }
        scored.sort_by(|a, b| {
            a.0.total_cmp(&b.0)
                .then_with(|| Reverse(a.1).cmp(&Reverse(b.1)))
                .then_with(|| a.3.item_id.cmp(&b.3.item_id))
        });
        scored.truncate(k);

        let raw_weights: Vec<f64> = scored
            .iter()
            .map(|(dist, _, _, _)| {
                let denom = f64::from(*dist) + f64::from(KNN_WEIGHT_EPS);
                1.0 / (denom * denom)
            })
            .collect();
        let weight_sum: f64 = raw_weights.iter().sum();
        let fallback_weight = 1.0 / scored.len() as f32;

        scored
            .into_iter()
            .zip(raw_weights)
            .map(|((dist, _, matched, item), raw_w)| {
                let weight = if weight_sum > 0.0 && weight_sum.is_finite() {
                    (raw_w / weight_sum) as f32
                } else {
                    fallback_weight
                };
                UnprojectNeighbor {
                    item_id: item.item_id,
                    item_key: String::new(),
                    local_file: None,
                    position_cube: item.position_cube,
                    distance_cube: dist,
                    cosine_similarity: None,
                    weight,
                    matched_axes: Some(matched),
                    embedding: None,
                    facets: BTreeMap::new(),
                }
            })
            .collect()
    };

    Ok(LayoutUnprojectResult {
        frame_id: frame.frame_id.clone(),
        coord_revision: params.coord_revision,
        layout_id: params.layout_id.clone(),
        dimensions: Some(UnprojectDimensionsResult {
            axes: unprojected_axes,
            cell_center_cube,
            cell_ranks,
        }),
        embedding: None,
        neighbors,
        suggested_group,
        coordinate_labels,
        in_bounds: all_in_bounds,
        cell_occupied,
        cell_item_count,
    })
}

fn unproject_axis(axis: &CachedAxis, rank: i64, slot_fraction: f32) -> UnprojectDimensionAxis {
    let rank_count = axis.ranks.len();
    let len = rank_count as i64;
    let t = (f64::from(slot_fraction) + 0.5).clamp(0.0, 1.0);

    let non_missing_label = |idx: i64| -> Option<String> {
        let u = usize::try_from(idx).ok()?;
        let r = axis.ranks.get(u)?;
        (!r.is_missing_slot).then(|| r.label.clone()).flatten()
    };

    let first_non_missing_label = || -> Option<String> {
        axis.ranks
            .iter()
            .find(|r| !r.is_missing_slot)
            .and_then(|r| r.label.clone())
    };
    let last_non_missing_label = || -> Option<String> {
        axis.ranks
            .iter()
            .rev()
            .find(|r| !r.is_missing_slot)
            .and_then(|r| r.label.clone())
    };

    match axis.kind {
        UnprojectAxisKind::None => UnprojectDimensionAxis {
            facet_key: axis.key.clone(),
            axis_label: axis.label.clone(),
            kind: UnprojectAxisKind::None,
            rank: 0,
            rank_count,
            in_bounds: true,
            extrapolated: false,
            is_missing_slot: false,
            value: None,
            tokens: Vec::new(),
            numeric_value: None,
            numeric_clamped: None,
            bin_bounds: None,
            date_value: None,
            slot_fraction: 0.0,
            prev_value: None,
            next_value: None,
        },
        UnprojectAxisKind::Categorical => {
            if rank >= 0 && rank < len {
                let r = &axis.ranks[rank as usize];
                UnprojectDimensionAxis {
                    facet_key: axis.key.clone(),
                    axis_label: axis.label.clone(),
                    kind: UnprojectAxisKind::Categorical,
                    rank,
                    rank_count,
                    in_bounds: true,
                    extrapolated: false,
                    is_missing_slot: r.is_missing_slot,
                    value: (!r.is_missing_slot).then(|| r.label.clone()).flatten(),
                    tokens: if r.is_missing_slot {
                        Vec::new()
                    } else {
                        r.tokens.clone()
                    },
                    numeric_value: None,
                    numeric_clamped: None,
                    bin_bounds: None,
                    date_value: None,
                    slot_fraction,
                    prev_value: non_missing_label(rank - 1),
                    next_value: non_missing_label(rank + 1),
                }
            } else {
                let nearest = if len > 0 {
                    let clamped = rank.clamp(0, len - 1) as usize;
                    Some(&axis.ranks[clamped])
                } else {
                    None
                };
                let value = nearest
                    .filter(|r| !r.is_missing_slot)
                    .and_then(|r| r.label.clone());
                let tokens = nearest
                    .filter(|r| !r.is_missing_slot)
                    .map(|r| r.tokens.clone())
                    .unwrap_or_default();
                let (prev_value, next_value) = if rank < 0 {
                    (None, first_non_missing_label())
                } else {
                    (last_non_missing_label(), None)
                };
                UnprojectDimensionAxis {
                    facet_key: axis.key.clone(),
                    axis_label: axis.label.clone(),
                    kind: UnprojectAxisKind::Categorical,
                    rank,
                    rank_count,
                    in_bounds: false,
                    extrapolated: true,
                    is_missing_slot: false,
                    value,
                    tokens,
                    numeric_value: None,
                    numeric_clamped: None,
                    bin_bounds: None,
                    date_value: None,
                    slot_fraction,
                    prev_value,
                    next_value,
                }
            }
        }
        UnprojectAxisKind::Numeric => {
            if rank >= 0 && rank < len {
                let r = &axis.ranks[rank as usize];
                if r.is_missing_slot {
                    UnprojectDimensionAxis {
                        facet_key: axis.key.clone(),
                        axis_label: axis.label.clone(),
                        kind: UnprojectAxisKind::Numeric,
                        rank,
                        rank_count,
                        in_bounds: true,
                        extrapolated: false,
                        is_missing_slot: true,
                        value: None,
                        tokens: Vec::new(),
                        numeric_value: None,
                        numeric_clamped: None,
                        bin_bounds: None,
                        date_value: None,
                        slot_fraction,
                        prev_value: None,
                        next_value: non_missing_label(rank + 1),
                    }
                } else {
                    let numeric_value = match r.bin_bounds {
                        Some([Some(lo), Some(hi)]) => Some(lo + (hi - lo) * t),
                        _ => None,
                    };
                    UnprojectDimensionAxis {
                        facet_key: axis.key.clone(),
                        axis_label: axis.label.clone(),
                        kind: UnprojectAxisKind::Numeric,
                        rank,
                        rank_count,
                        in_bounds: true,
                        extrapolated: false,
                        is_missing_slot: false,
                        value: r.label.clone(),
                        tokens: Vec::new(),
                        numeric_value,
                        numeric_clamped: numeric_value,
                        bin_bounds: r.bin_bounds,
                        date_value: None,
                        slot_fraction,
                        prev_value: non_missing_label(rank - 1),
                        next_value: non_missing_label(rank + 1),
                    }
                }
            } else {
                let (numeric_value, numeric_clamped) = match axis.numeric {
                    Some(scale) => {
                        let w = if scale.width > 0.0 { scale.width } else { 1.0 };
                        if rank < 0 {
                            let steps = (rank as f64) + t;
                            (
                                Some(scale.min + steps * w).filter(|v| v.is_finite()),
                                Some(scale.min),
                            )
                        } else {
                            // Continuous upper extrapolation: at (rank = len, t = 0) => steps = 0.0 => scale.max!
                            let steps = (rank - len) as f64 + t;
                            (
                                Some(scale.max + steps * w).filter(|v| v.is_finite()),
                                Some(scale.max),
                            )
                        }
                    }
                    None => (None, None),
                };
                let (prev_value, next_value) = if rank < 0 {
                    (None, first_non_missing_label())
                } else {
                    (last_non_missing_label(), None)
                };
                UnprojectDimensionAxis {
                    facet_key: axis.key.clone(),
                    axis_label: axis.label.clone(),
                    kind: UnprojectAxisKind::Numeric,
                    rank,
                    rank_count,
                    in_bounds: false,
                    extrapolated: true,
                    is_missing_slot: false,
                    value: None,
                    tokens: Vec::new(),
                    numeric_value,
                    numeric_clamped,
                    bin_bounds: None,
                    date_value: None,
                    slot_fraction,
                    prev_value,
                    next_value,
                }
            }
        }
        UnprojectAxisKind::TimestampDay => {
            if rank >= 0 && rank < len {
                let r = &axis.ranks[rank as usize];
                let val = (!r.is_missing_slot).then(|| r.label.clone()).flatten();
                UnprojectDimensionAxis {
                    facet_key: axis.key.clone(),
                    axis_label: axis.label.clone(),
                    kind: UnprojectAxisKind::TimestampDay,
                    rank,
                    rank_count,
                    in_bounds: true,
                    extrapolated: false,
                    is_missing_slot: r.is_missing_slot,
                    value: val.clone(),
                    tokens: Vec::new(),
                    numeric_value: None,
                    numeric_clamped: None,
                    bin_bounds: None,
                    date_value: val,
                    slot_fraction,
                    prev_value: non_missing_label(rank - 1),
                    next_value: non_missing_label(rank + 1),
                }
            } else {
                let step = median_day_step(&axis.ranks);
                let extrapolated_date = if rank < 0 {
                    axis.ranks
                        .iter()
                        .enumerate()
                        .find_map(|(i, r)| Some((i as i64, r.day_ordinal?)))
                        .and_then(|(first_rank, first_ord)| {
                            let delta = rank.saturating_sub(first_rank);
                            format_iso_day_ordinal(
                                first_ord.saturating_add(delta.saturating_mul(step)),
                            )
                        })
                } else {
                    axis.ranks
                        .iter()
                        .enumerate()
                        .rev()
                        .find_map(|(i, r)| Some((i as i64, r.day_ordinal?)))
                        .and_then(|(last_rank, last_ord)| {
                            let delta = rank.saturating_sub(last_rank);
                            format_iso_day_ordinal(
                                last_ord.saturating_add(delta.saturating_mul(step)),
                            )
                        })
                };
                let (prev_value, next_value) = if rank < 0 {
                    (None, first_non_missing_label())
                } else {
                    (last_non_missing_label(), None)
                };
                UnprojectDimensionAxis {
                    facet_key: axis.key.clone(),
                    axis_label: axis.label.clone(),
                    kind: UnprojectAxisKind::TimestampDay,
                    rank,
                    rank_count,
                    in_bounds: false,
                    extrapolated: true,
                    is_missing_slot: false,
                    value: extrapolated_date.clone(),
                    tokens: Vec::new(),
                    numeric_value: None,
                    numeric_clamped: None,
                    bin_bounds: None,
                    date_value: extrapolated_date,
                    slot_fraction,
                    prev_value,
                    next_value,
                }
            }
        }
        UnprojectAxisKind::MediaLength => {
            if rank >= 0 && rank < len {
                let r = &axis.ranks[rank as usize];
                if r.is_missing_slot {
                    UnprojectDimensionAxis {
                        facet_key: axis.key.clone(),
                        axis_label: axis.label.clone(),
                        kind: UnprojectAxisKind::MediaLength,
                        rank,
                        rank_count,
                        in_bounds: true,
                        extrapolated: false,
                        is_missing_slot: true,
                        value: None,
                        tokens: Vec::new(),
                        numeric_value: None,
                        numeric_clamped: None,
                        bin_bounds: None,
                        date_value: None,
                        slot_fraction,
                        prev_value: None,
                        next_value: non_missing_label(rank + 1),
                    }
                } else {
                    // Interpolate in seconds inside bounded buckets; leave None for open-ended [7200.0, None].
                    let numeric_value = match r.bin_bounds {
                        Some([Some(lo), Some(hi)]) => Some(lo + (hi - lo) * t),
                        _ => None,
                    };
                    UnprojectDimensionAxis {
                        facet_key: axis.key.clone(),
                        axis_label: axis.label.clone(),
                        kind: UnprojectAxisKind::MediaLength,
                        rank,
                        rank_count,
                        in_bounds: true,
                        extrapolated: false,
                        is_missing_slot: false,
                        value: r.label.clone(),
                        tokens: Vec::new(),
                        numeric_value,
                        numeric_clamped: numeric_value,
                        bin_bounds: r.bin_bounds,
                        date_value: None,
                        slot_fraction,
                        prev_value: non_missing_label(rank - 1),
                        next_value: non_missing_label(rank + 1),
                    }
                }
            } else {
                let (prev_value, next_value) = if rank < 0 {
                    (None, first_non_missing_label())
                } else {
                    (last_non_missing_label(), None)
                };
                UnprojectDimensionAxis {
                    facet_key: axis.key.clone(),
                    axis_label: axis.label.clone(),
                    kind: UnprojectAxisKind::MediaLength,
                    rank,
                    rank_count,
                    in_bounds: false,
                    extrapolated: true,
                    is_missing_slot: false,
                    value: None,
                    tokens: Vec::new(),
                    numeric_value: None,
                    numeric_clamped: None,
                    bin_bounds: None,
                    date_value: None,
                    slot_fraction,
                    prev_value,
                    next_value,
                }
            }
        }
    }
}

fn median_day_step(ranks: &[CachedRank]) -> i64 {
    let ordinals: Vec<i64> = ranks.iter().filter_map(|r| r.day_ordinal).collect();
    let mut diffs: Vec<i64> = ordinals
        .windows(2)
        .filter_map(|w| {
            let d = w[1] - w[0];
            (d > 0).then_some(d)
        })
        .collect();
    if diffs.is_empty() {
        return 1;
    }
    diffs.sort_unstable();
    diffs[diffs.len() / 2].max(1)
}

struct Cell {
    block: Block,
    key: String,
    labels: [Option<String>; 3],
    size: usize,
}

struct Block {
    columns: usize,
    rows: usize,
    extent: [usize; 3],
}

impl Block {
    fn holding(count: usize, packing: Packing) -> Self {
        match packing {
            Packing::Compact => Self::compact(count),
            Packing::Flat => {
                let columns = (count as f64).sqrt().ceil() as usize;
                Self::new(count, columns, count.div_ceil(columns))
            }
        }
    }

    fn new(count: usize, columns: usize, rows: usize) -> Self {
        Self {
            columns,
            rows,
            extent: [
                columns.min(count),
                rows.min(count.div_ceil(columns)),
                count.div_ceil(columns * rows),
            ],
        }
    }

    fn compact(count: usize) -> Self {
        let mut best = Self::new(count, count, 1);
        let mut best_score = best.score(count);
        for columns in axis_candidates(count, (count as f64).cbrt()) {
            let remaining = count.div_ceil(columns);
            for rows in axis_candidates(remaining, (remaining as f64).sqrt()) {
                let layers = remaining.div_ceil(rows);
                for (columns, rows) in [
                    (columns, rows),
                    (columns, layers),
                    (rows, columns),
                    (rows, layers),
                    (layers, columns),
                    (layers, rows),
                ] {
                    let candidate = Self::new(count, columns, rows);
                    let score = candidate.score(count);
                    if score < best_score {
                        best = candidate;
                        best_score = score;
                    }
                }
            }
        }
        best
    }

    fn score(&self, count: usize) -> (f64, usize, usize, usize, usize, usize, usize) {
        let [width, height, depth] = self.extent;
        let largest = width.max(height).max(depth);
        let smallest = width.min(height).min(depth);
        (
            largest as f64 / smallest as f64,
            largest,
            width * height * depth,
            self.columns * self.rows * depth - count,
            depth,
            self.rows,
            self.columns,
        )
    }

    fn offset(&self, slot: usize) -> [f32; 3] {
        let cells_per_layer = self.rows * self.columns;
        let coordinate = [
            slot % self.columns,
            slot % cells_per_layer / self.columns,
            slot / cells_per_layer,
        ];
        std::array::from_fn(|axis| coordinate[axis] as f32 - (self.extent[axis] - 1) as f32 * 0.5)
    }
}

fn axis_candidates(limit: usize, ideal: f64) -> impl Iterator<Item = usize> {
    let scaled = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 3.0]
        .map(|factor| (ideal * factor).round_ties_even() as usize);
    let rounded = ideal.round_ties_even() as usize;
    [1, limit]
        .into_iter()
        .chain(scaled)
        .chain((-4..=4).map(move |delta| rounded.saturating_add_signed(delta)))
        .filter(move |&axis| (1..=limit).contains(&axis))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn compact_packing_prefers_cube_aspect_ratio() {
        assert_eq!(Block::holding(9, Packing::Compact).extent, [3, 2, 2]);
        assert_eq!(Block::holding(9, Packing::Flat).extent, [3, 3, 1]);
        assert_eq!(Block::holding(25, Packing::Compact).extent, [3, 3, 3]);
    }
}
