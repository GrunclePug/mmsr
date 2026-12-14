//! The bundled layout for geometric shapes and source folders.

mod folders;
mod geometry;
mod panel;

use std::collections::VecDeque;
use std::sync::Mutex;

use anyhow::ensure;
use sha2::{Digest, Sha256};
use spatial_sdk::api::{PanelLayoutHint, StatLine};
use spatial_sdk::protocol::{
    LayoutPointOutput, LayoutProjectParams, LayoutProjectResult, LayoutScore, LayoutScores,
    ScoreAxisPolicy,
};
use spatial_sdk::{
    AttachmentMap, CancelToken, LayoutHandler, PluginContext, PluginLifecycle, Result,
};

use crate::geometry::{Layout, Rng, Shape};
use crate::panel::{Controls, RANDOMIZE};

const MAX_SHUFFLED_CATALOGS: usize = 32;

/// Keeps Randomize repeatable across pages. Later admissions are appended
/// behind the items that were present when it was pressed.
#[derive(Default)]
pub struct Shapes {
    shuffles: Mutex<VecDeque<(Vec<u64>, u64)>>,
}

impl PluginLifecycle for Shapes {
    fn plugin_version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn capabilities(&self) -> Vec<String> {
        vec!["layout".into()]
    }
}

impl LayoutHandler for Shapes {
    fn project(
        &self,
        _ctx: &PluginContext,
        cancel: &CancelToken,
        params: LayoutProjectParams,
        attachments: AttachmentMap,
    ) -> Result<LayoutProjectResult> {
        self.project_layout(&params, &attachments, cancel)
    }
}

impl Shapes {
    pub fn project_layout(
        &self,
        params: &LayoutProjectParams,
        attachments: &AttachmentMap,
        cancel: &CancelToken,
    ) -> Result<LayoutProjectResult> {
        ensure!(params.layout_id == "shapes", "unknown Shapes layout");
        cancel.check()?;
        let total = params.item_ids.len();
        let columns = &params.facet_columns;
        let paths = folders::facet(columns, attachments, "std.path", total)?;
        let from_urls = folders::facet(columns, attachments, "std.source_url", total)?
            .iter()
            .flatten()
            .count();
        let is_url = |id: &str| matches!(id, "builtin:url-catalog" | "url-catalog");
        let url_warnings = params
            .source_warnings
            .iter()
            .filter(|(id, _)| is_url(id))
            .map(|(_, count)| count)
            .sum::<usize>();
        let has_url_source = params.source_warnings.keys().any(|id| is_url(id));
        let (controls, error) = Controls::read(&params.control_values, has_url_source);
        if let Some(activated) = params.activated.as_deref() {
            let error = error.or_else(|| {
                (!matches!(
                    activated,
                    "shape" | "fill" | "radius" | "jitter" | "debug_scores" | "seed" | RANDOMIZE
                ))
                .then(|| format!("Unknown Shapes control '{activated}'."))
            });
            if error.is_some() {
                return Ok(LayoutProjectResult {
                    error,
                    ..Default::default()
                });
            }
        }

        let hierarchical = controls.shape == Shape::Folders;
        let levels = if hierarchical {
            folders::hierarchy(columns, attachments, &paths)?
        } else {
            Vec::new()
        };
        let videos = folders::facet(columns, attachments, "std.media_type", total)?
            .into_iter()
            .filter(|kind| kind.as_deref() == Some("video"))
            .count();
        let (shuffled_count, shuffle_round) = self.shuffle(
            &params.item_ids,
            total != 0 && params.activated.as_deref() == Some(RANDOMIZE),
        );
        let seed = controls.seed_value();
        let mut order: Vec<_> = (0..total).collect();
        if shuffled_count > 0 {
            Rng::new(seed ^ shuffle_round.wrapping_mul(0x9E37_79B9))
                .shuffle(&mut order[..shuffled_count]);
        }

        let points = if hierarchical {
            folders::project(
                &params.item_ids,
                &levels,
                &order,
                params.offset,
                params.limit,
            )
        } else {
            let layout = Layout {
                shape: controls.shape,
                fill: controls.fill,
                radius: controls.radius as f32,
                jitter: controls.jitter,
                seed,
            };
            order
                .iter()
                .zip(layout.positions(total))
                .skip(params.offset)
                .take(params.limit)
                .map(|(&row, position)| LayoutPointOutput {
                    item_id: params.item_ids[row],
                    position,
                    metric_position: None,
                    coordinate_labels: position.map(|axis| Some(format!("{axis:.1}"))),
                    group: None,
                    semantic_target_eligible: false,
                    mutable_position: false,
                })
                .collect()
        };
        cancel.check()?;

        let mut hash = Sha256::new();
        hash.update(controls.shape.id());
        hash.update(shuffle_round.to_le_bytes());
        if shuffle_round != 0 || (!hierarchical && controls.jitter) {
            hash.update(seed.to_le_bytes());
        }
        if !hierarchical {
            hash.update((controls.radius as f32).to_le_bytes());
            hash.update([u8::from(controls.jitter)]);
            if controls.shape.has_fill() {
                hash.update(controls.fill.id());
            }
        }

        let description = controls.description();
        let shown = points.len();
        let stats = [
            ("shape", description.clone()),
            ("shown", format!("{shown} / {total}")),
            ("videos", videos.to_string()),
            ("radius", format!("{:.1}", controls.radius)),
            ("shuffles", shuffle_round.to_string()),
            ("from URLs", from_urls.to_string()),
            ("URL warnings", url_warnings.to_string()),
        ]
        .map(|(label, value)| StatLine {
            label: label.into(),
            value,
        })
        .into();

        Ok(LayoutProjectResult {
            frame_id: format!("shapes:{}", hex::encode(hash.finalize())),
            axis_labels: controls.shape.axis_labels(),
            points,
            scores: controls.debug_scores.then(|| LayoutScores {
                label: "Debug scores".into(),
                values: params
                    .item_ids
                    .iter()
                    .copied()
                    .filter(|id| id % 3 != 0)
                    .map(|id| {
                        (
                            id,
                            LayoutScore {
                                score: ((id % 101) * 37 % 101) as f32 / 100.0,
                                detail: None,
                            },
                        )
                    })
                    .collect(),
                places: false,
                filters: false,
            }),
            score_axis: if hierarchical {
                ScoreAxisPolicy::Unsupported
            } else {
                ScoreAxisPolicy::ZOverride
            },
            summary: format!("{description}  {shown} pts"),
            stats,
            layout_hint: PanelLayoutHint::Compact,
            sections: vec![serde_json::to_value(controls.section(total))?],
            clear_drafts: params.activated.is_some(),
            ..Default::default()
        })
    }

    fn shuffle(&self, catalog: &[u64], activate: bool) -> (usize, u64) {
        let mut shuffles = self.shuffles.lock().unwrap();
        let entry = shuffles
            .iter()
            .enumerate()
            .filter(|(_, (items, _))| catalog.starts_with(items))
            .max_by_key(|(_, (items, _))| items.len())
            .map(|(index, _)| index);
        if !activate {
            return entry.map_or((0, 0), |index| {
                let (items, round) = &shuffles[index];
                (items.len(), *round)
            });
        }
        let round = entry
            .and_then(|index| shuffles.remove(index))
            .map_or(1, |(_, round)| round + 1);
        if shuffles.len() == MAX_SHUFFLED_CATALOGS {
            shuffles.pop_front();
        }
        shuffles.push_back((catalog.to_vec(), round));
        (catalog.len(), round)
    }
}
