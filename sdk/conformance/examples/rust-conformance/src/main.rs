use std::process;
use std::thread;
use std::time::{Duration, Instant};

use spatial_sdk::api::ControlValue;
use spatial_sdk::protocol::{
    EnrichBatchParams, EnrichBatchResult, FacetColumn, LayoutPointOutput, LayoutProjectParams,
    LayoutProjectResult,
};
use spatial_sdk::{
    item_result, AttachmentMap, CancelToken, EnrichItemOutputExt, EnricherHandler, LayoutHandler,
    PluginContext, PluginLifecycle, PluginServer, Result,
};

struct Conformance;

impl PluginLifecycle for Conformance {
    fn plugin_version(&self) -> &str {
        env!("CARGO_PKG_VERSION")
    }

    fn capabilities(&self) -> Vec<String> {
        vec!["enricher".into(), "layout".into()]
    }
}

impl EnricherHandler for Conformance {
    fn enrich(
        &self,
        _ctx: &PluginContext,
        cancel: &CancelToken,
        batch: EnrichBatchParams,
    ) -> Result<EnrichBatchResult> {
        if batch.control_values.get("poison") == Some(&ControlValue::Bool(true)) {
            process::exit(42);
        }
        if let Some(ControlValue::Number(ms)) = batch.control_values.get("sleep_ms") {
            let delay = Duration::try_from_secs_f64(ms / 1000.0)?;
            let start = Instant::now();
            loop {
                cancel.check()?;
                let remaining = delay.saturating_sub(start.elapsed());
                if remaining.is_zero() {
                    break;
                }
                thread::sleep(remaining.min(Duration::from_millis(10)));
            }
        }

        let mut results = Vec::with_capacity(batch.items.len());
        for item in &batch.items {
            cancel.check()?;
            if item.item_key.as_str() == "poison:crash" {
                process::exit(42);
            }
            let output = item_result(item);
            results.push(match (item.repr.width, item.repr.height) {
                (Some(width), Some(height)) if height > 0 => {
                    output.with_score("aspect", width as f32 / height as f32)
                }
                _ => output.not_applicable("missing dimensions"),
            });
        }
        Ok(EnrichBatchResult {
            results,
            ..Default::default()
        })
    }
}

impl LayoutHandler for Conformance {
    fn project(
        &self,
        _ctx: &PluginContext,
        _cancel: &CancelToken,
        params: LayoutProjectParams,
        attachments: AttachmentMap,
    ) -> Result<LayoutProjectResult> {
        let mut xs = Vec::new();
        let mut groups = Vec::new();
        for column in &params.facet_columns {
            match column {
                FacetColumn::NumericF32 { key, .. } if key == "std.x" => {
                    xs = attachments.numeric(column)?;
                }
                FacetColumn::Categorical { key, .. }
                | FacetColumn::CategoricalInline { key, .. }
                    if key == "conformance.group" =>
                {
                    groups = attachments.categorical(column)?;
                }
                _ => {}
            }
        }

        let points = params
            .item_ids
            .into_iter()
            .enumerate()
            .map(|(index, item_id)| {
                let x = xs.get(index).copied().flatten().unwrap_or(index as f32);
                let group = groups.get(index).copied().flatten();
                LayoutPointOutput {
                    item_id,
                    position: [x, u8::from(group.is_some()) as f32, 0.0],
                    metric_position: None,
                    coordinate_labels: [Some(format!("{x:.2}")), group.map(str::to_owned), None],
                    group: None,
                    semantic_target_eligible: false,
                    mutable_position: true,
                }
            })
            .collect();
        Ok(LayoutProjectResult {
            frame_id: "conformance-v1".into(),
            axis_labels: [Some("X".into()), Some("Group".into()), None],
            points,
            ..Default::default()
        })
    }
}

fn main() -> Result<()> {
    PluginServer::new(Conformance)
        .with_enricher(Conformance)
        .with_layout(Conformance)
        .run()
}
