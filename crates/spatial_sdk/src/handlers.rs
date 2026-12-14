use spatial_api::{ControlPanel, SourceSchema};

use crate::protocol::content::{methods, MediaDownloadResult, MediaResolveStreamResult};
use crate::protocol::*;
use crate::{rpc_failure, AttachmentMap, CancelToken, PluginContext, Result};

pub trait PluginLifecycle: Send + Sync + 'static {
    fn plugin_version(&self) -> &str;

    fn capabilities(&self) -> Vec<String> {
        Vec::new()
    }

    fn cache_version(&self) -> Option<&str> {
        None
    }

    fn configure(&self, _ctx: &PluginContext, _params: PluginConfigureParams) -> Result<()> {
        Ok(())
    }

    fn health(&self, _ctx: &PluginContext) -> Result<PluginHealthResult> {
        Ok(PluginHealthResult {
            ok: true,
            message: None,
        })
    }

    fn shutdown(&self, _ctx: &PluginContext) -> Result<()> {
        Ok(())
    }

    fn on_yield_ack(&self, _seq: u64) {}

    fn on_resource_pause(
        &self,
        _ctx: &PluginContext,
        _params: ResourcePauseParams,
    ) -> Result<ResourcePauseResult> {
        unsupported(methods::PLUGIN_RESOURCE_PAUSE)
    }

    fn on_resource_reclaim(
        &self,
        _ctx: &PluginContext,
        _params: ResourceReclaimParams,
    ) -> Result<ResourceReclaimResult> {
        unsupported(methods::PLUGIN_RESOURCE_RECLAIM)
    }

    fn on_resource_resume(&self, _ctx: &PluginContext, _params: ResourceResumeParams) {}

    fn config_panel(
        &self,
        _ctx: &PluginContext,
        _params: PluginConfigPanelParams,
    ) -> Result<Option<ControlPanel>> {
        Ok(None)
    }

    fn on_channel_event(&self, _ctx: &PluginContext, _params: ChannelEventParams) {}
}

pub trait HttpHandler: Send + Sync + 'static {
    fn handle(&self, ctx: &PluginContext, request: HttpRequest) -> Result<HttpResponse>;
}

pub trait SemanticTargetHandler: Send + Sync + 'static {
    fn target_open(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: TargetOpenParams,
    ) -> Result<TargetSessionInfo>;
    fn target_update_axes(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: TargetUpdateAxes,
    ) -> Result<TargetSessionInfo>;
    fn target_fit(
        &self,
        _ctx: &PluginContext,
        _cancel: &CancelToken,
        _params: TargetFit,
    ) -> Result<TargetSessionInfo> {
        unsupported(methods::TARGET_FIT)
    }
    fn target_set(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: TargetSet,
    ) -> Result<TargetStateSummary>;
    fn target_score(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: TargetScore,
    ) -> Result<Vec<CandidateScore>>;
    fn target_close(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: TargetClose,
    ) -> Result<()>;
}

pub trait CrawlerHandler: Send + Sync + 'static {
    fn schema(&self, ctx: &PluginContext, cancel: &CancelToken) -> Result<SourceSchema>;
    fn validate(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: CrawlerValidateParams,
    ) -> Result<CrawlerValidateResult>;
    fn enumerate(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: CrawlerEnumerateParams,
    ) -> Result<CrawlerEnumerateResult>;
    /// Write to the existing directory under DISCOVERY_TRANSFER named by
    /// params.transfer_id. Return only the file name. Never recreate a
    /// missing directory, as the host removes it when the call ends.
    fn fetch(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: CrawlerFetchParams,
    ) -> Result<CrawlerFetchResult>;
}

pub trait SourceHandler: Send + Sync + 'static {
    fn schema(&self, _ctx: &PluginContext) -> Result<SourceSchema> {
        unsupported("source.schema")
    }

    fn validate(
        &self,
        _ctx: &PluginContext,
        params: SourceValidateParams,
    ) -> Result<SourceValidateResult> {
        Ok(SourceValidateResult {
            valid: true,
            normalized: Some(params.config),
            error: None,
        })
    }

    fn ingest(
        &self,
        _ctx: &PluginContext,
        _cancel: &CancelToken,
        _params: SourceIngestParams,
    ) -> Result<()> {
        unsupported("source.ingest")
    }

    fn release_ingest(&self, _ingest_id: u64) {}

    fn resolve_stream(
        &self,
        _ctx: &PluginContext,
        _cancel: &CancelToken,
        _params: MediaResolveStreamParams,
    ) -> Result<MediaResolveStreamResult> {
        unsupported("media.resolve_stream")
    }

    fn download(
        &self,
        _ctx: &PluginContext,
        _cancel: &CancelToken,
        _params: MediaDownloadParams,
    ) -> Result<MediaDownloadResult> {
        unsupported("media.download")
    }

    fn fetch(
        &self,
        _ctx: &PluginContext,
        _cancel: &CancelToken,
        _params: MediaFetchParams,
    ) -> Result<MediaFetchResult> {
        unsupported("media.fetch")
    }
}

pub trait EnricherHandler: Send + Sync + 'static {
    fn enrich(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: EnrichBatchParams,
    ) -> Result<EnrichBatchResult>;
}

pub trait LayoutHandler: Send + Sync + 'static {
    fn project(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: LayoutProjectParams,
        attachments: AttachmentMap,
    ) -> Result<LayoutProjectResult>;

    fn unproject(
        &self,
        _ctx: &PluginContext,
        _cancel: &CancelToken,
        _params: LayoutUnprojectParams,
    ) -> Result<LayoutUnprojectResult> {
        Err(rpc_failure(
            RpcError::UNPROJECT_UNSUPPORTED,
            "layout.unproject is not supported by this layout",
        ))
    }
}

pub trait ReactiveHandler: Send + Sync + 'static {
    fn session_open(
        &self,
        _ctx: &PluginContext,
        _params: ReactiveSessionOpenParams,
    ) -> Result<ReactivePanelState> {
        Ok(ReactivePanelState::default())
    }

    fn controls(
        &self,
        _ctx: &PluginContext,
        _params: ReactiveControlsParams,
    ) -> Result<ReactivePanelState> {
        Ok(ReactivePanelState::default())
    }

    fn viewport_event(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        params: ViewportEventParams,
    ) -> Result<ViewportEventAck>;

    fn task_control(
        &self,
        _ctx: &PluginContext,
        _params: ReactiveTaskControlParams,
    ) -> Result<ReactiveTaskControlResult> {
        Ok(ReactiveTaskControlResult {
            ok: false,
            message: Some("reactive.task_control is not implemented".to_owned()),
        })
    }

    fn session_close(&self, _ctx: &PluginContext, _params: ReactiveSessionCloseParams) {}
}

pub trait ActionHandler: Send + Sync + 'static {
    fn list(&self, _ctx: &PluginContext) -> Result<ActionListResult> {
        unsupported("action.list")
    }

    fn state(&self, _ctx: &PluginContext, _params: ActionStateParams) -> Result<ActionListResult> {
        Ok(ActionListResult::default())
    }

    fn execute(
        &self,
        _ctx: &PluginContext,
        _cancel: &CancelToken,
        _params: ActionExecuteParams,
    ) -> Result<ActionExecuteResult> {
        unsupported("action.execute")
    }

    fn cancel(&self, _ctx: &PluginContext, _params: ActionCancelParams) -> Result<()> {
        Ok(())
    }
}

pub fn unsupported<T>(method: &str) -> Result<T> {
    Err(rpc_failure(
        RpcError::METHOD_NOT_FOUND,
        format!("unsupported method {method}"),
    ))
}

/// Build an output for an item. The server fills in the enclosing batch's request ID.
pub fn item_result(item: &EnrichBatchItem) -> EnrichItemOutput {
    EnrichItemOutput {
        item_id: item.item_id,
        request_id: 0,
        gen: item.gen.clone(),
        attributes: Default::default(),
        scores: Default::default(),
        representations: Vec::new(),
        state: None,
        background_pending: false,
    }
}

pub trait EnrichItemOutputExt {
    fn with_attribute(self, name: impl Into<String>, value: FacetValue) -> Self;
    fn with_score(self, name: impl Into<String>, score: f32) -> Self;
    fn with_representation(self, representation: Representation) -> Self;
    fn with_state(self, state: EnricherItemState) -> Self;
    fn not_applicable(self, reason: impl Into<String>) -> Self;
    fn failed(self, reason: impl Into<String>) -> Self;
}

impl EnrichItemOutputExt for EnrichItemOutput {
    fn with_attribute(mut self, name: impl Into<String>, value: FacetValue) -> Self {
        self.attributes.insert(name.into(), value);
        self
    }

    fn with_score(mut self, name: impl Into<String>, score: f32) -> Self {
        self.scores.insert(name.into(), score);
        self
    }

    fn with_representation(mut self, representation: Representation) -> Self {
        self.representations.push(representation);
        self
    }

    fn with_state(mut self, state: EnricherItemState) -> Self {
        self.state = Some(state);
        self
    }

    fn not_applicable(self, reason: impl Into<String>) -> Self {
        self.with_state(EnricherItemState::NotApplicable {
            reason: reason.into(),
        })
    }

    fn failed(self, reason: impl Into<String>) -> Self {
        self.with_state(EnricherItemState::Failed {
            reason: reason.into(),
        })
    }
}
