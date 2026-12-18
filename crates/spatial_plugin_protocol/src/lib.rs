//! Shared host-plugin protocol: canonical identity, manifests, lockfiles,
//! framed JSON-RPC + binary attachments, content representations, facet
//! columns, resource scheduling leases, reactive unprojection, and lossless
//! JSON-AST Schema v2 panel composition.

pub use content::PLUGIN_CAPABILITY_SEMANTIC_TARGET as CAPABILITY_SEMANTIC_TARGET;
pub use spatial_api::{
    CandidateScore, DirectionStatus, DisplayCoord, FitProgress, SamplerOption, SamplerState,
    ScoreCandidateInput, TargetAxes, TargetClose, TargetDirectionSpec, TargetDisplay, TargetFit,
    TargetNeighbor, TargetOpen, TargetOpenParams, TargetRecipe, TargetRunRef, TargetScore,
    TargetSessionInfo, TargetSet, TargetStateSummary, TargetUpdateAxes,
};
pub mod content;
pub mod framing;
pub mod identity;
pub mod manifest;
pub mod panel_ast;
pub mod reactive;
pub mod resources;
pub mod viewer_imports;

pub use content::{
    ActionCancelParams, ActionExecuteParams, ActionExecuteResult, ActionListResult,
    ActionStateParams, CatalogOrigin, CatalogRecord, CatalogSnapshot, CatalogSnapshotParams,
    ContentStamp, CrawlBudget, CrawlCandidate, CrawlUsage, CrawlerEnumerateParams,
    CrawlerEnumerateResult, CrawlerFetchParams, CrawlerFetchResult, CrawlerValidateParams,
    CrawlerValidateResult, EnrichBatchItem, EnrichBatchParams, EnrichBatchResult, EnrichItemOutput,
    EnricherItemState, FacetColumn, FacetColumnHeader, FacetSchema, FacetValue, FacetValueKind,
    FetchVariant, HttpBody, HttpRequest, HttpResponse, LayoutPointOutput, LayoutProjectParams,
    LayoutProjectResult, LayoutScore, LayoutScores, MediaDownloadParams, MediaFetchParams,
    MediaFetchResult, MediaResolveStreamParams, PluginActivityNotice, PluginConfigureParams,
    PluginHealthResult, PluginHelloParams, PluginHelloResult, Representation, RepresentationAccess,
    RepresentationRole, ScoreAxisPolicy, SourceIngestParams, SourceItem, SourceItemsBatchParams,
    SourceValidateParams, SourceValidateResult, TaskProgressDetail, TemporaryArtifact,
    MAX_CATALOG_SNAPSHOT_ITEMS, PLUGIN_CAPABILITY_ACTION, PLUGIN_CAPABILITY_CHANNELS,
    PLUGIN_CAPABILITY_CONFIG_PANEL, PLUGIN_CAPABILITY_ENRICHER, PLUGIN_CAPABILITY_HTTP,
    PLUGIN_CAPABILITY_IMAGE_CRAWLER, PLUGIN_CAPABILITY_LAYOUT, PLUGIN_CAPABILITY_LAYOUT_UNPROJECT,
    PLUGIN_CAPABILITY_REACTIVE, PLUGIN_CAPABILITY_RESOURCE_PAUSE,
    PLUGIN_CAPABILITY_RESOURCE_RECLAIM, PLUGIN_CAPABILITY_SEMANTIC_TARGET,
    PLUGIN_CAPABILITY_SOURCE, PROTOCOL_VERSION,
};
pub use framing::{
    read_frame, write_binary_attachment, write_frame, write_json_rpc, BinaryAttachmentHeader,
    CancelParams, Frame, FrameError, FrameKind, MemoryBudget, MemoryReservation, RpcError, RpcId,
    RpcMessage, RpcNotification, RpcRequest, RpcResponse, DEFAULT_PLUGIN_MEMORY_BUDGET,
    FRAME_HEADER_BYTES, MAX_FRAME_BYTES,
};
pub use identity::{
    CanonicalPluginId, IdentityError, ItemKey, PluginAlias, VersionTag, RESERVED_HOST_PREFIX,
    WIDGET_NAMESPACE_SEP,
};
pub use manifest::{
    http_prefix_matches, valid_channel_name, valid_http_prefix, AcceptSelector, ActionDecl,
    DependencySpec, EnricherDecl, EnricherResource, HttpMethod, HttpRouteDecl, LayoutDecl,
    LayoutFacetInputs, LockedPlugin, ManifestError, PluginManifest, PluginPermissions,
    PluginUserConfig, PluginsConfig, PluginsLockfile, ReactiveDecl, ReleaseAssetDecl, SourceDecl,
    ViewerModuleDecl, ViewerModuleLimitsDecl, ViewerSurfaceKind, MAX_SUBSCRIBE_CHANNELS,
    MAX_VIEWER_MODULES_PER_PLUGIN, SUPPORTED_VIEWER_WIT_WORLD,
};
pub use panel_ast::{
    compose_plugin_sections, namespace_section_json, strip_plugin_controls, ComposedPanelResult,
    PanelAstError, PluginSectionInput,
};
pub use reactive::{
    ChannelEventParams, ChannelPublishParams, ChannelPublishResult, EnsureLocalSourceParams,
    EnsureLocalSourceResult, HostUnprojectParams, LayoutUnprojectParams, LayoutUnprojectResult,
    NeighborMetric, NullspacePrior, PluginConfigPanelParams, ReactiveControlsParams,
    ReactivePanelState, ReactivePanelUpdateParams, ReactivePointUpsert, ReactiveSessionCloseParams,
    ReactiveSessionOpenParams, ReactiveTaskControlParams, ReactiveTaskControlResult,
    SessionPointsRemoveParams, SessionPointsRemoveResult, SessionPointsUpsertParams,
    SessionPointsUpsertResult, UnprojectAxisKind, UnprojectAxisPole, UnprojectDimensionAxis,
    UnprojectDimensionsResult, UnprojectEmbeddingResult, UnprojectHint, UnprojectNeighbor,
    UpsertedPointReceipt, ViewportEventAck, ViewportEventKind, ViewportEventParams,
    DEFAULT_DEDUP_RADIUS_MILLICUBES, DEFAULT_DWELL_MS, DEFAULT_LOOK_AHEAD_MILLICUBES,
    DEFAULT_UNPROJECT_K, MAX_DEDUP_RADIUS_MILLICUBES, MAX_DWELL_MS, MAX_LOOK_AHEAD_MILLICUBES,
    MAX_UNPROJECT_K, MIN_DEDUP_RADIUS_MILLICUBES, MIN_DWELL_MS,
};
pub use resources::{
    ActiveLeaseSummary, GpuVramSource, LeaseState, ResolvedResourceProfile, ResourceAcquireParams,
    ResourceAcquireResult, ResourceAcquireStatus, ResourceBudgetSnapshot, ResourceDemand,
    ResourceDevice, ResourcePauseParams, ResourcePauseResult, ResourcePriority, ResourceProfile,
    ResourceQueryParams, ResourceQueryResult, ResourceReclaimParams, ResourceReclaimResult,
    ResourceReleaseParams, ResourceReleaseResult, ResourceRenewParams, ResourceRenewResult,
    ResourceResumeParams, ResourceUpdateParams, ResourceUpdateResult, RetainedCacheSummary,
    ViewerYieldPolicy, DEFAULT_RESOURCE_PAUSE_DEADLINE_MS, DEFAULT_RESOURCE_TTL_MS,
    DEFAULT_RESOURCE_UPDATE_WAIT_TIMEOUT_MS, DEFAULT_RESOURCE_WAIT_TIMEOUT_MS, MAX_GPU_INDEX,
    MAX_RESOURCE_TTL_MS, MAX_RESOURCE_WAIT_TIMEOUT_MS, MIN_RESOURCE_TTL_MS,
};
