//! Shared host-plugin protocol: canonical identity, manifests, lockfiles,
//! framed JSON-RPC + binary attachments, content representations, facet
//! columns, and lossless JSON-AST Schema v2 panel composition.

pub mod content;
pub mod framing;
pub mod identity;
pub mod manifest;
pub mod panel_ast;

pub use content::{
    ActionCancelParams, ActionExecuteParams, ActionExecuteResult, ActionListResult,
    ActionStateParams, CatalogOrigin, CatalogRecord, CatalogSnapshot, CatalogSnapshotParams,
    ContentStamp, EnrichBatchItem, EnrichBatchParams, EnrichBatchResult, EnrichItemOutput,
    EnricherItemState, FacetColumn, FacetColumnHeader, FacetSchema, FacetValue, FacetValueKind,
    HttpBody, HttpRequest, HttpResponse, LayoutPointOutput, LayoutProjectParams,
    LayoutProjectResult, LayoutScore, LayoutScores, MediaDownloadParams, MediaFetchParams,
    MediaFetchResult, MediaResolveStreamParams, PluginActivityNotice, PluginConfigureParams,
    PluginHealthResult, PluginHelloParams, PluginHelloResult, Representation, RepresentationAccess,
    RepresentationRole, ScoreAxisPolicy, SourceIngestParams, SourceItem, SourceItemsBatchParams,
    SourceValidateParams, SourceValidateResult, TaskProgressDetail, MAX_CATALOG_SNAPSHOT_ITEMS,
    PROTOCOL_VERSION,
};
pub use framing::{
    read_frame, write_binary_attachment, write_frame, write_json_rpc, BinaryAttachmentHeader,
    CancelParams, Frame, FrameError, FrameKind, MemoryBudget, MemoryReservation, RpcError, RpcId,
    RpcMessage, RpcNotification, RpcRequest, RpcResponse, DEFAULT_PLUGIN_MEMORY_BUDGET,
    MAX_FRAME_BYTES,
};
pub use identity::{
    CanonicalPluginId, IdentityError, ItemKey, PluginAlias, VersionTag, RESERVED_HOST_PREFIX,
    WIDGET_NAMESPACE_SEP,
};
pub use manifest::{
    http_prefix_matches, valid_http_prefix, AcceptSelector, ActionDecl, DependencySpec,
    EnricherDecl, EnricherResource, HttpMethod, HttpRouteDecl, LayoutDecl, LayoutFacetInputs,
    LockedPlugin, ManifestError, PluginManifest, PluginPermissions, PluginUserConfig,
    PluginsConfig, PluginsLockfile, ReleaseAssetDecl, SourceDecl,
};
pub use panel_ast::{
    compose_plugin_sections, namespace_section_json, strip_plugin_controls, ComposedPanelResult,
    PanelAstError, PluginSectionInput,
};
