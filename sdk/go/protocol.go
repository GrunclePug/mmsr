package spatialplugin

import (
	"encoding/json"
	"fmt"
)

// ProtocolVersion matches spatial_plugin_protocol::PROTOCOL_VERSION.
const ProtocolVersion uint32 = 1

// Standard host<->plugin JSON-RPC 2.0 method names.
const (
	MethodPluginAuth            = "plugin.auth"
	MethodPluginHello           = "plugin.hello"
	MethodPluginConfigure       = "plugin.configure"
	MethodPluginHealth          = "plugin.health"
	MethodPluginShutdown        = "plugin.shutdown"
	MethodPluginHeartbeat       = "plugin.heartbeat"
	MethodPluginActivity        = "plugin.activity"
	MethodPluginLog             = "plugin.log"
	MethodPluginConfigPanel     = "plugin.config_panel"
	MethodPluginResourcePause   = "plugin.resource_pause"
	MethodPluginResourceResume  = "plugin.resource_resume"
	MethodPluginResourceReclaim = "plugin.resource_reclaim"
	MethodPluginChannelEvent    = "plugin.channel_event"

	MethodSourceSchema   = "source.schema"
	MethodSourceValidate = "source.validate"
	MethodSourceIngest   = "source.ingest"
	MethodSourceItems    = "source.items"
	MethodSourceCredit   = "source.credit"

	MethodMediaResolveStream = "media.resolve_stream"
	MethodMediaDownload      = "media.download"
	MethodMediaFetch         = "media.fetch"

	MethodEnrichBatch     = "enrich.batch"
	MethodLayoutProject   = "layout.project"
	MethodLayoutUnproject = "layout.unproject"

	MethodReactiveSessionOpen   = "reactive.session_open"
	MethodReactiveControls      = "reactive.controls"
	MethodReactiveViewportEvent = "reactive.viewport_event"
	MethodReactiveTaskControl   = "reactive.task_control"
	MethodReactiveSessionClose  = "reactive.session_close"

	MethodActionList    = "action.list"
	MethodActionState   = "action.state"
	MethodActionExecute = "action.execute"
	MethodActionCancel  = "action.cancel"

	MethodHostReadItem            = "host.read_item"
	MethodHostYieldAck            = "host.yield_ack"
	MethodHostResourceAcquire     = "host.resource_acquire"
	MethodHostResourceUpdate      = "host.resource_update"
	MethodHostResourceRenew       = "host.resource_renew"
	MethodHostResourceRelease     = "host.resource_release"
	MethodHostResourceQuery       = "host.resource_query"
	MethodHostUnproject           = "host.unproject"
	MethodHostReactivePanelUpdate = "host.reactive_panel_update"
	MethodHostSessionPointsUpsert = "host.session_points_upsert"
	MethodHostSessionPointsRemove = "host.session_points_remove"
	MethodHostEnsureLocalSource   = "host.ensure_local_source"
	MethodHostChannelPublish      = "host.channel_publish"

	MethodCancelRequest = "$/cancelRequest"
)

// AcceptSelector declares which representations an enricher consumes.
type AcceptSelector struct {
	Role       string   `json:"role"`
	Mime       []string `json:"mime"`
	Access     []string `json:"access"`
	Fetch      bool     `json:"fetch"`
	Extensions []string `json:"extensions"`
}

// ContentStamp is a tagged content fingerprint matching ContentStamp in Rust.
type ContentStamp struct {
	Kind    string `json:"kind"`
	Dev     uint64 `json:"dev,omitempty"`
	Ino     uint64 `json:"ino,omitempty"`
	Size    uint64 `json:"size,omitempty"`
	MtimeNS int64  `json:"mtime_ns,omitempty"`
	Version string `json:"version,omitempty"`
	SHA256  string `json:"sha256,omitempty"`
}

// MarshalJSON writes exact fields for each ContentStamp variant (even zero values).
func (c ContentStamp) MarshalJSON() ([]byte, error) {
	switch c.Kind {
	case "file":
		return json.Marshal(struct {
			Kind    string `json:"kind"`
			Dev     uint64 `json:"dev"`
			Ino     uint64 `json:"ino"`
			Size    uint64 `json:"size"`
			MtimeNS int64  `json:"mtime_ns"`
		}{"file", c.Dev, c.Ino, c.Size, c.MtimeNS})
	case "stream":
		return json.Marshal(struct {
			Kind    string `json:"kind"`
			Version string `json:"version"`
		}{"stream", c.Version})
	case "digest":
		return json.Marshal(struct {
			Kind   string `json:"kind"`
			SHA256 string `json:"sha256"`
		}{"digest", c.SHA256})
	default:
		return nil, fmt.Errorf("unknown ContentStamp kind %q", c.Kind)
	}
}

// RepresentationAccess is a tagged enum matching RepresentationAccess in Rust.
type RepresentationAccess struct {
	Kind   string `json:"kind"`
	Path   string `json:"path,omitempty"`
	Handle string `json:"handle,omitempty"`
	Text   string `json:"text,omitempty"`
}

// FilePathAccess constructs a file_path RepresentationAccess.
func FilePathAccess(path string) RepresentationAccess {
	return RepresentationAccess{Kind: "file_path", Path: path}
}

// PluginStreamAccess constructs a plugin_stream RepresentationAccess.
func PluginStreamAccess(handle string) RepresentationAccess {
	return RepresentationAccess{Kind: "plugin_stream", Handle: handle}
}

// InlineTextAccess constructs an inline_text RepresentationAccess.
func InlineTextAccess(text string) RepresentationAccess {
	return RepresentationAccess{Kind: "inline_text", Text: text}
}

// MarshalJSON writes exact tagged fields for each RepresentationAccess variant.
func (a RepresentationAccess) MarshalJSON() ([]byte, error) {
	switch a.Kind {
	case "file_path":
		return json.Marshal(struct {
			Kind string `json:"kind"`
			Path string `json:"path"`
		}{"file_path", a.Path})
	case "plugin_stream":
		return json.Marshal(struct {
			Kind   string `json:"kind"`
			Handle string `json:"handle"`
		}{"plugin_stream", a.Handle})
	case "inline_text":
		return json.Marshal(struct {
			Kind string `json:"kind"`
			Text string `json:"text"`
		}{"inline_text", a.Text})
	default:
		return nil, fmt.Errorf("unknown RepresentationAccess kind %q", a.Kind)
	}
}

// Representation describes one media representation attached to an item.
type Representation struct {
	Role            string               `json:"role"`
	Mime            string               `json:"mime"`
	Access          RepresentationAccess `json:"access"`
	Stamp           *ContentStamp        `json:"stamp,omitempty"`
	Width           *uint32              `json:"width,omitempty"`
	Height          *uint32              `json:"height,omitempty"`
	DurationSeconds *float32             `json:"duration_seconds,omitempty"`
}

// FilePath returns the path when Access is file_path.
func (r Representation) FilePath() (string, bool) {
	if r.Access.Kind == "file_path" {
		return r.Access.Path, true
	}
	return "", false
}

// StreamHandle returns the stream handle when Access is plugin_stream.
func (r Representation) StreamHandle() (string, bool) {
	if r.Access.Kind == "plugin_stream" {
		return r.Access.Handle, true
	}
	return "", false
}

// InlineText returns inline text when Access is inline_text.
func (r Representation) InlineText() (string, bool) {
	if r.Access.Kind == "inline_text" {
		return r.Access.Text, true
	}
	return "", false
}

// FacetSchema describes a facet column emitted by an enricher.
type FacetSchema struct {
	Key         string `json:"key"`
	DisplayName string `json:"display_name"`
	Kind        string `json:"kind"`
}

// FacetColumn matches FacetColumn in spatial_plugin_protocol::content.
type FacetColumn struct {
	Encoding          string   `json:"encoding"`
	Key               string   `json:"key"`
	DisplayName       string   `json:"display_name"`
	AttachmentID      uint32   `json:"attachment_id,omitempty"`
	Dict              []string `json:"dict,omitempty"`
	CodesAttachmentID uint32   `json:"codes_attachment_id,omitempty"`
	Codes             []uint32 `json:"codes,omitempty"`
	NullCode          uint32   `json:"null_code,omitempty"`
	Len               int      `json:"len,omitempty"`
	IsList            bool     `json:"is_list,omitempty"`
}

// MarshalJSON encodes exact tagged fields for each FacetColumn encoding.
func (c FacetColumn) MarshalJSON() ([]byte, error) {
	switch c.Encoding {
	case "numeric_f32", "numeric_f64":
		return json.Marshal(struct {
			Encoding     string `json:"encoding"`
			Key          string `json:"key"`
			DisplayName  string `json:"display_name"`
			AttachmentID uint32 `json:"attachment_id"`
			Len          int    `json:"len"`
		}{c.Encoding, c.Key, c.DisplayName, c.AttachmentID, c.Len})
	case "categorical":
		dict := c.Dict
		if dict == nil {
			dict = []string{}
		}
		return json.Marshal(struct {
			Encoding          string   `json:"encoding"`
			Key               string   `json:"key"`
			DisplayName       string   `json:"display_name"`
			Dict              []string `json:"dict"`
			CodesAttachmentID uint32   `json:"codes_attachment_id"`
			NullCode          uint32   `json:"null_code"`
			Len               int      `json:"len"`
			IsList            bool     `json:"is_list,omitempty"`
		}{c.Encoding, c.Key, c.DisplayName, dict, c.CodesAttachmentID, c.NullCode, c.Len, c.IsList})
	case "categorical_inline":
		dict := c.Dict
		if dict == nil {
			dict = []string{}
		}
		codes := c.Codes
		if codes == nil {
			codes = []uint32{}
		}
		return json.Marshal(struct {
			Encoding    string   `json:"encoding"`
			Key         string   `json:"key"`
			DisplayName string   `json:"display_name"`
			Dict        []string `json:"dict"`
			Codes       []uint32 `json:"codes"`
			NullCode    uint32   `json:"null_code"`
			IsList      bool     `json:"is_list,omitempty"`
		}{c.Encoding, c.Key, c.DisplayName, dict, codes, c.NullCode, c.IsList})
	default:
		return nil, fmt.Errorf("unknown FacetColumn encoding %q", c.Encoding)
	}
}

// DecodeNumeric decodes a numeric_f32 column using the message's binary attachments.
func (c FacetColumn) DecodeNumeric(att *MessageAttachments) ([]float32, error) {
	if c.Encoding != "numeric_f32" {
		return nil, fmt.Errorf("column %q has encoding %q, expected numeric_f32", c.Key, c.Encoding)
	}
	return att.DecodeF32(c.AttachmentID, c.Len)
}

// DecodeNumericF64 decodes a numeric_f64 column using the message's binary attachments.
func (c FacetColumn) DecodeNumericF64(att *MessageAttachments) ([]float64, error) {
	if c.Encoding != "numeric_f64" {
		return nil, fmt.Errorf("column %q has encoding %q, expected numeric_f64", c.Key, c.Encoding)
	}
	return att.DecodeF64(c.AttachmentID, c.Len)
}

// DecodeCategorical decodes a categorical or categorical_inline column into string pointers
// (nil represents NullCode).
func (c FacetColumn) DecodeCategorical(att *MessageAttachments) ([]*string, error) {
	var codes []uint32
	switch c.Encoding {
	case "categorical_inline":
		codes = c.Codes
	case "categorical":
		var err error
		codes, err = att.DecodeU32(c.CodesAttachmentID, c.Len)
		if err != nil {
			return nil, err
		}
	default:
		return nil, fmt.Errorf("column %q has encoding %q, expected categorical", c.Key, c.Encoding)
	}
	out := make([]*string, len(codes))
	for i, code := range codes {
		if code == c.NullCode || int(code) >= len(c.Dict) {
			out[i] = nil
			continue
		}
		val := c.Dict[code]
		out[i] = &val
	}
	return out, nil
}

// EnricherItemState matches EnricherItemState in spatial_plugin_protocol::content.
type EnricherItemState struct {
	State  string `json:"state"`
	Reason string `json:"reason,omitempty"`
}

// StatePending constructs a pending EnricherItemState.
func StatePending() *EnricherItemState {
	return &EnricherItemState{State: "pending"}
}

// StateNotApplicable constructs an "n/a" EnricherItemState with reason.
func StateNotApplicable(reason string) *EnricherItemState {
	return &EnricherItemState{State: "n/a", Reason: reason}
}

// StateFailed constructs a "failed" EnricherItemState with reason.
func StateFailed(reason string) *EnricherItemState {
	return &EnricherItemState{State: "failed", Reason: reason}
}

// MarshalJSON writes exact fields for each EnricherItemState variant.
func (s EnricherItemState) MarshalJSON() ([]byte, error) {
	switch s.State {
	case "pending", "done":
		return json.Marshal(struct {
			State string `json:"state"`
		}{s.State})
	case "n/a", "failed":
		return json.Marshal(struct {
			State  string `json:"state"`
			Reason string `json:"reason"`
		}{s.State, s.Reason})
	default:
		return nil, fmt.Errorf("unknown EnricherItemState %q", s.State)
	}
}

// ---------------------------------------------------------------------------
// Lifecycle payloads
// ---------------------------------------------------------------------------

type PluginHelloParams struct {
	ProtocolVersion  uint32   `json:"protocol_version"`
	HostVersion      string   `json:"host_version"`
	PluginID         string   `json:"plugin_id"`
	Alias            string   `json:"alias"`
	DataDir          string   `json:"data_dir"`
	Token            *string  `json:"token,omitempty"`
	HostCapabilities []string `json:"host_capabilities,omitempty"`
}

type PluginHelloResult struct {
	ProtocolVersion uint32   `json:"protocol_version"`
	PluginVersion   string   `json:"plugin_version"`
	Capabilities    []string `json:"capabilities"`
	CacheVersion    *string  `json:"cache_version,omitempty"`
}

type PluginConfigureParams struct {
	Settings  map[string]any `json:"settings"`
	ConfigRev uint64         `json:"config_rev"`
}

type PluginHealthResult struct {
	OK      bool    `json:"ok"`
	Message *string `json:"message,omitempty"`
}

// ResourceDemand declares compute/memory requirements for resource leases and telemetry.
type ResourceDemand struct {
	VRAMMiB                uint32 `json:"vram_mib"`
	AlreadyResidentVRAMMiB uint32 `json:"already_resident_vram_mib"`
	RAMMiB                 uint32 `json:"ram_mib"`
	CPUSlots               uint16 `json:"cpu_slots"`
	GPUExclusive           bool   `json:"gpu_exclusive"`
	GPUIndex               uint16 `json:"gpu_index"`
	Device                 string `json:"device"`
}

// MarshalJSON ensures Device defaults to "local_gpu" when omitted.
func (d ResourceDemand) MarshalJSON() ([]byte, error) {
	device := d.Device
	if device == "" {
		device = "local_gpu"
	}
	return json.Marshal(struct {
		VRAMMiB                uint32 `json:"vram_mib"`
		AlreadyResidentVRAMMiB uint32 `json:"already_resident_vram_mib"`
		RAMMiB                 uint32 `json:"ram_mib"`
		CPUSlots               uint16 `json:"cpu_slots"`
		GPUExclusive           bool   `json:"gpu_exclusive"`
		GPUIndex               uint16 `json:"gpu_index"`
		Device                 string `json:"device"`
	}{
		VRAMMiB:                d.VRAMMiB,
		AlreadyResidentVRAMMiB: d.AlreadyResidentVRAMMiB,
		RAMMiB:                 d.RAMMiB,
		CPUSlots:               d.CPUSlots,
		GPUExclusive:           d.GPUExclusive,
		GPUIndex:               d.GPUIndex,
		Device:                 device,
	})
}

// UnmarshalJSON defaults Device to "local_gpu" if omitted.
func (d *ResourceDemand) UnmarshalJSON(data []byte) error {
	type alias ResourceDemand
	var tmp alias
	if err := json.Unmarshal(data, &tmp); err != nil {
		return err
	}
	if tmp.Device == "" {
		tmp.Device = "local_gpu"
	}
	*d = ResourceDemand(tmp)
	return nil
}

// TaskProgressDetail reports per-category progress telemetry for the task HUD.
type TaskProgressDetail struct {
	Label       string  `json:"label"`
	DoneBytes   uint64  `json:"done_bytes,omitempty"`
	TotalBytes  uint64  `json:"total_bytes,omitempty"`
	BytesPerSec *uint64 `json:"bytes_per_sec,omitempty"`
	DoneCount   uint64  `json:"done_count,omitempty"`
	TotalCount  uint64  `json:"total_count,omitempty"`
}

type PluginActivityNotice struct {
	BusyLocalGPU   bool                 `json:"busy_local_gpu"`
	YieldRequest   *uint64              `json:"yield_request,omitempty"`
	LocalGPUShared bool                 `json:"local_gpu_shared"`
	EvictToMiB     *uint32              `json:"evict_to_mib,omitempty"`
	ActiveJobs     uint32               `json:"active_jobs"`
	Message        *string              `json:"message,omitempty"`
	Progress       *[2]uint64           `json:"progress,omitempty"`
	EtaSeconds     *uint64              `json:"eta_seconds,omitempty"`
	Details        []TaskProgressDetail `json:"details,omitempty"`
	ResourceDemand *ResourceDemand      `json:"resource_demand,omitempty"`
}

// ---------------------------------------------------------------------------
// Source & media payloads
// ---------------------------------------------------------------------------

type SourceEntry struct {
	PluginID string         `json:"plugin_id"`
	EntryID  string         `json:"entry_id"`
	Config   map[string]any `json:"config"`
}

type SourceItem struct {
	ItemKey         string           `json:"item_key"`
	PrimaryKind     string           `json:"primary_kind"`
	Status          string           `json:"status"`
	LocalFile       *string          `json:"local_file,omitempty"`
	FaceLabel       *string          `json:"face_label,omitempty"`
	Representations []Representation `json:"representations"`
	Facets          map[string]any   `json:"facets"`
	Caps            []string         `json:"caps"`
}

type SourceIngestParams struct {
	IngestID     uint64        `json:"ingest_id"`
	Entries      []SourceEntry `json:"entries"`
	CreditWindow uint32        `json:"credit_window"`
}

type SourceItemsBatchParams struct {
	IngestID        uint64       `json:"ingest_id"`
	Seq             uint64       `json:"seq"`
	Items           []SourceItem `json:"items"`
	Removals        []string     `json:"removals"`
	ProgressMessage *string      `json:"progress_message,omitempty"`
	Warnings        []string     `json:"warnings,omitempty"`
	Complete        bool         `json:"complete"`
}

type SourceValidateParams struct {
	Config map[string]any `json:"config"`
}

type SourceValidateResult struct {
	Valid      bool           `json:"valid"`
	Normalized map[string]any `json:"normalized,omitempty"`
	Error      *string        `json:"error,omitempty"`
}

type SourceSchema struct {
	PluginID           string         `json:"plugin_id"`
	Alias              string         `json:"alias"`
	Label              string         `json:"label"`
	Description        string         `json:"description"`
	Widgets            []any          `json:"widgets"`
	VisibleWhen        map[string]any `json:"visible_when,omitempty"`
	UsesBrowserCookies bool           `json:"uses_browser_cookies"`
}

type MediaInput struct {
	URL         string      `json:"url"`
	HTTPHeaders [][2]string `json:"http_headers"`
}

type MediaStream struct {
	Video MediaInput  `json:"video"`
	Audio *MediaInput `json:"audio,omitempty"`
}

type MediaDownload struct {
	SavedPath string `json:"saved_path"`
}

type MediaResolveStreamParams struct {
	ItemKey string `json:"item_key"`
	Handle  string `json:"handle"`
}

type MediaDownloadParams struct {
	ItemKey   string  `json:"item_key"`
	Handle    string  `json:"handle"`
	Directory *string `json:"directory,omitempty"`
}

type MediaFetchParams struct {
	ItemKey string `json:"item_key"`
	Handle  string `json:"handle"`
	Role    string `json:"role"`
	Mime    string `json:"mime"`
}

type MediaFetchResult struct {
	Path  string        `json:"path"`
	Mime  string        `json:"mime"`
	Stamp *ContentStamp `json:"stamp,omitempty"`
}

// ---------------------------------------------------------------------------
// Enricher payloads
// ---------------------------------------------------------------------------

// EnrichResultOptions configures an EnrichItemOutput built via EnrichBatchItem.Result.
type EnrichResultOptions struct {
	Attributes        map[string]any
	Scores            map[string]float32
	Representations   []Representation
	State             *EnricherItemState
	BackgroundPending bool
}

// EnrichBatchItem represents one item in an enrich.batch request.
type EnrichBatchItem struct {
	ItemID    uint64         `json:"item_id"`
	ItemKey   string         `json:"item_key"`
	ItemRev   uint64         `json:"item_rev"`
	Gen       string         `json:"gen"`
	Repr      Representation `json:"repr"`
	Facets    map[string]any `json:"facets"`
	RequestID uint64         `json:"-"`
}

// Result builds an EnrichItemOutput auto-filling ItemID, RequestID, and Gen.
func (item EnrichBatchItem) Result(opts EnrichResultOptions) EnrichItemOutput {
	state := opts.State
	if state != nil && state.State == "done" {
		state = nil
	}
	return EnrichItemOutput{
		ItemID:            item.ItemID,
		RequestID:         item.RequestID,
		Gen:               item.Gen,
		Attributes:        opts.Attributes,
		Scores:            opts.Scores,
		Representations:   opts.Representations,
		State:             state,
		BackgroundPending: opts.BackgroundPending,
	}
}

// NotApplicableResult builds an "n/a" EnrichItemOutput with auto-filled fencing fields.
func (item EnrichBatchItem) NotApplicableResult(reason string) EnrichItemOutput {
	return item.Result(EnrichResultOptions{State: StateNotApplicable(reason)})
}

// FailedResult builds a "failed" EnrichItemOutput with auto-filled fencing fields.
func (item EnrichBatchItem) FailedResult(reason string) EnrichItemOutput {
	return item.Result(EnrichResultOptions{State: StateFailed(reason)})
}

type EnrichBatchParams struct {
	EnricherID    string              `json:"enricher_id"`
	RequestID     uint64              `json:"request_id"`
	Session       uint64              `json:"session,omitempty"`
	Items         []EnrichBatchItem   `json:"items"`
	ControlValues map[string]any      `json:"control_values"`
	LendGPU       bool                `json:"lend_gpu,omitempty"`
	LendGPUEpoch  uint64              `json:"lend_gpu_epoch,omitempty"`
	Attachments   *MessageAttachments `json:"-"`
}

type EnrichItemOutput struct {
	ItemID            uint64             `json:"item_id"`
	RequestID         uint64             `json:"request_id"`
	Gen               string             `json:"gen"`
	Attributes        map[string]any     `json:"attributes,omitempty"`
	Scores            map[string]float32 `json:"scores,omitempty"`
	Representations   []Representation   `json:"representations,omitempty"`
	State             *EnricherItemState `json:"state,omitempty"`
	BackgroundPending bool               `json:"background_pending,omitempty"`
}

type EnrichBatchResult struct {
	Results      []EnrichItemOutput `json:"results"`
	Sections     []json.RawMessage  `json:"sections,omitempty"`
	FacetSchemas []FacetSchema      `json:"facet_schemas,omitempty"`
	ResourceHint *ResourceDemand    `json:"resource_hint,omitempty"`
}

// ---------------------------------------------------------------------------
// Layout payloads
// ---------------------------------------------------------------------------

type LayoutProjectParams struct {
	LayoutID          string              `json:"layout_id"`
	ItemIDs           []uint64            `json:"item_ids"`
	FacetColumns      []FacetColumn       `json:"facet_columns"`
	ControlValues     map[string]any      `json:"control_values"`
	Activated         *string             `json:"activated,omitempty"`
	Offset            int                 `json:"offset"`
	Limit             int                 `json:"limit"`
	PlaceScoreChannel *string             `json:"place_score_channel,omitempty"`
	Attachments       *MessageAttachments `json:"-"`
}

// Column finds a FacetColumn by key.
func (p *LayoutProjectParams) Column(key string) (FacetColumn, bool) {
	for _, col := range p.FacetColumns {
		if col.Key == key {
			return col, true
		}
	}
	return FacetColumn{}, false
}

// NumericColumn decodes a numeric_f32 FacetColumn by key.
func (p *LayoutProjectParams) NumericColumn(key string) ([]float32, error) {
	col, ok := p.Column(key)
	if !ok {
		return nil, fmt.Errorf("missing facet column %q", key)
	}
	return col.DecodeNumeric(p.Attachments)
}

// NumericColumnF64 decodes a numeric_f64 FacetColumn by key.
func (p *LayoutProjectParams) NumericColumnF64(key string) ([]float64, error) {
	col, ok := p.Column(key)
	if !ok {
		return nil, fmt.Errorf("missing facet column %q", key)
	}
	return col.DecodeNumericF64(p.Attachments)
}

// CategoricalColumn decodes a categorical FacetColumn by key.
func (p *LayoutProjectParams) CategoricalColumn(key string) ([]*string, error) {
	col, ok := p.Column(key)
	if !ok {
		return nil, fmt.Errorf("missing facet column %q", key)
	}
	return col.DecodeCategorical(p.Attachments)
}

type PointGroup struct {
	Key    string     `json:"key"`
	Index  [3]uint32  `json:"index"`
	Offset [3]float32 `json:"offset"`
}

type StatLine struct {
	Label string `json:"label"`
	Value string `json:"value"`
}

type LayoutPointOutput struct {
	ItemID           uint64      `json:"item_id"`
	Position         [3]float32  `json:"position"`
	Group            *PointGroup `json:"group,omitempty"`
	CoordinateLabels [3]*string  `json:"coordinate_labels"`
	MutablePosition  bool        `json:"mutable_position"`
}

type LayoutProjectResult struct {
	FrameID         string              `json:"frame_id"`
	AxisLabels      [3]*string          `json:"axis_labels"`
	AxisPoleLabels  *[3]*[2]string      `json:"axis_pole_labels,omitempty"`
	Points          []LayoutPointOutput `json:"points"`
	SyntheticPoints []json.RawMessage   `json:"synthetic_points,omitempty"`
	UnmappedReasons map[uint64]string   `json:"unmapped_reasons,omitempty"`
	ScoreAxis       string              `json:"score_axis"`
	Summary         string              `json:"summary"`
	Stats           []StatLine          `json:"stats"`
	LayoutHint      string              `json:"layout_hint"`
	Sections        []json.RawMessage   `json:"sections"`
	Error           *string             `json:"error,omitempty"`
	ClearDrafts     bool                `json:"clear_drafts"`
	// RetryAfterMS asks the host to project the same view again after this
	// many milliseconds, for a layout that waits on slow work. With Error,
	// the host keeps the current layout until then.
	RetryAfterMS *uint64 `json:"retry_after_ms,omitempty"`
}

// ---------------------------------------------------------------------------
// Action payloads
// ---------------------------------------------------------------------------

type ActionDescriptor struct {
	ID           string         `json:"id"`
	PluginID     string         `json:"plugin_id"`
	Label        string         `json:"label"`
	Section      string         `json:"section"`
	Kind         string         `json:"kind"`
	Scope        string         `json:"scope"`
	When         map[string]any `json:"when"`
	Effects      []string       `json:"effects"`
	DynamicState bool           `json:"dynamic_state"`
	Value        *string        `json:"value,omitempty"`
	Disabled     bool           `json:"disabled"`
	Hidden       bool           `json:"hidden,omitempty"`
}

type ActionListResult struct {
	Actions []ActionDescriptor `json:"actions"`
}

type ActionStateParams struct {
	ItemKey        string         `json:"item_key"`
	Session        *uint64        `json:"session,omitempty"`
	ItemID         *uint64        `json:"item_id,omitempty"`
	ActiveLayoutID *string        `json:"active_layout_id,omitempty"`
	ControlValues  map[string]any `json:"control_values,omitempty"`
}

type ActionJobState struct {
	Status     string   `json:"status"`
	Label      *string  `json:"label,omitempty"`
	Detail     *string  `json:"detail,omitempty"`
	ResultPath *string  `json:"result_path,omitempty"`
	Progress   *float32 `json:"progress,omitempty"`
}

type TypedEffect struct {
	Kind        string          `json:"kind"`
	Text        string          `json:"text,omitempty"`
	URL         string          `json:"url,omitempty"`
	Path        string          `json:"path,omitempty"`
	Entries     []SourceEntry   `json:"entries,omitempty"`
	Mode        string          `json:"mode,omitempty"`
	PushHistory bool            `json:"push_history,omitempty"`
	Message     string          `json:"message,omitempty"`
	IsError     bool            `json:"is_error,omitempty"`
	JobID       string          `json:"job_id,omitempty"`
	State       *ActionJobState `json:"state,omitempty"`
	LayoutID    string          `json:"layout_id,omitempty"`
	Values      map[string]any  `json:"values,omitempty"`
}

type ActionExecuteParams struct {
	ActionID          string         `json:"action_id"`
	JobID             string         `json:"job_id"`
	ItemKeys          []string       `json:"item_keys"`
	IngestIDs         []*uint64      `json:"ingest_ids,omitempty"`
	CurrentEntries    []SourceEntry  `json:"current_entries"`
	DownloadDirectory *string        `json:"download_directory,omitempty"`
	Value             any            `json:"value,omitempty"`
	SessionID         *string        `json:"session_id,omitempty"`
	Session           *uint64        `json:"session,omitempty"`
	ItemIDs           []uint64       `json:"item_ids,omitempty"`
	ActiveLayoutID    *string        `json:"active_layout_id,omitempty"`
	ControlValues     map[string]any `json:"control_values,omitempty"`
	SpacePosition     *[3]float32    `json:"space_position,omitempty"`
}

type ActionExecuteResult struct {
	Effects []TypedEffect   `json:"effects"`
	State   *ActionJobState `json:"state,omitempty"`
}

type ActionCancelParams struct {
	JobID string `json:"job_id"`
}

// ---------------------------------------------------------------------------
// Resource lease & cooperative preemption payloads
// ---------------------------------------------------------------------------

type ResourceAcquireParams struct {
	Demand        ResourceDemand `json:"demand"`
	Priority      string         `json:"priority"`
	Yieldable     bool           `json:"yieldable"`
	Label         *string        `json:"label,omitempty"`
	TaskID        *string        `json:"task_id,omitempty"`
	Session       *uint64        `json:"session,omitempty"`
	SessionID     *string        `json:"session_id,omitempty"`
	WaitTimeoutMS uint64         `json:"wait_timeout_ms"`
	TTLMS         uint64         `json:"ttl_ms"`
	ViewerYield   string         `json:"viewer_yield"`
}

type ActiveLeaseSummary struct {
	LeaseID         *string `json:"lease_id,omitempty"`
	PluginID        string  `json:"plugin_id"`
	Alias           string  `json:"alias"`
	Label           *string `json:"label,omitempty"`
	Priority        string  `json:"priority"`
	State           string  `json:"state"`
	VRAMMiB         uint32  `json:"vram_mib"`
	RAMMiB          uint32  `json:"ram_mib"`
	CPUSlots        uint16  `json:"cpu_slots"`
	GPUExclusive    bool    `json:"gpu_exclusive"`
	GPUIndex        uint16  `json:"gpu_index"`
	Yieldable       bool    `json:"yieldable"`
	RetainedVRAMMiB uint32  `json:"retained_vram_mib,omitempty"`
}

type RetainedCacheSummary struct {
	PluginID        string `json:"plugin_id"`
	Alias           string `json:"alias"`
	GPUIndex        uint16 `json:"gpu_index"`
	RetainedVRAMMiB uint32 `json:"retained_vram_mib"`
	RetainedRAMMiB  uint32 `json:"retained_ram_mib"`
	Reclaimable     bool   `json:"reclaimable"`
}

type ResourceBudgetSnapshot struct {
	GPUVRAMTotalMiB   *uint32                `json:"gpu_vram_total_mib,omitempty"`
	GPUVRAMSource     string                 `json:"gpu_vram_source"`
	GPUHeadroomMiB    uint32                 `json:"gpu_headroom_mib"`
	ViewerVRAMMiB     uint32                 `json:"viewer_vram_mib"`
	ReservedVRAMMiB   uint32                 `json:"reserved_vram_mib"`
	AvailableVRAMMiB  uint32                 `json:"available_vram_mib"`
	DriverFreeVRAMMiB *uint32                `json:"driver_free_vram_mib,omitempty"`
	RAMTotalMiB       *uint32                `json:"ram_total_mib,omitempty"`
	RAMHeadroomMiB    uint32                 `json:"ram_headroom_mib"`
	ReservedRAMMiB    uint32                 `json:"reserved_ram_mib"`
	AvailableRAMMiB   *uint32                `json:"available_ram_mib,omitempty"`
	CPULimit          uint16                 `json:"cpu_limit"`
	ReservedCPUSlots  uint16                 `json:"reserved_cpu_slots"`
	ActiveLeases      []ActiveLeaseSummary   `json:"active_leases,omitempty"`
	RetainedCaches    []RetainedCacheSummary `json:"retained_caches,omitempty"`
}

type ResourceAcquireResult struct {
	Status        string                 `json:"status"`
	LeaseID       *string                `json:"lease_id,omitempty"`
	ExpiresInMS   *uint64                `json:"expires_in_ms,omitempty"`
	Granted       *ResourceDemand        `json:"granted,omitempty"`
	ParallelWith  []string               `json:"parallel_with,omitempty"`
	Preempted     []string               `json:"preempted,omitempty"`
	Reclaimed     []string               `json:"reclaimed,omitempty"`
	ViewerYielded bool                   `json:"viewer_yielded"`
	Snapshot      ResourceBudgetSnapshot `json:"snapshot"`
	Reason        *string                `json:"reason,omitempty"`
}

// ResourceUpdateResult aliases ResourceAcquireResult.
type ResourceUpdateResult = ResourceAcquireResult

type ResourceUpdateParams struct {
	LeaseID       string         `json:"lease_id"`
	Demand        ResourceDemand `json:"demand"`
	Label         *string        `json:"label,omitempty"`
	WaitTimeoutMS uint64         `json:"wait_timeout_ms"`
	TTLMS         uint64         `json:"ttl_ms"`
	ViewerYield   string         `json:"viewer_yield"`
}

type ResourceRenewParams struct {
	LeaseID string `json:"lease_id"`
	TTLMS   uint64 `json:"ttl_ms"`
}

type ResourceRenewResult struct {
	OK          bool   `json:"ok"`
	ExpiresInMS uint64 `json:"expires_in_ms"`
	State       string `json:"state"`
}

type ResourceReleaseParams struct {
	LeaseID         *string `json:"lease_id,omitempty"`
	RetainedVRAMMiB uint32  `json:"retained_vram_mib"`
	RetainedRAMMiB  uint32  `json:"retained_ram_mib"`
	GPUIndex        uint16  `json:"gpu_index"`
}

type ResourceReleaseResult struct {
	Released bool `json:"released"`
}

type ResourceQueryParams struct {
	Demand   ResourceDemand `json:"demand"`
	Priority string         `json:"priority"`
}

type ResourceQueryResult struct {
	Snapshot             ResourceBudgetSnapshot `json:"snapshot"`
	AdmitNow             bool                   `json:"admit_now"`
	AdmitWithReclaim     bool                   `json:"admit_with_reclaim"`
	AdmitWithPreemption  bool                   `json:"admit_with_preemption"`
	AdmitWithViewerYield bool                   `json:"admit_with_viewer_yield"`
	WouldReclaim         []string               `json:"would_reclaim,omitempty"`
	WouldPreempt         []string               `json:"would_preempt,omitempty"`
	Reason               *string                `json:"reason,omitempty"`
}

type ResourcePauseParams struct {
	Seq           uint64   `json:"seq"`
	LeaseIDs      []string `json:"lease_ids"`
	Reason        string   `json:"reason"`
	PreemptedBy   string   `json:"preempted_by"`
	TargetVRAMMiB uint32   `json:"target_vram_mib"`
	DeadlineMS    uint64   `json:"deadline_ms"`
}

type ResourcePauseResult struct {
	Paused          bool    `json:"paused"`
	RetainedVRAMMiB uint32  `json:"retained_vram_mib"`
	RetainedRAMMiB  uint32  `json:"retained_ram_mib"`
	Message         *string `json:"message,omitempty"`
}

type ResourceResumeParams struct {
	Seq      uint64   `json:"seq"`
	LeaseIDs []string `json:"lease_ids"`
	Reason   string   `json:"reason"`
}

type ResourceReclaimParams struct {
	GPUIndex      uint16 `json:"gpu_index"`
	Reason        string `json:"reason"`
	RequestedBy   string `json:"requested_by"`
	TargetVRAMMiB uint32 `json:"target_vram_mib"`
	Urgent        bool   `json:"urgent"`
	DeadlineMS    uint64 `json:"deadline_ms"`
}

type ResourceReclaimResult struct {
	ReleasedVRAMMiB uint32  `json:"released_vram_mib"`
	RetainedVRAMMiB uint32  `json:"retained_vram_mib"`
	RetainedRAMMiB  uint32  `json:"retained_ram_mib"`
	RetryAfterMS    *uint64 `json:"retry_after_ms,omitempty"`
	Message         *string `json:"message,omitempty"`
}

// ---------------------------------------------------------------------------
// Unprojection, reactive session & config panel payloads
// ---------------------------------------------------------------------------

type UnprojectHint struct {
	Slot           *[3]int64   `json:"slot,omitempty"`
	SlotFraction   *[3]float32 `json:"slot_fraction,omitempty"`
	AnchorPointKey *string     `json:"anchor_point_key,omitempty"`
}

type LayoutUnprojectParams struct {
	Session                   uint64         `json:"session"`
	LayoutID                  string         `json:"layout_id"`
	FrameID                   string         `json:"frame_id"`
	CoordRevision             uint64         `json:"coord_revision"`
	PositionCube              [3]float32     `json:"position_cube"`
	Hint                      *UnprojectHint `json:"hint,omitempty"`
	K                         uint32         `json:"k"`
	NeighborMetric            string         `json:"neighbor_metric"`
	NullspacePrior            string         `json:"nullspace_prior"`
	IncludeEmbedding          bool           `json:"include_embedding"`
	IncludeNeighborEmbeddings bool           `json:"include_neighbor_embeddings"`
}

type UnprojectDimensionAxis struct {
	FacetKey       string       `json:"facet_key"`
	AxisLabel      string       `json:"axis_label"`
	Kind           string       `json:"kind"`
	Rank           int64        `json:"rank"`
	RankCount      int          `json:"rank_count"`
	InBounds       bool         `json:"in_bounds"`
	Extrapolated   bool         `json:"extrapolated"`
	IsMissingSlot  bool         `json:"is_missing_slot"`
	Value          *string      `json:"value,omitempty"`
	Tokens         []string     `json:"tokens,omitempty"`
	NumericValue   *float64     `json:"numeric_value,omitempty"`
	NumericClamped *float64     `json:"numeric_clamped,omitempty"`
	BinBounds      *[2]*float64 `json:"bin_bounds,omitempty"`
	DateValue      *string      `json:"date_value,omitempty"`
	SlotFraction   float32      `json:"slot_fraction"`
	PrevValue      *string      `json:"prev_value,omitempty"`
	NextValue      *string      `json:"next_value,omitempty"`
}

type UnprojectDimensionsResult struct {
	Axes           [3]UnprojectDimensionAxis `json:"axes"`
	CellCenterCube [3]float32                `json:"cell_center_cube"`
	CellRanks      [3]int64                  `json:"cell_ranks"`
}

type UnprojectAxisPole struct {
	Axis      uint8   `json:"axis"`
	Negative  string  `json:"negative"`
	Positive  string  `json:"positive"`
	CoordNorm float32 `json:"coord_norm"`
}

type UnprojectEmbeddingResult struct {
	ModelID            string              `json:"model_id"`
	Dim                int                 `json:"dim"`
	ProjectionMode     string              `json:"projection_mode"`
	NullspacePriorUsed string              `json:"nullspace_prior_used"`
	TargetVector       []float32           `json:"target_vector,omitempty"`
	RawNorm            float32             `json:"raw_norm"`
	ReprojectionError  float32             `json:"reprojection_error_cube"`
	Confidence         float32             `json:"confidence"`
	OutOfHull          bool                `json:"out_of_hull"`
	FallbackUsed       bool                `json:"fallback_used"`
	ApproximateAxes    bool                `json:"approximate_axes"`
	AxisDescriptions   [3]string           `json:"axis_descriptions"`
	AxisPoles          []UnprojectAxisPole `json:"axis_poles,omitempty"`
}

type UnprojectNeighbor struct {
	ItemID           uint64         `json:"item_id"`
	ItemKey          string         `json:"item_key"`
	LocalFile        *string        `json:"local_file,omitempty"`
	PositionCube     [3]float32     `json:"position_cube"`
	DistanceCube     float32        `json:"distance_cube"`
	CosineSimilarity *float32       `json:"cosine_similarity,omitempty"`
	Weight           float32        `json:"weight"`
	MatchedAxes      *[3]bool       `json:"matched_axes,omitempty"`
	Embedding        []float32      `json:"embedding,omitempty"`
	Facets           map[string]any `json:"facets,omitempty"`
}

type LayoutUnprojectResult struct {
	FrameID          string                     `json:"frame_id"`
	CoordRevision    uint64                     `json:"coord_revision"`
	LayoutID         string                     `json:"layout_id"`
	Dimensions       *UnprojectDimensionsResult `json:"dimensions,omitempty"`
	Embedding        *UnprojectEmbeddingResult  `json:"embedding,omitempty"`
	Neighbors        []UnprojectNeighbor        `json:"neighbors,omitempty"`
	SuggestedGroup   *PointGroup                `json:"suggested_group,omitempty"`
	CoordinateLabels [3]*string                 `json:"coordinate_labels"`
	InBounds         bool                       `json:"in_bounds"`
	CellOccupied     bool                       `json:"cell_occupied"`
	CellItemCount    int                        `json:"cell_item_count"`
}

type HostUnprojectParams struct {
	SessionID                 string         `json:"session_id"`
	CoordRevision             uint64         `json:"coord_revision"`
	PositionCube              [3]float32     `json:"position_cube"`
	Hint                      *UnprojectHint `json:"hint,omitempty"`
	K                         *uint32        `json:"k,omitempty"`
	NeighborMetric            string         `json:"neighbor_metric"`
	NullspacePrior            string         `json:"nullspace_prior"`
	IncludeEmbedding          bool           `json:"include_embedding"`
	IncludeNeighborEmbeddings bool           `json:"include_neighbor_embeddings"`
	IncludeFacets             bool           `json:"include_facets"`
	FacetKeys                 []string       `json:"facet_keys,omitempty"`
}

type ReactivePanelState struct {
	Sections        []json.RawMessage `json:"sections,omitempty"`
	Stats           []StatLine        `json:"stats,omitempty"`
	DwellArmed      *bool             `json:"dwell_armed,omitempty"`
	DwellMS         *uint32           `json:"dwell_ms,omitempty"`
	DedupRadiusCube *float32          `json:"dedup_radius_cube,omitempty"`
	LookAheadCubes  *float32          `json:"look_ahead_cubes,omitempty"`
	Error           *string           `json:"error,omitempty"`
	ClearDrafts     bool              `json:"clear_drafts"`
}

type ReactiveSessionOpenParams struct {
	ReactiveID    string         `json:"reactive_id"`
	SessionID     string         `json:"session_id"`
	LayoutID      string         `json:"layout_id"`
	CoordRevision uint64         `json:"coord_revision"`
	Sources       []SourceEntry  `json:"sources,omitempty"`
	ControlValues map[string]any `json:"control_values,omitempty"`
}

type ReactiveControlsParams struct {
	ReactiveID    string         `json:"reactive_id"`
	SessionID     string         `json:"session_id"`
	LayoutID      string         `json:"layout_id"`
	CoordRevision uint64         `json:"coord_revision"`
	Sources       []SourceEntry  `json:"sources,omitempty"`
	ControlValues map[string]any `json:"control_values,omitempty"`
	Activated     *string        `json:"activated,omitempty"`
}

type ReactiveViewportEventParams struct {
	SessionID                  string                 `json:"session_id"`
	StreamEpoch                uint64                 `json:"stream_epoch"`
	CoordRevision              uint64                 `json:"coord_revision"`
	LayoutID                   string                 `json:"layout_id"`
	Trigger                    string                 `json:"trigger"`
	PositionCube               [3]float32             `json:"position_cube"`
	Forward                    [3]float32             `json:"forward"`
	TargetCube                 [3]float32             `json:"target_cube"`
	Speed                      float32                `json:"speed"`
	Active                     bool                   `json:"active"`
	DwellMS                    uint32                 `json:"dwell_ms"`
	NearestPointKey            *string                `json:"nearest_point_key,omitempty"`
	NearestDistanceCube        *float32               `json:"nearest_distance_cube,omitempty"`
	Unproject                  *LayoutUnprojectResult `json:"unproject,omitempty"`
	UnprojectUnavailableReason *string                `json:"unproject_unavailable_reason,omitempty"`
}

type ReactiveViewportEventAck struct {
	Accepted bool    `json:"accepted"`
	JobID    *string `json:"job_id,omitempty"`
	Reason   *string `json:"reason,omitempty"`
}

type ReactiveTaskControlParams struct {
	SessionID string `json:"session_id"`
	TaskID    string `json:"task_id"`
	Action    string `json:"action"`
}

type ReactiveSessionCloseParams struct {
	SessionID string `json:"session_id"`
}

// ReactivePanelUpdateParams flattens ReactivePanelState alongside session_id.
type ReactivePanelUpdateParams struct {
	SessionID string `json:"session_id"`
	ReactivePanelState
}

type ReactivePointUpsert struct {
	LocalID          string         `json:"local_id"`
	Status           string         `json:"status"`
	PositionCube     *[3]float32    `json:"position_cube,omitempty"`
	Group            *PointGroup    `json:"group,omitempty"`
	CoordinateLabels *[3]*string    `json:"coordinate_labels,omitempty"`
	FaceLabel        *string        `json:"face_label,omitempty"`
	Progress         *float32       `json:"progress,omitempty"`
	PreviewFile      *string        `json:"preview_file,omitempty"`
	LocalFile        *string        `json:"local_file,omitempty"`
	LocalFiles       []string       `json:"local_files,omitempty"`
	ExpectedPrefix   *string        `json:"expected_prefix,omitempty"`
	OutputDir        *string        `json:"output_dir,omitempty"`
	Facets           map[string]any `json:"facets,omitempty"`
	PinPosition      bool           `json:"pin_position"`
	ErrorDetail      *string        `json:"error_detail,omitempty"`
}

type SessionPointsUpsertParams struct {
	SessionID     string                `json:"session_id"`
	CoordRevision *uint64               `json:"coord_revision,omitempty"`
	Points        []ReactivePointUpsert `json:"points"`
}

type UpsertedPointReceipt struct {
	LocalID  string `json:"local_id"`
	PointKey string `json:"point_key"`
	ImageID  uint64 `json:"image_id"`
	Status   string `json:"status"`
	MediaRev uint64 `json:"media_rev"`
}

type SessionPointsUpsertResult struct {
	Accepted []UpsertedPointReceipt `json:"accepted,omitempty"`
}

type SessionPointsRemoveParams struct {
	SessionID string   `json:"session_id"`
	LocalIDs  []string `json:"local_ids"`
}

type SessionPointsRemoveResult struct {
	Removed []string `json:"removed,omitempty"`
}

type EnsureLocalSourceParams struct {
	SessionID string  `json:"session_id"`
	Path      string  `json:"path"`
	Label     *string `json:"label,omitempty"`
	Recursive bool    `json:"recursive"`
	Watch     bool    `json:"watch"`
	Persist   bool    `json:"persist"`
}

type EnsureLocalSourceResult struct {
	EntryID       string        `json:"entry_id"`
	CanonicalPath string        `json:"canonical_path"`
	Added         bool          `json:"added"`
	Watching      bool          `json:"watching"`
	Sources       []SourceEntry `json:"sources,omitempty"`
}

type ConfigPanelParams struct {
	Settings map[string]any `json:"settings"`
}

// ---------------------------------------------------------------------------
// Plugin-namespaced channel pub/sub payloads
// ---------------------------------------------------------------------------

type ChannelPublishParams struct {
	SessionID string         `json:"session_id"`
	Channel   string         `json:"channel"`
	Payload   map[string]any `json:"payload"`
}

type ChannelPublishResult struct {
	Delivered int `json:"delivered"`
}

type ChannelEventParams struct {
	SessionID         string         `json:"session_id"`
	Channel           string         `json:"channel"`
	PublisherPluginID string         `json:"publisher_plugin_id"`
	Payload           map[string]any `json:"payload"`
}
