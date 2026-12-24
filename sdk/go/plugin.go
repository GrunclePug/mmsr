package spatialplugin

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net"
	"os"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// Handler signatures for plugin roles.
type (
	EnricherHandler              func(ctx context.Context, pctx *Context, batch *EnrichBatchParams) (*EnrichBatchResult, error)
	SourceHandler                func(ctx context.Context, pctx *Context, params *SourceIngestParams) (any, error)
	SourceSchemaHandler          func(ctx context.Context, pctx *Context) (*SourceSchema, error)
	SourceValidateHandler        func(ctx context.Context, pctx *Context, params *SourceValidateParams) (*SourceValidateResult, error)
	LayoutHandler                func(ctx context.Context, pctx *Context, params *LayoutProjectParams) (*LayoutProjectResult, error)
	LayoutUnprojectHandler       func(ctx context.Context, pctx *Context, params *LayoutUnprojectParams) (*LayoutUnprojectResult, error)
	ActionExecuteHandler         func(ctx context.Context, pctx *Context, params *ActionExecuteParams) (*ActionExecuteResult, error)
	ActionStateHandler           func(ctx context.Context, pctx *Context, params *ActionStateParams) (*ActionListResult, error)
	ActionCancelHandler          func(ctx context.Context, pctx *Context, params *ActionCancelParams) error
	ConfigureHandler             func(ctx context.Context, pctx *Context, params *PluginConfigureParams) error
	HealthHandler                func(ctx context.Context, pctx *Context) (*PluginHealthResult, error)
	ShutdownHandler              func(ctx context.Context, pctx *Context) error
	ConfigPanelHandler           func(ctx context.Context, pctx *Context, params *ConfigPanelParams) (any, error)
	ResourcePauseHandler         func(ctx context.Context, pctx *Context, params *ResourcePauseParams) (*ResourcePauseResult, error)
	ResourceReclaimHandler       func(ctx context.Context, pctx *Context, params *ResourceReclaimParams) (*ResourceReclaimResult, error)
	ResourceResumeHandler        func(ctx context.Context, pctx *Context, params *ResourceResumeParams)
	ReactiveSessionOpenHandler   func(ctx context.Context, pctx *Context, params *ReactiveSessionOpenParams) (*ReactivePanelState, error)
	ReactiveControlsHandler      func(ctx context.Context, pctx *Context, params *ReactiveControlsParams) (*ReactivePanelState, error)
	ReactiveViewportEventHandler func(ctx context.Context, pctx *Context, params *ReactiveViewportEventParams) (*ReactiveViewportEventAck, error)
	ReactiveTaskControlHandler   func(ctx context.Context, pctx *Context, params *ReactiveTaskControlParams) error
	ReactiveSessionCloseHandler  func(ctx context.Context, pctx *Context, params *ReactiveSessionCloseParams)
	ChannelEventHandler          func(ctx context.Context, pctx *Context, params *ChannelEventParams)
	MediaResolveStreamHandler    func(ctx context.Context, pctx *Context, params *MediaResolveStreamParams) (*MediaStream, error)
	MediaDownloadHandler         func(ctx context.Context, pctx *Context, params *MediaDownloadParams) (*MediaDownload, error)
	MediaFetchHandler            func(ctx context.Context, pctx *Context, params *MediaFetchParams) (*MediaFetchResult, error)
	RawMethodHandler             func(ctx context.Context, pctx *Context, params json.RawMessage, attachments *MessageAttachments) (any, error)
)

// Option configures a Plugin at construction time.
type Option func(*Plugin)

func WithID(id string) Option              { return func(p *Plugin) { p.pluginID = id } }
func WithAlias(alias string) Option        { return func(p *Plugin) { p.alias = alias } }
func WithVersion(version string) Option    { return func(p *Plugin) { p.version = version } }
func WithPluginDir(dir string) Option      { return func(p *Plugin) { p.pluginDir = dir } }
func WithDataDir(dir string) Option        { return func(p *Plugin) { p.dataDir = dir } }
func WithCacheVersion(ver string) Option   { return func(p *Plugin) { p.cacheVersion = &ver } }
func WithMemoryBudget(bytes uint64) Option { return func(p *Plugin) { p.memoryBudget = bytes } }
func WithCapabilities(caps ...string) Option {
	return func(p *Plugin) { p.extraCaps = append(p.extraCaps, caps...) }
}

type sourceReg struct {
	id      string
	label   string
	handler SourceHandler
}

type layoutReg struct {
	id      string
	label   string
	handler LayoutHandler
}

type actionReg struct {
	order   int // index in action.list, without gaps as actions are never removed
	desc    ActionDescriptor
	handler ActionExecuteHandler
}

// Plugin holds registered handlers and serves the spatial_host RPC protocol.
type Plugin struct {
	mu           sync.RWMutex
	pluginID     string
	alias        string
	version      string
	pluginDir    string
	dataDir      string
	cacheVersion *string
	memoryBudget uint64
	extraCaps    []string

	enrichers              map[string]EnricherHandler
	sources                map[string]sourceReg
	layouts                map[string]layoutReg
	layoutUnproject        map[string]LayoutUnprojectHandler
	defaultLayoutUnproject LayoutUnprojectHandler
	actions                map[string]actionReg
	customMethods          map[string]RawMethodHandler

	configureHandler             ConfigureHandler
	healthHandler                HealthHandler
	shutdownHandler              ShutdownHandler
	configPanelHandler           ConfigPanelHandler
	resourcePauseHandler         ResourcePauseHandler
	resourceReclaimHandler       ResourceReclaimHandler
	resourceResumeHandler        ResourceResumeHandler
	reactiveSessionOpenHandler   ReactiveSessionOpenHandler
	reactiveControlsHandler      ReactiveControlsHandler
	reactiveViewportEventHandler ReactiveViewportEventHandler
	reactiveTaskControlHandler   ReactiveTaskControlHandler
	reactiveSessionCloseHandler  ReactiveSessionCloseHandler
	channelEventHandler          ChannelEventHandler
	sourceSchemaHandler          SourceSchemaHandler
	sourceValidateHandler        SourceValidateHandler
	mediaResolveStreamHandler    MediaResolveStreamHandler
	mediaDownloadHandler         MediaDownloadHandler
	mediaFetchHandler            MediaFetchHandler
	actionStateHandler           ActionStateHandler
	actionCancelHandler          ActionCancelHandler
}

// New constructs a Plugin initialized from environment variables and options.
func New(opts ...Option) *Plugin {
	cwd, _ := os.Getwd()
	pluginDir := strings.TrimSpace(os.Getenv(EnvPluginDir))
	if pluginDir == "" {
		pluginDir = cwd
	}
	dataDir := strings.TrimSpace(os.Getenv(EnvDataDir))
	if dataDir == "" {
		dataDir = pluginDir
	}
	pluginID := strings.TrimSpace(os.Getenv(EnvPluginID))
	if pluginID == "" {
		pluginID = "plugin"
	}
	alias := strings.TrimSpace(os.Getenv(EnvPluginAlias))
	if alias == "" {
		alias = pluginID
	}

	p := &Plugin{
		pluginID:        pluginID,
		alias:           alias,
		version:         "0.1.0",
		pluginDir:       pluginDir,
		dataDir:         dataDir,
		memoryBudget:    DefaultPluginMemoryBudget,
		enrichers:       make(map[string]EnricherHandler),
		sources:         make(map[string]sourceReg),
		layouts:         make(map[string]layoutReg),
		layoutUnproject: make(map[string]LayoutUnprojectHandler),
		actions:         make(map[string]actionReg),
		customMethods:   make(map[string]RawMethodHandler),
	}
	for _, opt := range opts {
		opt(p)
	}
	return p
}

func (p *Plugin) HandleEnricher(id string, h EnricherHandler) { p.enrichers[id] = h }
func (p *Plugin) HandleSource(id, label string, h SourceHandler) {
	p.sources[id] = sourceReg{id: id, label: label, handler: h}
}
func (p *Plugin) HandleSourceSchema(h SourceSchemaHandler)     { p.sourceSchemaHandler = h }
func (p *Plugin) HandleSourceValidate(h SourceValidateHandler) { p.sourceValidateHandler = h }
func (p *Plugin) HandleLayout(id, label string, h LayoutHandler) {
	p.layouts[id] = layoutReg{id: id, label: label, handler: h}
}
func (p *Plugin) HandleLayoutUnproject(id string, h LayoutUnprojectHandler) {
	if id == "" {
		p.defaultLayoutUnproject = h
		return
	}
	p.layoutUnproject[id] = h
}

// HandleAction registers an action. The host gets actions in the order they
// were first registered. Registering an ID again replaces its action in place.
func (p *Plugin) HandleAction(d ActionDescriptor, h ActionExecuteHandler) {
	order := len(p.actions)
	if old, ok := p.actions[d.ID]; ok {
		order = old.order
	}
	p.actions[d.ID] = actionReg{order: order, desc: d, handler: h}
}

func (p *Plugin) HandleActionState(h ActionStateHandler)         { p.actionStateHandler = h }
func (p *Plugin) HandleActionCancel(h ActionCancelHandler)       { p.actionCancelHandler = h }
func (p *Plugin) HandleConfigure(h ConfigureHandler)             { p.configureHandler = h }
func (p *Plugin) HandleHealth(h HealthHandler)                   { p.healthHandler = h }
func (p *Plugin) HandleShutdown(h ShutdownHandler)               { p.shutdownHandler = h }
func (p *Plugin) HandleConfigPanel(h ConfigPanelHandler)         { p.configPanelHandler = h }
func (p *Plugin) HandleResourcePause(h ResourcePauseHandler)     { p.resourcePauseHandler = h }
func (p *Plugin) HandleResourceReclaim(h ResourceReclaimHandler) { p.resourceReclaimHandler = h }
func (p *Plugin) HandleResourceResume(h ResourceResumeHandler)   { p.resourceResumeHandler = h }
func (p *Plugin) HandleReactiveSessionOpen(h ReactiveSessionOpenHandler) {
	p.reactiveSessionOpenHandler = h
}
func (p *Plugin) HandleReactiveControls(h ReactiveControlsHandler) {
	p.reactiveControlsHandler = h
}
func (p *Plugin) HandleReactiveViewportEvent(h ReactiveViewportEventHandler) {
	p.reactiveViewportEventHandler = h
}
func (p *Plugin) HandleReactiveTaskControl(h ReactiveTaskControlHandler) {
	p.reactiveTaskControlHandler = h
}
func (p *Plugin) HandleReactiveSessionClose(h ReactiveSessionCloseHandler) {
	p.reactiveSessionCloseHandler = h
}
func (p *Plugin) HandleChannelEvent(h ChannelEventHandler) {
	p.channelEventHandler = h
}
func (p *Plugin) HandleMediaResolveStream(h MediaResolveStreamHandler) {
	p.mediaResolveStreamHandler = h
}
func (p *Plugin) HandleMediaDownload(h MediaDownloadHandler)     { p.mediaDownloadHandler = h }
func (p *Plugin) HandleMediaFetch(h MediaFetchHandler)           { p.mediaFetchHandler = h }
func (p *Plugin) HandleMethod(method string, h RawMethodHandler) { p.customMethods[method] = h }

// DeclaredCapabilities returns the list of roles advertised in plugin.hello.
func (p *Plugin) DeclaredCapabilities() []string {
	caps := make([]string, 0, 9+len(p.extraCaps))
	if len(p.sources) > 0 || p.sourceSchemaHandler != nil {
		caps = append(caps, "source")
	}
	if len(p.enrichers) > 0 {
		caps = append(caps, "enricher")
	}
	if len(p.layouts) > 0 {
		caps = append(caps, "layout")
	}
	if len(p.actions) > 0 {
		caps = append(caps, "action")
	}
	if p.resourcePauseHandler != nil {
		caps = append(caps, "resource_pause")
	}
	if p.resourceReclaimHandler != nil {
		caps = append(caps, "resource_reclaim")
	}
	if len(p.layoutUnproject) > 0 || p.defaultLayoutUnproject != nil {
		caps = append(caps, "layout_unproject")
	}
	if p.reactiveSessionOpenHandler != nil ||
		p.reactiveControlsHandler != nil ||
		p.reactiveViewportEventHandler != nil ||
		p.reactiveTaskControlHandler != nil ||
		p.reactiveSessionCloseHandler != nil {
		caps = append(caps, "reactive")
	}
	if p.configPanelHandler != nil {
		caps = append(caps, "config_panel")
	}
	if p.channelEventHandler != nil {
		caps = append(caps, "channels")
	}
	for _, extra := range p.extraCaps {
		found := false
		for _, existing := range caps {
			if existing == extra {
				found = true
				break
			}
		}
		if !found {
			caps = append(caps, extra)
		}
	}
	return caps
}

// Run opens the host transport from environment variables and serves RPC requests until shutdown/EOF.
func (p *Plugin) Run() error {
	conn, err := OpenHostTransport()
	if err != nil {
		return err
	}
	defer func() { _ = conn.Close() }()
	return p.RunOverConn(conn)
}

// RunOverConn serves RPC requests over an already-connected net.Conn.
func (p *Plugin) RunOverConn(conn net.Conn) error {
	return p.RunOverStreams(conn, conn)
}

// RunOverStreams serves RPC requests over any reader/writer pair (useful for unit tests).
func (p *Plugin) RunOverStreams(r io.Reader, w io.Writer) error {
	rt := newRuntime(p, r, w, NewMemoryBudget(p.memoryBudget))
	return rt.run()
}

// ---------------------------------------------------------------------------
// Context exposed to handlers
// ---------------------------------------------------------------------------

// Context provides host callback helpers to plugin handlers.
type Context struct {
	rt *pluginRuntime
}

func (c *Context) PluginID() string {
	c.rt.plugin.mu.RLock()
	defer c.rt.plugin.mu.RUnlock()
	return c.rt.plugin.pluginID
}

func (c *Context) Alias() string {
	c.rt.plugin.mu.RLock()
	defer c.rt.plugin.mu.RUnlock()
	return c.rt.plugin.alias
}

func (c *Context) PluginDir() string {
	c.rt.plugin.mu.RLock()
	defer c.rt.plugin.mu.RUnlock()
	return c.rt.plugin.pluginDir
}

func (c *Context) DataDir() string {
	c.rt.plugin.mu.RLock()
	defer c.rt.plugin.mu.RUnlock()
	return c.rt.plugin.dataDir
}

func (c *Context) LastYieldAck() uint64 {
	return c.rt.lastYieldAck.Load()
}

// HostCapabilities returns the capability strings advertised by the host in plugin.hello.
func (c *Context) HostCapabilities() []string {
	c.rt.mu.Lock()
	defer c.rt.mu.Unlock()
	out := make([]string, 0, len(c.rt.hostCaps))
	for capName := range c.rt.hostCaps {
		out = append(out, capName)
	}
	return out
}

// HostSupports reports whether the host advertised capability in plugin.hello.
func (c *Context) HostSupports(capability string) bool {
	c.rt.mu.Lock()
	defer c.rt.mu.Unlock()
	_, ok := c.rt.hostCaps[capability]
	return ok
}

// IsShuttingDown reports whether plugin shutdown or transport teardown has begun.
func (c *Context) IsShuttingDown() bool {
	return c.rt.shuttingDown.Load()
}

// Log sends a structured plugin.log notification to the host.
func (c *Context) Log(level, message string) error {
	return c.rt.sendNotification(MethodPluginLog, map[string]string{
		"level":   level,
		"message": message,
	})
}

// SendActivity sends a plugin.activity notification to the host.
func (c *Context) SendActivity(notice PluginActivityNotice) error {
	return c.rt.sendNotification(MethodPluginActivity, notice)
}

// SendSourceItems waits for source.credit availability (honoring ctx cancellation)
// and sends one source.items batch notification.
func (c *Context) SendSourceItems(ctx context.Context, batch SourceItemsBatchParams) error {
	if err := c.rt.acquireCredit(ctx, batch.IngestID); err != nil {
		return err
	}
	if batch.Items == nil {
		batch.Items = []SourceItem{}
	}
	if batch.Removals == nil {
		batch.Removals = []string{}
	}
	return c.rt.sendNotification(MethodSourceItems, batch)
}

// ReadItem invokes host.read_item to fetch representation bytes via binary attachment.
func (c *Context) ReadItem(ctx context.Context, itemID uint64, reprIndex int, maxBytes *int) (string, []byte, error) {
	params := map[string]any{
		"item_id":    itemID,
		"repr_index": reprIndex,
		"max_bytes":  maxBytes,
	}
	rawResult, attachments, err := c.rt.callHost(ctx, MethodHostReadItem, params, nil)
	if err != nil {
		return "", nil, err
	}
	defer attachments.Release()

	var resp struct {
		Mime         string `json:"mime"`
		Size         int    `json:"size"`
		AttachmentID uint32 `json:"attachment_id"`
	}
	if err := json.Unmarshal(rawResult, &resp); err != nil {
		return "", nil, fmt.Errorf("invalid host.read_item response: %w", err)
	}
	data, ok := attachments.Get(resp.AttachmentID)
	if !ok {
		return "", nil, fmt.Errorf("missing binary attachment %d for host.read_item", resp.AttachmentID)
	}
	copied := make([]byte, len(data))
	copy(copied, data)
	return resp.Mime, copied, nil
}

// ResourceAcquisitionError is returned by AcquireResource when a lease is not granted.
type ResourceAcquisitionError struct {
	Status string
	Reason string
	Result ResourceAcquireResult
}

func (e *ResourceAcquisitionError) Error() string {
	if e.Reason != "" {
		return fmt.Sprintf("resource acquisition failed (%s): %s", e.Status, e.Reason)
	}
	return fmt.Sprintf("resource acquisition failed (%s)", e.Status)
}

// ResourceLease represents an active host resource lease with automatic background renewal.
type ResourceLease struct {
	LeaseID       string
	Demand        ResourceDemand
	Granted       *ResourceDemand
	ExpiresInMS   uint64
	ParallelWith  []string
	Preempted     []string
	Reclaimed     []string
	ViewerYielded bool
	Snapshot      ResourceBudgetSnapshot
	Result        ResourceAcquireResult

	ctx         *Context
	mu          sync.Mutex
	ttlMS       uint64
	expiresInMS uint64
	gpuIndex    uint16
	released    bool
	stopCh      chan struct{}
	renewCancel context.CancelFunc
	renewDone   chan struct{}
}

// CurrentExpiresInMS returns the latest lease TTL remaining, synchronized with background renewals.
func (l *ResourceLease) CurrentExpiresInMS() uint64 {
	l.mu.Lock()
	defer l.mu.Unlock()
	return l.expiresInMS
}

func (l *ResourceLease) startAutoRenew() {
	l.stopCh = make(chan struct{})
	l.renewDone = make(chan struct{})
	renewCtx, renewCancel := context.WithCancel(context.Background())
	l.mu.Lock()
	l.renewCancel = renewCancel
	l.mu.Unlock()
	go func() {
		defer close(l.renewDone)
		defer renewCancel()
		for {
			l.mu.Lock()
			if l.released {
				l.mu.Unlock()
				return
			}
			ttlMS := l.ttlMS
			l.mu.Unlock()

			interval := time.Duration(ttlMS/3) * time.Millisecond
			if interval < 50*time.Millisecond {
				interval = 50 * time.Millisecond
			}
			timer := time.NewTimer(interval)
			select {
			case <-l.stopCh:
				timer.Stop()
				return
			case <-l.ctx.rt.stopCh:
				timer.Stop()
				return
			case <-timer.C:
			}

			l.mu.Lock()
			if l.released {
				l.mu.Unlock()
				return
			}
			renewTTL := l.ttlMS
			l.mu.Unlock()

			if l.ctx.IsShuttingDown() {
				return
			}
			rctx, cancel := context.WithTimeout(renewCtx, 10*time.Second)
			res, err := l.ctx.RenewResource(rctx, l.LeaseID, renewTTL)
			cancel()
			if err != nil {
				if renewCtx.Err() != nil || l.ctx.IsShuttingDown() {
					return
				}
				continue
			}
			l.mu.Lock()
			if !l.released {
				l.expiresInMS = res.ExpiresInMS
			}
			l.mu.Unlock()
			if !res.OK && res.State == "expired" {
				return
			}
		}
	}()
}

// Update adjusts the resource demand of this active lease.
func (l *ResourceLease) Update(ctx context.Context, params ResourceUpdateParams) (*ResourceAcquireResult, error) {
	params.LeaseID = l.LeaseID
	if params.TTLMS == 0 {
		l.mu.Lock()
		params.TTLMS = l.ttlMS
		l.mu.Unlock()
	}
	if params.ViewerYield == "" {
		params.ViewerYield = "if_needed"
	}
	res, err := l.ctx.UpdateResource(ctx, params)
	if err != nil {
		return nil, err
	}
	if res.Status == "granted" {
		l.mu.Lock()
		l.Demand = params.Demand
		l.gpuIndex = params.Demand.GPUIndex
		l.Granted = res.Granted
		l.ttlMS = params.TTLMS
		if res.ExpiresInMS != nil {
			l.ExpiresInMS = *res.ExpiresInMS
			l.expiresInMS = *res.ExpiresInMS
		}
		l.ParallelWith = res.ParallelWith
		l.Preempted = res.Preempted
		l.Reclaimed = res.Reclaimed
		l.ViewerYielded = res.ViewerYielded
		l.Snapshot = res.Snapshot
		l.Result = *res
		l.mu.Unlock()
	}
	return res, nil
}

// Renew explicitly extends this lease TTL.
func (l *ResourceLease) Renew(ctx context.Context, ttlMS uint64) (*ResourceRenewResult, error) {
	if ttlMS == 0 {
		l.mu.Lock()
		ttlMS = l.ttlMS
		l.mu.Unlock()
	}
	res, err := l.ctx.RenewResource(ctx, l.LeaseID, ttlMS)
	if err != nil {
		return nil, err
	}
	l.mu.Lock()
	l.ttlMS = ttlMS
	l.ExpiresInMS = res.ExpiresInMS
	l.expiresInMS = res.ExpiresInMS
	l.mu.Unlock()
	return res, nil
}

// Release idempotently releases this lease with zero retained VRAM/RAM.
func (l *ResourceLease) Release(ctx context.Context) error {
	return l.ReleaseWithRetained(ctx, 0, 0)
}

// ReleaseWithRetained idempotently releases this lease while reporting retained idle cache VRAM/RAM.
// It uses a fresh bounded background context so deferred releases still succeed even if the handler ctx was cancelled.
func (l *ResourceLease) ReleaseWithRetained(_ context.Context, retainedVRAMMiB, retainedRAMMiB uint32) error {
	l.mu.Lock()
	if l.released {
		l.mu.Unlock()
		return nil
	}
	l.released = true
	gpuIndex := l.gpuIndex
	leaseID := l.LeaseID
	stopCh := l.stopCh
	renewCancel := l.renewCancel
	renewDone := l.renewDone
	l.mu.Unlock()

	if renewCancel != nil {
		renewCancel()
	}
	if stopCh != nil {
		close(stopCh)
	}
	if renewDone != nil {
		<-renewDone
	}
	if l.ctx.IsShuttingDown() {
		return nil
	}
	relCtx, cancel := context.WithTimeout(context.Background(), 5*time.Second)
	defer cancel()
	_, err := l.ctx.ReleaseResource(relCtx, ResourceReleaseParams{
		LeaseID:         &leaseID,
		RetainedVRAMMiB: retainedVRAMMiB,
		RetainedRAMMiB:  retainedRAMMiB,
		GPUIndex:        gpuIndex,
	})
	return err
}

// AcquireResourceRaw invokes host.resource_acquire and returns the raw result without starting auto-renewal.
func (c *Context) AcquireResourceRaw(ctx context.Context, params ResourceAcquireParams) (*ResourceAcquireResult, error) {
	if params.Priority == "" {
		params.Priority = "active"
	}
	if params.TTLMS == 0 {
		params.TTLMS = 60000
	}
	if params.ViewerYield == "" {
		params.ViewerYield = "if_needed"
	}
	if params.Demand.Device == "" {
		params.Demand.Device = "local_gpu"
	}
	raw, att, err := c.rt.callHostWithOptions(ctx, MethodHostResourceAcquire, params, nil, true)
	if err != nil {
		return nil, err
	}
	att.Release()
	var res ResourceAcquireResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("invalid host.resource_acquire response: %w", err)
	}
	return &res, nil
}

// AcquireResource acquires a managed ResourceLease with background TTL renewal.
func (c *Context) AcquireResource(ctx context.Context, params ResourceAcquireParams) (*ResourceLease, error) {
	if params.TTLMS == 0 {
		params.TTLMS = 60000
	}
	res, err := c.AcquireResourceRaw(ctx, params)
	if err != nil {
		return nil, err
	}
	if res.Status != "granted" || res.LeaseID == nil || *res.LeaseID == "" {
		reason := ""
		if res.Reason != nil {
			reason = *res.Reason
		}
		return nil, &ResourceAcquisitionError{
			Status: res.Status,
			Reason: reason,
			Result: *res,
		}
	}
	exp := params.TTLMS
	if res.ExpiresInMS != nil {
		exp = *res.ExpiresInMS
	}
	lease := &ResourceLease{
		LeaseID:       *res.LeaseID,
		Demand:        params.Demand,
		Granted:       res.Granted,
		ExpiresInMS:   exp,
		ParallelWith:  res.ParallelWith,
		Preempted:     res.Preempted,
		Reclaimed:     res.Reclaimed,
		ViewerYielded: res.ViewerYielded,
		Snapshot:      res.Snapshot,
		Result:        *res,
		ctx:           c,
		ttlMS:         params.TTLMS,
		expiresInMS:   exp,
		gpuIndex:      params.Demand.GPUIndex,
	}
	lease.startAutoRenew()
	return lease, nil
}

// UpdateResource invokes host.resource_update.
func (c *Context) UpdateResource(ctx context.Context, params ResourceUpdateParams) (*ResourceAcquireResult, error) {
	if params.TTLMS == 0 {
		params.TTLMS = 60000
	}
	if params.ViewerYield == "" {
		params.ViewerYield = "if_needed"
	}
	raw, att, err := c.rt.callHost(ctx, MethodHostResourceUpdate, params, nil)
	if err != nil {
		return nil, err
	}
	att.Release()
	var res ResourceAcquireResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("invalid host.resource_update response: %w", err)
	}
	return &res, nil
}

// RenewResource invokes host.resource_renew.
func (c *Context) RenewResource(ctx context.Context, leaseID string, ttlMS uint64) (*ResourceRenewResult, error) {
	if ttlMS == 0 {
		ttlMS = 60000
	}
	raw, att, err := c.rt.callHost(ctx, MethodHostResourceRenew, ResourceRenewParams{
		LeaseID: leaseID,
		TTLMS:   ttlMS,
	}, nil)
	if err != nil {
		return nil, err
	}
	att.Release()
	var res ResourceRenewResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("invalid host.resource_renew response: %w", err)
	}
	return &res, nil
}

// ReleaseResource invokes host.resource_release.
func (c *Context) ReleaseResource(ctx context.Context, params ResourceReleaseParams) (*ResourceReleaseResult, error) {
	raw, att, err := c.rt.callHost(ctx, MethodHostResourceRelease, params, nil)
	if err != nil {
		return nil, err
	}
	att.Release()
	var res ResourceReleaseResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("invalid host.resource_release response: %w", err)
	}
	return &res, nil
}

// QueryResources invokes host.resource_query.
func (c *Context) QueryResources(ctx context.Context, params ResourceQueryParams) (*ResourceQueryResult, error) {
	if params.Priority == "" {
		params.Priority = "active"
	}
	raw, att, err := c.rt.callHost(ctx, MethodHostResourceQuery, params, nil)
	if err != nil {
		return nil, err
	}
	att.Release()
	var res ResourceQueryResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("invalid host.resource_query response: %w", err)
	}
	return &res, nil
}

// Unproject invokes host.unproject to invert a 3D cube position through the active layout.
func (c *Context) Unproject(ctx context.Context, params HostUnprojectParams) (*LayoutUnprojectResult, error) {
	if params.K == nil {
		defK := uint32(8)
		params.K = &defK
	}
	if params.NeighborMetric == "" {
		params.NeighborMetric = "cube3d"
	}
	if params.NullspacePrior == "" {
		params.NullspacePrior = "local_knn"
	}
	raw, att, err := c.rt.callHost(ctx, MethodHostUnproject, params, nil)
	if err != nil {
		return nil, err
	}
	att.Release()
	var res LayoutUnprojectResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("invalid host.unproject response: %w", err)
	}
	return &res, nil
}

// UpsertSessionPoints invokes host.session_points_upsert.
func (c *Context) UpsertSessionPoints(ctx context.Context, params SessionPointsUpsertParams) (*SessionPointsUpsertResult, error) {
	if params.Points == nil {
		params.Points = []ReactivePointUpsert{}
	}
	raw, att, err := c.rt.callHost(ctx, MethodHostSessionPointsUpsert, params, nil)
	if err != nil {
		return nil, err
	}
	att.Release()
	var res SessionPointsUpsertResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("invalid host.session_points_upsert response: %w", err)
	}
	return &res, nil
}

// RemoveSessionPoints invokes host.session_points_remove.
func (c *Context) RemoveSessionPoints(ctx context.Context, params SessionPointsRemoveParams) (*SessionPointsRemoveResult, error) {
	if params.LocalIDs == nil {
		params.LocalIDs = []string{}
	}
	raw, att, err := c.rt.callHost(ctx, MethodHostSessionPointsRemove, params, nil)
	if err != nil {
		return nil, err
	}
	att.Release()
	var res SessionPointsRemoveResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("invalid host.session_points_remove response: %w", err)
	}
	return &res, nil
}

// EnsureLocalSource invokes host.ensure_local_source.
func (c *Context) EnsureLocalSource(ctx context.Context, params EnsureLocalSourceParams) (*EnsureLocalSourceResult, error) {
	raw, att, err := c.rt.callHost(ctx, MethodHostEnsureLocalSource, params, nil)
	if err != nil {
		return nil, err
	}
	att.Release()
	var res EnsureLocalSourceResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("invalid host.ensure_local_source response: %w", err)
	}
	return &res, nil
}

// UpdateReactivePanel sends an asynchronous host.reactive_panel_update notification.
func (c *Context) UpdateReactivePanel(params ReactivePanelUpdateParams) error {
	return c.rt.sendNotification(MethodHostReactivePanelUpdate, params)
}

// PublishChannel publishes a plugin-namespaced metadata event via host.channel_publish.
func (c *Context) PublishChannel(ctx context.Context, params ChannelPublishParams) (*ChannelPublishResult, error) {
	if params.Payload == nil {
		params.Payload = map[string]any{}
	}
	raw, att, err := c.rt.callHost(ctx, MethodHostChannelPublish, params, nil)
	if err != nil {
		return nil, err
	}
	att.Release()
	var res ChannelPublishResult
	if err := json.Unmarshal(raw, &res); err != nil {
		return nil, fmt.Errorf("invalid host.channel_publish response: %w", err)
	}
	return &res, nil
}

// ---------------------------------------------------------------------------
// Internal runtime (dedicated reader + writer goroutines + worker goroutines)
// ---------------------------------------------------------------------------

type outboundAttachment struct {
	msgID        uint64
	attachmentID uint32
	data         []byte
}

type outboundPacket struct {
	attachments []outboundAttachment
	message     any
	flushed     chan struct{}
}

type pendingHostResult struct {
	result      json.RawMessage
	attachments *MessageAttachments
	err         error
}

const maxAbandonedAcquires = 1024

type resourceControlTask struct {
	req    *RPCRequest
	note   *RPCNotification
	ctx    context.Context
	cancel context.CancelFunc
	key    string
	numID  uint64
	hasNum bool
	att    *MessageAttachments
}

type pluginRuntime struct {
	plugin       *Plugin
	reader       io.Reader
	writer       io.Writer
	budget       *MemoryBudget
	attachments  *AttachmentMap
	outbound     chan outboundPacket
	writerStopCh chan struct{}
	pctx         *Context

	stopOnce     sync.Once
	stopCh       chan struct{}
	shuttingDown atomic.Bool
	shutdownOnce sync.Once
	shutdownErr  error

	mu               sync.Mutex
	activeCancel     map[string]context.CancelFunc
	activeByNum      map[uint64]context.CancelFunc
	actionJobs       map[string]context.CancelFunc
	nextHostID       uint64
	pendingHost      map[uint64]chan pendingHostResult
	abandonedAcquire map[uint64]struct{}
	abandonedOrder   []uint64
	hostCaps         map[string]struct{}

	resCtrlMu       sync.Mutex
	resCtrlCv       *sync.Cond
	resCtrlQueue    []resourceControlTask
	resCtrlClosed   bool
	lastResourceSeq uint64

	creditMu sync.Mutex
	creditCv *sync.Cond
	credits  map[uint64]uint32

	lastYieldAck atomic.Uint64
	workers      sync.WaitGroup
}

func newRuntime(plugin *Plugin, r io.Reader, w io.Writer, budget *MemoryBudget) *pluginRuntime {
	rt := &pluginRuntime{
		plugin:           plugin,
		reader:           r,
		writer:           w,
		budget:           budget,
		attachments:      NewAttachmentMap(),
		outbound:         make(chan outboundPacket, 128),
		writerStopCh:     make(chan struct{}),
		stopCh:           make(chan struct{}),
		activeCancel:     make(map[string]context.CancelFunc),
		activeByNum:      make(map[uint64]context.CancelFunc),
		actionJobs:       make(map[string]context.CancelFunc),
		nextHostID:       1,
		pendingHost:      make(map[uint64]chan pendingHostResult),
		abandonedAcquire: make(map[uint64]struct{}),
		hostCaps:         make(map[string]struct{}),
		credits:          make(map[uint64]uint32),
	}
	rt.creditCv = sync.NewCond(&rt.creditMu)
	rt.resCtrlCv = sync.NewCond(&rt.resCtrlMu)
	rt.pctx = &Context{rt: rt}
	return rt
}

func (rt *pluginRuntime) signalStop() {
	rt.stopOnce.Do(func() {
		close(rt.stopCh)
	})
}

func (rt *pluginRuntime) isStopped() bool {
	select {
	case <-rt.stopCh:
		return true
	default:
		return false
	}
}

func (rt *pluginRuntime) runShutdownOnce() error {
	rt.shutdownOnce.Do(func() {
		if rt.plugin.shutdownHandler != nil {
			rt.shutdownErr = rt.plugin.shutdownHandler(context.Background(), rt.pctx)
		}
	})
	return rt.shutdownErr
}

func (rt *pluginRuntime) enqueueResourceControl(task resourceControlTask) {
	rt.resCtrlMu.Lock()
	if rt.resCtrlClosed {
		rt.resCtrlMu.Unlock()
		if task.att != nil {
			task.att.Release()
		}
		if task.cancel != nil {
			task.cancel()
		}
		return
	}
	rt.resCtrlQueue = append(rt.resCtrlQueue, task)
	rt.resCtrlCv.Signal()
	rt.resCtrlMu.Unlock()
}

func (rt *pluginRuntime) resourceControlLoop() {
	for {
		rt.resCtrlMu.Lock()
		for len(rt.resCtrlQueue) == 0 && !rt.resCtrlClosed {
			rt.resCtrlCv.Wait()
		}
		if len(rt.resCtrlQueue) == 0 && rt.resCtrlClosed {
			rt.resCtrlMu.Unlock()
			return
		}
		task := rt.resCtrlQueue[0]
		rt.resCtrlQueue = rt.resCtrlQueue[1:]
		rt.resCtrlMu.Unlock()

		if rt.shuttingDown.Load() || rt.isStopped() {
			if task.att != nil {
				task.att.Release()
			}
			if task.cancel != nil {
				task.cancel()
			}
			if task.req != nil {
				rt.mu.Lock()
				delete(rt.activeCancel, task.key)
				if task.hasNum {
					delete(rt.activeByNum, task.numID)
				}
				rt.mu.Unlock()
			}
			continue
		}
		if task.ctx != nil && task.ctx.Err() != nil {
			if task.att != nil {
				task.att.Release()
			}
			if task.cancel != nil {
				task.cancel()
			}
			if task.req != nil {
				rt.mu.Lock()
				delete(rt.activeCancel, task.key)
				if task.hasNum {
					delete(rt.activeByNum, task.numID)
				}
				rt.mu.Unlock()
				_ = rt.enqueue(
					NewRPCResponseErr(task.req.ID, NewRPCError(CodeCancelled, "request cancelled")),
					nil,
					false,
				)
			}
			continue
		}

		if task.req != nil {
			rt.handleResourceControlRequest(task)
		} else if task.note != nil {
			if task.att != nil {
				task.att.Release()
			}
			rt.handleResourceResumeNotification(task.note)
		}
	}
}

func (rt *pluginRuntime) handleResourceControlRequest(task resourceControlTask) {
	defer func() {
		if task.att != nil {
			task.att.Release()
		}
		if task.cancel != nil {
			task.cancel()
		}
		rt.mu.Lock()
		delete(rt.activeCancel, task.key)
		if task.hasNum {
			delete(rt.activeByNum, task.numID)
		}
		rt.mu.Unlock()
	}()

	req := task.req
	var (
		res any
		err error
	)
	switch req.Method {
	case MethodPluginResourcePause:
		var params ResourcePauseParams
		if len(req.Params) > 0 {
			if uErr := json.Unmarshal(req.Params, &params); uErr != nil {
				err = NewRPCError(CodeInvalidParams, uErr.Error())
				break
			}
		}
		if params.Seq > rt.lastResourceSeq {
			rt.lastResourceSeq = params.Seq
		}
		if rt.plugin.resourcePauseHandler == nil {
			err = NewRPCError(CodeMethodNotFound, "plugin.resource_pause not implemented")
			break
		}
		res, err = rt.plugin.resourcePauseHandler(task.ctx, rt.pctx, &params)
		if err == nil && res == nil {
			res = &ResourcePauseResult{Paused: true}
		}
	case MethodPluginResourceReclaim:
		var params ResourceReclaimParams
		if len(req.Params) > 0 {
			if uErr := json.Unmarshal(req.Params, &params); uErr != nil {
				err = NewRPCError(CodeInvalidParams, uErr.Error())
				break
			}
		}
		if rt.plugin.resourceReclaimHandler == nil {
			err = NewRPCError(CodeMethodNotFound, "plugin.resource_reclaim not implemented")
			break
		}
		res, err = rt.plugin.resourceReclaimHandler(task.ctx, rt.pctx, &params)
		if err == nil && res == nil {
			res = &ResourceReclaimResult{}
		}
	default:
		err = NewRPCError(CodeMethodNotFound, fmt.Sprintf("unknown method: %s", req.Method))
	}

	if err != nil {
		if errors.Is(err, context.Canceled) || task.ctx.Err() != nil {
			_ = rt.enqueue(NewRPCResponseErr(req.ID, NewRPCError(CodeCancelled, "request cancelled")), nil, false)
			return
		}
		var rpcErr *RPCError
		if errors.As(err, &rpcErr) {
			_ = rt.enqueue(NewRPCResponseErr(req.ID, rpcErr), nil, false)
			return
		}
		_ = rt.enqueue(NewRPCResponseErr(req.ID, NewRPCError(CodeInternalError, err.Error())), nil, false)
		return
	}
	if task.ctx.Err() != nil {
		_ = rt.enqueue(NewRPCResponseErr(req.ID, NewRPCError(CodeCancelled, "request cancelled")), nil, false)
		return
	}
	resp, marshalErr := NewRPCResponseOK(req.ID, res)
	if marshalErr != nil {
		_ = rt.enqueue(NewRPCResponseErr(req.ID, NewRPCError(CodeInternalError, marshalErr.Error())), nil, false)
		return
	}
	_ = rt.enqueue(resp, nil, false)
}

func (rt *pluginRuntime) handleResourceResumeNotification(note *RPCNotification) {
	var params ResourceResumeParams
	if len(note.Params) > 0 {
		if err := json.Unmarshal(note.Params, &params); err != nil {
			return
		}
	}
	if params.Seq > 0 && params.Seq < rt.lastResourceSeq {
		return
	}
	if params.Seq > rt.lastResourceSeq {
		rt.lastResourceSeq = params.Seq
	}
	if rt.plugin.resourceResumeHandler != nil {
		rt.plugin.resourceResumeHandler(context.Background(), rt.pctx, &params)
	}
}

func (rt *pluginRuntime) run() error {
	writerDone := make(chan struct{})
	go func() {
		defer close(writerDone)
		rt.writerLoop()
	}()
	resCtrlDone := make(chan struct{})
	go func() {
		defer close(resCtrlDone)
		rt.resourceControlLoop()
	}()

	var runErr error
	for !rt.isStopped() {
		frame, err := ReadFrame(rt.reader, rt.budget)
		if err != nil {
			if !errors.Is(err, io.EOF) && !errors.Is(err, net.ErrClosed) {
				runErr = err
			}
			break
		}
		if stop := rt.handleFrame(frame); stop {
			break
		}
	}

	rt.shuttingDown.Store(true)
	rt.cancelAllInflight()
	rt.failPendingHostCalls(errors.New("transport closed"))

	rt.creditMu.Lock()
	rt.creditCv.Broadcast()
	rt.creditMu.Unlock()

	_ = rt.runShutdownOnce()
	rt.signalStop()

	rt.resCtrlMu.Lock()
	rt.resCtrlClosed = true
	rt.resCtrlCv.Broadcast()
	rt.resCtrlMu.Unlock()
	<-resCtrlDone

	rt.workers.Wait()
	close(rt.writerStopCh)
	<-writerDone
	rt.attachments.Clear()
	return runErr
}

func (rt *pluginRuntime) writePacket(pkt outboundPacket) {
	writeFailed := false
	for _, att := range pkt.attachments {
		if err := WriteBinaryAttachment(rt.writer, att.msgID, att.attachmentID, att.data); err != nil {
			writeFailed = true
			break
		}
	}
	if !writeFailed {
		if err := WriteJSONRPC(rt.writer, pkt.message); err != nil {
			writeFailed = true
		}
	}
	if pkt.flushed != nil {
		close(pkt.flushed)
	}
	if writeFailed {
		rt.signalStop()
	}
}

func (rt *pluginRuntime) writerLoop() {
	for {
		select {
		case pkt := <-rt.outbound:
			rt.writePacket(pkt)
		case <-rt.writerStopCh:
			for {
				select {
				case pkt := <-rt.outbound:
					rt.writePacket(pkt)
				default:
					return
				}
			}
		}
	}
}

func (rt *pluginRuntime) enqueue(msg any, attachments []outboundAttachment, waitFlush bool) error {
	if rt.isStopped() {
		return errors.New("plugin runtime stopped")
	}
	var flushed chan struct{}
	if waitFlush {
		flushed = make(chan struct{})
	}
	pkt := outboundPacket{
		attachments: attachments,
		message:     msg,
		flushed:     flushed,
	}
	select {
	case rt.outbound <- pkt:
	case <-rt.stopCh:
		return errors.New("plugin runtime stopped")
	}
	if flushed != nil {
		select {
		case <-flushed:
		case <-rt.stopCh:
		}
	}
	return nil
}

func (rt *pluginRuntime) sendNotification(method string, params any) error {
	note, err := NewRPCNotification(method, params)
	if err != nil {
		return err
	}
	return rt.enqueue(note, nil, false)
}

func (rt *pluginRuntime) recordAbandonedAcquireLocked(reqID uint64) {
	if _, exists := rt.abandonedAcquire[reqID]; exists {
		return
	}
	rt.abandonedAcquire[reqID] = struct{}{}
	rt.abandonedOrder = append(rt.abandonedOrder, reqID)
	for len(rt.abandonedOrder) > maxAbandonedAcquires {
		oldest := rt.abandonedOrder[0]
		rt.abandonedOrder = rt.abandonedOrder[1:]
		delete(rt.abandonedAcquire, oldest)
	}
}

func (rt *pluginRuntime) fireAndForgetRelease(leaseID string) {
	if rt.shuttingDown.Load() || rt.isStopped() {
		return
	}
	rt.mu.Lock()
	relID := rt.nextHostID
	rt.nextHostID++
	rt.mu.Unlock()
	lid := leaseID
	req, err := NewRPCRequest(relID, MethodHostResourceRelease, ResourceReleaseParams{
		LeaseID: &lid,
	})
	if err != nil {
		return
	}
	_ = rt.enqueue(req, nil, false)
}

func extractGrantedLeaseID(raw json.RawMessage) (string, bool) {
	if len(raw) == 0 {
		return "", false
	}
	var res struct {
		Status  string  `json:"status"`
		LeaseID *string `json:"lease_id"`
	}
	if err := json.Unmarshal(raw, &res); err != nil {
		return "", false
	}
	if res.Status == "granted" && res.LeaseID != nil && *res.LeaseID != "" {
		return *res.LeaseID, true
	}
	return "", false
}

func (rt *pluginRuntime) callHost(
	ctx context.Context,
	method string,
	params any,
	attachments []outboundAttachment,
) (json.RawMessage, *MessageAttachments, error) {
	return rt.callHostWithOptions(ctx, method, params, attachments, method == MethodHostResourceAcquire)
}

func (rt *pluginRuntime) callHostWithOptions(
	ctx context.Context,
	method string,
	params any,
	attachments []outboundAttachment,
	releaseOnLateGrant bool,
) (json.RawMessage, *MessageAttachments, error) {
	if err := ctx.Err(); err != nil {
		return nil, nil, err
	}
	rt.mu.Lock()
	if rt.shuttingDown.Load() || rt.isStopped() {
		rt.mu.Unlock()
		return nil, nil, NewRPCError(CodeInternalError, "plugin shutting down")
	}
	reqID := rt.nextHostID
	rt.nextHostID++
	ch := make(chan pendingHostResult, 1)
	rt.pendingHost[reqID] = ch
	rt.mu.Unlock()

	for i := range attachments {
		attachments[i].msgID = reqID
	}
	req, err := NewRPCRequest(reqID, method, params)
	if err != nil {
		rt.mu.Lock()
		delete(rt.pendingHost, reqID)
		rt.mu.Unlock()
		return nil, nil, err
	}
	if err := rt.enqueue(req, attachments, false); err != nil {
		rt.mu.Lock()
		delete(rt.pendingHost, reqID)
		rt.mu.Unlock()
		return nil, nil, err
	}

	select {
	case res := <-ch:
		return res.result, res.attachments, res.err
	case <-ctx.Done():
		var lateLeaseID string
		var gotResponse bool
		rt.mu.Lock()
		if _, stillPending := rt.pendingHost[reqID]; stillPending {
			delete(rt.pendingHost, reqID)
			if releaseOnLateGrant {
				rt.recordAbandonedAcquireLocked(reqID)
			}
		} else {
			select {
			case res := <-ch:
				gotResponse = true
				if res.attachments != nil {
					res.attachments.Release()
				}
				if releaseOnLateGrant && res.err == nil {
					if lid, ok := extractGrantedLeaseID(res.result); ok {
						lateLeaseID = lid
					}
				}
			default:
			}
		}
		rt.mu.Unlock()
		rt.attachments.DiscardMessage(reqID)
		if lateLeaseID != "" {
			rt.fireAndForgetRelease(lateLeaseID)
		} else if !gotResponse && !rt.shuttingDown.Load() {
			_ = rt.sendNotification(MethodCancelRequest, CancelParams{RequestID: NumberID(reqID)})
		}
		return nil, nil, ctx.Err()
	case <-rt.stopCh:
		rt.mu.Lock()
		delete(rt.pendingHost, reqID)
		rt.mu.Unlock()
		rt.attachments.DiscardMessage(reqID)
		return nil, nil, errors.New("plugin runtime stopped")
	}
}

func (rt *pluginRuntime) initCredits(ingestID uint64, initial uint32) {
	rt.creditMu.Lock()
	rt.credits[ingestID] += initial
	rt.creditCv.Broadcast()
	rt.creditMu.Unlock()
}

func (rt *pluginRuntime) addCredits(ingestID uint64, added uint32) {
	rt.creditMu.Lock()
	rt.credits[ingestID] += added
	rt.creditCv.Broadcast()
	rt.creditMu.Unlock()
}

func (rt *pluginRuntime) acquireCredit(ctx context.Context, ingestID uint64) error {
	stopAfter := context.AfterFunc(ctx, func() {
		rt.creditMu.Lock()
		rt.creditCv.Broadcast()
		rt.creditMu.Unlock()
	})
	defer stopAfter()

	rt.creditMu.Lock()
	defer rt.creditMu.Unlock()
	for rt.credits[ingestID] == 0 {
		if ctx.Err() != nil {
			return ctx.Err()
		}
		if rt.shuttingDown.Load() || rt.isStopped() {
			return context.Canceled
		}
		rt.creditCv.Wait()
	}
	rt.credits[ingestID]--
	return nil
}

func (rt *pluginRuntime) handleFrame(frame *Frame) bool {
	if frame.Kind == FrameKindBinaryAttachment {
		hdr, data, err := frame.DecodeAttachment()
		if err != nil {
			frame.Release()
			return false
		}
		res := frame.Reservation
		frame.Reservation = nil
		rt.attachments.Put(hdr.MsgID, hdr.AttachmentID, data, res)
		return false
	}

	msg, err := frame.DecodeJSONRPC()
	frame.Release()
	if err != nil {
		return false
	}

	if msg.Response != nil {
		rt.handleResponse(msg.Response)
		return false
	}
	if msg.Notification != nil {
		rt.handleNotification(msg.Notification)
		return false
	}
	if msg.Request != nil {
		return rt.handleRequest(msg.Request)
	}
	return false
}

func (rt *pluginRuntime) handleResponse(resp *RPCResponse) {
	numID, ok := resp.ID.AsUint64()
	var att *MessageAttachments
	if ok {
		att = rt.attachments.PopMessage(numID)
	} else {
		att = &MessageAttachments{}
	}

	var wasAbandoned bool
	rt.mu.Lock()
	ch, exists := rt.pendingHost[numID]
	if exists {
		delete(rt.pendingHost, numID)
		if resp.Error != nil {
			select {
			case ch <- pendingHostResult{err: resp.Error}:
			default:
			}
		} else {
			select {
			case ch <- pendingHostResult{result: resp.Result, attachments: att}:
			default:
			}
		}
	} else if ok {
		if _, found := rt.abandonedAcquire[numID]; found {
			delete(rt.abandonedAcquire, numID)
			wasAbandoned = true
		}
	}
	rt.mu.Unlock()

	if !exists {
		att.Release()
		if wasAbandoned && resp.Error == nil {
			if leaseID, granted := extractGrantedLeaseID(resp.Result); granted {
				rt.fireAndForgetRelease(leaseID)
			}
		}
		return
	}
	if resp.Error != nil {
		att.Release()
	}
}

func (rt *pluginRuntime) handleNotification(note *RPCNotification) {
	switch note.Method {
	case MethodCancelRequest:
		var params CancelParams
		if err := json.Unmarshal(note.Params, &params); err == nil {
			rt.cancelRequest(params.RequestID)
		}
	case MethodSourceCredit:
		var params struct {
			IngestID uint64 `json:"ingest_id"`
			Credits  uint32 `json:"credits"`
		}
		if err := json.Unmarshal(note.Params, &params); err == nil {
			rt.addCredits(params.IngestID, params.Credits)
		}
	case MethodHostYieldAck:
		var params struct {
			Seq uint64 `json:"seq"`
		}
		if err := json.Unmarshal(note.Params, &params); err == nil {
			for {
				cur := rt.lastYieldAck.Load()
				if params.Seq <= cur || rt.lastYieldAck.CompareAndSwap(cur, params.Seq) {
					break
				}
			}
		}
	case MethodPluginResourceResume:
		rt.enqueueResourceControl(resourceControlTask{note: note})
	case MethodReactiveSessionClose:
		if rt.plugin.reactiveSessionCloseHandler != nil {
			var params ReactiveSessionCloseParams
			if err := json.Unmarshal(note.Params, &params); err == nil {
				rt.workers.Add(1)
				go func() {
					defer rt.workers.Done()
					rt.plugin.reactiveSessionCloseHandler(context.Background(), rt.pctx, &params)
				}()
			}
		}
	case MethodPluginChannelEvent:
		if rt.plugin.channelEventHandler != nil {
			var params ChannelEventParams
			if err := json.Unmarshal(note.Params, &params); err == nil {
				rt.workers.Add(1)
				go func() {
					defer rt.workers.Done()
					rt.plugin.channelEventHandler(context.Background(), rt.pctx, &params)
				}()
			}
		}
	case MethodPluginHeartbeat:
		return
	}
}

func (rt *pluginRuntime) handleRequest(req *RPCRequest) bool {
	// Heartbeat is answered immediately on the reader goroutine so busy workers never block it.
	if req.Method == MethodPluginHeartbeat {
		resp, _ := NewRPCResponseOK(req.ID, map[string]bool{"ok": true})
		_ = rt.enqueue(resp, nil, false)
		return false
	}

	var att *MessageAttachments
	if numID, ok := req.ID.AsUint64(); ok {
		att = rt.attachments.PopMessage(numID)
	} else {
		att = &MessageAttachments{}
	}

	if req.Method == MethodPluginShutdown {
		att.Release()
		rt.shuttingDown.Store(true)
		rt.cancelAllInflight()
		rt.failPendingHostCalls(errors.New("plugin shutting down"))
		rt.creditMu.Lock()
		rt.creditCv.Broadcast()
		rt.creditMu.Unlock()
		if err := rt.runShutdownOnce(); err != nil {
			_ = rt.enqueue(NewRPCResponseErr(req.ID, NewRPCError(CodeInternalError, err.Error())), nil, true)
			return true
		}
		resp, _ := NewRPCResponseOK(req.ID, map[string]any{})
		_ = rt.enqueue(resp, nil, true)
		return true
	}

	if req.Method == MethodSourceIngest {
		var peek struct {
			IngestID     uint64 `json:"ingest_id"`
			CreditWindow uint32 `json:"credit_window"`
		}
		if err := json.Unmarshal(req.Params, &peek); err == nil {
			rt.initCredits(peek.IngestID, peek.CreditWindow)
		}
	}

	ctx, cancel := context.WithCancel(context.Background())
	key := req.ID.Key()
	numID, hasNum := req.ID.AsUint64()

	rt.mu.Lock()
	rt.activeCancel[key] = cancel
	if hasNum {
		rt.activeByNum[numID] = cancel
	}
	rt.mu.Unlock()

	if req.Method == MethodPluginResourcePause || req.Method == MethodPluginResourceReclaim {
		rt.enqueueResourceControl(resourceControlTask{
			req:    req,
			ctx:    ctx,
			cancel: cancel,
			key:    key,
			numID:  numID,
			hasNum: hasNum,
			att:    att,
		})
		return false
	}

	rt.workers.Add(1)
	go func() {
		defer rt.workers.Done()
		defer att.Release()
		defer func() {
			cancel()
			rt.mu.Lock()
			delete(rt.activeCancel, key)
			if hasNum {
				delete(rt.activeByNum, numID)
			}
			rt.mu.Unlock()
		}()

		var jobID string
		if req.Method == MethodActionExecute {
			var peek struct {
				JobID string `json:"job_id"`
			}
			if err := json.Unmarshal(req.Params, &peek); err == nil && peek.JobID != "" {
				jobID = peek.JobID
				rt.mu.Lock()
				rt.actionJobs[jobID] = cancel
				rt.mu.Unlock()
				defer func() {
					rt.mu.Lock()
					delete(rt.actionJobs, jobID)
					rt.mu.Unlock()
				}()
			}
		}

		res, err := rt.dispatch(ctx, req, att)
		if err != nil {
			if errors.Is(err, context.Canceled) || ctx.Err() != nil {
				_ = rt.enqueue(NewRPCResponseErr(req.ID, NewRPCError(CodeCancelled, "request cancelled")), nil, false)
				return
			}
			var rpcErr *RPCError
			if errors.As(err, &rpcErr) {
				_ = rt.enqueue(NewRPCResponseErr(req.ID, rpcErr), nil, false)
				return
			}
			_ = rt.enqueue(NewRPCResponseErr(req.ID, NewRPCError(CodeInternalError, err.Error())), nil, false)
			return
		}
		if ctx.Err() != nil {
			_ = rt.enqueue(NewRPCResponseErr(req.ID, NewRPCError(CodeCancelled, "request cancelled")), nil, false)
			return
		}
		resp, marshalErr := NewRPCResponseOK(req.ID, res)
		if marshalErr != nil {
			_ = rt.enqueue(NewRPCResponseErr(req.ID, NewRPCError(CodeInternalError, marshalErr.Error())), nil, false)
			return
		}
		_ = rt.enqueue(resp, nil, false)
	}()
	return false
}

func (rt *pluginRuntime) dispatch(ctx context.Context, req *RPCRequest, att *MessageAttachments) (any, error) {
	switch req.Method {
	case MethodPluginHello:
		var params PluginHelloParams
		if len(req.Params) > 0 {
			if err := json.Unmarshal(req.Params, &params); err != nil {
				return nil, NewRPCError(CodeInvalidParams, err.Error())
			}
		}
		rt.plugin.mu.Lock()
		if params.PluginID != "" {
			rt.plugin.pluginID = params.PluginID
		}
		if params.Alias != "" {
			rt.plugin.alias = params.Alias
		}
		if params.DataDir != "" {
			rt.plugin.dataDir = params.DataDir
		}
		ver := rt.plugin.version
		cacheVer := rt.plugin.cacheVersion
		rt.plugin.mu.Unlock()

		rt.mu.Lock()
		rt.hostCaps = make(map[string]struct{}, len(params.HostCapabilities))
		for _, capName := range params.HostCapabilities {
			rt.hostCaps[capName] = struct{}{}
		}
		rt.mu.Unlock()

		caps := rt.plugin.DeclaredCapabilities()
		if caps == nil {
			caps = []string{}
		}
		return PluginHelloResult{
			ProtocolVersion: ProtocolVersion,
			PluginVersion:   ver,
			Capabilities:    caps,
			CacheVersion:    cacheVer,
		}, nil

	case MethodPluginConfigure:
		var params PluginConfigureParams
		if len(req.Params) > 0 {
			if err := json.Unmarshal(req.Params, &params); err != nil {
				return nil, NewRPCError(CodeInvalidParams, err.Error())
			}
		}
		if rt.plugin.configureHandler != nil {
			if err := rt.plugin.configureHandler(ctx, rt.pctx, &params); err != nil {
				return nil, err
			}
		}
		return map[string]any{}, nil

	case MethodPluginHealth:
		if rt.plugin.healthHandler != nil {
			return rt.plugin.healthHandler(ctx, rt.pctx)
		}
		return &PluginHealthResult{OK: true}, nil

	case MethodEnrichBatch:
		var params EnrichBatchParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		params.Attachments = att
		for i := range params.Items {
			params.Items[i].RequestID = params.RequestID
		}
		handler, ok := rt.plugin.enrichers[params.EnricherID]
		if !ok && len(rt.plugin.enrichers) == 1 {
			for _, only := range rt.plugin.enrichers {
				handler = only
				ok = true
			}
		}
		if !ok {
			return nil, NewRPCError(CodeMethodNotFound, fmt.Sprintf("unknown enricher_id: %s", params.EnricherID))
		}
		res, err := handler(ctx, rt.pctx, &params)
		if err != nil {
			return nil, err
		}
		if res == nil {
			res = &EnrichBatchResult{}
		}
		if res.Results == nil {
			res.Results = []EnrichItemOutput{}
		}
		return res, nil

	case MethodLayoutProject:
		var params LayoutProjectParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		params.Attachments = att
		reg, ok := rt.plugin.layouts[params.LayoutID]
		if !ok && len(rt.plugin.layouts) == 1 {
			for _, only := range rt.plugin.layouts {
				reg = only
				ok = true
			}
		}
		if !ok {
			return nil, NewRPCError(CodeMethodNotFound, fmt.Sprintf("unknown layout_id: %s", params.LayoutID))
		}
		res, err := reg.handler(ctx, rt.pctx, &params)
		if err != nil {
			return nil, err
		}
		if res == nil {
			res = &LayoutProjectResult{}
		}
		if res.Points == nil {
			res.Points = []LayoutPointOutput{}
		}
		if res.Stats == nil {
			res.Stats = []StatLine{}
		}
		if res.Sections == nil {
			res.Sections = []json.RawMessage{}
		}
		if res.ScoreAxis == "" {
			res.ScoreAxis = "z_override"
		}
		if res.LayoutHint == "" {
			res.LayoutHint = "standard"
		}
		return res, nil

	case MethodLayoutUnproject:
		var params LayoutUnprojectParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		handler, ok := rt.plugin.layoutUnproject[params.LayoutID]
		if !ok {
			handler = rt.plugin.defaultLayoutUnproject
			ok = handler != nil
		}
		if !ok && len(rt.plugin.layoutUnproject) == 1 {
			for _, only := range rt.plugin.layoutUnproject {
				handler = only
				ok = true
			}
		}
		if !ok {
			return nil, NewRPCError(CodeUnprojectUnsupported, fmt.Sprintf("layout.unproject not supported for layout_id: %s", params.LayoutID))
		}
		res, err := handler(ctx, rt.pctx, &params)
		if err != nil {
			return nil, err
		}
		if res == nil {
			res = &LayoutUnprojectResult{
				FrameID:       params.FrameID,
				CoordRevision: params.CoordRevision,
				LayoutID:      params.LayoutID,
			}
		}
		return res, nil

	case MethodReactiveSessionOpen:
		if rt.plugin.reactiveSessionOpenHandler == nil {
			return nil, NewRPCError(CodeMethodNotFound, "reactive.session_open not implemented")
		}
		var params ReactiveSessionOpenParams
		if len(req.Params) > 0 {
			if err := json.Unmarshal(req.Params, &params); err != nil {
				return nil, NewRPCError(CodeInvalidParams, err.Error())
			}
		}
		res, err := rt.plugin.reactiveSessionOpenHandler(ctx, rt.pctx, &params)
		if err != nil {
			return nil, err
		}
		if res == nil {
			res = &ReactivePanelState{}
		}
		return res, nil

	case MethodReactiveControls:
		if rt.plugin.reactiveControlsHandler == nil {
			return nil, NewRPCError(CodeMethodNotFound, "reactive.controls not implemented")
		}
		var params ReactiveControlsParams
		if len(req.Params) > 0 {
			if err := json.Unmarshal(req.Params, &params); err != nil {
				return nil, NewRPCError(CodeInvalidParams, err.Error())
			}
		}
		res, err := rt.plugin.reactiveControlsHandler(ctx, rt.pctx, &params)
		if err != nil {
			return nil, err
		}
		if res == nil {
			res = &ReactivePanelState{}
		}
		return res, nil

	case MethodReactiveViewportEvent:
		if rt.plugin.reactiveViewportEventHandler == nil {
			return nil, NewRPCError(CodeMethodNotFound, "reactive.viewport_event not implemented")
		}
		var params ReactiveViewportEventParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		res, err := rt.plugin.reactiveViewportEventHandler(ctx, rt.pctx, &params)
		if err != nil {
			return nil, err
		}
		if res == nil {
			return map[string]any{}, nil
		}
		return res, nil

	case MethodReactiveTaskControl:
		if rt.plugin.reactiveTaskControlHandler == nil {
			return nil, NewRPCError(CodeMethodNotFound, "reactive.task_control not implemented")
		}
		var params ReactiveTaskControlParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		if err := rt.plugin.reactiveTaskControlHandler(ctx, rt.pctx, &params); err != nil {
			return nil, err
		}
		return map[string]any{}, nil

	case MethodReactiveSessionClose:
		if rt.plugin.reactiveSessionCloseHandler == nil {
			return nil, NewRPCError(CodeMethodNotFound, "reactive.session_close not implemented")
		}
		var params ReactiveSessionCloseParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		rt.plugin.reactiveSessionCloseHandler(ctx, rt.pctx, &params)
		return map[string]any{}, nil

	case MethodPluginConfigPanel:
		if rt.plugin.configPanelHandler == nil {
			return nil, NewRPCError(CodeMethodNotFound, "plugin.config_panel not implemented")
		}
		var params ConfigPanelParams
		if len(req.Params) > 0 {
			if err := json.Unmarshal(req.Params, &params); err != nil {
				return nil, NewRPCError(CodeInvalidParams, err.Error())
			}
		}
		res, err := rt.plugin.configPanelHandler(ctx, rt.pctx, &params)
		if err != nil {
			return nil, err
		}
		if res == nil {
			return json.RawMessage("null"), nil
		}
		return res, nil

	case MethodPluginChannelEvent:
		if rt.plugin.channelEventHandler == nil {
			return nil, NewRPCError(CodeMethodNotFound, "plugin.channel_event not implemented")
		}
		var params ChannelEventParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		rt.plugin.channelEventHandler(ctx, rt.pctx, &params)
		return map[string]any{}, nil

	case MethodSourceSchema:
		if rt.plugin.sourceSchemaHandler != nil {
			return rt.plugin.sourceSchemaHandler(ctx, rt.pctx)
		}
		for _, src := range rt.plugin.sources {
			return &SourceSchema{
				PluginID: rt.pctx.PluginID(),
				Alias:    rt.pctx.Alias(),
				Label:    src.label,
				Widgets:  []any{},
			}, nil
		}
		return nil, NewRPCError(CodeMethodNotFound, "source.schema not implemented")

	case MethodSourceValidate:
		var params SourceValidateParams
		if len(req.Params) > 0 {
			if err := json.Unmarshal(req.Params, &params); err != nil {
				return nil, NewRPCError(CodeInvalidParams, err.Error())
			}
		}
		if rt.plugin.sourceValidateHandler == nil {
			return &SourceValidateResult{Valid: true}, nil
		}
		return rt.plugin.sourceValidateHandler(ctx, rt.pctx, &params)

	case MethodSourceIngest:
		var params SourceIngestParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		for _, src := range rt.plugin.sources {
			res, err := src.handler(ctx, rt.pctx, &params)
			if err != nil {
				return nil, err
			}
			if res == nil {
				return map[string]any{}, nil
			}
			return res, nil
		}
		return nil, NewRPCError(CodeMethodNotFound, "source.ingest not implemented")

	case MethodMediaResolveStream:
		if rt.plugin.mediaResolveStreamHandler == nil {
			return nil, NewRPCError(CodeMethodNotFound, "media.resolve_stream not implemented")
		}
		var params MediaResolveStreamParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		return rt.plugin.mediaResolveStreamHandler(ctx, rt.pctx, &params)

	case MethodMediaDownload:
		if rt.plugin.mediaDownloadHandler == nil {
			return nil, NewRPCError(CodeMethodNotFound, "media.download not implemented")
		}
		var params MediaDownloadParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		return rt.plugin.mediaDownloadHandler(ctx, rt.pctx, &params)

	case MethodMediaFetch:
		if rt.plugin.mediaFetchHandler == nil {
			return nil, NewRPCError(CodeMethodNotFound, "media.fetch not implemented")
		}
		var params MediaFetchParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		return rt.plugin.mediaFetchHandler(ctx, rt.pctx, &params)

	case MethodActionList:
		actions := make([]ActionDescriptor, len(rt.plugin.actions))
		for _, reg := range rt.plugin.actions {
			desc := reg.desc
			if desc.PluginID == "" {
				desc.PluginID = rt.pctx.PluginID()
			}
			if desc.Kind == "" {
				desc.Kind = "action"
			}
			if desc.Scope == "" {
				desc.Scope = "single_billboard"
			}
			if desc.When == nil {
				desc.When = map[string]any{"op": "always"}
			}
			if desc.Effects == nil {
				desc.Effects = []string{}
			}
			actions[reg.order] = desc
		}
		return &ActionListResult{Actions: actions}, nil

	case MethodActionState:
		if rt.plugin.actionStateHandler == nil {
			return &ActionListResult{Actions: []ActionDescriptor{}}, nil
		}
		var params ActionStateParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		return rt.plugin.actionStateHandler(ctx, rt.pctx, &params)

	case MethodActionExecute:
		var params ActionExecuteParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		reg, ok := rt.plugin.actions[params.ActionID]
		if !ok {
			return nil, NewRPCError(CodeMethodNotFound, fmt.Sprintf("unknown action_id: %s", params.ActionID))
		}
		res, err := reg.handler(ctx, rt.pctx, &params)
		if err != nil {
			return nil, err
		}
		if res == nil {
			res = &ActionExecuteResult{}
		}
		if res.Effects == nil {
			res.Effects = []TypedEffect{}
		}
		return res, nil

	case MethodActionCancel:
		var params ActionCancelParams
		if err := json.Unmarshal(req.Params, &params); err != nil {
			return nil, NewRPCError(CodeInvalidParams, err.Error())
		}
		rt.mu.Lock()
		jobCancel := rt.actionJobs[params.JobID]
		rt.mu.Unlock()
		if jobCancel != nil {
			jobCancel()
		}
		if rt.plugin.actionCancelHandler != nil {
			if err := rt.plugin.actionCancelHandler(ctx, rt.pctx, &params); err != nil {
				return nil, err
			}
		}
		return map[string]any{}, nil

	default:
		if h, ok := rt.plugin.customMethods[req.Method]; ok {
			res, err := h(ctx, rt.pctx, req.Params, att)
			if err != nil {
				return nil, err
			}
			if res == nil {
				return map[string]any{}, nil
			}
			return res, nil
		}
		return nil, NewRPCError(CodeMethodNotFound, fmt.Sprintf("unknown method: %s", req.Method))
	}
}

func (rt *pluginRuntime) cancelRequest(target RPCID) {
	rt.mu.Lock()
	cancel := rt.activeCancel[target.Key()]
	if cancel == nil {
		if numID, ok := target.AsUint64(); ok {
			cancel = rt.activeByNum[numID]
		}
	}
	rt.mu.Unlock()
	if cancel != nil {
		cancel()
	}
}

func (rt *pluginRuntime) cancelAllInflight() {
	rt.mu.Lock()
	cancels := make([]context.CancelFunc, 0, len(rt.activeCancel))
	for _, fn := range rt.activeCancel {
		cancels = append(cancels, fn)
	}
	rt.mu.Unlock()
	for _, fn := range cancels {
		fn()
	}
}

func (rt *pluginRuntime) failPendingHostCalls(err error) {
	rt.mu.Lock()
	pending := rt.pendingHost
	rt.pendingHost = make(map[uint64]chan pendingHostResult)
	for _, ch := range pending {
		select {
		case ch <- pendingHostResult{err: err}:
		default:
		}
	}
	rt.mu.Unlock()
}
