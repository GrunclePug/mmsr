use std::collections::HashMap;
use std::io::{Read, Write};
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::atomic::Ordering;
use std::sync::{mpsc, Arc};
use std::thread;

use anyhow::{ensure, Context};
use crossbeam_channel::{bounded, select_biased, unbounded, Receiver, Sender};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::context::{Connection, Outgoing};
use crate::protocol::content::methods::*;
use crate::protocol::*;
use crate::{
    connect_from_env, rpc_failure, unsupported, ActionHandler, AttachmentMap, CancelToken,
    CrawlerHandler, EnricherHandler, HttpHandler, LayoutHandler, PluginContext, PluginIdentity,
    PluginLifecycle, ReactiveHandler, Result, RpcFailure, SemanticTargetHandler, SourceHandler,
};

const MAX_ACTIVE_REQUESTS: usize = 64;

enum ResourceControlCmd {
    Pause {
        id: RpcId,
        params: Value,
        identity: Arc<PluginIdentity>,
        cancel: CancelToken,
    },
    Reclaim {
        id: RpcId,
        params: Value,
        identity: Arc<PluginIdentity>,
        cancel: CancelToken,
    },
    Resume {
        params: Value,
        identity: Arc<PluginIdentity>,
    },
    Shutdown,
}

enum ChannelEventCmd {
    Event {
        params: ChannelEventParams,
        identity: Arc<PluginIdentity>,
    },
    Shutdown,
}

pub struct PluginServer {
    identity: PluginIdentity,
    lifecycle: Arc<dyn PluginLifecycle>,
    target: Option<Arc<dyn SemanticTargetHandler>>,
    crawler: Option<Arc<dyn CrawlerHandler>>,
    source: Option<Arc<dyn SourceHandler>>,
    enricher: Option<Arc<dyn EnricherHandler>>,
    layout: Option<Arc<dyn LayoutHandler>>,
    action: Option<Arc<dyn ActionHandler>>,
    http: Option<Arc<dyn HttpHandler>>,
    reactive: Option<Arc<dyn ReactiveHandler>>,
}

impl PluginServer {
    pub fn new(lifecycle: impl PluginLifecycle) -> Self {
        Self {
            identity: PluginIdentity::from_env(),
            lifecycle: Arc::new(lifecycle),
            crawler: None,
            target: None,
            source: None,
            enricher: None,
            layout: None,
            action: None,
            http: None,
            reactive: None,
        }
    }

    pub fn with_identity(mut self, identity: PluginIdentity) -> Self {
        self.identity = identity;
        self
    }

    pub fn with_semantic_target(mut self, handler: impl SemanticTargetHandler) -> Self {
        self.target = Some(Arc::new(handler));
        self
    }
    pub fn with_crawler(mut self, handler: impl CrawlerHandler) -> Self {
        self.crawler = Some(Arc::new(handler));
        self
    }
    pub fn with_source(mut self, handler: impl SourceHandler) -> Self {
        self.source = Some(Arc::new(handler));
        self
    }

    pub fn with_enricher(mut self, handler: impl EnricherHandler) -> Self {
        self.enricher = Some(Arc::new(handler));
        self
    }

    pub fn with_layout(mut self, handler: impl LayoutHandler) -> Self {
        self.layout = Some(Arc::new(handler));
        self
    }

    pub fn with_action(mut self, handler: impl ActionHandler) -> Self {
        self.action = Some(Arc::new(handler));
        self
    }

    pub fn with_http(mut self, handler: impl HttpHandler) -> Self {
        self.http = Some(Arc::new(handler));
        self
    }

    pub fn with_reactive(mut self, handler: impl ReactiveHandler) -> Self {
        self.reactive = Some(Arc::new(handler));
        self
    }

    pub fn run(self) -> Result<()> {
        let (reader, writer) = connect_from_env()?;
        self.run_over_streams(reader, writer)
    }

    pub fn run_over_streams(
        self,
        reader: impl Read + Send + 'static,
        writer: impl Write + Send + 'static,
    ) -> Result<()> {
        enum Exit {
            Reader(Result<()>),
            Writer(Result<()>),
        }

        let (outgoing, messages) = bounded(64);
        let (control, priority) = bounded(16);
        let (resource_ctrl_tx, resource_ctrl_rx) = unbounded::<ResourceControlCmd>();
        let (channel_event_tx, channel_event_rx) = unbounded::<ChannelEventCmd>();
        let (finished, exits) = mpsc::channel();
        let connection = Arc::new(Connection::new(outgoing, control));
        let writer_exit = finished.clone();
        thread::Builder::new()
            .name("plugin-rpc-writer".into())
            .spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    write_messages(writer, messages, priority)
                }))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("plugin RPC writer panicked")));
                let _ = writer_exit.send(Exit::Writer(result));
            })?;

        let server = Arc::new(self);

        // Dedicated serialized worker for pause/resume/reclaim control messages so
        // they never starve behind MAX_ACTIVE_REQUESTS, never block the reader loop,
        // and execute strictly in arrival order.
        let ctrl_server = Arc::clone(&server);
        let ctrl_connection = Arc::clone(&connection);
        let ctrl_handle = thread::Builder::new()
            .name("plugin-resource-ctrl".into())
            .spawn(move || {
                run_resource_control_loop(ctrl_server, ctrl_connection, resource_ctrl_rx);
            })?;

        let chan_server = Arc::clone(&server);
        let chan_connection = Arc::clone(&connection);
        let chan_handle = thread::Builder::new()
            .name("plugin-channel-events".into())
            .spawn(move || {
                run_channel_event_loop(chan_server, chan_connection, channel_event_rx);
            })?;

        let ctrl_shutdown_tx = resource_ctrl_tx.clone();
        let chan_shutdown_tx = channel_event_tx.clone();
        let reader_connection = Arc::clone(&connection);
        let reader_server = Arc::clone(&server);
        let started = thread::Builder::new()
            .name("plugin-rpc-reader".into())
            .spawn(move || {
                let result = catch_unwind(AssertUnwindSafe(|| {
                    reader_server.read_messages(
                        reader,
                        &reader_connection,
                        &resource_ctrl_tx,
                        &channel_event_tx,
                    )
                }))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("plugin RPC reader panicked")));
                drop(resource_ctrl_tx);
                drop(channel_event_tx);
                let _ = finished.send(Exit::Reader(result));
            });
        if let Err(error) = started {
            connection.close();
            let _ = ctrl_shutdown_tx.send(ResourceControlCmd::Shutdown);
            let _ = chan_shutdown_tx.send(ChannelEventCmd::Shutdown);
            connection.stop_writer();
            return Err(error.into());
        }

        let result = exits.recv()?;
        connection.close();
        let _ = ctrl_shutdown_tx.send(ResourceControlCmd::Shutdown);
        let _ = chan_shutdown_tx.send(ChannelEventCmd::Shutdown);
        let outcome = match result {
            Exit::Writer(result) => result,
            Exit::Reader(result) => {
                connection.stop_writer();
                match exits.recv()? {
                    Exit::Writer(writer) => result.and(writer),
                    Exit::Reader(_) => unreachable!("one reader"),
                }
            }
        };
        let _ = ctrl_handle.join();
        let _ = chan_handle.join();
        outcome
    }

    fn read_messages(
        self: Arc<Self>,
        mut reader: impl Read,
        connection: &Arc<Connection>,
        resource_ctrl: &Sender<ResourceControlCmd>,
        channel_events: &Sender<ChannelEventCmd>,
    ) -> Result<()> {
        let budget = MemoryBudget::default_plugin();
        let mut buffered = HashMap::<u64, AttachmentMap>::new();
        let mut identity = Arc::new(self.identity.clone());
        while let Some(frame) = read_frame(&mut reader, Some(&budget))? {
            if connection.state.lock().unwrap().closed {
                break;
            }
            if frame.kind == FrameKind::BinaryAttachment {
                let (header, _) = frame.decode_attachment()?;
                buffered
                    .entry(header.msg_id)
                    .or_default()
                    .insert_frame(header.attachment_id, frame)?;
                continue;
            }
            let message = frame.decode_json_rpc()?;
            match message {
                RpcMessage::Response(response) => {
                    let attachments = take_attachments(&mut buffered, &response.id);
                    connection.reply_to_callback(response, attachments);
                }
                RpcMessage::Notification(notice) if notice.method == PLUGIN_SHUTDOWN => {
                    self.shutdown(connection, identity)?;
                    break;
                }
                RpcMessage::Notification(notice) => {
                    self.notification(connection, &identity, resource_ctrl, channel_events, notice)
                }
                RpcMessage::Request(request) => {
                    let attachments = take_attachments(&mut buffered, &request.id);
                    match request.method.as_str() {
                        PLUGIN_HEARTBEAT => {
                            connection.send_control(rpc_response(request.id, Ok(json!({}))))?
                        }
                        PLUGIN_HELLO => {
                            let result = self.hello(&mut identity, request.params);
                            reply(connection, request.id, result)?;
                        }
                        PLUGIN_SHUTDOWN => {
                            let result = self.shutdown(connection, identity);
                            connection.send_response(rpc_response(
                                request.id,
                                result.and_then(|()| value(())),
                            ))?;
                            break;
                        }
                        CANCEL_REQUEST => {
                            let result = params::<CancelParams>(request.params).map(|params| {
                                cancel_request(connection, params.request_id);
                                Value::Null
                            });
                            reply(connection, request.id, result)?;
                        }
                        PLUGIN_RESOURCE_PAUSE | PLUGIN_RESOURCE_RECLAIM => {
                            self.enqueue_resource_control_request(
                                connection,
                                &identity,
                                resource_ctrl,
                                request,
                            )?;
                        }
                        _ => {
                            self.start_request(connection, &identity, request, frame, attachments)?
                        }
                    }
                }
            }
        }
        Ok(())
    }

    fn enqueue_resource_control_request(
        &self,
        connection: &Arc<Connection>,
        identity: &Arc<PluginIdentity>,
        resource_ctrl: &Sender<ResourceControlCmd>,
        request: RpcRequest,
    ) -> Result<()> {
        let cancel = CancelToken::default();
        {
            let mut state = connection.state.lock().unwrap();
            ensure!(!state.closed, "plugin connection closed");
            if state.active.contains_key(&request.id) {
                return reply(
                    connection,
                    request.id,
                    Err(rpc_failure(
                        RpcError::INVALID_REQUEST,
                        "duplicate RPC request ID",
                    )),
                );
            }
            // Intentionally bypass MAX_ACTIVE_REQUESTS so pause/reclaim can never
            // starve when normal handler threads are blocked waiting for leases.
            state.active.insert(request.id.clone(), cancel.clone());
        }
        let id = request.id.clone();
        let cmd = if request.method == PLUGIN_RESOURCE_PAUSE {
            ResourceControlCmd::Pause {
                id: request.id,
                params: request.params,
                identity: Arc::clone(identity),
                cancel,
            }
        } else {
            ResourceControlCmd::Reclaim {
                id: request.id,
                params: request.params,
                identity: Arc::clone(identity),
                cancel,
            }
        };
        if resource_ctrl.send(cmd).is_err() {
            connection.state.lock().unwrap().active.remove(&id);
            return reply(
                connection,
                id,
                Err(anyhow::anyhow!("resource control worker closed")),
            );
        }
        Ok(())
    }

    fn hello(&self, identity: &mut Arc<PluginIdentity>, message: Value) -> Result<Value> {
        let hello: PluginHelloParams = params(message)?;
        if hello.protocol_version != PROTOCOL_VERSION {
            return Err(rpc_failure(
                RpcError::INVALID_PARAMS,
                "unsupported plugin protocol version",
            ));
        }
        Arc::make_mut(identity).apply_hello(&hello)?;
        let mut capabilities = self.lifecycle.capabilities();
        capabilities.retain(|cap| cap != CAPABILITY_SEMANTIC_TARGET);
        let mut push_cap = |cap: &str| {
            if !capabilities.iter().any(|existing| existing == cap) {
                capabilities.push(cap.to_owned());
            }
        };
        if self.target.is_some() {
            push_cap(CAPABILITY_SEMANTIC_TARGET);
        }
        if self.crawler.is_some() {
            push_cap(PLUGIN_CAPABILITY_IMAGE_CRAWLER);
        }
        if self.source.is_some() {
            push_cap(PLUGIN_CAPABILITY_SOURCE);
        }
        if self.enricher.is_some() {
            push_cap(PLUGIN_CAPABILITY_ENRICHER);
        }
        if self.layout.is_some() {
            push_cap(PLUGIN_CAPABILITY_LAYOUT);
        }
        if self.action.is_some() {
            push_cap(PLUGIN_CAPABILITY_ACTION);
        }
        if self.http.is_some() {
            push_cap(PLUGIN_CAPABILITY_HTTP);
        }
        if self.reactive.is_some() {
            push_cap(PLUGIN_CAPABILITY_REACTIVE);
        }
        value(PluginHelloResult {
            protocol_version: PROTOCOL_VERSION,
            plugin_version: self.lifecycle.plugin_version().to_owned(),
            capabilities,
            cache_version: self.lifecycle.cache_version().map(str::to_owned),
        })
    }

    fn shutdown(&self, connection: &Arc<Connection>, identity: Arc<PluginIdentity>) -> Result<()> {
        connection.close();
        let ctx = PluginContext::new(
            Arc::clone(connection),
            identity,
            CancelToken::default(),
            None,
        );
        self.lifecycle.shutdown(&ctx)
    }

    fn notification(
        &self,
        connection: &Arc<Connection>,
        identity: &Arc<PluginIdentity>,
        resource_ctrl: &Sender<ResourceControlCmd>,
        channel_events: &Sender<ChannelEventCmd>,
        notice: RpcNotification,
    ) {
        #[derive(Deserialize)]
        struct Credit {
            ingest_id: u64,
            credits: u32,
        }
        #[derive(Deserialize)]
        struct YieldAck {
            seq: u64,
        }

        match notice.method.as_str() {
            CANCEL_REQUEST => {
                if let Ok(params) = params::<CancelParams>(notice.params) {
                    cancel_request(connection, params.request_id);
                }
            }
            "source.credit" => {
                if let Ok(credit) = params::<Credit>(notice.params) {
                    let mut state = connection.state.lock().unwrap();
                    if let Some(available) = state.credits.get_mut(&credit.ingest_id) {
                        *available = available.saturating_add(credit.credits);
                        connection.changed.notify_all();
                    }
                }
            }
            "source.release" => {
                if let (Some(source), Some(id)) =
                    (&self.source, notice.params["ingest_id"].as_u64())
                {
                    {
                        let state = connection.state.lock().unwrap();
                        if let Some(cancel) = state
                            .ingest_requests
                            .get(&id)
                            .and_then(|id| state.active.get(id))
                        {
                            cancel.cancel();
                            connection.changed.notify_all();
                        }
                    }
                    source.release_ingest(id);
                }
            }
            "host.yield_ack" => {
                if let Ok(ack) = params::<YieldAck>(notice.params) {
                    if connection.yield_ack.fetch_max(ack.seq, Ordering::AcqRel) < ack.seq {
                        let lifecycle = Arc::clone(&self.lifecycle);
                        thread::spawn(move || lifecycle.on_yield_ack(ack.seq));
                    }
                }
            }
            PLUGIN_RESOURCE_RESUME => {
                let _ = resource_ctrl.send(ResourceControlCmd::Resume {
                    params: notice.params,
                    identity: Arc::clone(identity),
                });
            }
            PLUGIN_CHANNEL_EVENT => {
                if let Ok(event_params) = params::<ChannelEventParams>(notice.params) {
                    let _ = channel_events.send(ChannelEventCmd::Event {
                        params: event_params,
                        identity: Arc::clone(identity),
                    });
                }
            }
            REACTIVE_SESSION_CLOSE => {
                if let Some(reactive) = &self.reactive {
                    if let Ok(close_params) = params::<ReactiveSessionCloseParams>(notice.params) {
                        let reactive = Arc::clone(reactive);
                        let ctx = PluginContext::new(
                            Arc::clone(connection),
                            Arc::clone(identity),
                            CancelToken::default(),
                            None,
                        );
                        thread::spawn(move || {
                            let _ = catch_unwind(AssertUnwindSafe(|| {
                                reactive.session_close(&ctx, close_params);
                            }));
                        });
                    }
                }
            }
            _ => {}
        }
    }

    fn start_request(
        self: &Arc<Self>,
        connection: &Arc<Connection>,
        identity: &Arc<PluginIdentity>,
        request: RpcRequest,
        frame: Frame,
        attachments: AttachmentMap,
    ) -> Result<()> {
        let ingest = if request.method == SOURCE_INGEST {
            match params::<SourceIngestParams>(request.params.clone()) {
                Ok(ingest) => Some((ingest.ingest_id, ingest.credit_window)),
                Err(error) => return reply(connection, request.id, Err(error)),
            }
        } else {
            None
        };

        let cancel = CancelToken::default();
        {
            let mut state = connection.state.lock().unwrap();
            ensure!(!state.closed, "plugin connection closed");
            if state.active.contains_key(&request.id) {
                return reply(
                    connection,
                    request.id,
                    Err(rpc_failure(
                        RpcError::INVALID_REQUEST,
                        "duplicate RPC request ID",
                    )),
                );
            }
            if state.active.len() >= MAX_ACTIVE_REQUESTS {
                return reply(
                    connection,
                    request.id,
                    Err(rpc_failure(
                        RpcError::INTERNAL_ERROR,
                        "too many active plugin requests",
                    )),
                );
            }
            if let Some((id, window)) = ingest {
                if state.credits.contains_key(&id) {
                    return reply(
                        connection,
                        request.id,
                        Err(rpc_failure(RpcError::INVALID_PARAMS, "duplicate ingest ID")),
                    );
                }
                state.credits.insert(id, window);
                state.ingest_requests.insert(id, request.id.clone());
            }
            state.active.insert(request.id.clone(), cancel.clone());
        }
        let ingest_id = ingest.map(|(id, _)| id);
        let ctx = PluginContext::new(
            Arc::clone(connection),
            Arc::clone(identity),
            cancel,
            ingest_id,
        );
        let server = Arc::clone(self);
        let handler_connection = Arc::clone(connection);
        let id = request.id.clone();
        let start_id = id.clone();
        let started = thread::Builder::new()
            .name("plugin-rpc-handler".into())
            .spawn(move || {
                // Retain the budget reservation until this message is done.
                let _frame = frame;
                let result = catch_unwind(AssertUnwindSafe(|| {
                    ctx.cancel_token().check()?;
                    server.dispatch(&ctx, request, attachments)
                }))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("plugin handler panicked")));

                let mut state = handler_connection.state.lock().unwrap();
                if let Some(id) = ingest_id {
                    state.credits.remove(&id);
                    state.ingest_requests.remove(&id);
                    handler_connection.changed.notify_all();
                }
                let closed = state.closed;
                state.active.remove(&id);
                drop(state);
                if !closed {
                    let result = ctx.cancel_token().check().and(result);
                    let response = rpc_response(id.clone(), result);
                    if let Err(error) = handler_connection.send(response) {
                        let _ = handler_connection.send_control(rpc_response(id, Err(error)));
                    }
                }
            });
        if let Err(error) = started {
            let mut state = connection.state.lock().unwrap();
            state.active.remove(&start_id);
            if let Some(id) = ingest_id {
                state.credits.remove(&id);
                state.ingest_requests.remove(&id);
            }
            return reply(connection, start_id, Err(error.into()));
        }
        Ok(())
    }

    fn dispatch(
        &self,
        ctx: &PluginContext,
        request: RpcRequest,
        attachments: AttachmentMap,
    ) -> Result<Value> {
        let cancel = ctx.cancel_token();
        let method = request.method.as_str();
        let input = request.params;
        match method {
            PLUGIN_CONFIGURE => {
                let config: PluginConfigureParams = params(input)?;
                let rev = config.config_rev;
                self.lifecycle.configure(ctx, config)?;
                ctx.cancel_token().check()?;
                ctx.update_config_rev(rev);
                value(())
            }
            PLUGIN_CONFIG_PANEL => {
                let panel_params = if input.is_null() {
                    PluginConfigPanelParams::default()
                } else {
                    params(input)?
                };
                value(self.lifecycle.config_panel(ctx, panel_params)?)
            }
            PLUGIN_HEALTH => value(self.lifecycle.health(ctx)?),
            HTTP_HANDLE => value(handler(&self.http, method)?.handle(ctx, params(input)?)?),
            TARGET_OPEN => {
                value(handler(&self.target, method)?.target_open(ctx, cancel, params(input)?)?)
            }
            TARGET_UPDATE_AXES => value(handler(&self.target, method)?.target_update_axes(
                ctx,
                cancel,
                params(input)?,
            )?),
            TARGET_FIT => {
                value(handler(&self.target, method)?.target_fit(ctx, cancel, params(input)?)?)
            }
            TARGET_SET => {
                value(handler(&self.target, method)?.target_set(ctx, cancel, params(input)?)?)
            }
            TARGET_SCORE => {
                value(handler(&self.target, method)?.target_score(ctx, cancel, params(input)?)?)
            }
            TARGET_CLOSE => {
                value(handler(&self.target, method)?.target_close(ctx, cancel, params(input)?)?)
            }
            CRAWLER_SCHEMA => value(handler(&self.crawler, method)?.schema(ctx, cancel)?),
            CRAWLER_VALIDATE => {
                value(handler(&self.crawler, method)?.validate(ctx, cancel, params(input)?)?)
            }
            CRAWLER_ENUMERATE => {
                value(handler(&self.crawler, method)?.enumerate(ctx, cancel, params(input)?)?)
            }
            CRAWLER_FETCH => {
                value(handler(&self.crawler, method)?.fetch(ctx, cancel, params(input)?)?)
            }
            SOURCE_SCHEMA => value(handler(&self.source, method)?.schema(ctx)?),
            SOURCE_VALIDATE => value(handler(&self.source, method)?.validate(ctx, params(input)?)?),
            SOURCE_INGEST => {
                value(handler(&self.source, method)?.ingest(ctx, cancel, params(input)?)?)
            }
            MEDIA_RESOLVE_STREAM => {
                value(handler(&self.source, method)?.resolve_stream(ctx, cancel, params(input)?)?)
            }
            MEDIA_DOWNLOAD => {
                value(handler(&self.source, method)?.download(ctx, cancel, params(input)?)?)
            }
            MEDIA_FETCH => {
                value(handler(&self.source, method)?.fetch(ctx, cancel, params(input)?)?)
            }
            ENRICH_BATCH => {
                let batch: EnrichBatchParams = params(input)?;
                let request_id = batch.request_id;
                let mut result = handler(&self.enricher, method)?.enrich(ctx, cancel, batch)?;
                for output in &mut result.results {
                    output.request_id = request_id;
                }
                value(result)
            }
            LAYOUT_PROJECT => value(handler(&self.layout, method)?.project(
                ctx,
                cancel,
                params(input)?,
                attachments,
            )?),
            LAYOUT_UNPROJECT => {
                value(handler(&self.layout, method)?.unproject(ctx, cancel, params(input)?)?)
            }
            REACTIVE_SESSION_OPEN => {
                value(handler(&self.reactive, method)?.session_open(ctx, params(input)?)?)
            }
            REACTIVE_CONTROLS => {
                value(handler(&self.reactive, method)?.controls(ctx, params(input)?)?)
            }
            REACTIVE_VIEWPORT_EVENT => value(handler(&self.reactive, method)?.viewport_event(
                ctx,
                cancel,
                params(input)?,
            )?),
            REACTIVE_TASK_CONTROL => {
                value(handler(&self.reactive, method)?.task_control(ctx, params(input)?)?)
            }
            ACTION_LIST => value(handler(&self.action, method)?.list(ctx)?),
            ACTION_STATE => value(handler(&self.action, method)?.state(ctx, params(input)?)?),
            ACTION_EXECUTE => {
                value(handler(&self.action, method)?.execute(ctx, cancel, params(input)?)?)
            }
            ACTION_CANCEL => value(handler(&self.action, method)?.cancel(ctx, params(input)?)?),
            _ => unsupported(method),
        }
    }
}

fn run_resource_control_loop(
    server: Arc<PluginServer>,
    connection: Arc<Connection>,
    rx: Receiver<ResourceControlCmd>,
) {
    while let Ok(cmd) = rx.recv() {
        if connection.state.lock().unwrap().closed {
            break;
        }
        match cmd {
            ResourceControlCmd::Shutdown => break,
            ResourceControlCmd::Pause {
                id,
                params: input,
                identity,
                cancel,
            } => {
                let ctx = PluginContext::new(Arc::clone(&connection), identity, cancel, None);
                let result = catch_unwind(AssertUnwindSafe(|| {
                    ctx.cancel_token().check()?;
                    let pause_params: ResourcePauseParams = params(input)?;
                    value(server.lifecycle.on_resource_pause(&ctx, pause_params)?)
                }))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("resource pause handler panicked")));
                let closed = {
                    let mut state = connection.state.lock().unwrap();
                    state.active.remove(&id);
                    state.closed
                };
                if !closed {
                    let result = ctx.cancel_token().check().and(result);
                    let _ = connection.send_control_reliable(rpc_response(id, result));
                }
            }
            ResourceControlCmd::Reclaim {
                id,
                params: input,
                identity,
                cancel,
            } => {
                let ctx = PluginContext::new(Arc::clone(&connection), identity, cancel, None);
                let result = catch_unwind(AssertUnwindSafe(|| {
                    ctx.cancel_token().check()?;
                    let reclaim_params: ResourceReclaimParams = params(input)?;
                    value(server.lifecycle.on_resource_reclaim(&ctx, reclaim_params)?)
                }))
                .unwrap_or_else(|_| Err(anyhow::anyhow!("resource reclaim handler panicked")));
                let closed = {
                    let mut state = connection.state.lock().unwrap();
                    state.active.remove(&id);
                    state.closed
                };
                if !closed {
                    let result = ctx.cancel_token().check().and(result);
                    let _ = connection.send_control_reliable(rpc_response(id, result));
                }
            }
            ResourceControlCmd::Resume {
                params: input,
                identity,
            } => {
                if connection.state.lock().unwrap().closed {
                    continue;
                }
                if let Ok(resume_params) = params::<ResourceResumeParams>(input) {
                    let ctx = PluginContext::new(
                        Arc::clone(&connection),
                        identity,
                        CancelToken::default(),
                        None,
                    );
                    let _ = catch_unwind(AssertUnwindSafe(|| {
                        server.lifecycle.on_resource_resume(&ctx, resume_params);
                    }));
                }
            }
        }
    }
}

fn run_channel_event_loop(
    server: Arc<PluginServer>,
    connection: Arc<Connection>,
    rx: Receiver<ChannelEventCmd>,
) {
    while let Ok(cmd) = rx.recv() {
        if connection.state.lock().unwrap().closed {
            break;
        }
        let ChannelEventCmd::Event { params, identity } = cmd else {
            break;
        };
        let ctx = PluginContext::new(
            Arc::clone(&connection),
            identity,
            CancelToken::default(),
            None,
        );
        let _ = catch_unwind(AssertUnwindSafe(|| {
            server.lifecycle.on_channel_event(&ctx, params);
        }));
    }
}

fn cancel_request(connection: &Connection, id: RpcId) {
    if let Some(cancel) = connection.state.lock().unwrap().active.get(&id) {
        cancel.cancel();
        connection.changed.notify_all();
    }
}

fn take_attachments(buffer: &mut HashMap<u64, AttachmentMap>, id: &RpcId) -> AttachmentMap {
    match id {
        RpcId::Number(id) => buffer.remove(id).unwrap_or_default(),
        RpcId::String(_) => AttachmentMap::default(),
    }
}

fn handler<'a, T: ?Sized>(handler: &'a Option<Arc<T>>, method: &str) -> Result<&'a T> {
    match handler.as_deref() {
        Some(handler) => Ok(handler),
        None => unsupported(method),
    }
}

fn params<T: DeserializeOwned>(input: Value) -> Result<T> {
    serde_json::from_value(input)
        .map_err(|error| rpc_failure(RpcError::INVALID_PARAMS, error.to_string()))
}

fn value(result: impl Serialize) -> Result<Value> {
    Ok(serde_json::to_value(result)?)
}

fn reply(connection: &Connection, id: RpcId, result: Result<Value>) -> Result<()> {
    connection.send_control(rpc_response(id, result))
}

fn rpc_response(id: RpcId, result: Result<Value>) -> RpcMessage {
    let response = match result {
        Ok(value) => RpcResponse::ok(id, value),
        Err(error) => {
            let code = error
                .downcast_ref::<RpcFailure>()
                .map_or(RpcError::INTERNAL_ERROR, |error| error.code);
            RpcResponse::err(id, RpcError::new(code, format!("{error:#}")))
        }
    };
    RpcMessage::Response(response)
}

fn write_messages(
    mut writer: impl Write,
    messages: Receiver<Outgoing>,
    priority: Receiver<RpcMessage>,
) -> Result<()> {
    loop {
        select_biased! {
            recv(priority) -> message => {
                write_json_rpc(&mut writer, &message.context("plugin connection closed")?)?;
            }
            recv(messages) -> message => {
                match message {
                    Ok(Outgoing::Message(packet)) => write_frame(&mut writer, FrameKind::JsonRpc, &packet.payload)?,
                    Ok(Outgoing::Close) | Err(_) => break,
                }
            }
        }
    }
    writer.flush().context("flush plugin connection")
}
