use std::net::TcpListener;

use serde_json::json;
use spatial_sdk::protocol::*;
use spatial_sdk::{cleanup_old_cache_versions, connect_tcp};

#[test]
fn tcp_authentication_is_the_first_frame() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let client = connect_tcp(listener.local_addr().unwrap(), "one-time-token").unwrap();
    let (mut host, _) = listener.accept().unwrap();
    host.set_read_timeout(Some(std::time::Duration::from_secs(2)))
        .unwrap();
    let received = read_frame(&mut host, None)
        .unwrap()
        .unwrap()
        .decode_json_rpc()
        .unwrap();
    assert_eq!(
        received,
        RpcMessage::Notification(RpcNotification::new(
            "plugin.auth",
            json!({ "token": "one-time-token" })
        )),
    );
    drop(client);
}

#[test]
fn cleans_superseded_cache_entries_and_keeps_current_version() {
    let cache = tempfile::tempdir().unwrap();
    let elsewhere = tempfile::tempdir().unwrap();
    let root = cache.path();
    std::fs::create_dir(root.join("2")).unwrap();
    std::fs::create_dir(root.join("1")).unwrap();
    std::fs::write(root.join("1/file"), b"old").unwrap();
    std::fs::write(root.join("legacy"), b"old").unwrap();
    std::fs::write(elsewhere.path().join("keep"), b"current").unwrap();
    #[cfg(unix)]
    std::os::unix::fs::symlink(elsewhere.path(), root.join("old-link")).unwrap();

    assert!(cleanup_old_cache_versions(root, "../other").is_err());
    let expected = if cfg!(unix) { 3 } else { 2 };
    assert_eq!(cleanup_old_cache_versions(root, "2").unwrap(), expected);
    assert_eq!(cleanup_old_cache_versions(root, "2").unwrap(), 0);
    assert!(root.join("2").is_dir());
    assert!(elsewhere.path().join("keep").is_file());
}

#[cfg(unix)]
mod unix {
    use std::net::Shutdown;
    use std::os::unix::net::UnixStream;
    use std::sync::mpsc;
    use std::thread;
    use std::time::Duration;

    use serde_json::{json, Value};
    use spatial_sdk::protocol::content::methods::*;
    use spatial_sdk::protocol::*;
    use spatial_sdk::*;

    /// Ends a hung test. Every wait expects an answer, so the length costs
    /// nothing, and a busy machine can take seconds over a large frame.
    const WAIT: Duration = Duration::from_secs(30);

    struct Session {
        stream: UnixStream,
        server: thread::JoinHandle<Result<()>>,
    }

    impl Session {
        fn spawn(server: PluginServer) -> Self {
            let (stream, peer) = UnixStream::pair().unwrap();
            stream.set_read_timeout(Some(WAIT)).unwrap();
            let reader = peer.try_clone().unwrap();
            let server = thread::spawn(move || server.run_over_streams(reader, peer));
            Self { stream, server }
        }

        fn send(&mut self, message: RpcMessage) {
            write_json_rpc(&mut self.stream, &message).unwrap();
        }

        fn request(&mut self, id: u64, method: &str, params: Value) {
            self.send(RpcMessage::Request(RpcRequest::new(id, method, params)));
        }

        fn notify(&mut self, method: &str, params: Value) {
            self.send(RpcMessage::Notification(RpcNotification::new(
                method, params,
            )));
        }

        fn next(&mut self) -> RpcMessage {
            read_frame(&mut self.stream, None)
                .unwrap()
                .unwrap()
                .decode_json_rpc()
                .unwrap()
        }

        fn response(&mut self, id: u64) -> RpcResponse {
            let RpcMessage::Response(response) = self.next() else {
                panic!("expected response")
            };
            assert_eq!(response.id, RpcId::Number(id));
            response
        }

        fn ok(&mut self, id: u64) -> Value {
            let response = self.response(id);
            assert_eq!(response.error, None);
            response.result.unwrap_or(Value::Null)
        }

        fn finish(mut self) {
            self.request(900, PLUGIN_SHUTDOWN, Value::Null);
            self.ok(900);
            self.stream.shutdown(Shutdown::Both).unwrap();
            self.server.join().unwrap().unwrap();
        }
    }

    struct Lifecycle;

    impl PluginLifecycle for Lifecycle {
        fn plugin_version(&self) -> &str {
            "1.2.3"
        }

        fn capabilities(&self) -> Vec<String> {
            vec!["enricher".into(), "layout".into()]
        }

        fn cache_version(&self) -> Option<&str> {
            Some("4")
        }

        fn configure(&self, ctx: &PluginContext, params: PluginConfigureParams) -> Result<()> {
            assert_eq!(ctx.plugin_id(), "builtin:test");
            assert_eq!(ctx.alias(), "test");
            assert_eq!(ctx.plugin_dir(), std::path::Path::new("/plugin"));
            assert_eq!(ctx.data_dir(), std::path::Path::new("/data"));
            assert_eq!(params.config_rev, 18);
            Ok(())
        }

        fn health(&self, ctx: &PluginContext) -> Result<PluginHealthResult> {
            Ok(PluginHealthResult {
                ok: ctx.config_rev() == 18 && ctx.last_yield_ack() == 6,
                message: None,
            })
        }
    }

    struct Discovery;
    impl CrawlerHandler for Discovery {
        fn schema(&self, _: &PluginContext, _: &CancelToken) -> Result<api::SourceSchema> {
            unreachable!()
        }
        fn validate(
            &self,
            _: &PluginContext,
            _: &CancelToken,
            p: CrawlerValidateParams,
        ) -> Result<CrawlerValidateResult> {
            Ok(CrawlerValidateResult {
                valid: true,
                normalized: p.config,
                uses_query: false,
                error: None,
                summary: String::new(),
                display_identity: String::new(),
            })
        }
        fn enumerate(
            &self,
            _: &PluginContext,
            _: &CancelToken,
            _: CrawlerEnumerateParams,
        ) -> Result<CrawlerEnumerateResult> {
            unreachable!()
        }
        fn fetch(
            &self,
            _: &PluginContext,
            _: &CancelToken,
            _: CrawlerFetchParams,
        ) -> Result<CrawlerFetchResult> {
            unreachable!()
        }
    }
    #[test]
    fn discovery_capability_only_with_handler_and_distinct_rpc() {
        for present in [false, true] {
            let server = PluginServer::new(Lifecycle);
            let mut session = Session::spawn(if present {
                server.with_crawler(Discovery)
            } else {
                server
            });
            session.request(1,PLUGIN_HELLO,json!({"protocol_version":PROTOCOL_VERSION,"host_version":"test","plugin_id":"builtin:test","alias":"test","data_dir":"/data"}));
            let hello: PluginHelloResult = serde_json::from_value(session.ok(1)).unwrap();
            assert_eq!(
                hello
                    .capabilities
                    .iter()
                    .any(|c| c == PLUGIN_CAPABILITY_IMAGE_CRAWLER),
                present
            );
            assert!(!hello
                .capabilities
                .iter()
                .any(|c| c == PLUGIN_CAPABILITY_SOURCE));
            session.request(2, CRAWLER_VALIDATE, json!({"config":{}}));
            if present {
                assert_eq!(session.ok(2)["valid"], true)
            } else {
                assert!(session.response(2).error.is_some())
            }
            session.finish();
        }
    }

    struct Echo;
    impl EnricherHandler for Echo {
        fn enrich(
            &self,
            _: &PluginContext,
            _: &CancelToken,
            batch: EnrichBatchParams,
        ) -> Result<EnrichBatchResult> {
            let results = batch
                .items
                .iter()
                .map(|item| item_result(item).with_score("warm", 0.25))
                .collect();
            Ok(EnrichBatchResult {
                results,
                ..EnrichBatchResult::default()
            })
        }
    }

    struct Project;
    impl LayoutHandler for Project {
        fn project(
            &self,
            _: &PluginContext,
            _: &CancelToken,
            params: LayoutProjectParams,
            attachments: AttachmentMap,
        ) -> Result<LayoutProjectResult> {
            let numeric = attachments.numeric(&params.facet_columns[0])?;
            assert_eq!(numeric[1], None);
            assert_eq!(
                attachments.categorical(&params.facet_columns[1])?,
                [Some("a"), None]
            );
            assert_eq!(
                attachments.categorical(&params.facet_columns[2])?,
                [None, Some("b")]
            );
            Ok(LayoutProjectResult {
                frame_id: params.layout_id,
                points: vec![LayoutPointOutput {
                    item_id: params.item_ids[0],
                    position: [numeric[0].unwrap(), 0., 0.],
                    metric_position: None,
                    group: None,
                    coordinate_labels: [None, None, None],
                    semantic_target_eligible: false,
                    mutable_position: false,
                }],
                ..LayoutProjectResult::default()
            })
        }
    }

    fn batch() -> Value {
        json!({
            "enricher_id": "test", "request_id": 500, "items": [{
                "item_id": 91, "item_key": "plugin:builtin:test:91", "item_rev": 2, "gen": "gen-2",
                "repr": {"role": "primary", "mime": "text/plain", "access": {"kind": "inline_text", "text": "hi"}}
            }]
        })
    }

    fn projection(id: u64) -> Value {
        json!({
            "layout_id": format!("layout-{id}"),
            "item_ids": [id, id + 1], "offset": 0, "limit": 2,
            "facet_columns": [
                {"encoding": "numeric_f32", "key": "size", "display_name": "Size", "attachment_id": 0, "len": 2},
                {"encoding": "categorical", "key": "name", "display_name": "Name", "dict": ["a"], "codes_attachment_id": 1, "null_code": 99, "len": 2},
                {"encoding": "categorical_inline", "key": "label", "display_name": "Label", "dict": ["b"], "codes": [99, 0], "null_code": 99}
            ]
        })
    }

    #[test]
    fn lifecycle_enrich_and_interleaved_layout_attachments_round_trip() {
        let server = PluginServer::new(Lifecycle)
            .with_identity(PluginIdentity {
                plugin_dir: "/plugin".into(),
                ..PluginIdentity::default()
            })
            .with_enricher(Echo)
            .with_layout(Project);
        let mut session = Session::spawn(server);
        session.request(1, PLUGIN_HELLO, json!({
            "protocol_version": PROTOCOL_VERSION, "host_version": "test", "plugin_id": "builtin:test", "alias": "test", "data_dir": "/data"
        }));
        let hello: PluginHelloResult = serde_json::from_value(session.ok(1)).unwrap();
        assert_eq!(hello.plugin_version, "1.2.3");
        assert_eq!(hello.capabilities, ["enricher", "layout"]);
        assert_eq!(hello.cache_version.as_deref(), Some("4"));
        session.request(2, PLUGIN_CONFIGURE, json!({"config_rev": 18}));
        session.ok(2);
        session.notify("host.yield_ack", json!({"seq": 6}));
        session.request(3, PLUGIN_HEALTH, Value::Null);
        assert_eq!(session.ok(3), json!({"ok": true}));
        session.request(4, ENRICH_BATCH, batch());
        let enriched: EnrichBatchResult = serde_json::from_value(session.ok(4)).unwrap();
        let item = &enriched.results[0];
        assert_eq!(
            (item.item_id, item.request_id, item.gen.as_str()),
            (91, 500, "gen-2")
        );
        assert_eq!(item.scores["warm"], 0.25);

        for id in [42, 43] {
            write_binary_attachment(
                &mut session.stream,
                id,
                0,
                &encode_f32_le(&[id as f32, f32::NAN]),
            )
            .unwrap();
        }
        session.request(7, PLUGIN_HEARTBEAT, Value::Null);
        session.ok(7);
        for id in [43, 42] {
            write_binary_attachment(&mut session.stream, id, 1, &encode_u32_le(&[0, 99])).unwrap();
            session.request(id, LAYOUT_PROJECT, projection(id));
        }
        let mut seen = Vec::new();
        for _ in 0..2 {
            let RpcMessage::Response(response) = session.next() else {
                panic!("expected layout response")
            };
            let id = response.id.as_u64().unwrap();
            let projected: LayoutProjectResult =
                serde_json::from_value(response.result.unwrap()).unwrap();
            assert_eq!(projected.points[0].item_id, id);
            assert_eq!(projected.points[0].position, [id as f32, 0.0, 0.0]);
            seen.push(id);
        }
        seen.sort_unstable();
        assert_eq!(seen, [42, 43]);
        session.finish();
    }

    struct Slow(mpsc::Sender<()>);
    impl EnricherHandler for Slow {
        fn enrich(
            &self,
            _: &PluginContext,
            cancel: &CancelToken,
            _: EnrichBatchParams,
        ) -> Result<EnrichBatchResult> {
            self.0.send(())?;
            for _ in 0..500 {
                cancel.check()?;
                thread::sleep(Duration::from_millis(10));
            }
            panic!("request was never cancelled")
        }
    }

    #[test]
    fn heartbeat_and_cancellation_pass_an_active_handler() {
        let (started, wait) = mpsc::channel();
        let mut session = Session::spawn(PluginServer::new(Lifecycle).with_enricher(Slow(started)));
        session.request(1, ENRICH_BATCH, batch());
        wait.recv_timeout(WAIT).unwrap();
        session.request(2, PLUGIN_HEARTBEAT, Value::Null);
        session.ok(2);
        session.notify(CANCEL_REQUEST, json!({"request_id": 1}));
        assert_eq!(session.response(1).error.unwrap().code, RpcError::CANCELLED);
        session.finish();
    }

    struct Source;
    impl SourceHandler for Source {
        fn ingest(
            &self,
            ctx: &PluginContext,
            _: &CancelToken,
            params: SourceIngestParams,
        ) -> Result<()> {
            for seq in [0, 1] {
                ctx.send_source_items(SourceItemsBatchParams {
                    ingest_id: params.ingest_id,
                    seq,
                    items: Vec::new(),
                    removals: Vec::new(),
                    progress_message: None,
                    warnings: Vec::new(),
                    complete: seq == 1,
                })?;
            }
            Ok(())
        }
    }

    fn expect_items(session: &mut Session, seq: u64) {
        let RpcMessage::Notification(notification) = session.next() else {
            panic!("expected source items")
        };
        assert_eq!(notification.method, SOURCE_ITEMS);
        assert_eq!(notification.params["seq"], seq);
    }

    #[test]
    fn source_ingest_waits_for_its_own_credit_and_can_be_cancelled() {
        let mut session = Session::spawn(PluginServer::new(Lifecycle).with_source(Source));
        session.request(
            1,
            SOURCE_INGEST,
            json!({"ingest_id": 9, "entries": [], "credit_window": 1}),
        );
        expect_items(&mut session, 0);

        session.notify("source.credit", json!({"ingest_id": 8, "credits": 1}));
        session.request(2, PLUGIN_HEARTBEAT, Value::Null);
        session.ok(2);

        session.notify("source.credit", json!({"ingest_id": 9, "credits": 1}));
        expect_items(&mut session, 1);
        session.ok(1);

        session.request(
            3,
            SOURCE_INGEST,
            json!({"ingest_id": 10, "entries": [], "credit_window": 1}),
        );
        expect_items(&mut session, 0);
        session.notify(CANCEL_REQUEST, json!({"request_id": 3}));
        assert_eq!(session.response(3).error.unwrap().code, RpcError::CANCELLED);
        session.finish();
    }
    /// Returns a reply over the frame limit unless asked for one item.
    struct Bulky;
    impl LayoutHandler for Bulky {
        fn project(
            &self,
            _: &PluginContext,
            _: &CancelToken,
            params: LayoutProjectParams,
            _: AttachmentMap,
        ) -> Result<LayoutProjectResult> {
            let summary = if params.limit > 1 {
                "x".repeat(MAX_FRAME_BYTES)
            } else {
                String::new()
            };
            Ok(LayoutProjectResult {
                frame_id: params.layout_id,
                summary,
                ..LayoutProjectResult::default()
            })
        }
    }

    #[test]
    fn an_oversized_reply_reports_a_typed_frame_error() {
        let server = PluginServer::new(Lifecycle)
            .with_identity(PluginIdentity {
                plugin_dir: "/plugin".into(),
                ..PluginIdentity::default()
            })
            .with_layout(Bulky);
        let mut session = Session::spawn(server);
        session.request(1, PLUGIN_HELLO, json!({
            "protocol_version": PROTOCOL_VERSION, "host_version": "test", "plugin_id": "builtin:test", "alias": "test", "data_dir": "/data"
        }));
        session.ok(1);
        session.request(2, PLUGIN_CONFIGURE, json!({"config_rev": 18}));
        session.ok(2);
        let layout = |limit: usize| json!({"layout_id": "bulky", "item_ids": [1, 2], "offset": 0, "limit": limit});
        session.request(3, LAYOUT_PROJECT, layout(2));
        let error = session.response(3).error.unwrap();
        assert_eq!(error.code, RpcError::FRAME_TOO_LARGE);
        assert!(error.message.contains("exceeds maximum payload size"));
        session.request(4, LAYOUT_PROJECT, layout(1));
        assert_eq!(session.ok(4)["frame_id"], "bulky");
        session.finish();
    }

    #[test]
    fn resource_lease_guard_renews_updates_and_releases_even_when_cancelled() {
        struct LeaseWorker(mpsc::Sender<()>);
        impl ActionHandler for LeaseWorker {
            fn execute(
                &self,
                ctx: &PluginContext,
                cancel: &CancelToken,
                _: ActionExecuteParams,
            ) -> Result<ActionExecuteResult> {
                assert!(ctx.host_supports("resource_scheduler_v1"));
                let mut guard = ctx.acquire_resource_guard(ResourceAcquireParams {
                    demand: ResourceDemand {
                        vram_mib: 2048,
                        ..Default::default()
                    },
                    priority: ResourcePriority::Active,
                    ttl_ms: 3_000,
                    ..Default::default()
                })?;
                assert_eq!(guard.lease_id(), "rlease-01");
                // Wait for at least one automatic renewal and update.
                self.0.send(())?;
                while !cancel.is_cancelled() {
                    thread::sleep(Duration::from_millis(10));
                }
                let updated = guard.update(ResourceUpdateParams {
                    lease_id: String::new(),
                    demand: ResourceDemand {
                        vram_mib: 1024,
                        ..Default::default()
                    },
                    label: Some("shrunk".into()),
                    wait_timeout_ms: 5_000,
                    ttl_ms: 60_000,
                    viewer_yield: ViewerYieldPolicy::IfNeeded,
                })?;
                assert_eq!(updated.status, ResourceAcquireStatus::Granted);
                guard.set_retained_on_release(512, 0);
                // Dropping guard while `cancel.is_cancelled()` is true must still release!
                drop(guard);
                Ok(ActionExecuteResult::default())
            }
        }

        let (acquired_tx, acquired_rx) = mpsc::channel();
        let mut session =
            Session::spawn(PluginServer::new(Lifecycle).with_action(LeaseWorker(acquired_tx)));
        session.request(
            1,
            PLUGIN_HELLO,
            json!({
                "protocol_version": PROTOCOL_VERSION,
                "host_version": "test",
                "plugin_id": "builtin:test",
                "alias": "test",
                "data_dir": "/data",
                "host_capabilities": ["resource_scheduler_v1"],
            }),
        );
        let hello: PluginHelloResult = serde_json::from_value(session.ok(1)).unwrap();
        assert!(hello.capabilities.contains(&"action".to_owned()));

        session.request(
            2,
            ACTION_EXECUTE,
            json!({ "action_id": "run", "job_id": "j1" }),
        );

        // Expect host.resource_acquire.
        let RpcMessage::Request(acq_req) = session.next() else {
            panic!("expected host.resource_acquire");
        };
        assert_eq!(acq_req.method, HOST_RESOURCE_ACQUIRE);
        session.send(RpcMessage::Response(RpcResponse::ok(
            acq_req.id,
            json!({
                "status": "granted",
                "lease_id": "rlease-01",
                "expires_in_ms": 3000,
                "granted": { "vram_mib": 2048 },
                "snapshot": {}
            }),
        )));
        acquired_rx.recv_timeout(WAIT).unwrap();

        // Wait for background auto-renewal (~1 s for ttl_ms = 3000).
        let RpcMessage::Request(renew_req) = session.next() else {
            panic!("expected host.resource_renew");
        };
        assert_eq!(renew_req.method, HOST_RESOURCE_RENEW);
        assert_eq!(renew_req.params["lease_id"], "rlease-01");
        session.send(RpcMessage::Response(RpcResponse::ok(
            renew_req.id,
            json!({ "ok": true, "expires_in_ms": 3000, "state": "active" }),
        )));

        // Cancel the handler RPC; guard.update and Drop release must still complete cleanly.
        session.notify(CANCEL_REQUEST, json!({ "request_id": 2 }));

        let RpcMessage::Request(upd_req) = session.next() else {
            panic!("expected host.resource_update");
        };
        assert_eq!(upd_req.method, HOST_RESOURCE_UPDATE);
        assert_eq!(upd_req.params["lease_id"], "rlease-01");
        session.send(RpcMessage::Response(RpcResponse::ok(
            upd_req.id,
            json!({
                "status": "granted",
                "lease_id": "rlease-01",
                "expires_in_ms": 60000,
                "granted": { "vram_mib": 1024 },
                "snapshot": {}
            }),
        )));

        let RpcMessage::Request(rel_req) = session.next() else {
            panic!("expected host.resource_release on drop");
        };
        assert_eq!(rel_req.method, HOST_RESOURCE_RELEASE);
        assert_eq!(rel_req.params["lease_id"], "rlease-01");
        assert_eq!(rel_req.params["retained_vram_mib"], 512);
        session.send(RpcMessage::Response(RpcResponse::ok(
            rel_req.id,
            json!({ "released": true }),
        )));

        let action_resp = session.response(2);
        assert_eq!(action_resp.error.unwrap().code, RpcError::CANCELLED);
        session.finish();
    }

    #[test]
    fn cancelled_acquire_forwards_cancel_and_auto_releases_late_grant() {
        struct Waiter;
        impl ActionHandler for Waiter {
            fn execute(
                &self,
                ctx: &PluginContext,
                _: &CancelToken,
                _: ActionExecuteParams,
            ) -> Result<ActionExecuteResult> {
                let _ = ctx.acquire_resource(ResourceAcquireParams {
                    demand: ResourceDemand {
                        vram_mib: 4096,
                        ..Default::default()
                    },
                    wait_timeout_ms: 15_000,
                    ..Default::default()
                })?;
                Ok(ActionExecuteResult::default())
            }
        }

        let mut session = Session::spawn(PluginServer::new(Lifecycle).with_action(Waiter));
        session.request(
            1,
            ACTION_EXECUTE,
            json!({ "action_id": "wait", "job_id": "j2" }),
        );
        let RpcMessage::Request(acq_req) = session.next() else {
            panic!("expected host.resource_acquire");
        };
        assert_eq!(acq_req.method, HOST_RESOURCE_ACQUIRE);

        // Cancel handler while acquire is waiting.
        session.notify(CANCEL_REQUEST, json!({ "request_id": 1 }));

        // Expect forwarded $/cancelRequest for the outbound acquire RPC id, plus handler CANCELLED reply.
        let mut saw_cancel_forward = false;
        let mut saw_handler_reply = false;
        while !(saw_cancel_forward && saw_handler_reply) {
            match session.next() {
                RpcMessage::Notification(n) if n.method == CANCEL_REQUEST => {
                    assert_eq!(
                        n.params["request_id"],
                        serde_json::to_value(&acq_req.id).unwrap()
                    );
                    saw_cancel_forward = true;
                }
                RpcMessage::Response(r) if r.id == RpcId::Number(1) => {
                    assert_eq!(r.error.unwrap().code, RpcError::CANCELLED);
                    saw_handler_reply = true;
                }
                other => panic!("unexpected message: {other:?}"),
            }
        }

        // Simulate a late host Granted response racing with $/cancelRequest -> SDK must auto-release!
        session.send(RpcMessage::Response(RpcResponse::ok(
            acq_req.id,
            json!({
                "status": "granted",
                "lease_id": "rlease-late-99",
                "expires_in_ms": 60000,
                "granted": { "vram_mib": 4096, "gpu_index": 1 },
                "snapshot": {}
            }),
        )));

        let RpcMessage::Request(auto_rel) = session.next() else {
            panic!("expected automatic host.resource_release for late grant");
        };
        assert_eq!(auto_rel.method, HOST_RESOURCE_RELEASE);
        assert_eq!(auto_rel.params["lease_id"], "rlease-late-99");
        assert_eq!(auto_rel.params["gpu_index"], 1);
        session.finish();
    }

    #[test]
    fn resource_control_bypasses_max_active_requests_and_serializes_in_order() {
        use std::sync::{Arc, Mutex};

        struct CtrlLifecycle {
            events: Arc<Mutex<Vec<String>>>,
        }
        impl PluginLifecycle for CtrlLifecycle {
            fn plugin_version(&self) -> &str {
                "0.1.0"
            }
            fn capabilities(&self) -> Vec<String> {
                vec![
                    PLUGIN_CAPABILITY_RESOURCE_PAUSE.into(),
                    PLUGIN_CAPABILITY_RESOURCE_RECLAIM.into(),
                    PLUGIN_CAPABILITY_CONFIG_PANEL.into(),
                ]
            }
            fn on_resource_pause(
                &self,
                _: &PluginContext,
                params: ResourcePauseParams,
            ) -> Result<ResourcePauseResult> {
                thread::sleep(Duration::from_millis(30));
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("pause:{}", params.seq));
                Ok(ResourcePauseResult {
                    paused: true,
                    retained_vram_mib: 0,
                    retained_ram_mib: 0,
                    message: None,
                })
            }
            fn on_resource_resume(&self, _: &PluginContext, params: ResourceResumeParams) {
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("resume:{}", params.seq));
            }
            fn on_resource_reclaim(
                &self,
                _: &PluginContext,
                params: ResourceReclaimParams,
            ) -> Result<ResourceReclaimResult> {
                self.events
                    .lock()
                    .unwrap()
                    .push(format!("reclaim:{}", params.gpu_index));
                Ok(ResourceReclaimResult {
                    released_vram_mib: 1024,
                    retained_vram_mib: 0,
                    retained_ram_mib: 0,
                    retry_after_ms: None,
                    message: None,
                })
            }
        }

        struct Blocker(mpsc::Sender<()>);
        impl EnricherHandler for Blocker {
            fn enrich(
                &self,
                _: &PluginContext,
                cancel: &CancelToken,
                _: EnrichBatchParams,
            ) -> Result<EnrichBatchResult> {
                let _ = self.0.send(());
                while !cancel.is_cancelled() {
                    thread::sleep(Duration::from_millis(10));
                }
                cancel.check()?;
                Ok(EnrichBatchResult::default())
            }
        }

        let events = Arc::new(Mutex::new(Vec::new()));
        let (started_tx, started_rx) = mpsc::channel();
        let mut session = Session::spawn(
            PluginServer::new(CtrlLifecycle {
                events: Arc::clone(&events),
            })
            .with_enricher(Blocker(started_tx)),
        );

        // Fill all 64 normal MAX_ACTIVE_REQUESTS slots.
        for id in 1..=64 {
            session.request(id, ENRICH_BATCH, batch());
        }
        for _ in 0..64 {
            started_rx.recv_timeout(WAIT).unwrap();
        }
        // 65th normal request hits MAX_ACTIVE_REQUESTS.
        session.request(65, ENRICH_BATCH, batch());
        assert!(session
            .response(65)
            .error
            .unwrap()
            .message
            .contains("too many active"));

        // Pause, resume, and reclaim must bypass MAX_ACTIVE_REQUESTS and execute strictly in order!
        session.request(
            100,
            PLUGIN_RESOURCE_PAUSE,
            json!({ "seq": 1, "lease_ids": ["r1"], "reason": "preempt", "preempted_by": "other" }),
        );
        session.notify(
            PLUGIN_RESOURCE_RESUME,
            json!({ "seq": 2, "lease_ids": ["r1"], "reason": "done" }),
        );
        session.request(
            101,
            PLUGIN_RESOURCE_RECLAIM,
            json!({ "gpu_index": 0, "reason": "idle", "requested_by": "other", "urgent": true }),
        );

        let pause_ok = session.ok(100);
        assert_eq!(pause_ok["paused"], true);
        let reclaim_ok = session.ok(101);
        assert_eq!(reclaim_ok["released_vram_mib"], 1024);

        assert_eq!(
            *events.lock().unwrap(),
            vec!["pause:1", "resume:2", "reclaim:0"]
        );

        session.finish();
    }

    #[test]
    fn reactive_handler_unproject_default_and_host_callbacks_round_trip() {
        struct DemoReactive(mpsc::Sender<String>);
        impl ReactiveHandler for DemoReactive {
            fn session_open(
                &self,
                ctx: &PluginContext,
                params: ReactiveSessionOpenParams,
            ) -> Result<ReactivePanelState> {
                ctx.update_reactive_panel(ReactivePanelUpdateParams {
                    session_id: params.session_id,
                    reactive_id: params.reactive_id,
                    state: ReactivePanelState {
                        dwell_armed: Some(true),
                        ..Default::default()
                    },
                })?;
                Ok(ReactivePanelState {
                    dwell_armed: Some(true),
                    dwell_ms: Some(1200),
                    ..Default::default()
                })
            }

            fn viewport_event(
                &self,
                ctx: &PluginContext,
                _: &CancelToken,
                params: ViewportEventParams,
            ) -> Result<ViewportEventAck> {
                let detached = ctx.detached();
                let _ = detached.unproject(HostUnprojectParams {
                    session_id: params.session_id.clone(),
                    coord_revision: params.coord_revision,
                    position_cube: params.target_cube,
                    hint: None,
                    k: 4,
                    neighbor_metric: NeighborMetric::Cube3d,
                    nullspace_prior: NullspacePrior::LocalKnn,
                    include_embedding: false,
                    include_neighbor_embeddings: false,
                    include_facets: false,
                    facet_keys: Vec::new(),
                })?;
                Ok(ViewportEventAck {
                    accepted: true,
                    job_id: Some("job-7".into()),
                    reason: None,
                })
            }

            fn session_close(&self, _: &PluginContext, params: ReactiveSessionCloseParams) {
                let _ = self.0.send(params.session_id);
            }
        }

        let (closed_tx, closed_rx) = mpsc::channel();
        let mut session = Session::spawn(
            PluginServer::new(Lifecycle)
                .with_layout(Project)
                .with_reactive(DemoReactive(closed_tx)),
        );
        session.request(
            1,
            PLUGIN_HELLO,
            json!({
                "protocol_version": PROTOCOL_VERSION,
                "host_version": "test",
                "plugin_id": "builtin:test",
                "alias": "test",
                "data_dir": "/data",
            }),
        );
        let hello: PluginHelloResult = serde_json::from_value(session.ok(1)).unwrap();
        assert!(hello
            .capabilities
            .contains(&PLUGIN_CAPABILITY_REACTIVE.to_owned()));

        // Default LayoutHandler::unproject returns UNPROJECT_UNSUPPORTED.
        session.request(
            2,
            LAYOUT_UNPROJECT,
            json!({
                "session": 1,
                "layout_id": "demo",
                "frame_id": "f1",
                "coord_revision": 1,
                "position_cube": [0.0, 0.0, 0.0],
            }),
        );
        assert_eq!(
            session.response(2).error.unwrap().code,
            RpcError::UNPROJECT_UNSUPPORTED
        );

        // Default plugin.config_panel returns null.
        session.request(3, PLUGIN_CONFIG_PANEL, json!({ "settings": {} }));
        assert_eq!(session.ok(3), Value::Null);

        // reactive.session_open pushes host.reactive_panel_update notification then returns state.
        session.request(
            4,
            REACTIVE_SESSION_OPEN,
            json!({ "session_id": "s1", "reactive_id": "live" }),
        );
        let RpcMessage::Notification(panel_push) = session.next() else {
            panic!("expected host.reactive_panel_update notification");
        };
        assert_eq!(panel_push.method, HOST_REACTIVE_PANEL_UPDATE);
        assert_eq!(panel_push.params["dwell_armed"], true);
        let open_ok = session.ok(4);
        assert_eq!(open_ok["dwell_ms"], 1200);

        // reactive.viewport_event calls host.unproject via detached context and returns ack.
        session.request(
            5,
            REACTIVE_VIEWPORT_EVENT,
            json!({
                "session_id": "s1",
                "stream_epoch": 1,
                "coord_revision": 2,
                "layout_id": "embeddings",
                "trigger": "dwell",
                "position_cube": [0.0, 0.0, 0.0],
                "forward": [0.0, 0.0, -1.0],
                "target_cube": [0.0, 0.0, -3.0],
            }),
        );
        let RpcMessage::Request(unproj_req) = session.next() else {
            panic!("expected host.unproject");
        };
        assert_eq!(unproj_req.method, HOST_UNPROJECT);
        session.send(RpcMessage::Response(RpcResponse::ok(
            unproj_req.id,
            json!({
                "frame_id": "f1",
                "coord_revision": 2,
                "layout_id": "embeddings",
            }),
        )));
        let vp_ack = session.ok(5);
        assert_eq!(vp_ack["accepted"], true);
        assert_eq!(vp_ack["job_id"], "job-7");

        // reactive.session_close notification dispatches off reader thread.
        session.notify(
            REACTIVE_SESSION_CLOSE,
            json!({ "session_id": "s1", "reactive_id": "live" }),
        );
        assert_eq!(closed_rx.recv_timeout(WAIT).unwrap(), "s1");

        session.finish();
    }

    #[test]
    fn channel_event_dispatches_in_order_and_publish_channel_round_trips() {
        struct ChannelLifecycle(mpsc::Sender<ChannelEventParams>);
        impl PluginLifecycle for ChannelLifecycle {
            fn plugin_version(&self) -> &str {
                "0.1.0"
            }
            fn capabilities(&self) -> Vec<String> {
                vec![PLUGIN_CAPABILITY_CHANNELS.into()]
            }
            fn on_channel_event(&self, ctx: &PluginContext, params: ChannelEventParams) {
                if params.channel == "demo.ping" {
                    let mut out = serde_json::Map::new();
                    out.insert(
                        "echo".into(),
                        serde_json::Value::Object(params.payload.clone()),
                    );
                    let res = ctx
                        .publish_channel(ChannelPublishParams {
                            session_id: params.session_id.clone(),
                            channel: "demo.pong".into(),
                            payload: out,
                        })
                        .expect("publish_channel");
                    assert_eq!(res.delivered, 2);
                }
                let _ = self.0.send(params);
            }
        }

        let (tx, rx) = mpsc::channel();
        let mut session = Session::spawn(PluginServer::new(ChannelLifecycle(tx)));
        session.request(
            1,
            PLUGIN_HELLO,
            json!({
                "protocol_version": PROTOCOL_VERSION,
                "host_version": "test",
                "plugin_id": "builtin:sub",
                "alias": "sub",
                "data_dir": "/data",
            }),
        );
        let hello: PluginHelloResult = serde_json::from_value(session.ok(1)).unwrap();
        assert!(hello
            .capabilities
            .contains(&PLUGIN_CAPABILITY_CHANNELS.to_owned()));

        session.notify(
            PLUGIN_CHANNEL_EVENT,
            json!({
                "session_id": "s1",
                "channel": "demo.ping",
                "publisher_plugin_id": "builtin:pub",
                "payload": { "seq": 1 },
            }),
        );
        session.notify(
            PLUGIN_CHANNEL_EVENT,
            json!({
                "session_id": "s1",
                "channel": "demo.follow",
                "publisher_plugin_id": "builtin:pub",
                "payload": { "seq": 2 },
            }),
        );

        let RpcMessage::Request(pub_req) = session.next() else {
            panic!("expected host.channel_publish request");
        };
        assert_eq!(pub_req.method, HOST_CHANNEL_PUBLISH);
        assert_eq!(pub_req.params["channel"], "demo.pong");
        assert_eq!(pub_req.params["payload"]["echo"]["seq"], 1);
        session.send(RpcMessage::Response(RpcResponse::ok(
            pub_req.id,
            json!({ "delivered": 2 }),
        )));

        let first = rx.recv_timeout(WAIT).unwrap();
        let second = rx.recv_timeout(WAIT).unwrap();
        assert_eq!(first.channel, "demo.ping");
        assert_eq!(second.channel, "demo.follow");

        session.finish();
    }

    #[test]
    fn writer_failure_while_reader_open_does_not_deadlock_shutdown() {
        struct FailingWriter;
        impl std::io::Write for FailingWriter {
            fn write(&mut self, _buf: &[u8]) -> std::io::Result<usize> {
                Err(std::io::Error::new(
                    std::io::ErrorKind::BrokenPipe,
                    "simulated writer broken pipe",
                ))
            }
            fn flush(&mut self) -> std::io::Result<()> {
                Ok(())
            }
        }

        struct OneRequestThenBlock {
            first: Vec<u8>,
            offset: usize,
            release: std::sync::Arc<std::sync::atomic::AtomicBool>,
        }
        impl std::io::Read for OneRequestThenBlock {
            fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
                if self.offset < self.first.len() {
                    let n = (self.first.len() - self.offset).min(buf.len());
                    buf[..n].copy_from_slice(&self.first[self.offset..self.offset + n]);
                    self.offset += n;
                    return Ok(n);
                }
                while !self.release.load(std::sync::atomic::Ordering::Acquire) {
                    std::thread::sleep(std::time::Duration::from_millis(10));
                }
                Ok(0)
            }
        }

        let mut req_bytes = Vec::new();
        spatial_plugin_protocol::write_json_rpc(
            &mut req_bytes,
            &RpcMessage::Request(RpcRequest::new(1, PLUGIN_HEARTBEAT, json!({}))),
        )
        .unwrap();
        let release_reader = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let reader = OneRequestThenBlock {
            first: req_bytes,
            offset: 0,
            release: std::sync::Arc::clone(&release_reader),
        };

        let (done_tx, done_rx) = mpsc::channel();
        let handle = std::thread::spawn(move || {
            let res = PluginServer::new(Lifecycle).run_over_streams(reader, FailingWriter);
            let _ = done_tx.send(res);
        });

        let outcome = done_rx
            .recv_timeout(std::time::Duration::from_secs(2))
            .expect("run_over_streams deadlocked when writer exited before reader EOF");
        assert!(outcome.is_err());
        release_reader.store(true, std::sync::atomic::Ordering::Release);
        let _ = handle.join();
    }
}
