//! Runs the plugins screen's requests against the host.
//!
//! Every call goes out on a thread of its own and its answer is read on a
//! later frame, so a slow or stuck host never stalls the window. One request
//! runs at a time, in the order the screen queued them; a log refresh runs
//! alongside nothing else but never makes the screen wait on it.

use std::collections::VecDeque;

use bevy::{
    prelude::*,
    winit::{EventLoopProxyWrapper, WinitUserEvent},
};
use crossbeam_channel::{unbounded, Receiver, TryRecvError};
use spatial_api::{
    PluginInstallEvent, PluginInstallRequest, PluginPreviewOp, PluginPreviewRequest,
    PluginPreviewResponse, PluginResolveRequest, PluginResolveResponse, PluginsListResponse,
    SpatialApiClient,
};
use spatial_viewer_ui::{PluginsPanel, PluginsRequest, SourcesForm};

use crate::{
    arrangement_store::ArrangementStore, item_actions::ItemActions,
    session_stream::SessionStreamTask, ExplorerScene,
};

/// What a finished request brings back.
enum Outcome {
    List(Result<PluginsListResponse, String>),
    Preview {
        plugin_id: String,
        op: PluginPreviewOp,
        result: Result<PluginPreviewResponse, String>,
    },
    PlanPreview {
        plan_id: String,
        result: Result<PluginPreviewResponse, String>,
    },
    RollbackPreview(Result<PluginPreviewResponse, String>),
    Resolved(Result<PluginResolveResponse, String>),
    /// One event of a streamed install.
    Install(PluginInstallEvent),
    /// The install stream ended, with how.
    InstallEnded(Result<(), String>),
    Changed {
        message: String,
        result: Result<PluginsListResponse, String>,
    },
    Configured {
        plugin_id: String,
        result: Result<PluginsListResponse, String>,
    },
    Logs {
        plugin_id: String,
        result: Result<Vec<String>, String>,
    },
}

struct InFlight {
    outcome: Receiver<Outcome>,
    /// A log refresh, which the screen does not wait on.
    quiet: bool,
}

#[derive(Resource, Default)]
pub(crate) struct PluginsClientTask {
    queue: VecDeque<PluginsRequest>,
    in_flight: Option<InFlight>,
}

/// The union of the plugins a change reaches and the ones that block it.
fn reached_plugins(preview: &PluginPreviewResponse) -> Vec<String> {
    let mut reached = preview.affected_dependents.clone();
    for blocker in &preview.blocked_by_dependents {
        if !reached.contains(blocker) {
            reached.push(blocker.clone());
        }
    }
    reached
}

/// Runs `request` against the host, handing each outcome to `emit`; a request
/// gives one outcome, an install gives one per event and then its end.
/// `emit` returning `false` stops an install.
fn run(client: SpatialApiClient, request: PluginsRequest, emit: &mut dyn FnMut(Outcome) -> bool) {
    let outcome = match request {
        PluginsRequest::List => Outcome::List(client.list_plugins()),
        PluginsRequest::Preview { plugin_id, op } => {
            let result = client.preview_plugins(&PluginPreviewRequest {
                op,
                plugin_ids: vec![plugin_id.clone()],
                plan_id: None,
            });
            Outcome::Preview {
                plugin_id,
                op,
                result,
            }
        }
        PluginsRequest::PreviewPlan {
            plan_id,
            plugin_ids,
        } => Outcome::PlanPreview {
            result: client.preview_plugins(&PluginPreviewRequest {
                op: PluginPreviewOp::Update,
                plugin_ids,
                plan_id: Some(plan_id.clone()),
            }),
            plan_id,
        },
        PluginsRequest::PreviewRollback => {
            Outcome::RollbackPreview(client.preview_plugins(&PluginPreviewRequest {
                op: PluginPreviewOp::Rollback,
                plugin_ids: Vec::new(),
                plan_id: None,
            }))
        }
        PluginsRequest::Resolve { spec, update_all } => {
            Outcome::Resolved(client.resolve_plugin(&PluginResolveRequest { spec, update_all }))
        }
        PluginsRequest::Install { plan_id } => {
            let result = client.install_plugin_stream(&PluginInstallRequest { plan_id }, |event| {
                emit(Outcome::Install(event))
            });
            Outcome::InstallEnded(result)
        }
        PluginsRequest::Uninstall { plugin_id } => Outcome::Changed {
            message: format!("Uninstalled {plugin_id}."),
            result: client.uninstall_plugin(&plugin_id, false),
        },
        PluginsRequest::Rollback => Outcome::Changed {
            message: "Rolled back to the previous plugin set.".to_owned(),
            result: client.rollback_plugins(),
        },
        PluginsRequest::Enable { plugin_id } => Outcome::Changed {
            message: format!("Enabled {plugin_id}."),
            result: client.enable_plugin(&plugin_id),
        },
        PluginsRequest::Disable { plugin_id, cascade } => Outcome::Changed {
            message: format!("Disabled {plugin_id}."),
            result: client.disable_plugin(&plugin_id, cascade),
        },
        PluginsRequest::Restart { plugin_id } => Outcome::Changed {
            message: format!("Restarted {plugin_id}."),
            result: client.restart_plugin(&plugin_id),
        },
        PluginsRequest::Configure { plugin_id, values } => Outcome::Configured {
            result: client.configure_plugin(&plugin_id, values),
            plugin_id,
        },
        PluginsRequest::Logs { plugin_id } => Outcome::Logs {
            result: client.plugin_logs(&plugin_id).map(|logs| logs.lines),
            plugin_id,
        },
    };
    emit(outcome);
}

fn is_quiet(request: &PluginsRequest) -> bool {
    matches!(request, PluginsRequest::Logs { .. })
}

/// Hands the screen's requests to the host and its answers back.
#[allow(clippy::too_many_arguments)]
pub(crate) fn drive_plugins(
    mut panel: ResMut<PluginsPanel>,
    mut task: ResMut<PluginsClientTask>,
    scene: Res<ExplorerScene>,
    arrangements: Res<ArrangementStore>,
    mut sources: ResMut<SourcesForm>,
    mut item_actions: ResMut<ItemActions>,
    mut session: Option<ResMut<SessionStreamTask>>,
    proxy: Option<Res<EventLoopProxyWrapper>>,
) {
    let connected = session.as_deref().is_some_and(SessionStreamTask::connected);
    if panel.connected() != connected {
        panel.set_connected(connected);
    }
    let requests = panel.take_requests();
    if !connected {
        // Nothing can answer; the screen says it is not connected.
        task.queue.clear();
    } else {
        for request in requests {
            if !task.queue.contains(&request) {
                task.queue.push_back(request);
            }
        }
    }

    let mut outcomes = Vec::new();
    let mut ended = false;
    let mut disconnected = false;
    if let Some(flight) = &task.in_flight {
        loop {
            match flight.outcome.try_recv() {
                Ok(outcome) => {
                    // Install events stream in; anything else is the answer.
                    let last = !matches!(outcome, Outcome::Install(_));
                    outcomes.push(outcome);
                    if last {
                        ended = true;
                        break;
                    }
                }
                Err(TryRecvError::Empty) => break,
                Err(TryRecvError::Disconnected) => {
                    ended = true;
                    disconnected = true;
                    break;
                }
            }
        }
    }
    if ended {
        task.in_flight = None;
    }
    for outcome in outcomes {
        if apply_outcome(&mut panel, &arrangements, session.as_deref_mut(), outcome) {
            invalidate_catalogs(&mut sources, &mut item_actions);
        }
    }
    if disconnected {
        panel.fail("The plugin request ended unexpectedly.");
        panel.install_interrupted("The plugin request ended unexpectedly.");
    }

    if task.in_flight.is_none() {
        if let Some(request) = task.queue.pop_front() {
            let quiet = is_quiet(&request);
            let client = scene.client.clone();
            let wake = proxy.map(|proxy| (**proxy).clone());
            let (send, outcome) = unbounded();
            std::thread::spawn(move || {
                let tell = |outcome| {
                    let delivered = send.send(outcome).is_ok();
                    if let Some(wake) = &wake {
                        let _ = wake.send_event(WinitUserEvent::WakeUp);
                    }
                    delivered
                };
                run(client, request, &mut { tell });
            });
            task.in_flight = Some(InFlight { outcome, quiet });
        }
    }
    let busy = task.in_flight.as_ref().is_some_and(|flight| !flight.quiet);
    panel.set_busy(busy);
}

/// What the host serves for adding sources and for item menus comes from its
/// plugins, so both are asked for again after a plugin change.
fn invalidate_catalogs(sources: &mut SourcesForm, item_actions: &mut ItemActions) {
    sources.refresh_schemas();
    item_actions.invalidate();
}

/// Shows `outcome` on the screen. Returns whether it was a change that
/// reached the host, after which the session and the catalogs it serves are
/// stale.
fn apply_outcome(
    panel: &mut PluginsPanel,
    arrangements: &ArrangementStore,
    session: Option<&mut SessionStreamTask>,
    outcome: Outcome,
) -> bool {
    match outcome {
        Outcome::List(Ok(list)) => panel.show_list(list),
        Outcome::List(Err(error)) => panel.fail(error),
        Outcome::Preview {
            plugin_id,
            op: PluginPreviewOp::Uninstall,
            result: Ok(preview),
        } => {
            let loss = arrangements.arrangement_loss(&preview);
            panel.resolve_uninstall(&plugin_id, preview.blocked_by_dependents, loss.message());
        }
        Outcome::Preview {
            plugin_id,
            op,
            result: Ok(preview),
        } => {
            let loss = arrangements.arrangement_loss(&preview);
            panel.resolve_preview(
                &plugin_id,
                op == PluginPreviewOp::Enable,
                reached_plugins(&preview),
                loss.message(),
            );
        }
        Outcome::PlanPreview {
            plan_id,
            result: Ok(preview),
        } => {
            let loss = arrangements.arrangement_loss(&preview);
            panel.resolve_plan_preview(&plan_id, loss.message());
        }
        Outcome::PlanPreview {
            plan_id,
            result: Err(error),
        } => panel.resolve_plan_preview(
            &plan_id,
            Some(format!("Could not check saved arrangements ({error})")),
        ),
        Outcome::RollbackPreview(Ok(preview)) => {
            let loss = arrangements.arrangement_loss(&preview);
            panel.resolve_rollback_preview(loss.message());
        }
        Outcome::RollbackPreview(Err(error)) => {
            panel.fail(format!("Could not check the rollback: {error}"));
        }
        Outcome::Resolved(Ok(plan)) => panel.show_plan(plan),
        Outcome::Resolved(Err(error)) => panel.fail(error),
        Outcome::Install(event) => panel.install_event(event),
        Outcome::InstallEnded(Ok(())) => {}
        Outcome::InstallEnded(Err(error)) => {
            panel.install_interrupted(error.clone());
            panel.fail(error);
        }
        Outcome::Preview {
            plugin_id,
            result: Err(error),
            ..
        } => panel.fail(format!("Could not check {plugin_id}: {error}")),
        Outcome::Changed {
            message,
            result: Ok(list),
        } => panel.changed(list, message),
        Outcome::Changed {
            result: Err(error), ..
        } => panel.fail(error),
        Outcome::Configured {
            plugin_id,
            result: Ok(list),
        } => panel.config_saved(&plugin_id, list),
        Outcome::Configured {
            result: Err(error), ..
        } => panel.fail(error),
        Outcome::Logs {
            plugin_id,
            result: Ok(lines),
        } => panel.set_logs(&plugin_id, lines),
        Outcome::Logs {
            plugin_id,
            result: Err(error),
        } => panel.fail(format!("Could not read the log of {plugin_id}: {error}")),
    }
    let changed = panel.take_projection_refresh();
    if changed {
        if let Some(session) = session {
            session.request_refresh();
        }
    }
    changed
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::{
        ControlValue, ControlValues, PluginRole, PluginRuntimeKind, PluginStatus, PluginSummary,
        SourceEntry, ViewKeyInput,
    };
    use spatial_viewer_ui::SourcesRequest;
    use std::{
        io::{BufRead, BufReader, Write},
        net::TcpListener,
        time::{Duration, Instant},
    };

    fn summary(id: &str, enabled: bool) -> PluginSummary {
        PluginSummary {
            id: id.to_owned(),
            alias: id.to_owned(),
            name: id.to_owned(),
            version: "1".to_owned(),
            description: String::new(),
            runtime: PluginRuntimeKind::Rust,
            roles: vec![PluginRole::Layout],
            enabled,
            builtin: true,
            status: if enabled {
                PluginStatus::Running
            } else {
                PluginStatus::Disabled
            },
            status_message: None,
            dependencies: Vec::new(),
            dependents: Vec::new(),
            permissions: Vec::new(),
            os_trusted: false,
            config_panel: None,
            can_rollback: false,
            updatable: false,
            bundled_override: false,
            viewer_modules: Vec::new(),
        }
    }

    fn ready_panel(plugins: Vec<PluginSummary>) -> PluginsPanel {
        let mut panel = PluginsPanel::default();
        panel.set_supported(true);
        panel.set_connected(true);
        panel.show_list(PluginsListResponse {
            plugins,
            rollback_available: false,
        });
        panel
    }

    #[test]
    fn a_preview_that_strands_saved_arrangements_waits_for_confirmation() {
        let mut arrangements = ArrangementStore::in_memory();
        let stranded = ViewKeyInput {
            sources: vec![SourceEntry {
                plugin_id: "core.local_fs".to_owned(),
                entry_id: String::new(),
                config: ControlValues::from([("p".to_owned(), ControlValue::Bool(true))]),
            }],
            layout_id: "embeddings".to_owned(),
            view_values: ControlValues::new(),
        }
        .canonical_json();
        arrangements.insert_test_view(stranded);
        let mut panel = ready_panel(vec![summary("embeddings", true)]);
        panel.begin_toggle(0, false);
        panel.take_requests();
        let preview = PluginPreviewResponse {
            proposed_layout_ids: vec!["shapes".to_owned()],
            affected_dependents: vec!["viewer-tools".to_owned()],
            blocked_by_dependents: vec!["viewer-tools".to_owned(), "extra".to_owned()],
            ..Default::default()
        };
        assert_eq!(reached_plugins(&preview), ["viewer-tools", "extra"]);
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Preview {
                plugin_id: "embeddings".to_owned(),
                op: PluginPreviewOp::Disable,
                result: Ok(preview),
            },
        );
        let pending = panel.confirmation().expect("asks first");
        assert_eq!(pending.dependents, ["viewer-tools", "extra"]);
        assert_eq!(
            pending.arrangement_loss.as_deref(),
            Some("1 saved arrangements (0 cameras) won't carry over")
        );
        assert!(panel.take_requests().is_empty());
    }

    #[test]
    fn an_update_plan_warns_about_layouts_whose_new_controls_are_unknown() {
        let mut arrangements = ArrangementStore::in_memory();
        arrangements.insert_test_view(
            ViewKeyInput {
                sources: Vec::new(),
                layout_id: "embeddings".to_owned(),
                view_values: ControlValues::from([("seed".to_owned(), ControlValue::Number(1.0))]),
            }
            .canonical_json(),
        );
        let mut panel = ready_panel(vec![summary("embeddings", true)]);
        panel.show_plan(PluginResolveResponse {
            plan_id: "plan-1".to_owned(),
            lockfile_generation: 1,
            nodes: Vec::new(),
            disclosure: String::new(),
            preflight_errors: vec!["pending".to_owned()],
        });
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::PlanPreview {
                plan_id: "plan-1".to_owned(),
                result: Ok(PluginPreviewResponse {
                    proposed_layout_ids: vec!["embeddings".to_owned()],
                    changed_layout_ids: vec!["embeddings".to_owned()],
                    ..Default::default()
                }),
            },
        );
        assert_eq!(
            panel
                .plan()
                .and_then(|plan| plan.arrangement_loss.as_deref()),
            Some("1 saved arrangements (0 cameras) may not carry over")
        );
    }

    #[test]
    fn only_a_changing_layout_with_unlisted_controls_warns_on_update_and_rollback() {
        let mut arrangements = ArrangementStore::in_memory();
        arrangements.insert_test_view(
            ViewKeyInput {
                sources: Vec::new(),
                layout_id: "embeddings".to_owned(),
                view_values: ControlValues::from([("seed".to_owned(), ControlValue::Number(1.0))]),
            }
            .canonical_json(),
        );
        for (changed, expected) in [
            (Vec::new(), None),
            (vec!["other".to_owned()], None),
            (
                vec!["embeddings".to_owned()],
                Some("1 saved arrangements (0 cameras) may not carry over"),
            ),
        ] {
            let preview = PluginPreviewResponse {
                proposed_layout_ids: vec!["embeddings".to_owned()],
                changed_layout_ids: changed,
                ..Default::default()
            };
            let mut panel = ready_panel(Vec::new());
            panel.show_list(PluginsListResponse {
                plugins: vec![summary("embeddings", true)],
                rollback_available: true,
            });
            panel.begin_rollback();
            apply_outcome(
                &mut panel,
                &arrangements,
                None,
                Outcome::RollbackPreview(Ok(preview.clone())),
            );
            let rollback = panel.pending_rollback().expect("asks first");
            assert_eq!(rollback.arrangement_loss.as_deref(), expected);

            panel.cancel_rollback();
            panel.show_plan(PluginResolveResponse {
                plan_id: "plan-1".to_owned(),
                lockfile_generation: 1,
                nodes: Vec::new(),
                disclosure: String::new(),
                preflight_errors: vec!["pending".to_owned()],
            });
            apply_outcome(
                &mut panel,
                &arrangements,
                None,
                Outcome::PlanPreview {
                    plan_id: "plan-1".to_owned(),
                    result: Ok(preview),
                },
            );
            let plan = panel.plan().expect("under review");
            assert_eq!(plan.arrangement_loss.as_deref(), expected);
        }
    }

    #[test]
    fn a_preview_with_nothing_lost_enables_straight_away_and_changes_ask_for_a_refresh() {
        let arrangements = ArrangementStore::in_memory();
        let mut panel = ready_panel(vec![summary("a", false)]);
        panel.begin_toggle(0, true);
        panel.take_requests();
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Preview {
                plugin_id: "a".to_owned(),
                op: PluginPreviewOp::Enable,
                result: Ok(PluginPreviewResponse::default()),
            },
        );
        assert_eq!(
            panel.take_requests(),
            vec![PluginsRequest::Enable {
                plugin_id: "a".to_owned()
            }]
        );
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Changed {
                message: "Enabled a.".to_owned(),
                result: Ok(PluginsListResponse {
                    plugins: vec![summary("a", true)],
                    rollback_available: false,
                }),
            },
        );
        assert!(panel.plugins()[0].enabled);
        // The refresh request was spent on the (absent) session.
        assert!(!panel.take_projection_refresh());
    }

    #[test]
    fn a_plugin_change_asks_for_the_source_schemas_and_the_action_catalog_again() {
        let arrangements = ArrangementStore::in_memory();
        let list = || PluginsListResponse {
            plugins: vec![summary("a", true)],
            rollback_available: false,
        };
        let outcomes = [
            Outcome::Changed {
                message: "Enabled a.".to_owned(),
                result: Ok(list()),
            },
            Outcome::Configured {
                plugin_id: "a".to_owned(),
                result: Ok(list()),
            },
        ];
        for outcome in outcomes {
            let mut panel = ready_panel(vec![summary("a", false)]);
            let mut sources = SourcesForm::default();
            sources.set_connected(true);
            sources.request_schemas();
            sources.take_requests();
            sources.show_schemas(Vec::new());
            let mut actions = ItemActions::default();
            actions.mark_fresh();
            assert!(!actions.is_stale());

            if apply_outcome(&mut panel, &arrangements, None, outcome) {
                invalidate_catalogs(&mut sources, &mut actions);
            }
            assert_eq!(sources.take_requests(), vec![SourcesRequest::Schemas]);
            assert!(actions.is_stale());
        }
    }

    #[test]
    fn a_failed_plugin_change_leaves_both_catalogs_alone() {
        let arrangements = ArrangementStore::in_memory();
        let mut panel = ready_panel(vec![summary("a", true)]);
        let changed = apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Changed {
                message: "Disabled a.".to_owned(),
                result: Err("refused".to_owned()),
            },
        );
        assert!(!changed);
    }

    #[test]
    fn requests_run_in_the_background_and_carry_the_token() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()))
            .with_token("launch-token");
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut head = String::new();
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if line == "\r\n" {
                    break;
                }
                head.push_str(&line);
            }
            assert!(head.starts_with("GET /plugins "), "{head}");
            assert!(
                head.to_ascii_lowercase()
                    .contains("x-spatial-token: launch-token"),
                "{head}"
            );
            let body = r#"{"plugins":[],"rollback_available":false}"#;
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}",
                body.len()
            )
            .unwrap();
        });
        let (send, outcome) = unbounded();
        std::thread::spawn(move || {
            run(client, PluginsRequest::List, &mut |outcome| {
                send.send(outcome).is_ok()
            });
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        let outcome = loop {
            match outcome.try_recv() {
                Ok(outcome) => break outcome,
                Err(_) => {
                    assert!(Instant::now() < deadline);
                    std::thread::sleep(Duration::from_millis(5));
                }
            }
        };
        assert!(matches!(outcome, Outcome::List(Ok(list)) if list.plugins.is_empty()));
        server.join().unwrap();
    }

    fn github_summary(id: &str) -> PluginSummary {
        PluginSummary {
            builtin: false,
            ..summary(id, true)
        }
    }

    #[test]
    fn a_resolved_plan_waits_for_approval_and_an_update_preview_gates_it() {
        let arrangements = ArrangementStore::in_memory();
        let mut panel = ready_panel(vec![github_summary("github.com/o/app")]);
        let node = spatial_api::PluginInstallPlanNode {
            id: "github.com/o/app".to_owned(),
            alias: "app".to_owned(),
            name: "App".to_owned(),
            version: "1.1.0".to_owned(),
            commit_sha: "a".repeat(40),
            runtime: PluginRuntimeKind::Rust,
            manifest_sha256: "b".repeat(64),
            asset_url: None,
            asset_sha256: None,
            build_recipe: "cargo build --release --locked".to_owned(),
            permissions: vec!["network:example.com".to_owned()],
            added_permissions: vec!["network:example.com".to_owned()],
            os_trusted: true,
            digest_verified: true,
            is_update: true,
            previous_version: Some("1.0.0".to_owned()),
            viewer_module_count: 0,
            viewer_modules: Vec::new(),
        };
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Resolved(Ok(spatial_api::PluginResolveResponse {
                plan_id: "plan-1".to_owned(),
                lockfile_generation: 1,
                nodes: vec![node],
                disclosure: String::new(),
                preflight_errors: Vec::new(),
            })),
        );
        assert!(!panel.plan().unwrap().approvable());
        assert_eq!(
            panel.take_requests(),
            vec![PluginsRequest::PreviewPlan {
                plan_id: "plan-1".to_owned(),
                plugin_ids: vec!["github.com/o/app".to_owned()],
            }]
        );
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::PlanPreview {
                plan_id: "plan-1".to_owned(),
                result: Ok(PluginPreviewResponse::default()),
            },
        );
        assert!(panel.plan().unwrap().approvable());
        // A preview that cannot be had still lets the user decide, informed.
        let mut other = ready_panel(vec![]);
        other.set_spec("o/app".to_owned());
        other.begin_resolve();
        assert!(matches!(
            other.take_requests().as_slice(),
            [PluginsRequest::Resolve {
                update_all: false,
                ..
            }]
        ));
        apply_outcome(
            &mut other,
            &arrangements,
            None,
            Outcome::Resolved(Err("repository not found".to_owned())),
        );
        assert!(other.status_line().ends_with("repository not found"));
    }

    #[test]
    fn an_uninstall_preview_with_dependents_blocks_and_one_without_asks() {
        let arrangements = ArrangementStore::in_memory();
        let mut panel = ready_panel(vec![github_summary("github.com/o/dep")]);
        panel.begin_uninstall(0);
        panel.take_requests();
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Preview {
                plugin_id: "github.com/o/dep".to_owned(),
                op: PluginPreviewOp::Uninstall,
                result: Ok(PluginPreviewResponse {
                    blocked_by_dependents: vec!["github.com/o/app".to_owned()],
                    ..Default::default()
                }),
            },
        );
        assert!(panel.pending_uninstall().unwrap().blocked());
        panel.cancel_pending();
        panel.begin_uninstall(0);
        panel.take_requests();
        apply_outcome(
            &mut panel,
            &arrangements,
            None,
            Outcome::Preview {
                plugin_id: "github.com/o/dep".to_owned(),
                op: PluginPreviewOp::Uninstall,
                result: Ok(PluginPreviewResponse::default()),
            },
        );
        assert!(!panel.pending_uninstall().unwrap().blocked());
        panel.confirm_pending();
        assert_eq!(
            panel.take_requests(),
            vec![PluginsRequest::Uninstall {
                plugin_id: "github.com/o/dep".to_owned()
            }]
        );
    }

    #[test]
    fn an_install_streams_its_events_to_the_screen_without_waiting_for_the_end() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let client = SpatialApiClient::new(format!("http://{}", listener.local_addr().unwrap()))
            .with_token("launch-token");
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut reader = BufReader::new(socket.try_clone().unwrap());
            let mut length = 0;
            loop {
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                    length = value.trim().parse().unwrap();
                }
                if line == "\r\n" {
                    break;
                }
            }
            let mut body = vec![0; length];
            std::io::Read::read_exact(&mut reader, &mut body).unwrap();
            assert_eq!(String::from_utf8(body).unwrap(), r#"{"plan_id":"plan-1"}"#);
            let events = concat!(
                "{\"kind\":\"progress\",\"message\":\"Fetching\"}\n",
                "{\"kind\":\"heartbeat\"}\n",
                "{\"kind\":\"done\",\"plugins\":[]}\n",
            );
            write!(
                socket,
                "HTTP/1.1 200 OK\r\nContent-Type: application/x-ndjson\r\nContent-Length: {}\r\n\r\n{events}",
                events.len()
            )
            .unwrap();
        });
        let mut outcomes = Vec::new();
        run(
            client,
            PluginsRequest::Install {
                plan_id: "plan-1".to_owned(),
            },
            &mut |outcome| {
                outcomes.push(outcome);
                true
            },
        );
        server.join().unwrap();
        assert!(matches!(
            outcomes[0],
            Outcome::Install(PluginInstallEvent::Progress { .. })
        ));
        assert!(matches!(
            outcomes[1],
            Outcome::Install(PluginInstallEvent::Heartbeat)
        ));
        assert!(matches!(
            outcomes[2],
            Outcome::Install(PluginInstallEvent::Done { .. })
        ));
        assert!(matches!(
            outcomes.last(),
            Some(Outcome::InstallEnded(Ok(())))
        ));

        // The screen follows the same events.
        let arrangements = ArrangementStore::in_memory();
        let mut panel = ready_panel(vec![]);
        let node = spatial_api::PluginInstallPlanNode {
            id: "github.com/o/app".to_owned(),
            alias: "app".to_owned(),
            name: "App".to_owned(),
            version: "1.0.0".to_owned(),
            commit_sha: "a".repeat(40),
            runtime: PluginRuntimeKind::Luau,
            manifest_sha256: "b".repeat(64),
            asset_url: None,
            asset_sha256: None,
            build_recipe: "none".to_owned(),
            permissions: Vec::new(),
            added_permissions: Vec::new(),
            os_trusted: false,
            digest_verified: true,
            is_update: false,
            previous_version: None,
            viewer_module_count: 0,
            viewer_modules: Vec::new(),
        };
        panel.show_plan(spatial_api::PluginResolveResponse {
            plan_id: "plan-1".to_owned(),
            lockfile_generation: 0,
            nodes: vec![node],
            disclosure: String::new(),
            preflight_errors: Vec::new(),
        });
        panel.approve_plan();
        for outcome in outcomes {
            apply_outcome(&mut panel, &arrangements, None, outcome);
        }
        assert!(panel.install().unwrap().finished());
        assert!(panel.status_line().ends_with("Plugins installed."));
    }
}
