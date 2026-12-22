#![cfg(unix)]

use std::fs;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use spatial_host::server::Host;
use spatial_sdk::api::{
    CatalogStreamEvent, ControlPanel, ControlValue, ControlValues, PluginStatus, ProjectionRequest,
    SessionSubmitReply, SpatialApiClient, CAPABILITY_PANEL_V2, CAPABILITY_SUBMIT_SEQ,
};
use tiny_http::Server;

fn with_host(test: impl FnOnce(SpatialApiClient, &Path)) {
    const TOKEN: &str = "layout-fixture-token";
    let scratch = tempfile::tempdir().unwrap();
    let plugins = scratch.path().join("plugins");
    let plugin = plugins.join("dimensions");
    let media = scratch.path().join("media");
    fs::create_dir_all(&plugin).unwrap();
    fs::create_dir(&media).unwrap();
    fs::write(
        plugin.join("spatial-plugin.toml"),
        include_str!("../spatial-plugin.toml"),
    )
    .unwrap();
    spatial_test_support::copy_program(
        env!("CARGO_BIN_EXE_spatial-plugin-dimensions"),
        plugin.join("spatial-plugin-dimensions"),
    );
    let listener = Server::http("127.0.0.1:0").unwrap();
    let address = listener.server_addr().to_ip().unwrap();
    let host = Host::new(
        TOKEN.into(),
        &scratch.path().join("state"),
        Some(&plugins),
        &[],
    )
    .unwrap();
    let host = Arc::new(host);
    let stopped = Arc::new(AtomicBool::new(false));

    // Join the listener and its host even if an assertion in the client fails.
    std::thread::scope(|scope| {
        let _stop = StopListener(Arc::clone(&stopped));
        scope.spawn(|| {
            while !stopped.load(Ordering::Acquire) {
                if let Some(request) = listener.recv_timeout(Duration::from_millis(50)).unwrap() {
                    let host = Arc::clone(&host);
                    scope.spawn(move || {
                        let _ = host.handle(request, address);
                    });
                }
            }
        });

        let client = SpatialApiClient::new(format!("http://{address}")).with_token(TOKEN);
        test(client, &media);
    });
}

#[test]
fn host_projects_with_the_bundled_worker_and_falls_back_when_disabled() {
    with_host(|client, media| {
        for name in ["a.png", "b.png", "c.png"] {
            fs::write(media.join(name), []).unwrap();
        }
        let controls: ControlValues = [
            (
                "__layout".into(),
                ControlValue::Text("dimensions::dimensions".into()),
            ),
            (
                "dimensions::x_axis".into(),
                ControlValue::Text("std.path".into()),
            ),
        ]
        .into();
        let request = ProjectionRequest::new(50)
            .with_client_capabilities(vec![CAPABILITY_PANEL_V2.into()])
            .with_roots(vec![media.to_string_lossy().into_owned()])
            .with_controls(controls, None);
        let projected = client.projection(&request).unwrap();
        let axis = projected.panel.find("dimensions::x_axis").unwrap();
        assert_eq!(axis.value().unwrap().as_text(), "std.path");
        assert_eq!(projected.projection.points.len(), 3);
        for point in &projected.projection.points {
            assert!(point.group.is_some());
            assert_eq!(
                point.coordinate_labels[0].as_deref(),
                Some(point.path.as_str())
            );
        }
        let list = client.list_plugins().unwrap();
        assert!(list.plugins.iter().any(|plugin| {
            plugin.id == "builtin:dimensions"
                && plugin.builtin
                && plugin.status == PluginStatus::Running
        }));

        let list = client.disable_plugin("builtin:dimensions", false).unwrap();
        assert!(list
            .plugins
            .iter()
            .any(|plugin| plugin.id == "builtin:dimensions" && !plugin.enabled));
        let fallback = client.projection(&request).unwrap();
        assert_eq!(
            fallback
                .panel
                .find("__layout")
                .unwrap()
                .value()
                .unwrap()
                .as_text(),
            "core.grid"
        );
        assert_eq!(fallback.projection.points.len(), 3);
        assert!(fallback
            .projection
            .points
            .iter()
            .all(|point| point.group.is_none()));
    });
}

#[test]
fn host_updates_automatic_dimensions_axes_as_the_catalog_grows() {
    with_host(|client, media| {
        let write_image = |name: &str, size: u8| {
            let header = [
                137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, b'I', b'H', b'D', b'R', 0, 0, 0,
                size, 0, 0, 0, size, 8, 2, 0, 0, 0,
            ];
            fs::write(media.join(name), header).unwrap();
        };
        let request = ProjectionRequest::new(50)
            .with_client_capabilities(vec![
                CAPABILITY_PANEL_V2.into(),
                CAPABILITY_SUBMIT_SEQ.into(),
            ])
            .with_roots(vec![media.to_string_lossy().into_owned()]);
        let mut session = None;
        let mut panel = ControlPanel::default();
        let mut total = 0;
        let mut phase = 0;
        let deadline = Instant::now() + Duration::from_secs(15);
        client
            .stream_catalog(&request, |event| {
                let applied = match event {
                    CatalogStreamEvent::Snapshot {
                        session_id: Some(id),
                        stream_epoch,
                        panel: snapshot,
                        projection,
                        applied_submit_seq,
                        ..
                    } => {
                        session = Some((id, stream_epoch));
                        panel = snapshot;
                        total = projection.total;
                        applied_submit_seq
                    }
                    CatalogStreamEvent::Delta {
                        panel: update,
                        total: count,
                        applied_submit_seq,
                        ..
                    } => {
                        if let Some(update) = update {
                            panel = update;
                        }
                        if let Some(count) = count {
                            total = count;
                        }
                        applied_submit_seq
                    }
                    _ => return Instant::now() < deadline,
                };
                let submit = |seq, activated: &str, id: &str, value: &str| {
                    let (session, epoch) = session.as_ref().unwrap();
                    let body = request
                        .clone()
                        .with_session(session, *epoch)
                        .with_submit_seq(seq)
                        .with_controls(
                            [(id.into(), ControlValue::Text(value.into()))].into(),
                            Some(activated.into()),
                        );
                    assert_eq!(
                        client.session_projection_reply(&body).unwrap(),
                        SessionSubmitReply::Accepted
                    );
                };
                let axis = |id| {
                    panel
                        .find(id)
                        .and_then(|widget| widget.value())
                        .map(|v| v.as_text())
                };
                let [x, y, z] = [
                    "dimensions::x_axis",
                    "dimensions::y_axis",
                    "dimensions::z_axis",
                ]
                .map(axis);
                match phase {
                    0 => {
                        assert_eq!(total, 0);
                        assert_eq!(axis("__layout").as_deref(), Some("core.grid"));
                        submit(1, "__layout", "__layout", "dimensions::dimensions");
                        phase = 1;
                    }
                    1 if x.is_some() => {
                        assert_eq!(total, 0);
                        assert_eq!(
                            [x.as_deref(), y.as_deref(), z.as_deref()],
                            [Some("none"); 3]
                        );
                        write_image("small.png", 10);
                        write_image("large.png", 40);
                        phase = 2;
                    }
                    2 if total == 2 && matches!(x.as_deref(), Some("std.height" | "std.width")) => {
                        assert!(matches!(y.as_deref(), Some("std.height" | "std.width")));
                        assert_ne!(x, y);
                        submit(2, "dimensions::apply", "dimensions::x_axis", "none");
                        phase = 3;
                    }
                    3 if applied == 2 => {
                        assert_eq!(x.as_deref(), Some("none"));
                        write_image("medium.png", 20);
                        phase = 4;
                    }
                    4 if total == 3 => {
                        assert_eq!(x.as_deref(), Some("none"));
                        phase = 5;
                    }
                    _ => {}
                }
                phase < 5 && Instant::now() < deadline
            })
            .unwrap();
        assert_eq!(phase, 5, "axis update stalled with {total} catalog items");
    });
}

struct StopListener(Arc<AtomicBool>);

impl Drop for StopListener {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Release);
    }
}
