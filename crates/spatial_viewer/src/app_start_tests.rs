//! Starts the whole viewer without a GPU, display or audio device.
//!
//! Bevy checks a system's parameters when its schedule is first built, and its
//! resources when it runs. So a system whose queries conflict (error B0001), or
//! that reads a resource nobody inserted, compiles, passes its own tests and
//! then panics on the user's screen. Building every schedule of the app that
//! `main` runs, then running its first frame, brings that panic here.

use std::process::Command;
use std::sync::Arc;

use bevy::ecs::schedule::{ScheduleCleanupPolicy, ScheduleLabel};
use bevy::log::LogPlugin;
use bevy::prelude::*;
use bevy::render::pipelined_rendering::PipelinedRenderingPlugin;
use bevy::render::renderer::{
    RenderAdapter, RenderAdapterInfo, RenderDevice, RenderInstance, RenderQueue, WgpuWrapper,
};
use bevy::render::settings::{Backends, RenderCreation};
use bevy::render::{MainWorld, Render, RenderApp};
use bevy::winit::WinitPlugin;

use spatial_viewer_ui::GraphicsStatus;

use crate::cli::ViewerArgs;
use crate::performance::PERF_CONFIG_ENV;
use crate::splat::dlss::DlssCapability;
use crate::splat::SplatCapability;
use crate::ui_gallery::UiGalleryRun;

const OWN_PROCESS_ENV: &str = "SPATIAL_VIEWER_APP_START_TEST";

/// Builds every schedule and runs the first frame of the app `main` runs, as an
/// offline `--ui-gallery` run with no catalog. It does not cover:
///
/// - `WinitPlugin`, which needs a display: the runner and its event loop, and
///   the systems that keep the real window, its cursor and its accessibility
///   tree in step.
/// - `PipelinedRenderingPlugin`: drawing on a thread of its own, which
///   `App::cleanup` starts.
/// - The log file, and the DLSS and Vulkan setup of the graphics device. wgpu's
///   `noop` device stands in for the real one. It has every feature, but finds
///   no texture format for Bevy's atmosphere plugin, which stays out, and
///   cannot run Solari's `compact_raytracing_blas`, which is only built.
/// - An integrated GPU, where Solari stays out.
/// - What the gallery skips: the API health check, loading the saved settings,
///   arrangements, control bindings, last catalog and theme, opening the audio
///   output, and running the systems that talk to the host (`drive_plugins`,
///   `drive_sources`, `discovery_client::drive` and `drive_item_actions`).
/// - The performance harness, and running what other flags turn on: splats,
///   DLSS, benchmarks and screenshots.
/// - Anything that needs a catalog or a second frame.
/// - Cargo features and platforms other than those the test was built for.
#[test]
fn the_app_starts() {
    if std::env::var_os(OWN_PROCESS_ENV).is_some() {
        return start_app();
    }
    // The app takes over logging and Ctrl-C, reads the shell's environment and
    // sweeps the temporary folder, so it gets a process and folders of its own.
    let scratch = std::env::temp_dir().join(format!("spatial-viewer-start-{}", std::process::id()));
    std::fs::create_dir_all(&scratch).unwrap();
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", "app_start_tests::the_app_starts", "--nocapture"])
        .env(OWN_PROCESS_ENV, "1")
        .env_remove(PERF_CONFIG_ENV);
    for folder in ["TMPDIR", "TMP", "TEMP", "XDG_CONFIG_HOME", "XDG_CACHE_HOME"] {
        command.env(folder, &scratch);
    }
    let output = command.output().unwrap();
    let _ = std::fs::remove_dir_all(&scratch);
    let log = String::from_utf8_lossy(&output.stdout) + String::from_utf8_lossy(&output.stderr);
    assert!(
        output.status.success() && log.contains(STARTED),
        "the viewer does not start ({}):\n{log}",
        output.status
    );
}

/// Printed once the first frame is done, so a renamed test cannot pass by
/// matching nothing in its own process.
const STARTED: &str = "the first frame ran";

fn start_app() {
    // The offline gallery run opens no audio device or connection, and reads
    // and writes none of the user's settings.
    let gallery = ["--ui-gallery", "unused"].map(str::to_owned);
    let args = ViewerArgs::parse_args(gallery.into_iter()).unwrap();
    let mut app = crate::build_app(
        args,
        noop_render_device,
        |decode_budget, render_creation| {
            crate::viewer_default_plugins(decode_budget, render_creation)
                .disable::<WinitPlugin>()
                .disable::<PipelinedRenderingPlugin>()
                .set(LogPlugin::default())
        },
    )
    .unwrap();
    // The gallery leaves Solari out as the plugins finish; the viewer does not.
    let gallery = app.world_mut().remove_resource::<UiGalleryRun>().unwrap();
    app.finish();
    app.cleanup();
    // Without these, the systems they decide on would go untested unnoticed.
    assert!(app.world().resource::<SplatCapability>().supported);
    let solari_unavailable = app.world().resource::<GraphicsStatus>().solari_unavailable;
    assert_eq!(
        solari_unavailable.is_none(),
        cfg!(feature = "solari"),
        "{solari_unavailable:?}"
    );

    build_schedules(app.world_mut());
    // Extraction systems look into the main world, which Bevy lends to the
    // render world while they run.
    let mut main_world = MainWorld::default();
    std::mem::swap(&mut *main_world, app.world_mut());
    let render_world = app.sub_app_mut(RenderApp).world_mut();
    render_world.insert_resource(main_world);
    build_schedules(render_world);
    if cfg!(feature = "solari") {
        // It panics unless the ray tracing structures it compacts were built,
        // and a noop device builds none.
        skip_system(
            render_world,
            Render,
            "bevy_solari::scene::blas::compact_raytracing_blas",
        );
    }
    let mut main_world = render_world.remove_resource::<MainWorld>().unwrap();
    std::mem::swap(&mut *main_world, app.world_mut());

    // The gallery captures nothing before its second frame.
    app.insert_resource(gallery);
    app.update();
    assert_eq!(app.should_exit(), None);
    println!("{STARTED}");
}

/// Builds every schedule in `world` the way its first run does: initializes
/// each system and run condition, then resolves their order.
fn build_schedules(world: &mut World) {
    let labels: Vec<_> = world
        .resource::<Schedules>()
        .iter()
        .map(|(_, schedule)| schedule.label())
        .collect();
    for label in labels {
        world.schedule_scope(label, |world, schedule| {
            if let Err(error) = schedule.initialize(world) {
                panic!(
                    "{label:?} does not build: {}",
                    error.to_string(schedule.graph(), world)
                );
            }
        });
    }
}

/// Takes the system called `name` out of a built schedule.
fn skip_system(world: &mut World, label: impl ScheduleLabel, name: &str) {
    world.schedule_scope(label, |world, schedule| {
        let set = schedule
            .systems()
            .unwrap()
            .find(|(_, system)| system.name().to_string() == name)
            .unwrap_or_else(|| panic!("no system called {name}"))
            .1
            .default_system_sets()[0];
        schedule
            .remove_systems_in_set(set, world, ScheduleCleanupPolicy::RemoveSystemsOnly)
            .unwrap();
    });
}

/// A device that supports every feature and does nothing.
fn noop_render_device(_: Backends) -> (RenderCreation, DlssCapability) {
    let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor {
        backends: wgpu::Backends::NOOP,
        backend_options: wgpu::BackendOptions {
            noop: wgpu::NoopBackendOptions { enable: true },
            ..default()
        },
        ..default()
    });
    let (adapter, (device, queue)) = futures_lite::future::block_on(async {
        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions::default())
            .await
            .unwrap();
        let device = adapter
            .request_device(&wgpu::DeviceDescriptor {
                // Without this one, textures may be used as WebGPU guarantees
                // instead of as the adapter says, which for noop is not at all.
                required_features: adapter.features()
                    - wgpu::Features::TEXTURE_ADAPTER_SPECIFIC_FORMAT_FEATURES,
                // Bevy makes room for this many in every render pass, and the
                // noop device allows two billion.
                required_limits: wgpu::Limits {
                    max_bind_groups: 8,
                    max_vertex_buffers: 16,
                    ..adapter.limits()
                },
                // SAFETY: the noop backend executes nothing.
                experimental_features: unsafe { wgpu::ExperimentalFeatures::enabled() },
                ..default()
            })
            .await
            .unwrap();
        (adapter, device)
    });
    let render_creation = RenderCreation::manual(
        RenderDevice::from(device),
        RenderQueue(Arc::new(WgpuWrapper::new(queue))),
        RenderAdapterInfo(WgpuWrapper::new(adapter.get_info())),
        RenderAdapter(Arc::new(WgpuWrapper::new(adapter))),
        RenderInstance(Arc::new(WgpuWrapper::new(instance))),
    );
    let dlss = DlssCapability {
        compiled: cfg!(feature = "dlss"),
        super_resolution: false,
        ray_reconstruction: false,
        unavailable_reason: Some("no GPU".to_owned()),
    };
    (render_creation, dlss)
}
