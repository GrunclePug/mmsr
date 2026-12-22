use std::{collections::HashMap, path::Path, sync::Arc, time::Instant};

use bevy::{ecs::system::RunSystemOnce, time::TimeUpdateStrategy};
use image::{Rgba, RgbaImage};
use spatial_api::{
    PluginRuntimeKind, PointStatus, ViewerModuleDescriptor, ViewerModuleLimits, ViewerSurfaceKind,
};
use spatial_morph::{Target, THUMBNAIL_CELLS};
use spatial_viewer_sandbox::{ModuleKey, ModuleStatus};
use spatial_viewer_ui::{
    ControlBindings, ControlInputState, ControlPanelState, HudVisibility, PauseMenuState,
    PluginUiEvent, PluginUiEvents, PluginUiNode, PluginUiSurfaces, PluginUiWidget, PluginsPanel,
    TextEntry, TypingFocus, UiInputCapture, ViewerNotices,
};

use super::*;
use crate::{
    fit_view::CameraFlight, folders::BillboardHover, image_loading::make_test_resident,
    viewer_plugins::ViewerPluginsPlugin, BILLBOARD_WORLD_SIZE,
};

const USE_SELECTED_BUTTON: &str = "10";
const FRAMING_SELECT: &str = "11";
const START_BUTTON: &str = "13";
const STOP_BUTTON: &str = "14";
const RESTORE_BUTTON: &str = "15";
const BACKGROUND: [u8; 3] = [6, 7, 8];

impl ImageMorph {
    /// Shows these items where the layout has them, seen from `camera`.
    pub(crate) fn displacing(points: &[BillboardPoint], camera: Transform) -> Self {
        let from = viewpoint(Vec3::ZERO);
        let facing = BillboardFacingSettings {
            axis: BillboardFacingAxis::All,
        };
        Self {
            run: Some(Run::new(points, 0, BILLBOARD_WORLD_SIZE, from)),
            turned: Some((camera, facing)),
            ..default()
        }
    }

    fn is_moving(&self) -> bool {
        self.run.as_ref().is_some_and(Run::is_moving)
    }

    pub(crate) fn wants_target(&self) -> bool {
        self.wanted.is_some()
    }

    pub(crate) fn notice(&self) -> Option<&str> {
        self.notice.as_deref()
    }
}

/// Numbers from 0 to 1 that look random and are the same every time.
fn noise(seed: usize) -> f32 {
    let mut value = seed as u64 ^ 0x9e37_79b9_7f4a_7c15;
    value = (value ^ (value >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    ((value ^ (value >> 31)) >> 40) as f32 / (1u64 << 24) as f32
}

pub(crate) fn scattered(count: usize) -> Vec<BillboardPoint> {
    (0..count)
        .map(|index| BillboardPoint {
            semantic_target_eligible: false,
            image_id: index + 1,
            point_key: Some(format!("key-{index}").into()),
            status: PointStatus::Ready,
            path: format!("/pictures/{index}.png").into(),
            display_face_path: Some(format!("/pictures/{index}.png").into()),
            position: (Vec3::new(noise(index * 3), noise(index * 3 + 1), noise(index * 3 + 2))
                - 0.5)
                * 60.0,
            metric_position: None,
            scale: 1.0,
            score: None,
            is_query: false,
            is_video: false,
            duration_seconds: None,
            source_size: Some(UVec2::new(300, 400)),
            coordinate_labels: [None, None, None],
            media_rev: 0,
            primary_rev: 0,
            tile: None,
        })
        .collect()
}

fn viewpoint(position: Vec3) -> Viewpoint {
    Viewpoint {
        transform: Transform::from_translation(position).looking_at(Vec3::ZERO, Vec3::Y),
        half_extent: Vec2::new(0.8, 0.45),
        near: 0.1,
    }
}

/// Dark on the left, bright on the right.
fn gradient() -> Target {
    let rgba: Vec<u8> = (0..64 * 36)
        .flat_map(|pixel| {
            let grey = (pixel % 64 * 255 / 63) as u8;
            [grey, grey, grey, 255]
        })
        .collect();
    Target::from_rgba(&rgba, 64, 36).unwrap()
}

/// A run whose items all have a grey of their own, already known.
fn running(points: &[BillboardPoint], from: Vec3) -> (Run, Thumbnails) {
    let mut run = Run::new(points, 0, BILLBOARD_WORLD_SIZE, viewpoint(from));
    let mut thumbnails = Thumbnails::default();
    for (index, item) in run.items.iter().enumerate() {
        let grey = (noise(index + 10_000) * 255.0) as u8;
        thumbnails.insert(
            item.face.key.clone(),
            spatial_morph::Thumbnail([[grey; 3]; THUMBNAIL_CELLS]),
        );
    }
    run.start(
        Arc::new(gradient()),
        Framing::Whole,
        viewpoint(from),
        BACKGROUND,
    );
    (run, thumbnails)
}

/// Plays a run until nothing moves and there is nothing left to solve.
fn play(run: &mut Run, thumbnails: &Thumbnails, mut each_frame: impl FnMut(&Run)) {
    let started = Instant::now();
    while run.stage().is_some() || run.is_moving() {
        assert!(started.elapsed().as_secs() < 120, "the morph never ends");
        run.exchange(1.0 / 60.0, thumbnails);
        run.advance(1.0 / 60.0);
        each_frame(run);
        if run.stage().is_some() && !run.is_moving() {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
}

fn in_view(position: Vec3, from: Vec3) -> Vec3 {
    let view = viewpoint(from).transform.to_matrix().inverse();
    view.transform_point3(position) * Vec3::new(1.0, 1.0, -1.0)
}

#[test]
fn items_fly_around_the_viewer_and_keep_their_order_in_depth() {
    // From among the items, where the way to their places leads past the viewer.
    let from = Vec3::new(3.0, 1.0, 14.0);
    let points = scattered(500);
    let (mut run, thumbnails) = running(&points, from);
    let homes = run.shown.clone();
    let mut by_depth: Vec<usize> = (0..run.items.len()).collect();
    by_depth.sort_by(|&a, &b| {
        in_view(homes[a], from)
            .z
            .total_cmp(&in_view(homes[b], from).z)
    });
    let mut previous = homes.clone();
    play(&mut run, &thumbnails, |run| {
        // Fine-tuning may move items past others they do not cover.
        let only_matched = matches!(run.stage(), Some(Stage::Fitted | Stage::Matching));
        let depths: Vec<f32> = by_depth
            .iter()
            .map(|&index| in_view(run.shown[index], from).z)
            .collect();
        assert!(!only_matched || depths.windows(2).all(|pair| pair[0] < pair[1] + 1e-3));
        for (index, &position) in run.shown.iter().enumerate() {
            // Those that start out closer than that swing out of the way.
            let near = (2.5 * BILLBOARD_WORLD_SIZE).min(0.8 * homes[index].distance(from));
            assert!(
                position.distance(from) > near - 0.02,
                "item {index} flew through the viewer"
            );
            // Nothing jumps: the fastest item still takes several frames.
            assert!(position.distance(previous[index]) < 12.0);
        }
        previous.clone_from(&run.shown);
    });

    let half_extent = viewpoint(from).half_extent;
    for &position in &run.shown {
        let view = in_view(position, from);
        assert!(view.z > 0.0);
        let on_screen = view.truncate() / view.z;
        assert!(on_screen.abs().cmple(half_extent * 1.1).all());
    }
    let likeness = run.likeness.unwrap();
    assert!(likeness > 0.6, "likeness is only {likeness}");

    run.go_home();
    play(&mut run, &thumbnails, |_| {});
    assert_eq!(run.shown, homes);
}

#[test]
fn restarting_elsewhere_continues_from_where_everything_is() {
    let points = scattered(200);
    let (mut run, thumbnails) = running(&points, Vec3::new(0.0, 0.0, 90.0));
    for _ in 0..40 {
        run.exchange(1.0 / 60.0, &thumbnails);
        run.advance(1.0 / 60.0);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    let before = run.shown.clone();
    let from = Vec3::new(60.0, 10.0, 5.0);
    run.start(
        Arc::new(gradient()),
        Framing::Fill,
        viewpoint(from),
        BACKGROUND,
    );
    let mut previous = before;
    play(&mut run, &thumbnails, |run| {
        for (now, before) in run.shown.iter().zip(&previous) {
            assert!(now.distance(*before) < 12.0);
        }
        previous.clone_from(&run.shown);
    });
    assert!(run
        .shown
        .iter()
        .all(|&position| in_view(position, from).z > 0.0));
    run.go_home();
    play(&mut run, &thumbnails, |_| {});
    for (item, point) in run.items.iter().zip(&points) {
        assert_eq!(run.shown[run.item_of[&item.image_id]], point.position);
    }
}

#[test]
fn even_a_single_image_comes_close_enough_to_fill_the_screen() {
    let from = Vec3::new(0.0, 0.0, 40.0);
    for size in [[300, 400], [200, 400], [1600, 900], [100, 700]] {
        let mut points = scattered(1);
        points[0].source_size = Some(size.into());
        let (mut run, thumbnails) = running(&points, from);
        run.start(
            Arc::new(gradient()),
            Framing::Fill,
            viewpoint(from),
            BACKGROUND,
        );
        play(&mut run, &thumbnails, |_| {});
        let place = in_view(run.shown[0], from);
        let on_screen = run.items[0].half_extent / place.z;
        let screen = viewpoint(from).half_extent;
        assert!(
            on_screen.cmpge(screen * 0.95).all(),
            "{size:?}: {on_screen}"
        );
    }
}

#[test]
fn stopping_halts_everything_wherever_it_is() {
    let from = Vec3::new(3.0, 1.0, 14.0);
    let points = scattered(300);
    // Among the first frames, halfway, and once there is nothing to solve.
    for frames in [1, 15, 40, 70, 130] {
        let (mut run, thumbnails) = running(&points, from);
        for _ in 0..frames {
            run.exchange(1.0 / 60.0, &thumbnails);
            run.advance(1.0 / 60.0);
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
        let stopped_at = run.shown.clone();
        run.stop();
        assert_eq!((run.stage(), run.likeness), (None, None));
        let mut frames = 0;
        play(&mut run, &thumbnails, |run| {
            assert_eq!(run.shown, stopped_at);
            frames += 1;
        });
        assert!(frames <= 1, "there is nowhere left to fly to");
        run.go_home();
        play(&mut run, &thumbnails, |_| {});
        assert!(run
            .shown
            .iter()
            .zip(&points)
            .all(|(shown, point)| *shown == point.position));
    }
}

#[test]
fn a_new_layout_changes_where_items_return_to() {
    let points = scattered(60);
    let (mut run, thumbnails) = running(&points, Vec3::new(0.0, 0.0, 90.0));
    play(&mut run, &thumbnails, |_| {});
    let mosaic = run.shown.clone();
    let likeness = run.likeness;
    assert!(run.shows(&points, 0) && likeness.is_some());

    // One item moves, another goes, one comes and all are renumbered.
    let mut laid_out: Vec<BillboardPoint> = points
        .iter()
        .map(|point| BillboardPoint {
            image_id: point.image_id + 1000,
            ..point.clone()
        })
        .collect();
    run.adopt(&laid_out, 1);
    assert_eq!(run.likeness, likeness, "the picture is still the same");
    laid_out[1].position = Vec3::new(5.0, 6.0, 7.0);
    laid_out.remove(0);
    laid_out.push(BillboardPoint {
        image_id: 1,
        point_key: Some("new".into()),
        position: Vec3::splat(9.0),
        ..points[0].clone()
    });
    assert!(!run.shows(&laid_out, 1));
    run.adopt(&laid_out, 2);
    assert!(run.shows(&laid_out, 2));
    assert_eq!(run.likeness, None, "an item of the picture is missing");
    play(&mut run, &thumbnails, |_| {});
    assert_eq!(run.shown[..59], mosaic[1..]);
    assert_eq!(run.shown[59], Vec3::splat(9.0));
    for (point, shown) in run.as_shown(&laid_out).iter().zip(&run.shown) {
        assert_eq!(point.position, *shown);
    }

    run.go_home();
    play(&mut run, &thumbnails, |_| {});
    for (point, shown) in laid_out.iter().zip(&run.shown) {
        assert_eq!(point.position, *shown);
    }
}

/// Compares with what a ray does in the camera's own space.
#[test]
fn a_picture_is_not_judged_by_items_it_no_longer_has() {
    let points = scattered(60);
    let from = Vec3::new(0.0, 0.0, 90.0);
    let other_picture = |point: &mut BillboardPoint| point.media_rev += 1;
    let other_size = |point: &mut BillboardPoint| point.scale = 0.4;
    for change in [other_picture, other_size] {
        let (mut run, thumbnails) = running(&points, from);
        let mut points = points.clone();
        change(&mut points[3]);
        run.adopt(&points, 1);
        play(&mut run, &thumbnails, |run| assert_eq!(run.likeness, None));
        run.start(
            Arc::new(gradient()),
            Framing::Whole,
            viewpoint(from),
            BACKGROUND,
        );
        play(&mut run, &thumbnails, |_| {});
        assert!(run.likeness.is_some());
    }
}

#[test]
fn a_ray_hits_the_nearest_item_whether_or_not_it_is_loaded() {
    let camera = Transform::from_xyz(20.0, 10.0, 70.0).looking_at(Vec3::ZERO, Vec3::Y);
    let points = scattered(400);
    let morph = ImageMorph::displacing(&points, camera);
    let to_camera = camera.to_matrix().inverse();
    let (mut hits, mut blocked) = (0, 0);
    for (index, aimed_at) in points.iter().enumerate() {
        let aside = Vec3::new(noise(index + 500) - 0.5, noise(index + 900) - 0.5, 0.0);
        let direction = (aimed_at.position + aside * BILLBOARD_WORLD_SIZE * 1.5
            - camera.translation)
            .normalize();
        let ray = to_camera.transform_vector3(direction);
        let expected = points
            .iter()
            .filter(|point| {
                let center = to_camera.transform_point3(point.position);
                let crossing = ray * (center.z / ray.z) - center;
                crossing.x.abs() <= BILLBOARD_WORLD_SIZE * 0.375
                    && crossing.y.abs() <= BILLBOARD_WORLD_SIZE * 0.5
            })
            .min_by(|left, right| {
                let depth = |point: &BillboardPoint| -to_camera.transform_point3(point.position).z;
                depth(left).total_cmp(&depth(right))
            })
            .map(|point| point.image_id);
        let hit = morph.nearest_hit(camera.translation, direction);
        assert_eq!(hit.map(|hit| hit.image_id), expected);
        hits += usize::from(expected.is_some());
        blocked += usize::from(expected.is_some_and(|hit| hit != aimed_at.image_id));
    }
    assert!(hits > 100 && hits < 400 && blocked > 10, "{hits} {blocked}");
    let away = morph.nearest_hit(camera.translation, camera.back().into());
    assert!(away.is_none());
}

struct Folder(PathBuf);

impl Drop for Folder {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn descriptor(permissions: &[&str]) -> ViewerModuleDescriptor {
    ViewerModuleDescriptor {
        plugin_id: "builtin:image-morph".to_owned(),
        plugin_alias: "image-morph".to_owned(),
        plugin_name: "Image Morph".to_owned(),
        plugin_version: "0.1.0".to_owned(),
        plugin_runtime: PluginRuntimeKind::Wasm,
        module_id: "morph".to_owned(),
        qualified_id: "image-morph::morph".to_owned(),
        label: "Image Morph".to_owned(),
        description: String::new(),
        wit_world: spatial_viewer_sandbox::SUPPORTED_WIT_WORLD.to_owned(),
        sha256: String::new(),
        byte_len: 0,
        surfaces: vec![ViewerSurfaceKind::Ui, ViewerSurfaceKind::PixelBuffer],
        permissions: permissions
            .iter()
            .map(|&permission| permission.to_owned())
            .collect(),
        // The manifest's.
        limits: ViewerModuleLimits {
            max_memory_mib: 8,
            max_fuel_per_frame: 1_000_000,
            max_init_fuel: 10_000_000,
            max_ui_nodes: 32,
            max_pixel_buffers: 1,
            max_pixel_width: 96,
            max_pixel_height: 96,
            max_pixel_bytes_total: 36_864,
            max_tick_hz: 15,
            ..default()
        },
        default_visible: true,
        config_rev: 1,
        settings: Default::default(),
        artifact_url: String::new(),
        backend_actions: Vec::new(),
        backend_http_routes: Vec::new(),
    }
}

/// The bundled plugin in a viewer without a window, showing a catalog of
/// small grey pictures and, as the last item, a picture that gets brighter
/// from left to right.
fn app_with_plugin(folder: &Folder) -> (App, ModuleKey) {
    std::fs::create_dir_all(&folder.0).unwrap();
    let mut points = scattered(241);
    for (index, point) in points.iter_mut().enumerate() {
        let file = folder.0.join(format!("{index}.png"));
        let picture = if index == 240 {
            RgbaImage::from_fn(160, 90, |x, _| {
                let grey = (x * 255 / 159) as u8;
                Rgba([grey, grey, grey, 255])
            })
        } else {
            let grey = (index * 255 / 239) as u8;
            RgbaImage::from_pixel(30, 40, Rgba([grey, grey, grey, 255]))
        };
        picture.save(&file).unwrap();
        point.path = file.to_string_lossy().into();
        point.display_face_path = Some(point.path.clone());
    }
    let mut scene = crate::tests::test_scene();
    scene.image_points = points.clone();

    let mut app = App::new();
    app.add_plugins(MinimalPlugins)
        .insert_resource(TimeUpdateStrategy::ManualDuration(
            std::time::Duration::from_millis(64),
        ))
        .add_message::<bevy::input::mouse::MouseWheel>()
        .add_message::<crate::billboard_menu::WorldRightClick>()
        .init_resource::<ButtonInput<KeyCode>>()
        .init_resource::<ButtonInput<MouseButton>>()
        .init_resource::<ControlBindings>()
        .init_resource::<ControlInputState>()
        .init_resource::<TypingFocus>()
        .init_resource::<UiInputCapture>()
        .init_resource::<Assets<Image>>()
        .init_resource::<Assets<Mesh>>()
        .init_resource::<Assets<StandardMaterial>>()
        .init_resource::<Assets<MosaicMaterial>>()
        .init_resource::<Assets<ShaderStorageBuffer>>()
        .init_resource::<Mosaic>()
        .init_resource::<ViewBounds>()
        .init_resource::<PauseMenuState>()
        .insert_resource(crate::audio_stream::AudioPlaybackState::without_output())
        .insert_resource(crate::media_settings::MediaSettings::in_memory())
        .insert_resource(spatial_viewer_ui::AudioSettings::with_volume(1.0))
        .init_resource::<HudVisibility>()
        .init_resource::<PluginsPanel>()
        .init_resource::<ViewerNotices>()
        .init_resource::<CameraFlight>()
        .init_resource::<BillboardHover>()
        .init_resource::<SelectionState>()
        .init_resource::<TextEntry>()
        .insert_resource(ClearColor(Color::BLACK))
        .insert_resource(ImagePointIndex::new(&points))
        .insert_resource(NavigationTargets::from_positions([]))
        .insert_resource(ControlPanelState::new(Default::default()))
        .insert_resource(BillboardFacingSettings {
            axis: BillboardFacingAxis::All,
        })
        .insert_resource({
            let loading = ImageLoadingState::new(points.clone(), 1 << 30, 1, 0);
            let mut tiers = BillboardTierStore::default();
            tiers.rebuild_for_points(&points, loading.any_scored(), |point| {
                loading.point_texture_bytes(point)
            });
            tiers
        })
        .insert_resource(ImageLoadingState::new(points, 1 << 30, 1, 0))
        .insert_resource(scene)
        .add_plugins(ViewerPluginsPlugin::headless_sync());
    add_systems(&mut app);
    app.world_mut().resource_mut::<ImageMorph>().thumbnails =
        Thumbnails::with_cache_file(folder.0.join("thumbnails.bin"));
    app.world_mut().spawn((
        FlyCamera {
            yaw: 0.0,
            pitch: 0.0,
            sensitivity: 0.002,
            velocity: Vec3::ZERO,
            velocity_response: 6.5,
        },
        Transform::from_xyz(0.0, 8.0, 90.0).looking_at(Vec3::ZERO, Vec3::Y),
        Projection::Perspective(PerspectiveProjection {
            aspect_ratio: 16.0 / 9.0,
            ..default()
        }),
    ));

    let wasm = std::fs::read(
        Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../plugins/image-morph/viewer/image-morph.wasm"),
    )
    .unwrap();
    let (key, status) = app
        .world_mut()
        .resource_mut::<ViewerPluginsRuntime>()
        .load_module_sync(
            descriptor(&[
                "viewer:ui",
                "viewer:pixel_buffer",
                "viewer:input",
                "viewer:morph",
            ]),
            wasm,
        );
    assert!(matches!(status, ModuleStatus::Running), "got {status:?}");
    (app, key)
}

fn update_until(app: &mut App, what: &str, done: impl Fn(&ImageMorph) -> bool) {
    let started = Instant::now();
    loop {
        app.update();
        if done(app.world().resource::<ImageMorph>()) {
            return;
        }
        assert!(started.elapsed().as_secs() < 120, "never happened: {what}");
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
}

fn click(app: &mut App, key: &ModuleKey, button: &str) {
    app.world_mut()
        .resource_mut::<PluginUiEvents>()
        .push(PluginUiEvent::ButtonClick {
            module_key: key.as_str().to_owned(),
            node_id: button.to_owned(),
        });
}

/// The label of every button and text the plugin shows.
fn panel_texts(app: &App, key: &ModuleKey) -> Vec<String> {
    fn collect(node: &PluginUiNode, texts: &mut Vec<String>) {
        match &node.widget {
            PluginUiWidget::Column { children, .. }
            | PluginUiWidget::Row { children, .. }
            | PluginUiWidget::Card { children, .. } => {
                children.iter().for_each(|child| collect(child, texts));
            }
            PluginUiWidget::Text { text, .. } => texts.push(text.clone()),
            PluginUiWidget::Button { label, .. } => texts.push(label.clone()),
            _ => {}
        }
    }
    let mut texts = Vec::new();
    let runtime = app.world().resource::<ViewerPluginsRuntime>();
    let status = runtime.module_status(key);
    assert_eq!(status, Some(&ModuleStatus::Running));
    let surfaces = app.world().resource::<PluginUiSurfaces>();
    collect(&surfaces.panel(key.as_str()).unwrap().root, &mut texts);
    texts
}

#[test]
fn the_plugin_turns_the_catalog_into_a_picture_and_back() {
    let folder = Folder(std::env::temp_dir().join(format!("morph_e2e_{}", std::process::id())));
    let (mut app, key) = app_with_plugin(&folder);
    app.update();
    let homes = catalog_places(&app);

    // As the right-click entry does.
    let target = app.world().resource::<ExplorerScene>().image_points[240].clone();
    let mut morph = app.world_mut().resource_mut::<ImageMorph>();
    assert!(morph.is_offered());
    morph.use_item(Some(&target));
    update_until(&mut app, "a target", |morph| morph.target.is_some());
    for _ in 0..8 {
        app.update();
    }
    let texts = panel_texts(&app, &key);
    assert!(texts.contains(&"240.png".to_owned()), "{texts:?}");
    assert!(texts.contains(&"160 × 90".to_owned()), "{texts:?}");
    assert!(!app.world().resource::<ImageMorph>().is_displacing());

    click(&mut app, &key, START_BUTTON);
    update_until(&mut app, "a start", ImageMorph::is_moving);
    let start = *app
        .world_mut()
        .query_filtered::<&Transform, With<FlyCamera>>()
        .single(app.world())
        .unwrap();
    // Looking elsewhere changes nothing about the picture being made.
    for mut camera in app
        .world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .iter_mut(app.world_mut())
    {
        *camera = Transform::from_xyz(-70.0, 0.0, 0.0).looking_at(Vec3::ZERO, Vec3::Y);
    }
    for _ in 0..4 {
        app.update();
    }
    navigation_follows_what_is_shown(&mut app);
    // The loader only learns the places once everything rests there.
    assert_eq!(loader_places(&app), homes);
    update_until(&mut app, "a finished morph", |morph| {
        morph.activity() == MorphActivity::Holding && !morph.is_moving()
    });
    assert!(panel_texts(&app, &key).contains(&"Restore layout".to_owned()));
    assert!(app
        .world()
        .resource::<ViewBounds>()
        .drawn_elsewhere
        .is_some());

    // Whatever is saved of the catalog's arrangement comes from here.
    assert_eq!(catalog_places(&app), homes);
    let places = loader_places(&app);
    assert_eq!(places, shown_places(&app));
    let view = start.to_matrix().inverse();
    let mut brightness = [(0.0, 0.0); 4];
    for index in 0..240 {
        let place = view.transform_point3(places[&(index + 1)]);
        let across = place.x / -place.z / (16.0 / 9.0 * (std::f32::consts::PI / 8.0).tan());
        assert!(place.z < 0.0 && across.abs() < 1.05, "off screen: {place}");
        let column = (((across + 1.0) * 2.0) as usize).min(3);
        brightness[column].0 += index as f32 / 239.0;
        brightness[column].1 += 1.0;
    }
    let loading = app.world().resource::<ImageLoadingState>();
    assert_eq!(loading.loaded_len(), 0);
    let columns = brightness.map(|(sum, count)| sum / count);
    assert!(
        columns.windows(2).all(|pair| pair[0] + 0.1 < pair[1]),
        "left to right it should get brighter: {columns:?}"
    );

    click(&mut app, &key, RESTORE_BUTTON);
    update_until(&mut app, "the layout", |morph| !morph.is_displacing());
    app.update();
    assert_eq!(loader_places(&app), homes);
    assert_eq!(app.world().resource::<ViewBounds>().drawn_elsewhere, None);
    assert!(folder.0.join("thumbnails.bin").is_file());
}

/// With items in flight and none of them loaded.
fn navigation_follows_what_is_shown(app: &mut App) {
    let places = shown_places(app);
    let camera = |app: &mut App| {
        *app.world_mut()
            .query_filtered::<&Transform, With<FlyCamera>>()
            .single(app.world())
            .unwrap()
    };
    let before = camera(app);
    for key in [KeyCode::ArrowRight, KeyCode::KeyF] {
        app.world_mut()
            .resource_mut::<ButtonInput<KeyCode>>()
            .press(key);
    }

    app.world_mut()
        .resource_mut::<SelectionState>()
        .select_only_images([5]);
    app.world_mut()
        .run_system_once(crate::fit_view::fit_selection_to_view)
        .unwrap();
    let flight = app.world().resource::<CameraFlight>();
    let ahead = places[&5] - flight.destination().unwrap();
    assert!(ahead.angle_between(*before.forward()) < 1e-3, "{ahead}");

    app.world_mut()
        .run_system_once(crate::teleport_on_arrow_keys)
        .unwrap();
    let step = camera(app).translation - before.translation;
    let focus = before.translation + before.forward() * BILLBOARD_WORLD_SIZE * 1.5;
    let nearest = |to: Vec3| {
        let distances = places.values().map(|place| place.distance(to));
        distances.fold(f32::INFINITY, f32::min)
    };
    let from = places
        .values()
        .copied()
        .min_by(|left, right| left.distance(focus).total_cmp(&right.distance(focus)))
        .unwrap();
    assert!(step.length() > 1.0 && nearest(from + step) < 1e-3, "{step}");

    app.world_mut().resource_mut::<SelectionState>().clear();
    app.world_mut()
        .resource_mut::<ButtonInput<KeyCode>>()
        .reset_all();
}

/// Whether a press right in front of an item's place, `aside` of its middle in
/// item sizes, reaches its picture. The solver's timing decides whether another
/// picture ends up in between, so the press goes on through any it finds.
fn reaches_picture(app: &mut App, image_id: usize, aside: Vec2) -> bool {
    let world = app.world_mut();
    let camera = *world
        .query_filtered::<&Transform, With<FlyCamera>>()
        .single(world)
        .unwrap();
    let facing = *world.resource::<BillboardFacingSettings>();
    let mut loaded =
        world.query_filtered::<(&mut Transform, &mut GlobalTransform), With<MediaBillboard>>();
    for (mut transform, mut shown) in loaded.iter_mut(world) {
        face_camera(&mut transform, &camera, &facing);
        *shown = (*transform).into();
    }
    let scene = world.resource::<ExplorerScene>();
    let point = &scene.image_points[image_id - 1];
    let mut place = Transform::from_translation(world.resource::<ImageMorph>().place_of(point));
    face_camera(&mut place, &camera, &facing);
    let origin = place.transform_point((aside * BILLBOARD_WORLD_SIZE).extend(0.05));
    world
        .run_system_once(
            move |billboards: Query<(&MediaBillboard, &GlobalTransform, &Visibility)>,
                  morph: Res<ImageMorph>| {
                let mut depth = 0.0;
                while let Some(hit) = crate::manual_spacing::nearest_picture_hit(
                    origin + place.forward() * depth,
                    *place.forward(),
                    BILLBOARD_WORLD_SIZE,
                    &billboards,
                    &morph,
                ) {
                    depth += hit.distance;
                    if hit.image_id == image_id || depth > 0.1 {
                        return depth <= 0.1;
                    }
                    depth += 1e-5;
                }
                false
            },
        )
        .unwrap()
}

#[test]
fn a_press_finds_the_picture_that_is_shown_all_through_a_morph() {
    // Half sizes: the catalog has every item at 0.375 by 0.5.
    const WIDE: UVec2 = UVec2::new(400, 200);
    const IN_WIDE: Vec2 = Vec2::new(0.45, 0.0);
    const IN_CATALOG: Vec2 = Vec2::new(0.0, 0.4);
    const NOWHERE: Vec2 = Vec2::new(0.45, 0.4);
    let [kept, dropped_id, late_id, unloaded_id, unknown_id] = [1, 2, 3, 4, 5];

    fn load(app: &mut App, image_id: usize) -> Entity {
        let scene = app.world().resource::<ExplorerScene>();
        let point = scene.image_points[image_id - 1].clone();
        let (entity, _) = make_test_resident(app.world_mut(), point);
        let mut entity = app.world_mut().entity_mut(entity);
        entity.insert(Visibility::Inherited);
        entity.get_mut::<MediaBillboard>().unwrap().source_size = Some(WIDE);
        entity.id()
    }
    fn assert_wide(app: &mut App, image_id: usize, when: &str) {
        let found = [IN_WIDE, IN_CATALOG, NOWHERE].map(|at| reaches_picture(app, image_id, at));
        assert_eq!(found, [true, false, false], "{image_id} {when}");
    }

    let folder = Folder(std::env::temp_dir().join(format!("morph_pick_{}", std::process::id())));
    let (mut app, key) = app_with_plugin(&folder);
    app.world_mut().resource_mut::<ExplorerScene>().image_points[unknown_id - 1].source_size = None;
    load(&mut app, kept);
    let dropped = load(&mut app, dropped_id);
    assert_wide(&mut app, kept, "in the layout");

    start_with_last_item(&mut app, &key);
    update_until(&mut app, "a finished morph", |morph| {
        morph.activity() == MorphActivity::Holding && !morph.is_moving()
    });
    assert_wide(&mut app, kept, "in the morph");
    assert_wide(&mut app, dropped_id, "in the morph");
    // What was never loaded is as the catalog has it, or a square.
    let mut found =
        |image_id| [IN_WIDE, IN_CATALOG, NOWHERE].map(|at| reaches_picture(&mut app, image_id, at));
    assert_eq!(found(unloaded_id), [false, true, false]);
    assert_eq!(found(unknown_id), [true; 3]);

    // The mosaic goes on drawing a dropped picture in its own shape, and
    // takes on that of one that comes late.
    app.world_mut().despawn(dropped);
    let late = load(&mut app, late_id);
    // Nothing says whether it is drawn before or after it is taken in.
    app.update();
    app.update();
    assert_wide(&mut app, dropped_id, "after it was dropped");
    assert_wide(&mut app, late_id, "once loaded");
    let drawn = app.world().resource::<Mosaic>().half_extents_set().unwrap();
    let wide = [0.5, 0.25].map(|half| half * BILLBOARD_WORLD_SIZE);
    assert_eq!([dropped_id, late_id].map(|id| drawn[id - 1]), [wide; 2]);
    app.world_mut().despawn(late);
    // Nor does a changed catalog make it forget.
    app.world_mut().resource_mut::<ExplorerScene>().image_points[unloaded_id - 1].score = Some(0.5);
    app.world_mut()
        .resource_mut::<ExplorerScene>()
        .folder_generation += 1;
    app.update();
    assert_wide(&mut app, dropped_id, "in a changed catalog");

    click(&mut app, &key, RESTORE_BUTTON);
    update_until(&mut app, "the layout", |morph| !morph.is_displacing());
    assert_wide(&mut app, kept, "back in the layout");
}

fn shown_places(app: &App) -> HashMap<usize, Vec3> {
    app.world().resource::<ImageMorph>().shown().collect()
}

fn loader_places(app: &App) -> HashMap<usize, Vec3> {
    let loading = app.world().resource::<ImageLoadingState>();
    catalog_places(app)
        .into_keys()
        .map(|image_id| (image_id, loading.place_of(image_id).unwrap()))
        .collect()
}

fn tier_places(app: &App) -> HashMap<usize, Vec3> {
    let tiers = app.world().resource::<BillboardTierStore>();
    catalog_places(app)
        .into_keys()
        .map(|image_id| (image_id, tiers.position_of(image_id).unwrap()))
        .collect()
}

fn catalog_places(app: &App) -> HashMap<usize, Vec3> {
    let scene = app.world().resource::<ExplorerScene>();
    let points = scene.image_points.iter();
    points
        .map(|point| (point.image_id, point.position))
        .collect()
}

/// Takes the last item as the target and has the plugin start.
fn start_with_last_item(app: &mut App, key: &ModuleKey) {
    app.update();
    let target = app.world().resource::<ExplorerScene>().image_points[240].clone();
    app.world_mut()
        .resource_mut::<ImageMorph>()
        .use_item(Some(&target));
    update_until(app, "a target", |morph| morph.target.is_some());
    click(app, key, START_BUTTON);
    update_until(app, "a start", ImageMorph::is_moving);
}

fn in_flight(app: &mut App) -> bool {
    app.world_mut()
        .run_system_once(crate::morph_in_flight)
        .unwrap()
}

#[test]
fn the_buttons_stop_and_start_over_and_never_forget_the_layout() {
    let folder = Folder(std::env::temp_dir().join(format!("morph_buttons_{}", std::process::id())));
    let (mut app, key) = app_with_plugin(&folder);
    let homes = catalog_places(&app);
    app.update();

    // Two selected items are one too many to be the target.
    let select = |app: &mut App, ids: &[usize]| {
        app.world_mut()
            .resource_mut::<SelectionState>()
            .select_only_images(ids.iter().copied());
        app.update();
        click(app, &key, USE_SELECTED_BUTTON);
        for _ in 0..4 {
            app.update();
        }
    };
    select(&mut app, &[1, 2]);
    let morph = app.world().resource::<ImageMorph>();
    assert_eq!(morph.notice(), Some("Select a single item first."));
    select(&mut app, &[1]);
    update_until(&mut app, "a target", |morph| morph.target.is_some());
    let morph = app.world().resource::<ImageMorph>();
    assert_eq!(morph.notice(), None);
    assert_eq!(
        morph.target.as_ref().unwrap().description.label,
        "0.png",
        "the selected item"
    );

    app.world_mut()
        .resource_mut::<PluginUiEvents>()
        .push(PluginUiEvent::SelectChanged {
            module_key: key.as_str().to_owned(),
            node_id: FRAMING_SELECT.to_owned(),
            selected: 1,
        });
    // What is being dragged is still part of the layout.
    let hold = |app: &mut App, pressing: bool| {
        let mut selection = app.world_mut().resource_mut::<SelectionState>();
        selection.set_pressing(pressing);
    };
    hold(&mut app, true);
    click(&mut app, &key, START_BUTTON);
    for _ in 0..8 {
        app.update();
    }
    assert!(!app.world().resource::<ImageMorph>().is_displacing());
    hold(&mut app, false);
    update_until(&mut app, "a start", ImageMorph::is_moving);
    assert!(in_flight(&mut app), "nothing is loaded on the way");
    for _ in 0..20 {
        app.update();
    }

    click(&mut app, &key, STOP_BUTTON);
    update_until(&mut app, "a stop", |morph| {
        morph.activity() == MorphActivity::Holding
    });
    assert!(!in_flight(&mut app));
    let stopped_at = shown_places(&app);
    for _ in 0..30 {
        app.update();
    }
    let likeness = app.world().resource::<ImageMorph>().status(false).likeness;
    assert_eq!(likeness, None, "it never got to finish");
    assert_eq!(shown_places(&app), stopped_at);
    assert_eq!(loader_places(&app), stopped_at);
    assert_ne!(stopped_at, homes);

    click(&mut app, &key, START_BUTTON);
    update_until(&mut app, "another start", ImageMorph::is_moving);
    for (image_id, place) in shown_places(&app) {
        let moved = place.distance(stopped_at[&image_id]);
        assert!(moved < 5.0, "{image_id} jumped {moved} from where it was");
    }
    update_until(&mut app, "a finished morph", |morph| {
        morph.activity() == MorphActivity::Holding
    });
    // Uncropped, a picture this tall would take less than half of the screen.
    let covered = app
        .world()
        .resource::<ImageMorph>()
        .shown()
        .map(|(_, place)| {
            let distance = 90.0 - place.z;
            BILLBOARD_WORLD_SIZE.powi(2) * 0.75 / distance.powi(2)
        })
        .sum::<f32>();
    let screen = (2.0 * (std::f32::consts::PI / 8.0).tan()).powi(2) * 16.0 / 9.0;
    assert!(covered > screen * 0.8, "{covered} of {screen}");

    click(&mut app, &key, RESTORE_BUTTON);
    update_until(&mut app, "the layout", |morph| !morph.is_displacing());
    assert_eq!(loader_places(&app), homes);
    assert_eq!(catalog_places(&app), homes);
}

#[test]
fn a_morph_follows_the_catalog_and_ends_with_it() {
    let folder = Folder(std::env::temp_dir().join(format!("morph_changes_{}", std::process::id())));
    let (mut app, key) = app_with_plugin(&folder);
    start_with_last_item(&mut app, &key);
    update_until(&mut app, "a finished morph", |morph| {
        morph.activity() == MorphActivity::Holding
    });

    // A picture that was replaced gets its new colors, wherever it stands.
    let before = shown_places(&app);
    let replaced = folder.0.join("replaced.png");
    RgbaImage::from_pixel(30, 40, Rgba([250, 0, 0, 255]))
        .save(&replaced)
        .unwrap();
    let mut scene = app.world_mut().resource_mut::<ExplorerScene>();
    scene.image_points[7].display_face_path = Some(replaced.to_string_lossy().into());
    scene.image_points[7].media_rev += 1;
    update_until(&mut app, "the new colors", |morph| {
        let item = &morph.run.as_ref().unwrap().items[7];
        morph.thumbnails.get(&item.face.key).is_some_and(|read| {
            read.is_some_and(|thumbnail| thumbnail.0 == [[250, 0, 0]; THUMBNAIL_CELLS])
        })
    });
    update_until(&mut app, "rest", |morph| !morph.is_moving());
    assert_eq!(shown_places(&app), before);
    let likeness = app.world().resource::<ImageMorph>().status(false).likeness;
    assert_eq!(likeness, None, "nobody measured this picture");

    // New metadata for an item does not send the loader to the layout's place.
    let point = app.world().resource::<ExplorerScene>().image_points[11].clone();
    let next = BillboardPoint {
        coordinate_labels: [Some("new".into()), None, None],
        ..point.clone()
    };
    app.world_mut()
        .resource_mut::<ImageLoadingState>()
        .patch_point_metadata(&point, &next);
    assert_eq!(loader_places(&app), before);

    // Nothing of what was morphed is left in another catalog.
    let others: Vec<BillboardPoint> = scattered(5)
        .into_iter()
        .map(|point| BillboardPoint {
            image_id: point.image_id + 1000,
            point_key: Some(format!("other-{}", point.image_id).into()),
            ..point
        })
        .collect();
    let mut scene = app.world_mut().resource_mut::<ExplorerScene>();
    scene.image_points.clone_from(&others);
    scene.folder_generation += 1;
    app.world_mut()
        .resource_mut::<ImageLoadingState>()
        .update_points(others.clone());
    assert!(in_flight(&mut app), "the loader has yet to be told");
    app.update();
    assert!(!in_flight(&mut app));
    assert!(!app.world().resource::<ImageMorph>().is_displacing());
    assert_eq!(loader_places(&app), catalog_places(&app));
}

#[test]
fn a_real_picture_shows_once_it_is_large_enough_on_screen() {
    let folder = Folder(std::env::temp_dir().join(format!("morph_detail_{}", std::process::id())));
    let (mut app, key) = app_with_plugin(&folder);
    start_with_last_item(&mut app, &key);
    update_until(&mut app, "a finished morph", |morph| {
        morph.activity() == MorphActivity::Holding
    });

    let mut point = app.world().resource::<ExplorerScene>().image_points[9].clone();
    point.position = shown_places(&app)[&point.image_id];
    let surface = app.world_mut().spawn(Visibility::Inherited).id();
    let (billboard, _) = make_test_resident(app.world_mut(), point.clone());
    let mut billboard = app.world_mut().entity_mut(billboard);
    billboard.insert(BillboardGrowth::default());
    billboard
        .get_mut::<MediaBillboard>()
        .unwrap()
        .surface_assets
        .entity = Some(surface);

    // Twice half the field of view covers 1080 pixels without a window.
    let distance_at = |pixels: f32| {
        BILLBOARD_WORLD_SIZE * 1080.0 / (2.0 * (std::f32::consts::PI / 8.0).tan() * pixels)
    };
    for (pixels, real) in [(50.0, false), (63.0, false), (65.0, true), (57.0, true)]
        .into_iter()
        .chain([(55.0, false), (63.0, false)])
    {
        let place = point.position + Vec3::Z * distance_at(pixels);
        for mut camera in app
            .world_mut()
            .query_filtered::<&mut Transform, With<FlyCamera>>()
            .iter_mut(app.world_mut())
        {
            *camera = Transform::from_translation(place);
        }
        app.update();
        let shown = app.world().get::<Visibility>(surface).unwrap();
        assert_eq!(*shown == Visibility::Inherited, real, "at {pixels} px");
        // What loads next would be shown.
        let bounds = app.world().resource::<ViewBounds>();
        assert_eq!(bounds.is_beyond(place, point.position, 1.0), pixels < 64.0);
        assert!(bounds.is_beyond(place, point.position, 0.5));
    }

    click(&mut app, &key, RESTORE_BUTTON);
    update_until(&mut app, "the layout", |morph| !morph.is_displacing());
    app.update();
    let shown = app.world().get::<Visibility>(surface).unwrap();
    assert_eq!(*shown, Visibility::Inherited);
}

#[test]
fn the_layout_comes_back_when_the_plugin_goes_away() {
    let folder = Folder(std::env::temp_dir().join(format!("morph_gone_{}", std::process::id())));
    let (mut app, key) = app_with_plugin(&folder);
    app.update();
    // Without a target there is nothing to start, and the panel says so.
    app.world_mut()
        .resource_mut::<ImageMorph>()
        .requests
        .push(Request::Start(Framing::Whole));
    for _ in 0..8 {
        app.update();
    }
    let texts = panel_texts(&app, &key);
    assert!(
        texts.contains(&"Choose an image or video first.".to_owned()),
        "{texts:?}"
    );

    // A picture that cannot be read is reported without where it is.
    let mut target = app.world().resource::<ExplorerScene>().image_points[240].clone();
    let missing = BillboardPoint {
        display_face_path: Some("/secret/place/missing.png".into()),
        ..target.clone()
    };
    let mut morph = app.world_mut().resource_mut::<ImageMorph>();
    morph.use_item(Some(&missing));
    update_until(&mut app, "an error", |morph| {
        morph.choosing.is_none() && morph.wanted.is_none()
    });
    let status = app.world().resource::<ImageMorph>().status(false);
    assert_eq!(
        status.notice.as_deref(),
        Some("That target could not be opened.")
    );

    target.path = r"C:\Users\someone\picture.png".into();
    app.world_mut()
        .resource_mut::<ImageMorph>()
        .use_item(Some(&target));
    update_until(&mut app, "a target", |morph| morph.target.is_some());
    let status = app.world().resource::<ImageMorph>().status(false);
    assert_eq!(status.target.unwrap().label, "picture.png");
    app.update();
    click(&mut app, &key, START_BUTTON);
    update_until(&mut app, "a start", ImageMorph::is_moving);

    // It wants to start over, and is gone before that could happen.
    app.world_mut()
        .resource_mut::<SelectionState>()
        .set_pressing(true);
    click(&mut app, &key, START_BUTTON);
    for _ in 0..8 {
        app.update();
    }
    app.world_mut()
        .resource_mut::<ViewerPluginsRuntime>()
        .unload_module(&key);
    update_until(&mut app, "the layout", |morph| !morph.is_displacing());
    app.world_mut()
        .resource_mut::<SelectionState>()
        .set_pressing(false);
    for _ in 0..8 {
        app.update();
    }
    let morph = app.world().resource::<ImageMorph>();
    assert!(!morph.is_offered() && !morph.is_displacing());
}

#[test]
fn landed_morph_updates_tier_store_positions_and_metadata_patch_preserves_them() {
    let folder = Folder(std::env::temp_dir().join(format!("morph_tiers_{}", std::process::id())));
    let (mut app, key) = app_with_plugin(&folder);
    let homes = catalog_places(&app);
    assert_eq!(tier_places(&app), homes);

    start_with_last_item(&mut app, &key);
    update_until(&mut app, "a finished morph", |morph| {
        morph.activity() == MorphActivity::Holding && !morph.is_moving()
    });

    let shown = shown_places(&app);
    assert_ne!(shown, homes);
    assert_eq!(loader_places(&app), shown);
    assert_eq!(
        tier_places(&app),
        shown,
        "landing a morph must sync BillboardTierStore positions to match displayed positions"
    );

    // A metadata patch during a settled morph receives the home layout point from
    // `ExplorerScene::image_points` and must preserve the morphed displayed position
    // in BOTH `ImageLoadingState` and `BillboardTierStore`.
    let prev = app.world().resource::<ExplorerScene>().image_points[11].clone();
    assert_eq!(prev.position, homes[&prev.image_id]);
    let next = BillboardPoint {
        score: Some(0.95),
        coordinate_labels: [Some("patched".into()), None, None],
        ..prev.clone()
    };
    {
        let world = app.world_mut();
        let mut queue = bevy::ecs::world::CommandQueue::default();
        let mut loading = world.remove_resource::<ImageLoadingState>().unwrap();
        let mut cloud = crate::point_cloud::PointCloud::default();
        let mut images = world.remove_resource::<Assets<Image>>().unwrap();
        let mut materials = world.remove_resource::<Assets<StandardMaterial>>().unwrap();
        let mut tiers = world.remove_resource::<BillboardTierStore>().unwrap();
        {
            let mut commands = Commands::new(&mut queue, world);
            let _ = crate::catalog_load::patch_billboard_point_stores(
                &mut commands,
                &prev,
                &next,
                &mut loading,
                &mut cloud,
                &mut images,
                &mut materials,
                None,
                None,
                None,
                None,
                None,
                true,
                &mut tiers,
            );
        }
        queue.apply(world);
        world.insert_resource(loading);
        world.insert_resource(images);
        world.insert_resource(materials);
        world.insert_resource(tiers);
    }
    assert_eq!(loader_places(&app), shown);
    assert_eq!(
        tier_places(&app),
        shown,
        "metadata patch during a settled morph must preserve displayed positions in BillboardTierStore"
    );

    // Restoring layout must return `BillboardTierStore` positions back to home.
    click(&mut app, &key, RESTORE_BUTTON);
    update_until(&mut app, "the layout", |morph| !morph.is_displacing());
    assert_eq!(loader_places(&app), homes);
    assert_eq!(tier_places(&app), homes);
}

#[test]
fn local_video_targets_reject_playlists_even_with_a_movie_extension() {
    if !ffmpeg_available() {
        return;
    }
    let dir = crate::ffmpeg_pipe::test_support::TempDirGuard::new("morph-local");
    let movie = dir.path().join("movie.mp4");
    let list = dir.path().join("playlist.mp4");
    std::fs::copy(
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/morph/variable.mp4"),
        &movie,
    )
    .unwrap();
    std::fs::write(
        &list,
        "ffconcat version 1.0
file movie.mp4
",
    )
    .unwrap();
    assert!(crate::media_probe::probe_video_target(&movie).is_ok());
    assert!(crate::media_probe::probe_video_target(&list).is_err());
    assert!(crate::media_decode::single_video_preview(&list, 128).is_err());
}

#[test]
fn video_plays_every_frame_in_the_live_view_and_restores_the_layout() {
    if !ffmpeg_available() {
        return;
    }
    let folder = Folder(std::env::temp_dir().join(format!("morph_video_{}", std::process::id())));
    let (mut app, key) = app_with_plugin(&folder);
    app.update();
    let homes = catalog_places(&app);
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/video-rotation/video-90.mp4");
    let mut point = app.world().resource::<ExplorerScene>().image_points[0].clone();
    // A local video can have an image poster. Use the primary file.
    point.is_video = true;
    point.path = path.to_string_lossy().into();
    app.world_mut()
        .resource_mut::<crate::media_settings::MediaSettings>()
        .update(&point.settings_key(), |video| video.looping = false);
    app.world_mut()
        .resource_mut::<ImageMorph>()
        .use_item(Some(&point));
    update_until(&mut app, "video target", |morph| {
        morph.target.is_some() || morph.notice.is_some()
    });
    let morph = app.world().resource::<ImageMorph>();
    assert_eq!(morph.notice(), None);
    let target = &morph.target.as_ref().unwrap().description;
    assert_eq!((target.width, target.height), (180, 320));
    assert_eq!(target.label, "video-90.mp4");
    assert!(target.preview_width < target.preview_height);

    click(&mut app, &key, START_BUTTON);
    let frame = |morph: &ImageMorph| morph.video().map(|video| video.number);
    update_until(&mut app, "first video frame", |morph| {
        frame(morph) == Some(1) || morph.notice.is_some()
    });
    assert_eq!(frame(app.world().resource::<ImageMorph>()), Some(1));
    let places = shown_places(&app);
    assert_ne!(places, homes);
    app.world_mut().resource_mut::<PauseMenuState>().paused = true;
    for _ in 0..8 {
        app.update();
    }
    assert_eq!(frame(app.world().resource::<ImageMorph>()), Some(1));
    app.world_mut().resource_mut::<PauseMenuState>().paused = false;
    let offset = Vec3::new(50.0, -20.0, 8.0);
    app.world_mut()
        .query_filtered::<&mut Transform, With<FlyCamera>>()
        .single_mut(app.world_mut())
        .unwrap()
        .translation += offset;
    app.update();
    for (id, place) in shown_places(&app) {
        assert!(place.distance(places[&id] + offset) < 0.0001);
    }
    assert_eq!(loader_places(&app), homes);
    let mut seen = vec![1];
    let started = Instant::now();
    loop {
        app.update();
        let morph = app.world().resource::<ImageMorph>();
        assert_eq!(morph.notice(), None);
        let number = frame(morph).expect("a finished clip keeps its controls");
        if !morph
            .video()
            .unwrap()
            .controls
            .clock_advancing(MORPH_CHANNEL)
        {
            break;
        }
        if seen.last() != Some(&number) {
            seen.push(number);
        }
        assert!(started.elapsed().as_secs() < 10);
        std::thread::sleep(std::time::Duration::from_millis(1));
    }
    assert_eq!(seen, [1, 2, 3, 4, 5]);
    assert_eq!(catalog_places(&app), homes);

    app.init_resource::<crate::video_controls::VideoControlsState>()
        .init_resource::<crate::media_probe::MediaProbes>()
        .init_resource::<crate::video_stream::VideoPlaybackState>()
        .init_resource::<spatial_viewer_ui::PlaybackSettings>();
    let press = |app: &mut App, key| {
        let world = app.world_mut();
        world.resource_mut::<ButtonInput<KeyCode>>().press(key);
        world
            .run_system_once(crate::video_controls::handle_video_keyboard)
            .unwrap();
        world.resource_mut::<ButtonInput<KeyCode>>().reset_all();
        let controls = &world.resource::<ImageMorph>().video().unwrap().controls;
        (
            controls.clock_advancing(MORPH_CHANNEL),
            controls.clock(MORPH_CHANNEL).unwrap().normalized_time(),
        )
    };
    assert_eq!(press(&mut app, KeyCode::KeyK), (true, 0.0));
    update_until(&mut app, "replay", |morph| frame(morph) == Some(1));
    assert!(!press(&mut app, KeyCode::KeyK).0);
    assert_eq!(press(&mut app, KeyCode::KeyL), (false, 1.0));
    assert_eq!(press(&mut app, KeyCode::KeyJ), (false, 0.0));
    assert_eq!(press(&mut app, KeyCode::KeyK), (true, 0.0));
    click(&mut app, &key, STOP_BUTTON);
    update_until(&mut app, "stopped", |morph| {
        morph.activity() == MorphActivity::Holding
    });
    let stopped = shown_places(&app);
    for _ in 0..10 {
        app.update();
    }
    assert_eq!(shown_places(&app), stopped);
    click(&mut app, &key, RESTORE_BUTTON);
    update_until(&mut app, "restored", |morph| !morph.is_displacing());
    assert_eq!(loader_places(&app), homes);
}

pub(super) fn ffmpeg_available() -> bool {
    ["ffmpeg", "ffprobe"].into_iter().all(|program| {
        std::process::Command::new(program)
            .arg("-version")
            .output()
            .is_ok_and(|output| output.status.success())
    })
}
