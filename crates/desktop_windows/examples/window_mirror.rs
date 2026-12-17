//! Shows another application's window live, scaled to fit, and passes the
//! pointer through to it over the mirror, as a check of capture and
//! passthrough end to end. A click on the mirror makes the application the
//! foreground window, so it gets the keyboard too; a click beside the mirror
//! takes it back.
//!
//! ```sh
//! cargo run --release -p desktop_windows --example window_mirror              # list windows
//! cargo run --release -p desktop_windows --example window_mirror -- notepad   # mirror one
//! ```
//!
//! The argument picks the first window whose title contains it, ignoring
//! case. Passthrough moves the real window behind the mirror while it is
//! used; closing the mirror puts it back.

use bevy::asset::RenderAssetUsages;
use bevy::input::mouse::{MouseButtonInput, MouseScrollUnit, MouseWheel};
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::window::{CursorOptions, PrimaryWindow, RawHandleWrapper};
use desktop_windows::{
    list_windows, maybe_run_input_helper_from_args, CaptureOptions, FrameProjection, Passthrough,
    PassthroughAim, PointerButton, WindowCapture, WindowId,
};

#[derive(Resource)]
struct Mirror {
    window: WindowId,
    capture: WindowCapture,
    frame_size: UVec2,
    capture_end_reported: bool,
}

/// Started once the mirror's own window exists.
#[derive(Resource, Default)]
struct MirrorPassthrough(Option<Passthrough>);

#[derive(Component)]
struct MirrorSprite;

fn main() {
    maybe_run_input_helper_from_args();
    let windows: Vec<_> = list_windows()
        .expect("windows can be listed")
        .into_iter()
        .filter(|window| window.process_id != std::process::id())
        .collect();
    let Some(filter) = std::env::args().nth(1) else {
        for window in &windows {
            let executable = window.executable_name.as_deref().unwrap_or("?");
            println!("{executable:<28} {}", window.title);
        }
        return;
    };
    let filter = filter.to_lowercase();
    let Some(target) = windows
        .iter()
        .find(|window| window.title.to_lowercase().contains(&filter))
    else {
        eprintln!("no window title contains {filter:?}; run without arguments to list them");
        std::process::exit(1);
    };
    let capture = WindowCapture::start(target.id, &CaptureOptions::default())
        .expect("the window can be captured");
    App::new()
        .add_plugins(DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: format!("Mirror of {}", target.title),
                ..default()
            }),
            ..default()
        }))
        .insert_resource(ClearColor(Color::srgb(0.08, 0.08, 0.09)))
        .insert_resource(Mirror {
            window: target.id,
            capture,
            frame_size: UVec2::ZERO,
            capture_end_reported: false,
        })
        .init_resource::<MirrorPassthrough>()
        .add_systems(Startup, spawn_camera_and_sprite)
        .add_systems(
            Update,
            (
                start_passthrough,
                show_latest_frame,
                fit_sprite_to_window,
                pass_the_pointer_through,
                report_capture_end,
            )
                .chain(),
        )
        .run();
}

fn spawn_camera_and_sprite(mut commands: Commands) {
    commands.spawn(Camera2d);
    commands.spawn((Sprite::default(), MirrorSprite));
}

fn start_passthrough(
    mirror: Res<Mirror>,
    mut passthrough: ResMut<MirrorPassthrough>,
    host: Single<&RawHandleWrapper, With<PrimaryWindow>>,
) {
    if passthrough.0.is_some() {
        return;
    }
    let session = Passthrough::start(host.get_window_handle()).expect("passthrough starts");
    session.set_guest_windows(&[mirror.window]);
    passthrough.0 = Some(session);
}

fn show_latest_frame(
    mut mirror: ResMut<Mirror>,
    mut images: ResMut<Assets<Image>>,
    mut sprite: Single<&mut Sprite, With<MirrorSprite>>,
) {
    let Some(frame) = mirror.capture.take_frame() else {
        return;
    };
    let size = UVec2::new(frame.width, frame.height);
    match images.get_mut(&sprite.image) {
        Some(image) if size == mirror.frame_size => image.data = Some(frame.pixels),
        // First frame, or the window was resized: a new texture.
        _ => {
            sprite.image = images.add(Image::new(
                Extent3d {
                    width: frame.width,
                    height: frame.height,
                    depth_or_array_layers: 1,
                },
                TextureDimension::D2,
                frame.pixels,
                TextureFormat::Rgba8UnormSrgb,
                RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD,
            ));
            mirror.frame_size = size;
        }
    }
}

/// Largest size with the frame's aspect that fits the mirror window, never
/// above the frame's own size so text stays pixel-sharp.
fn fit_sprite_to_window(
    mirror: Res<Mirror>,
    window: Single<&Window, With<PrimaryWindow>>,
    mut sprite: Single<&mut Sprite, With<MirrorSprite>>,
) {
    if mirror.frame_size == UVec2::ZERO {
        return;
    }
    let frame = mirror.frame_size.as_vec2();
    let scale = (window.size() / frame).min_element().min(1.0);
    sprite.custom_size = Some(frame * scale);
}

/// The sprite's rectangle in physical pixels of the mirror window, origin
/// top left: the camera is centered on the sprite at one unit per logical
/// pixel.
fn sprite_rect(window: &Window, sprite: &Sprite) -> Option<Rect> {
    let size = sprite.custom_size? * window.scale_factor();
    let center = window.physical_size().as_vec2() / 2.0;
    Some(Rect::from_center_size(center, size))
}

/// Lets the pointer through to the mirrored window while it is over the
/// mirror, while passthrough keeps the mirror in front (it or the mirrored
/// window has the keyboard).
fn pass_the_pointer_through(
    mirror: Res<Mirror>,
    passthrough: Res<MirrorPassthrough>,
    buttons: Res<ButtonInput<MouseButton>>,
    mut button_events: MessageReader<MouseButtonInput>,
    mut wheel_events: MessageReader<MouseWheel>,
    window: Single<(&Window, &mut CursorOptions), With<PrimaryWindow>>,
    sprite: Single<&Sprite, With<MirrorSprite>>,
) {
    let (window, mut cursor_options) = window.into_inner();
    let Some(session) = passthrough.0.as_ref() else {
        button_events.clear();
        wheel_events.clear();
        return;
    };
    let phys_size = window.resolution.physical_size();
    session.set_host_hit_test(cursor_options.hit_test);
    session.notify_host_pointer(
        cursor_options
            .hit_test
            .then(|| window.physical_cursor_position())
            .flatten()
            .map(|p| [f64::from(p.x), f64::from(p.y)]),
        [phys_size.x, phys_size.y],
        f64::from(window.scale_factor()),
    );
    let pointer = if cursor_options.hit_test {
        window.physical_cursor_position()
    } else {
        session
            .pointer_on_host()
            .map(|[x, y]| Vec2::new(x as f32, y as f32))
    };
    let rect = sprite_rect(window, &sprite);
    let over_mirror = pointer
        .zip(rect)
        .is_some_and(|(pointer, rect)| rect.contains(pointer));
    let aim = (session.window_holds_pointer()
        || (session.in_front() && over_mirror && buttons.get_pressed().next().is_none()))
    .then_some(rect)
    .flatten()
    .map(|rect| PassthroughAim {
        window: mirror.window,
        projection: FrameProjection {
            host_from_frame: [
                [f64::from(rect.width()), 0.0, f64::from(rect.min.x)],
                [0.0, f64::from(rect.height()), f64::from(rect.min.y)],
                [0.0, 0.0, 1.0],
            ],
        },
    });
    let has_aim = aim.is_some();
    let has_aim = session.aim(aim).is_ok() && has_aim;
    for event in button_events.read() {
        let button = match event.button {
            MouseButton::Left => PointerButton::Primary,
            MouseButton::Right => PointerButton::Secondary,
            MouseButton::Middle => PointerButton::Middle,
            MouseButton::Back => PointerButton::Back,
            MouseButton::Forward => PointerButton::Forward,
            MouseButton::Other(_) => continue,
        };
        session.forward_host_button(button, event.state.is_pressed());
    }
    for wheel in wheel_events.read() {
        session.forward_host_wheel(
            -f64::from(wheel.x),
            -f64::from(wheel.y),
            matches!(wheel.unit, MouseScrollUnit::Line),
        );
    }
    let hit_test = !(has_aim && session.wants_host_click_through());
    if cursor_options.hit_test != hit_test {
        cursor_options.hit_test = hit_test;
    }
}

fn report_capture_end(mut mirror: ResMut<Mirror>) {
    if !mirror.capture_end_reported {
        if let Some(end) = mirror.capture.ended() {
            info!("capture ended: {end:?}");
            mirror.capture_end_reported = true;
        }
    }
}
