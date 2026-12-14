//! Minimal repro: does `Hdr` + `DepthPrepass` blank a camera that renders to
//! an IMAGE target?
//!
//! This exists because whole-view DLSS upscaling needs BOTH -- `Hdr` so the
//! view target can be storage-bound (DLSS writes its output as a storage
//! image, and `Rgba8UnormSrgb` cannot be), and the prepasses so meshes
//! contribute depth and motion. In the viewer, turning both on renders the
//! scene nearly black, and disabling either one fixes it. Every candidate
//! inside the viewer was eliminated by disabling it independently, which
//! leaves the combination itself, on Bevy's own mesh path.
//!
//! The viewer is far too large to be evidence, so this reduces the claim to a
//! cube, a light and a camera, with the one structural feature the viewer has
//! and a default Bevy app does not: the 3D camera renders into an `Image`,
//! which a 2D camera then presents.
//!
//! Run each combination and compare the counts:
//!
//! ```text
//! cargo run --example hdr_prepass_repro -- plain
//! cargo run --example hdr_prepass_repro -- prepass
//! cargo run --example hdr_prepass_repro -- hdr
//! cargo run --example hdr_prepass_repro -- hdr prepass
//! ```
//!
//! Each prints how many pixels of the render target are lit. If `hdr prepass`
//! reports far fewer than `hdr`, the interaction reproduces outside the
//! viewer and belongs upstream.

use bevy::app::AppExit;
use bevy::asset::RenderAssetUsages;
use bevy::camera::RenderTarget;
use bevy::core_pipeline::prepass::{DepthPrepass, MotionVectorPrepass};
use bevy::core_pipeline::tonemapping::Tonemapping;
use bevy::image::TextureFormatPixelInfo;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat, TextureUsages};
use bevy::render::view::Hdr;

/// Which features the run under test turns on.
#[derive(Resource, Clone, Copy)]
struct Options {
    hdr: bool,
    prepass: bool,
    /// Leave Bevy's default tonemapping in place instead of `None`.
    ///
    /// Its own variable, because `Tonemapping::None` on an HDR target means
    /// NOTHING converts the linear buffer for display -- so testing HDR with
    /// it pinned off confounds "HDR breaks the render" with "the render was
    /// never converted".
    tonemap: bool,
    /// Render straight to the window instead of to an `Image`.
    ///
    /// The control: if the interaction only shows up on the image path, that
    /// narrows it from "HDR plus prepass" to "HDR plus prepass plus an image
    /// render target", which is a much more specific claim.
    to_window: bool,
}

/// The image the 3D camera renders into, and the readback target.
#[derive(Resource)]
struct SceneImage(Handle<Image>);

/// Frames rendered so far, so the readback happens after the pipeline has
/// settled rather than on a frame that may still be warming up.
#[derive(Resource, Default)]
struct FrameCount(u32);

const SIZE: UVec2 = UVec2::new(320, 200);

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let options = Options {
        hdr: args.iter().any(|arg| arg == "hdr"),
        prepass: args.iter().any(|arg| arg == "prepass"),
        to_window: args.iter().any(|arg| arg == "window"),
        tonemap: args.iter().any(|arg| arg == "tonemap"),
    };
    println!(
        "hdr={} prepass={} tonemap={} target={}",
        options.hdr,
        options.prepass,
        options.tonemap,
        if options.to_window { "window" } else { "image" }
    );

    App::new()
        .add_plugins(DefaultPlugins)
        .insert_resource(options)
        .init_resource::<FrameCount>()
        .add_systems(Startup, setup)
        .add_systems(Update, read_back)
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut images: ResMut<Assets<Image>>,
    options: Res<Options>,
) {
    // A lit cube, centred, filling a good part of the frame.
    #[allow(clippy::disallowed_methods)]
    let cube_color = Color::srgb(0.8, 0.3, 0.3);
    commands.spawn((
        Mesh3d(meshes.add(Cuboid::new(1.5, 1.5, 1.5))),
        MeshMaterial3d(materials.add(StandardMaterial {
            base_color: cube_color,
            unlit: true,
            ..default()
        })),
        Transform::from_xyz(0.0, 0.0, 0.0),
    ));
    commands.spawn((
        DirectionalLight {
            illuminance: 10_000.0,
            ..default()
        },
        Transform::from_xyz(4.0, 6.0, 5.0).looking_at(Vec3::ZERO, Vec3::Y),
    ));

    let mut image = Image::new_fill(
        Extent3d {
            width: SIZE.x,
            height: SIZE.y,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        &[0, 0, 0, 255],
        // The same format the viewer's scene render target uses.
        TextureFormat::Bgra8UnormSrgb,
        RenderAssetUsages::default(),
    );
    image.texture_descriptor.usage = TextureUsages::TEXTURE_BINDING
        | TextureUsages::COPY_DST
        | TextureUsages::COPY_SRC
        | TextureUsages::RENDER_ATTACHMENT;
    let image = images.add(image);
    commands.insert_resource(SceneImage(image.clone()));

    // Spawned as ONE bundle rather than a spawn followed by conditional
    // `insert`s. `Camera3d` brings required components with it, and inserting
    // over an entity that already has them is a different operation from
    // spawning with them -- which is exactly the kind of difference this repro
    // must not introduce itself while testing for one.
    let camera = commands
        .spawn((
            Camera3d::default(),
            Camera {
                order: -1,
                ..default()
            },
            Transform::from_xyz(0.0, 0.0, 4.0).looking_at(Vec3::ZERO, Vec3::Y),
            Msaa::Off,
        ))
        .id();
    if !options.tonemap {
        // Matches the viewer, which runs no tonemapping today.
        commands.entity(camera).insert(Tonemapping::None);
    }
    if !options.to_window {
        commands
            .entity(camera)
            .insert(RenderTarget::Image(image.clone().into()));
    }
    if options.hdr {
        commands.entity(camera).insert(Hdr);
    }
    if options.prepass {
        commands
            .entity(camera)
            .insert((DepthPrepass, MotionVectorPrepass));
    }

    // Presents the render target, exactly as the viewer does.
    if !options.to_window {
        commands.spawn((
            Camera2d,
            Camera {
                order: 0,
                ..default()
            },
        ));
        commands.spawn((
            Sprite {
                image,
                custom_size: Some(SIZE.as_vec2()),
                ..default()
            },
            Transform::IDENTITY,
        ));
    }
}

/// Counts lit pixels in the render target once the pipeline has settled.
///
/// Uses `Screenshot::image`, which reads the texture back off the GPU. An
/// `Image`'s CPU-side `data` is the bytes it was CREATED with and is not
/// updated by rendering into it, so counting those would report the clear
/// colour forever -- which it did, on every configuration including the ones
/// known to work.
fn read_back(
    mut frames: ResMut<FrameCount>,
    scene: Option<Res<SceneImage>>,
    options: Res<Options>,
    mut commands: Commands,
) {
    frames.0 += 1;
    // Configurable, because each of HDR, the prepass and tonemapping adds a
    // pipeline that must be COMPILED before it can draw, and Bevy skips a
    // draw whose pipeline is not ready yet. A fixed small number of frames
    // therefore measures shader compilation, not rendering.
    let settle: u32 = std::env::var("REPRO_FRAMES")
        .ok()
        .and_then(|value| value.parse().ok())
        .unwrap_or(10);
    if frames.0 != settle {
        return;
    }
    let screenshot = match (options.to_window, scene) {
        // The control: same scene straight to the window, so "image target" can
        // be told apart from "HDR and prepass" as the cause.
        (true, _) => bevy::render::view::screenshot::Screenshot::primary_window(),
        (false, Some(scene)) => bevy::render::view::screenshot::Screenshot::image(scene.0.clone()),
        (false, None) => return,
    };
    commands.spawn(screenshot).observe(
        |captured: On<bevy::render::view::screenshot::ScreenshotCaptured>,
         mut exit: MessageWriter<AppExit>| {
            let image = &captured.image;
            let Some(data) = image.data.as_ref() else {
                println!("CUBE PIXELS: unavailable (no data in capture)");
                exit.write(AppExit::Success);
                return;
            };
            let pixel: usize = image
                .texture_descriptor
                .format
                .pixel_size()
                .expect("the capture format has a fixed pixel size");
            let total = data.len() / pixel;
            // The cube is the only RED thing in frame, so count pixels
            // whose red channel leads -- but measure the lead against the
            // BACKGROUND rather than a fixed threshold. Tonemapping and
            // HDR both move absolute values around, so any hardcoded
            // cut-off measures the grade instead of the geometry: an
            // earlier `r > 40` version reported zero for every
            // configuration once tonemapping darkened the frame, including
            // ones known to draw.
            //
            // The background is whatever the corner texel is, which is
            // never covered by the centred cube.
            let corner = &data[0..pixel];
            let (bg_b, bg_g, bg_r) = (corner[0] as i32, corner[1] as i32, corner[2] as i32);
            let mut cube = 0usize;
            let mut sum_r = 0u64;
            for texel in data.chunks_exact(pixel) {
                // Bgra8UnormSrgb: B, G, R, A.
                let (b, g, r) = (texel[0] as i32, texel[1] as i32, texel[2] as i32);
                sum_r += r as u64;
                // Differs from the background AND is red-dominant.
                let differs = (r - bg_r).abs() + (g - bg_g).abs() + (b - bg_b).abs() > 12;
                if differs && r > g + 8 && r > b + 8 {
                    cube += 1;
                }
            }
            // The centre texel is inside the cube and the corner is not,
            // so printing both makes a null result checkable rather than
            // trusted: if they are equal, nothing was drawn.
            let mid = (total / 2) * pixel;
            println!(
                "CUBE PIXELS: {cube} of {total} ({:.1}%)  mean red {:.1}  centre {:?} corner {:?}",
                100.0 * cube as f32 / total as f32,
                sum_r as f64 / total as f64,
                &data[mid..mid + pixel],
                corner
            );
            // Written out so the frame can be LOOKED at. Two different
            // pixel metrics have already given confidently wrong answers
            // here, and an image cannot.
            if let Some(path) = std::env::var_os("REPRO_PNG") {
                let mut rgba = Vec::with_capacity(total * 4);
                for texel in data.chunks_exact(pixel) {
                    rgba.extend_from_slice(&[texel[2], texel[1], texel[0], 255]);
                }
                let width = image.texture_descriptor.size.width;
                let height = image.texture_descriptor.size.height;
                match image::save_buffer(
                    std::path::Path::new(&path),
                    &rgba,
                    width,
                    height,
                    image::ColorType::Rgba8,
                ) {
                    Ok(()) => println!("  wrote {}", path.to_string_lossy()),
                    Err(error) => println!("  PNG write failed: {error}"),
                }
            }
            exit.write(AppExit::Success);
        },
    );
}
