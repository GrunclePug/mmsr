//! A local file is decoded off the render thread and uploaded only while a
//! photographic backdrop is in use. The sandbox never receives its path.

use std::{
    path::PathBuf,
    sync::mpsc::{channel, Receiver, TryRecvError},
};

use bevy::{
    asset::RenderAssetUsages,
    image::{ImageAddressMode, ImageSampler, ImageSamplerDescriptor},
    prelude::*,
    render::{
        render_resource::{Extent3d, TextureDimension, TextureFormat},
        renderer::RenderDevice,
    },
    winit::{EventLoopProxyWrapper, WinitUserEvent},
};
use spatial_viewer_ui::{
    scenery::{SceneryRequest, ScenerySettings, SceneryStatus},
    ViewerNotices,
};

use crate::{
    catalog_load::{pick_image_dialog, FolderPickOutcome},
    media_decode::open_image_file,
};

const MAX_SIDE: u32 = 8192;
const MAX_PIXELS: u32 = 8192 * 4096;

#[derive(Resource, Default)]
pub(super) struct Backdrop {
    pub texture: Option<Handle<Image>>,
    pub aspect: f32,
    attempted: Option<PathBuf>,
}

type Outcome = Result<Option<(PathBuf, Image)>, String>;

/// A native dialog cannot be cancelled by dropping the result channel.
/// Keep its slot until it actually exits. Switching away and back must
/// neither open a second dialog nor adopt a stale selection.
pub(super) struct ReadTask {
    receiver: Receiver<Outcome>,
    source: Option<PathBuf>,
    abandoned: bool,
}

impl ReadTask {
    fn poll(&mut self, settings: &ScenerySettings) -> Option<Outcome> {
        self.abandoned |= !settings.background.uses_file() || settings.image != self.source;
        let result = match self.receiver.try_recv() {
            Err(TryRecvError::Empty) => return None,
            Err(TryRecvError::Disconnected) => Err("The image reader stopped.".to_string()),
            Ok(outcome) => outcome,
        };
        Some(if self.abandoned { Ok(None) } else { result })
    }
}

fn read(path: Option<PathBuf>, dialog: bool, limit: u32) -> Outcome {
    let path = if dialog {
        let folder = path
            .as_deref()
            .and_then(|p| p.parent())
            .and_then(|p| p.to_str());
        match pick_image_dialog(folder) {
            FolderPickOutcome::Selected(file) => PathBuf::from(file),
            FolderPickOutcome::Cancelled => return Ok(None),
            FolderPickOutcome::Unavailable(reason) => return Err(reason),
        }
    } else if let Some(path) = path {
        path
    } else {
        return Ok(None);
    };
    // Keep the exact requested path. Resolving symlinks here would also
    // bypass the regular-file checks in the shared image loader.
    let mut pixels = open_image_file(&path).map_err(|e| format!("{e:#}"))?;
    let (w, h) = pixels.dimensions();
    if w == 0 || h == 0 {
        return Err("The background is empty.".into());
    }
    let scale = ((MAX_PIXELS as f64 / (f64::from(w) * f64::from(h))).sqrt())
        .min(f64::from(limit.min(MAX_SIDE)) / f64::from(w.max(h)));
    if scale < 1.0 {
        let size = |x| ((f64::from(x) * scale).round() as u32).max(1);
        pixels = image::imageops::thumbnail(&pixels, size(w), size(h));
    }
    let mut image = Image::new(
        Extent3d {
            width: pixels.width(),
            height: pixels.height(),
            ..default()
        },
        TextureDimension::D2,
        pixels.into_raw(),
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD,
    );
    image.sampler = ImageSampler::Descriptor(ImageSamplerDescriptor {
        address_mode_u: ImageAddressMode::Repeat,
        ..ImageSamplerDescriptor::linear()
    });
    Ok(Some((path, image)))
}

#[allow(clippy::too_many_arguments)]
pub(super) fn load(
    mut requests: MessageReader<SceneryRequest>,
    mut settings: ResMut<ScenerySettings>,
    mut status: ResMut<SceneryStatus>,
    mut backdrop: ResMut<Backdrop>,
    mut task: Local<Option<ReadTask>>,
    mut images: ResMut<Assets<Image>>,
    device: Res<RenderDevice>,
    proxy: Option<Res<EventLoopProxyWrapper>>,
    mut notices: ResMut<ViewerNotices>,
) {
    let dialog = requests
        .read()
        .any(|request| matches!(request, SceneryRequest::ChooseImage));
    if !settings.background.uses_file()
        && (backdrop.attempted.is_some() || !status.image.is_empty())
    {
        *backdrop = Backdrop::default();
        status.image.clear();
    }
    if let Some(active) = task.as_mut() {
        let Some(outcome) = active.poll(&settings) else {
            return;
        };
        *task = None;
        status.choosing = false;
        match outcome {
            Ok(Some((path, image))) => {
                status.image = format!("Loaded · {} × {} pixels", image.width(), image.height());
                backdrop.aspect = image.width() as f32 / image.height() as f32;
                backdrop.texture = Some(images.add(image));
                if backdrop.attempted.as_ref() != Some(&path) {
                    backdrop.attempted = Some(path.clone());
                    settings.image = Some(path);
                }
            }
            Ok(None) => {}
            Err(reason) => {
                status.image = if backdrop.texture.is_some() {
                    "Kept previous picture"
                } else {
                    "Using sky · choose a picture"
                }
                .to_owned();
                notices.post(format!("Could not open background – {reason}"));
            }
        }
    }
    if !settings.background.uses_file() || (!dialog && settings.image == backdrop.attempted) {
        return;
    }
    let path = settings.image.clone();
    if !dialog {
        backdrop.attempted = path.clone();
        backdrop.texture = None;
    }
    status.choosing = true;
    let (sender, receiver) = channel();
    *task = Some(ReadTask {
        receiver,
        source: path.clone(),
        abandoned: false,
    });
    let wake = proxy.as_deref().map(|proxy| (**proxy).clone());
    let limit = device.limits().max_texture_dimension_2d;
    std::thread::spawn(move || {
        let _ = sender.send(read(path, dialog, limit));
        if let Some(wake) = wake {
            let _ = wake.send_event(WinitUserEvent::WakeUp);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_viewer_ui::scenery::Background;

    #[test]
    fn switching_away_keeps_the_reader_slot_and_discards_a_late_choice() {
        let (sender, receiver) = channel();
        let mut reader = ReadTask {
            receiver,
            source: None,
            abandoned: false,
        };
        let mut settings = ScenerySettings::default();
        assert!(reader.poll(&settings).is_none());
        settings.background = Background::Panorama;
        sender
            .send(Ok(Some(("stale.png".into(), Image::default()))))
            .unwrap();
        assert!(matches!(reader.poll(&settings), Some(Ok(None))));
    }

    #[test]
    fn a_launch_picture_loads_without_turning_into_a_preference_edit() {
        let folder = format!("viewer-scenery-{}", std::process::id());
        let dir = std::env::temp_dir().join(&folder);
        std::fs::create_dir_all(&dir).unwrap();
        let requested = dir.join("..").join(folder).join("sky.png");
        image::RgbaImage::new(8, 4).save(&requested).unwrap();
        let result = read(Some(requested.clone()), false, 2);
        std::fs::remove_file(&requested).unwrap();
        std::fs::remove_dir(dir).unwrap();
        let (loaded, image) = result.unwrap().unwrap();
        assert_eq!(loaded, requested);
        assert!(image.width().max(image.height()) <= 2);
    }

    #[test]
    fn invalid_photos_never_replace_the_background() {
        assert!(read(Some(PathBuf::from("missing-photo.png")), false, MAX_SIDE).is_err());
        assert!(read(Some(PathBuf::from(".")), false, MAX_SIDE).is_err());
        assert!(read(None, false, MAX_SIDE).unwrap().is_none());
    }
}
