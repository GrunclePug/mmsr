//! Choosing an image or local video from a file or catalog item.

use std::{
    path::{Path, PathBuf},
    sync::{mpsc::Receiver, Arc, Mutex},
};

use bevy::{
    prelude::*,
    winit::{EventLoopProxyWrapper, WinitUserEvent},
};
use spatial_morph::Target;
use spatial_viewer_sandbox::MorphTarget;

use super::{
    thumbnails::{content_of, Face},
    video::Clip,
};
use crate::{
    broken_files::is_not_found,
    components::VIDEOS_NEED_FFMPEG,
    file_dialog::{pick_morph_dialog, FolderPickOutcome},
    image_loading::BillboardPoint,
    media_decode::{atlas_content_geometry, open_image_file, single_video_preview},
    media_probe::probe_video_target,
    viewer_plugins::bridge::privacy_safe_label_fragment,
};

/// Longest side of the target's preview.
const PREVIEW_SIDE: u32 = 96;
const VIDEO_STILL_SIDE: u32 = 1024;

/// Where the next target comes from.
pub(super) enum TargetSource {
    /// The user picks a file, in a dialog that opens in this folder.
    Dialog(Option<PathBuf>),
    Video(PathBuf, Arc<str>),
    Item {
        label: String,
        face: Face,
    },
}

/// `Ok(None)` when the dialog was dismissed. An error may hold paths, which
/// are for the user's eyes only.
pub(super) type TargetOutcome = Result<Option<ChosenTarget>, String>;

pub(super) struct ChosenTarget {
    /// The folder it was picked from.
    pub folder: Option<PathBuf>,
    pub media: TargetMedia,
    pub description: MorphTarget,
}

pub(super) enum TargetMedia {
    Picture(Arc<Target>),
    Video(Clip),
}

impl TargetSource {
    pub(super) fn item(point: &BillboardPoint) -> Option<Self> {
        if point.is_video
            && point.is_decodable()
            && point.status == spatial_api::PointStatus::Ready
            && !point.path.is_empty()
        {
            return Some(Self::Video(
                PathBuf::from(&*point.path),
                point.settings_key(),
            ));
        }
        Some(Self::Item {
            label: label_of(&point.path),
            face: Face::of(point)?,
        })
    }

    /// Reads it on a thread of its own, and wakes the viewer when done.
    pub(super) fn read_in_background(
        self,
        proxy: Option<&EventLoopProxyWrapper>,
    ) -> Mutex<Receiver<TargetOutcome>> {
        let wake = proxy.map(|proxy| (**proxy).clone());
        let (sender, receiver) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let _ = sender.send(self.read());
            if let Some(wake) = wake {
                let _ = wake.send_event(WinitUserEvent::WakeUp);
            }
        });
        Mutex::new(receiver)
    }

    fn read(self) -> TargetOutcome {
        match self {
            Self::Dialog(folder) => {
                let folder = folder.map(|folder| folder.to_string_lossy().into_owned());
                match pick_morph_dialog(folder.as_deref()) {
                    FolderPickOutcome::Selected(file) => read_file(Path::new(&file)).map(Some),
                    FolderPickOutcome::Cancelled => Ok(None),
                    FolderPickOutcome::Unavailable(message) => Err(message),
                }
            }
            Self::Video(path, key) => read_video(&path, Some(key)).map(Some),
            Self::Item { label, face } => {
                let (rgba, size) = face
                    .decode(VIDEO_STILL_SIDE)
                    .map_err(|error| format!("Could not read {label}: {error:#}"))?;
                describe(label, &rgba, size).map(Some)
            }
        }
    }
}

fn read_video(file: &Path, key: Option<Arc<str>>) -> Result<ChosenTarget, String> {
    let label = label_of(&file.to_string_lossy());
    let read = || -> anyhow::Result<_> {
        let path = std::fs::canonicalize(file)?;
        anyhow::ensure!(path.is_file(), "Choose a local video file.");
        let (info, pixel_aspect, start) = probe_video_target(&path)?;
        let mut still = single_video_preview(&path, VIDEO_STILL_SIDE)?;
        let video = info.video.as_ref().expect("probed video track");
        let size = UVec2::new(video.width, video.height);
        let (crop, displayed) = atlas_content_geometry(&still, Some(size));
        let pixel_aspect = if displayed == size {
            pixel_aspect
        } else {
            pixel_aspect.recip()
        };
        still.content = crop;
        Ok((
            Clip {
                path,
                start,
                size: displayed,
                pixel_aspect,
                settings_key: key.unwrap_or_else(|| file.to_string_lossy().into()),
                info: Arc::new(info),
                passthrough: super::video::passthrough_args(),
            },
            content_of(&still),
        ))
    };
    let (clip, (pixels, size)) = read().map_err(|error| {
        if is_not_found(&error) && file.is_file() {
            // The video is there, so what is missing is the program.
            VIDEOS_NEED_FFMPEG.to_owned()
        } else {
            format!("Could not read {label}: {error:#}")
        }
    })?;
    let description = preview(label, &pixels, size, clip.display_size())?;
    Ok(ChosenTarget {
        folder: None,
        media: TargetMedia::Video(clip),
        description,
    })
}

pub(super) fn read_file(file: &Path) -> Result<ChosenTarget, String> {
    let extension = file
        .extension()
        .and_then(|ext| ext.to_str())
        .unwrap_or_default()
        .to_ascii_lowercase();
    let mut target = match extension.as_str() {
        "mp4" | "m4v" | "mov" | "mkv" | "webm" | "avi" | "ogv" => read_video(file, None)?,
        "png" | "jpg" | "jpeg" | "webp" | "bmp" => read_image(file)?,
        _ => read_image(file).or_else(|_| read_video(file, None))?,
    };
    target.folder = file.parent().map(Path::to_path_buf);
    Ok(target)
}

fn read_image(file: &Path) -> Result<ChosenTarget, String> {
    let label = label_of(&file.to_string_lossy());
    // The reader refuses links, which are fine when the user points at one.
    let picture = std::fs::canonicalize(file)
        .map_err(anyhow::Error::from)
        .and_then(|file| open_image_file(&file))
        .map_err(|error| format!("Could not read {label}: {error:#}"))?;
    let size = UVec2::from(picture.dimensions());
    describe(label, &picture, size)
}

/// What plugins may call the picture at `path`.
fn label_of(path: &str) -> String {
    match privacy_safe_label_fragment(path) {
        label if label.is_empty() => "Picture".to_owned(),
        label => label,
    }
}

fn describe(label: String, rgba: &[u8], size: UVec2) -> Result<ChosenTarget, String> {
    let picture = Target::from_rgba(rgba, size.x as usize, size.y as usize)
        .ok_or_else(|| format!("{label} is empty."))?;
    Ok(ChosenTarget {
        folder: None,
        media: TargetMedia::Picture(Arc::new(picture)),
        description: preview(label, rgba, size, size)?,
    })
}

fn preview(label: String, rgba: &[u8], pixels: UVec2, size: UVec2) -> Result<MorphTarget, String> {
    let scale = (PREVIEW_SIDE as f32 / size.max_element() as f32).min(1.0);
    let preview_size = (size.as_vec2() * scale).round().as_uvec2().max(UVec2::ONE);
    let preview = image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(pixels.x, pixels.y, rgba)
        .map(|picture| image::imageops::thumbnail(&picture, preview_size.x, preview_size.y))
        .ok_or_else(|| format!("{label} is empty."))?;
    Ok(MorphTarget {
        revision: 0,
        label,
        width: size.x,
        height: size.y,
        preview_width: preview_size.x,
        preview_height: preview_size.y,
        preview_rgba: preview.into_raw().into(),
    })
}

#[cfg(test)]
mod tests {
    use image::{Rgba, RgbaImage};

    use super::*;

    #[test]
    fn targets_are_described_at_any_shape() {
        for (width, height, preview) in [(1, 1, (1, 1)), (400, 200, (96, 48)), (3, 900, (1, 96))] {
            let picture = RgbaImage::from_pixel(width, height, Rgba([9, 8, 7, 255]));
            let target = describe("p".into(), &picture, UVec2::new(width, height)).unwrap();
            let shown = &target.description;
            assert_eq!((shown.width, shown.height), (width, height));
            assert_eq!((shown.preview_width, shown.preview_height), preview);
            assert_eq!(shown.preview_rgba.len() as u32, preview.0 * preview.1 * 4);
        }
        assert!(describe("p".into(), &[], UVec2::ZERO).is_err());
    }
}
