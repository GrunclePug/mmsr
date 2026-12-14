//! Choosing the picture to morph into: an image file, or an item's picture.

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

use super::thumbnails::Face;
use crate::{
    catalog_load::{pick_image_dialog, FolderPickOutcome},
    image_loading::BillboardPoint,
    media_decode::open_image_file,
    viewer_plugins::bridge::privacy_safe_label_fragment,
};

/// Longest side of the target's preview.
const PREVIEW_SIDE: u32 = 96;
const VIDEO_STILL_SIDE: u32 = 1024;

/// Where the next target comes from.
pub(super) enum TargetSource {
    /// The user picks a file, in a dialog that opens in this folder.
    Dialog(Option<PathBuf>),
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
    pub picture: Arc<Target>,
    pub description: MorphTarget,
}

impl TargetSource {
    pub(super) fn item(point: &BillboardPoint) -> Option<Self> {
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
                match pick_image_dialog(folder.as_deref()) {
                    FolderPickOutcome::Selected(file) => read_file(Path::new(&file)).map(Some),
                    FolderPickOutcome::Cancelled => Ok(None),
                    FolderPickOutcome::Unavailable(message) => Err(message),
                }
            }
            Self::Item { label, face } => {
                let (rgba, size) = face
                    .decode(VIDEO_STILL_SIDE)
                    .map_err(|error| format!("Could not read {label}: {error:#}"))?;
                describe(label, &rgba, size).map(Some)
            }
        }
    }
}

fn read_file(file: &Path) -> Result<ChosenTarget, String> {
    let label = label_of(&file.to_string_lossy());
    // The reader refuses links, which are fine when the user points at one.
    let picture = std::fs::canonicalize(file)
        .map_err(anyhow::Error::from)
        .and_then(|file| open_image_file(&file))
        .map_err(|error| format!("Could not read {label}: {error:#}"))?;
    let size = UVec2::from(picture.dimensions());
    let mut target = describe(label, &picture, size)?;
    target.folder = file.parent().map(Path::to_path_buf);
    Ok(target)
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
    let scale = (PREVIEW_SIDE as f32 / size.max_element() as f32).min(1.0);
    let preview_size = (size.as_vec2() * scale).round().as_uvec2().max(UVec2::ONE);
    let preview = image::ImageBuffer::<image::Rgba<u8>, _>::from_raw(size.x, size.y, rgba)
        .map(|picture| image::imageops::thumbnail(&picture, preview_size.x, preview_size.y))
        .ok_or_else(|| format!("{label} is empty."))?;
    Ok(ChosenTarget {
        folder: None,
        picture: Arc::new(picture),
        description: MorphTarget {
            revision: 0,
            label,
            width: size.x,
            height: size.y,
            preview_width: preview_size.x,
            preview_height: preview_size.y,
            preview_rgba: preview.into_raw().into(),
        },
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
