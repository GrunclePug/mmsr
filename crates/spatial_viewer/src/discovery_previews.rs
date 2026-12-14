//! A single bounded preview request independent of paused world loading.
use crate::{session_stream::SessionStreamTask, ExplorerScene};
use bevy::{
    asset::RenderAssetUsages,
    prelude::*,
    render::render_resource::{Extent3d, TextureDimension, TextureFormat},
};
use crossbeam_channel::{bounded, Receiver};
use spatial_viewer_ui::{
    discovery_panel::{Panel, Thumbnail},
    PauseMenuState,
};

#[derive(Resource, Default)]
pub(crate) struct Loader {
    requested: Option<String>,
    retry: Option<std::time::Instant>,
    pending: Option<Receiver<(String, Result<Image, String>)>>,
}
fn decode(bytes: &[u8]) -> Result<Image, String> {
    let reader =
        image::io::Reader::with_format(std::io::Cursor::new(bytes), image::ImageFormat::Jpeg);
    let (width, height) = reader.into_dimensions().map_err(|e| e.to_string())?;
    if width > 448 || height > 448 {
        return Err("Invalid preview dimensions".into());
    }
    let rgba = image::load_from_memory_with_format(bytes, image::ImageFormat::Jpeg)
        .map_err(|e| e.to_string())?
        .to_rgba8();
    Ok(Image::new(
        Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rgba.into_raw(),
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::default(),
    ))
}
pub(crate) fn drive(
    mut loader: ResMut<Loader>,
    mut panel: ResMut<Panel>,
    mut images: ResMut<Assets<Image>>,
    pause: Res<PauseMenuState>,
    scene: Res<ExplorerScene>,
    session: Option<Res<SessionStreamTask>>,
    mut nodes: Query<(&mut ImageNode, &mut Node), With<Thumbnail>>,
) {
    let Some(id) = session.as_ref().and_then(|s| s.session_id()) else {
        return;
    };
    let current = panel
        .item
        .as_ref()
        .filter(|_| pause.discovering())
        .map(|i| i.digest.clone());
    if current != panel.shown {
        panel.shown = None;
        for (mut image, mut node) in &mut nodes {
            image.image = default();
            node.display = Display::None;
        }
    }
    if let Some(rx) = &loader.pending {
        match rx.try_recv() {
            Ok((digest, result)) if Some(&digest) == current.as_ref() => match result {
                Ok(image) => {
                    let ratio = image.width() as f32 / image.height() as f32;
                    let handle = images.add(image);
                    for (mut image, mut node) in &mut nodes {
                        image.image = handle.clone();
                        node.display = Display::Flex;
                        node.aspect_ratio = Some(ratio);
                    }
                    panel.shown = Some(digest);
                }
                Err(e) => {
                    panel.status = e;
                    loader.retry =
                        Some(std::time::Instant::now() + std::time::Duration::from_secs(3));
                }
            },
            Err(crossbeam_channel::TryRecvError::Empty) => return,
            _ => {}
        }
        loader.pending = None;
    }
    if current == loader.requested && loader.retry.is_none_or(|t| t > std::time::Instant::now()) {
        return;
    }
    loader.retry = None;
    loader.requested = current.clone();
    if let Some(digest) = current {
        let (tx, rx) = bounded(1);
        loader.pending = Some(rx);
        let client = scene.client.clone();
        let session = id.to_owned();
        std::thread::spawn(move || {
            let result = client
                .discovery_thumbnail(&session, &digest)
                .and_then(|b| decode(&b));
            let _ = tx.send((digest, result));
        });
    }
}
