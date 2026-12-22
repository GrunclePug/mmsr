//! Where saved copies go: the folder the settings screen chooses, which
//! the viewer hands to an action that saves something, and tells effects
//! they may act inside. Also keeps what the catalog says about each path's
//! media (its key, revision and whether it streams) current for the probes.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::{
    mpsc::{channel, Receiver, TryRecvError},
    Arc,
};

use bevy::prelude::*;
use bevy::winit::{EventLoopProxyWrapper, WinitUserEvent};
use spatial_api::ProjectionPoint;
use spatial_viewer_ui::{DownloadDestination, DownloadSettings};

use crate::file_dialog::{pick_folder_dialog, FolderPickOutcome};
use crate::image_loading::settings_key;
use crate::media_probe::{MediaProbes, ProbedMedia};
use crate::session_stream::SessionStreamTask;
use crate::ExplorerScene;

/// Where downloads go under the user's Downloads folder; the plugin that
/// saves adds a folder per site inside it.
const DOWNLOADS_SUBFOLDER: &str = "URL catalogs";

/// The folder the server saves into for `destination`; `None` keeps copies
/// in its catalog cache.
pub(crate) fn download_directory(destination: &DownloadDestination) -> Option<PathBuf> {
    match destination {
        DownloadDestination::DownloadsFolder => dirs::download_dir()
            .or_else(|| dirs::home_dir().map(|home| home.join("Downloads")))
            .map(|downloads| downloads.join(DOWNLOADS_SUBFOLDER)),
        DownloadDestination::CatalogCache => None,
        DownloadDestination::Folder(folder) => Some(folder.clone()),
    }
}

/// What the catalog says about each path's media.
pub(crate) fn probed_media(
    points: &[ProjectionPoint],
    session: Option<&str>,
) -> HashMap<Arc<str>, ProbedMedia> {
    let session_id = session.map(Arc::from);
    points
        .iter()
        .filter_map(|point| {
            let streamed = point.web.as_ref().is_some_and(|web| web.streamed);
            (!point.path.is_empty() || (streamed && point.point_key.is_some())).then(|| {
                (
                    settings_key(point.point_key.as_deref(), &point.path),
                    ProbedMedia {
                        path: PathBuf::from(&point.path),
                        point_key: point.point_key.clone(),
                        session_id: if streamed { session_id.clone() } else { None },
                        primary_rev: point.playback_revision(),
                        streamed,
                    },
                )
            })
        })
        .collect()
}

/// Keeps the probes' view of the catalog's media in step with the scene:
/// which paths stream, and the revision each probe is valid for.
pub(crate) fn sync_media_probes(
    scene: Res<ExplorerScene>,
    session: Option<Res<SessionStreamTask>>,
    mut probes: ResMut<MediaProbes>,
) {
    if probes.scene_generation == Some(scene.folder_generation) {
        return;
    }
    probes.scene_generation = Some(scene.folder_generation);
    let session = session
        .as_deref()
        .and_then(SessionStreamTask::shown_session_id);
    probes.set_media(
        scene.client.clone(),
        probed_media(&scene.projection.points, session),
    );
}

fn apply_download_folder_outcome(settings: &mut DownloadSettings, outcome: FolderPickOutcome) {
    match outcome {
        FolderPickOutcome::Selected(folder) => {
            settings.destination = DownloadDestination::Folder(PathBuf::from(folder));
            settings.dialog_error = None;
        }
        FolderPickOutcome::Cancelled => {
            settings.dialog_error = None;
        }
        FolderPickOutcome::Unavailable(message) => {
            settings.dialog_error = Some(message);
        }
    }
}

/// Opens a folder dialog when the settings screen's "Choose folder" is
/// pressed, and makes the folder picked the download destination.
pub(crate) fn choose_download_folder(
    mut settings: ResMut<DownloadSettings>,
    mut dialog: Local<Option<Receiver<FolderPickOutcome>>>,
    proxy: Option<Res<EventLoopProxyWrapper>>,
) {
    if settings.choose_folder_requested {
        settings.choose_folder_requested = false;
        if dialog.is_none() {
            let initial = download_directory(&settings.destination)
                .map(|directory| directory.to_string_lossy().into_owned());
            let wake_proxy = proxy.as_deref().map(|proxy| (**proxy).clone());
            let (sender, receiver) = channel();
            std::thread::spawn(move || {
                let _ = sender.send(pick_folder_dialog(initial.as_deref()));
                if let Some(wake_proxy) = wake_proxy {
                    let _ = wake_proxy.send_event(WinitUserEvent::WakeUp);
                }
            });
            *dialog = Some(receiver);
        }
    }
    let Some(receiver) = dialog.as_ref() else {
        return;
    };
    match receiver.try_recv() {
        Ok(outcome) => {
            *dialog = None;
            apply_download_folder_outcome(&mut settings, outcome);
        }
        Err(TryRecvError::Empty) => {}
        Err(TryRecvError::Disconnected) => {
            *dialog = None;
            settings.dialog_error = Some("Folder dialog failed.".to_owned());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_catalogs_media_is_described_by_key_revision_and_streaming() {
        let point = |path: &str, key: &str, rev: u64, streamed: bool| ProjectionPoint {
            image_id: 0,
            point_key: Some(key.to_owned()),
            path: path.to_owned(),
            position: [0.0; 3],
            metric_position: None,
            group: None,
            width: None,
            height: None,
            media_type: "video".to_owned(),
            duration_seconds: None,
            coordinate_labels: [None, None, None],
            web: streamed.then(|| spatial_api::WebMedia {
                source_url: "https://example.com/v".to_owned(),
                streamed: true,
                links_to: None,
            }),
            score: None,
            status: spatial_api::PointStatus::Ready,
            semantic_target_eligible: false,
            mutable_position: false,
            media_rev: 0,
            primary_rev: rev,
            caps: Vec::new(),
            face_path: None,
            face_label: None,
            score_detail: None,
            progress: None,
            position_provisional: false,
        };
        let media = probed_media(
            &[
                point("/m/a.mp4", "k1", 3, true),
                point("/m/b.mp4", "k2", 0, false),
                point("", "k3", 0, false),
                point("", "k4", 0, true),
                point("", "k5", 0, true),
            ],
            Some("fixture"),
        );
        assert_eq!(media.len(), 4);
        assert!(!media.contains_key("point:k3"));
        assert!(media["point:k4"].path.as_os_str().is_empty());
        assert_eq!(media["point:k5"].point_key.as_deref(), Some("k5"));
        let a = &media["point:k1"];
        assert_eq!(a.point_key.as_deref(), Some("k1"));
        assert_eq!(a.primary_rev, 3);
        assert!(a.streamed);
        assert_eq!(a.session_id.as_deref(), Some("fixture"));
        assert!(!media["point:k2"].streamed);
    }

    #[test]
    fn downloads_go_to_a_folder_of_their_own_unless_kept_in_the_cache() {
        assert_eq!(download_directory(&DownloadDestination::CatalogCache), None);
        let chosen = PathBuf::from("E:/saved");
        assert_eq!(
            download_directory(&DownloadDestination::Folder(chosen.clone())),
            Some(chosen)
        );
        let downloads = download_directory(&DownloadDestination::DownloadsFolder);
        assert!(downloads.is_some_and(|folder| folder.ends_with(DOWNLOADS_SUBFOLDER)));
    }

    #[test]
    fn unavailable_folder_dialog_surfaces_error_and_keeps_destination() {
        let mut settings = DownloadSettings {
            destination: DownloadDestination::CatalogCache,
            choose_folder_requested: false,
            dialog_error: None,
        };
        apply_download_folder_outcome(
            &mut settings,
            FolderPickOutcome::Unavailable("No desktop file-chooser portal available.".to_owned()),
        );
        assert_eq!(settings.destination, DownloadDestination::CatalogCache);
        assert!(settings
            .summary()
            .contains("Downloads save to the catalog cache"));
        assert!(settings
            .summary()
            .contains("No desktop file-chooser portal available."));

        apply_download_folder_outcome(
            &mut settings,
            FolderPickOutcome::Selected("/tmp/downloads".to_owned()),
        );
        assert_eq!(
            settings.destination,
            DownloadDestination::Folder(PathBuf::from("/tmp/downloads"))
        );
        assert_eq!(settings.dialog_error, None);
    }
}
