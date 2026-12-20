//! Downloading what a page links to: images and preview clips directly, and
//! videos and streams through yt-dlp. Every request names the page that
//! linked the file as its referrer, as a browser does: media hosts often
//! refuse requests that come from nowhere.

use std::collections::HashMap;
use std::fs;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::Mutex;
use std::thread;

use reqwest::blocking::Client;
use reqwest::header::{CONTENT_TYPE, REFERER};
use reqwest::Url;
use sha2::{Digest, Sha256};

use crate::html::IMAGE_EXTENSIONS;

/// Images smaller than this on both sides are icons, avatars and spacers,
/// not catalog content.
const MIN_IMAGE_SIDE: usize = 128;
/// Larger direct downloads are not thumbnails or preview clips.
const MAX_DIRECT_BYTES: u64 = 64 * 1024 * 1024;
const DIRECT_DOWNLOAD_WORKERS: usize = 6;
/// yt-dlp runs at once. Each is mostly waiting on its startup and the
/// network, so a few overlap well without crowding the connection.
pub(crate) const VIDEO_DOWNLOAD_WORKERS: usize = 4;
/// Video files the viewer plays as they are, which a direct download can
/// store without yt-dlp remuxing them.
pub(crate) const DIRECT_VIDEO_EXTENSIONS: [&str; 5] = ["mp4", "webm", "m4v", "mov", "mkv"];
/// Marks a file that was fetched and rejected, so a later fetch of the
/// catalog skips it without downloading it again.
const REJECTED_EXTENSION: &str = "rejected";
/// A file being written, before it takes its final name.
const PARTIAL_EXTENSION: &str = "partial";

/// The file name a URL's download is stored under, stable across fetches.
pub(crate) fn url_file_stem(url: &Url) -> String {
    let digest = Sha256::digest(url.as_str().as_bytes());
    digest[..12]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// What a direct download must turn out to be.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DirectKind {
    Image,
    /// A video file the viewer plays as it is, such as a hover clip.
    Video,
}

impl DirectKind {
    fn extensions(self) -> &'static [&'static str] {
        match self {
            DirectKind::Image => &["jpg", "jpeg", "png", "webp", "gif", "bmp"],
            DirectKind::Video => &DIRECT_VIDEO_EXTENSIONS,
        }
    }

    fn content_types(self) -> &'static [(&'static str, &'static str)] {
        match self {
            DirectKind::Image => &[
                ("image/jpeg", "jpg"),
                ("image/jpg", "jpg"),
                ("image/png", "png"),
                ("image/webp", "webp"),
                ("image/gif", "gif"),
                ("image/bmp", "bmp"),
            ],
            DirectKind::Video => &[
                ("video/mp4", "mp4"),
                ("video/webm", "webm"),
                ("video/x-m4v", "m4v"),
                ("video/quicktime", "mov"),
                ("video/x-matroska", "mkv"),
            ],
        }
    }

    fn noun(self) -> &'static str {
        match self {
            DirectKind::Image => "an image",
            DirectKind::Video => "a video",
        }
    }
}

/// The extension a `kind` download is stored under: from its content type,
/// or from its address when the server names no usable type.
fn direct_extension(kind: DirectKind, content_type: &str, url: &Url) -> Option<&'static str> {
    let content_type = content_type.to_ascii_lowercase();
    let by_type = kind
        .content_types()
        .iter()
        .find(|(mime, _)| content_type.starts_with(mime))
        .map(|(_, extension)| *extension);
    if by_type.is_some() || !content_type.is_empty() && content_type != "application/octet-stream" {
        return by_type;
    }
    let path = url.path().to_ascii_lowercase();
    kind.extensions()
        .iter()
        .find(|extension| path.ends_with(&format!(".{extension}")))
        .copied()
}

/// Runs `work` on every item, `workers` at a time, and returns the results
/// in the order of `items`.
pub(crate) fn parallel_map<T: Sync, R: Send>(
    items: &[T],
    workers: usize,
    work: impl Fn(&T) -> R + Sync,
) -> Vec<R> {
    let next = AtomicUsize::new(0);
    let results: Mutex<Vec<Option<R>>> = Mutex::new(items.iter().map(|_| None).collect());
    thread::scope(|scope| {
        for _ in 0..workers.min(items.len()) {
            scope.spawn(|| loop {
                let index = next.fetch_add(1, Ordering::Relaxed);
                let Some(item) = items.get(index) else {
                    return;
                };
                let result = work(item);
                results.lock().expect("parallel results lock")[index] = Some(result);
            });
        }
    });
    results
        .into_inner()
        .expect("parallel results lock")
        .into_iter()
        .map(|result| result.expect("every item was worked on"))
        .collect()
}

/// The files a folder of direct downloads already holds, by URL file stem.
pub(crate) struct FileStore {
    directory: PathBuf,
    existing: HashMap<String, PathBuf>,
}

/// What became of one direct download.
pub(crate) enum FileOutcome {
    Stored(PathBuf),
    /// Too small or too large, judged from the file itself. Remembered, so
    /// later fetches skip it.
    Rejected,
    /// Did not arrive as the kind expected this time: an error, a sign-in
    /// or bot check page, a format the viewer cannot show. Tried again next
    /// fetch.
    Failed(String),
    /// The fetch was cancelled before this file was downloaded.
    Cancelled,
}

impl FileStore {
    pub fn open(directory: PathBuf) -> std::io::Result<Self> {
        fs::create_dir_all(&directory)?;
        let mut existing = HashMap::new();
        for path in fs::read_dir(&directory)?
            .flatten()
            .map(|entry| entry.path())
        {
            let (Some(stem), Some(extension)) = (
                path.file_stem().and_then(|stem| stem.to_str()),
                path.extension().and_then(|extension| extension.to_str()),
            ) else {
                continue;
            };
            let extension = extension.to_ascii_lowercase();
            if extension == PARTIAL_EXTENSION {
                // Left by a fetch killed mid-write; never a whole image.
                let _ = fs::remove_file(&path);
            } else if extension == REJECTED_EXTENSION
                || IMAGE_EXTENSIONS.contains(&extension.as_str())
                || DIRECT_VIDEO_EXTENSIONS.contains(&extension.as_str())
            {
                existing.insert(stem.to_owned(), path);
            }
        }
        Ok(Self {
            directory,
            existing,
        })
    }

    /// Downloads every file of `requests` not stored yet, several at a
    /// time, naming `referrer` as the page that links them, and starts no
    /// new download once `cancel` is set. Outcomes come back in the order of
    /// `requests`.
    pub fn fetch_all(
        &mut self,
        client: &Client,
        requests: &[(Url, DirectKind)],
        referrer: &Url,
        cancel: &AtomicBool,
    ) -> Vec<FileOutcome> {
        let outcomes = parallel_map(requests, DIRECT_DOWNLOAD_WORKERS, |(url, kind)| {
            if let Some(stored) = self.stored(url) {
                stored
            } else if cancel.load(Ordering::Relaxed) {
                FileOutcome::Cancelled
            } else {
                self.download(client, url, *kind, referrer)
            }
        });
        for ((url, _), outcome) in requests.iter().zip(&outcomes) {
            if let FileOutcome::Stored(path) = outcome {
                self.existing.insert(url_file_stem(url), path.clone());
            }
        }
        outcomes
    }

    fn stored(&self, url: &Url) -> Option<FileOutcome> {
        let path = self.existing.get(&url_file_stem(url))?;
        Some(
            if path.extension().and_then(|extension| extension.to_str()) == Some(REJECTED_EXTENSION)
            {
                FileOutcome::Rejected
            } else {
                FileOutcome::Stored(path.clone())
            },
        )
    }

    fn download(
        &self,
        client: &Client,
        url: &Url,
        kind: DirectKind,
        referrer: &Url,
    ) -> FileOutcome {
        let stem = url_file_stem(url);
        let reject = || {
            let _ = fs::write(
                self.directory.join(format!("{stem}.{REJECTED_EXTENSION}")),
                url.as_str(),
            );
            FileOutcome::Rejected
        };
        let response = match client
            .get(url.clone())
            .header(REFERER, referrer.as_str())
            .send()
            .and_then(|response| response.error_for_status())
        {
            Ok(response) => response,
            Err(error) => return FileOutcome::Failed(format!("{url}: {error}")),
        };
        let content_type = response
            .headers()
            .get(CONTENT_TYPE)
            .and_then(|value| value.to_str().ok())
            .unwrap_or_default()
            .to_owned();
        let Some(extension) = direct_extension(kind, &content_type, url) else {
            return FileOutcome::Failed(format!(
                "{url}: answered with {}, not {}",
                if content_type.is_empty() {
                    "no content type"
                } else {
                    &content_type
                },
                kind.noun()
            ));
        };
        let mut bytes = Vec::new();
        if let Err(error) = response.take(MAX_DIRECT_BYTES + 1).read_to_end(&mut bytes) {
            return FileOutcome::Failed(format!("{url}: {error}"));
        }
        if bytes.len() as u64 > MAX_DIRECT_BYTES {
            return reject();
        }
        if kind == DirectKind::Image {
            match imagesize::blob_size(&bytes) {
                Ok(size) if size.width >= MIN_IMAGE_SIDE || size.height >= MIN_IMAGE_SIDE => {}
                _ => return reject(),
            }
        }
        let path = self.directory.join(format!("{stem}.{extension}"));
        // Written beside its final name, so a fetch cut short never leaves
        // a truncated file the next fetch would take as complete.
        let partial = path.with_extension(PARTIAL_EXTENSION);
        match fs::write(&partial, &bytes).and_then(|()| fs::rename(&partial, &path)) {
            Ok(()) => FileOutcome::Stored(path),
            Err(error) => FileOutcome::Failed(format!("{}: {error}", path.display())),
        }
    }
}

/// Whether a file yt-dlp downloaded is an image (a site extractor may
/// return photos) rather than a video, by its extension.
pub(crate) fn is_image_file(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            IMAGE_EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str())
        })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_url_always_maps_to_the_same_file_stem() {
        let url = Url::parse("https://example.com/a.jpg?size=large").unwrap();
        assert_eq!(url_file_stem(&url), url_file_stem(&url.clone()));
        assert_eq!(url_file_stem(&url).len(), 24);
        assert_ne!(
            url_file_stem(&url),
            url_file_stem(&Url::parse("https://example.com/b.jpg").unwrap())
        );
    }

    #[test]
    fn the_file_format_comes_from_the_content_type_before_the_address() {
        let image = DirectKind::Image;
        let jpg = Url::parse("https://example.com/photo.jpg").unwrap();
        let bare = Url::parse("https://example.com/render?id=4").unwrap();
        assert_eq!(direct_extension(image, "image/webp", &jpg), Some("webp"));
        assert_eq!(direct_extension(image, "image/svg+xml", &jpg), None);
        assert_eq!(direct_extension(image, "", &jpg), Some("jpg"));
        assert_eq!(
            direct_extension(image, "application/octet-stream", &bare),
            None
        );
        assert_eq!(direct_extension(image, "text/html", &jpg), None);

        let video = DirectKind::Video;
        let clip = Url::parse("https://cdn.example.com/1_preview.webm?token=a").unwrap();
        assert_eq!(direct_extension(video, "video/webm", &bare), Some("webm"));
        assert_eq!(direct_extension(video, "", &clip), Some("webm"));
        assert_eq!(direct_extension(video, "image/jpeg", &clip), None);
        assert_eq!(direct_extension(video, "video/ogg", &clip), None);
    }

    #[test]
    fn parallel_work_comes_back_in_input_order() {
        let numbers: Vec<u64> = (0..50).collect();
        let doubled = parallel_map(&numbers, 4, |number| {
            // Later items finish first.
            thread::sleep(std::time::Duration::from_millis(50 - number));
            number * 2
        });
        assert_eq!(
            doubled,
            numbers.iter().map(|number| number * 2).collect::<Vec<_>>()
        );
    }

    #[test]
    fn downloaded_images_are_told_apart_by_extension() {
        assert!(is_image_file(Path::new(r"C:\cache\Instagram-abc.JPG")));
        assert!(!is_image_file(Path::new("/cache/clip.mkv")));
        assert!(!is_image_file(Path::new("/cache/Generic-clip.ogv")));
    }
}
