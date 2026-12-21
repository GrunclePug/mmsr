//! Turns a [`UrlCatalog`] — a web page, or a numbered run of pages — into
//! local media files a catalog server can show.
//!
//! [`fetch_catalog`] reads each page (scrolling it in a headless browser when
//! the catalog says pages grow as they scroll), follows same-site links up to
//! the catalog's search depth, asks gallery-dl for images a site extractor
//! knows, downloads the images the page itself shows, and hands videos,
//! stream playlists, embedded players and the pages themselves to yt-dlp,
//! several at a time. Links that preview the page they open, with a
//! thumbnail or a hover clip, become one item each, kept apart from the
//! page's own media. Every item carries where it came from as a three-level
//! [`UrlHierarchy`] — catalog, page, linked page — which servers lay out as
//! nested folders.
//!
//! Downloads stay in a folder per catalog under the cache directory, so
//! fetching a catalog again only downloads what is new. Each fetch reports
//! what the pages show now; when no page can be reached at all, the items
//! of the last successful fetch stand in.

mod cookies;
mod download;
pub use download::parallel_map;
mod gallery_dl;
pub use html::{gallery_page, GalleryPage};
mod html;
mod page_source;
pub use page_source::{open_browser, USER_AGENT};
mod saved;
mod yt_dlp;

use std::collections::{HashSet, VecDeque};
use std::fmt;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use reqwest::Url;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

pub use spatial_api::{MediaInput, MediaStream, UrlCatalog};

use cookies::BrowserCookies;
use download::{
    is_image_file, DirectKind, FileOutcome, FileStore, DIRECT_VIDEO_EXTENSIONS,
    VIDEO_DOWNLOAD_WORKERS,
};
use gallery_dl::{GalleryDl, DEFAULT_IMAGE_LIMIT};
use html::{link_kind, page_links, safe_to_follow, same_site, LinkKind, LinkPreview, PageLinks};
use page_source::{fetch_html, http_client, PageSource, ScrollingBrowser};
use yt_dlp::{Extractors, VideoOutcome, VideoTarget, YtDlp};

/// A depth search stops after this many pages per catalog, so a link-dense
/// site cannot turn one catalog into a crawl of the whole site.
pub const MAX_PAGES_PER_CATALOG: usize = 500;

/// The pre-plugin location for URL catalog manifests and media.
pub fn legacy_cache_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(std::env::temp_dir)
        .join(UrlCatalog::LEGACY_CACHE_SUBDIRECTORY)
}
const MANIFEST_FILE_NAME: &str = "manifest.json";
const MANIFEST_VERSION: u32 = 3;
/// Ends the narrowest level of a page's link previews, which sit beside the
/// page's own media as a folder of their own.
pub const LINKED_PAGES_SUFFIX: &str = " · linked pages";
/// Ends the narrowest level of a page's own media below
/// [`LOW_RESOLUTION_SIDE`] (logos, small thumbnails, low-quality copies),
/// which sit beside the rest as a folder of their own.
pub const LOW_RESOLUTION_SUFFIX: &str = " · low resolution";
/// The page and linked-page levels of every item of a catalog shown as one
/// folder (see [`UrlCatalog::as_folder`]).
pub const EARLIER_PAGE_LABEL: &str = "earlier page";
/// Media whose shorter side is below this many pixels, under 360p, count as
/// low resolution.
pub const LOW_RESOLUTION_SIDE: u32 = 360;

/// The browser whose cookies a fetch uses unless told otherwise: Zen, a
/// Firefox fork (see the `cookies` module). Any of yt-dlp's
/// `--cookies-from-browser` values also works, `firefox` among them.
pub const DEFAULT_COOKIE_BROWSER: &str = "zen";

/// Where an item came from, from the widest level to the narrowest.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct UrlHierarchy {
    /// The catalog's URL as the user wrote it, without the scheme.
    pub catalog: String,
    /// Which start page: `page 3` for a numbered catalog, else `start page`.
    pub page: String,
    /// The page the item was found on: the start page itself, or one the
    /// depth search reached from it. Link previews add
    /// [`LINKED_PAGES_SUFFIX`] and the page's low-resolution media
    /// [`LOW_RESOLUTION_SUFFIX`], so each forms a folder beside the page's.
    pub linked_page: String,
}

impl UrlHierarchy {
    /// The levels every item of a catalog shown as one folder shares.
    fn as_one_folder(&self) -> Self {
        Self {
            catalog: self.catalog.clone(),
            page: EARLIER_PAGE_LABEL.to_owned(),
            linked_page: EARLIER_PAGE_LABEL.to_owned(),
        }
    }

    /// These levels with `suffix` added to the narrowest.
    fn with_suffix(&self, suffix: &str) -> Self {
        Self {
            linked_page: format!("{}{suffix}", self.linked_page),
            ..self.clone()
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MediaKind {
    Image,
    Video,
}

impl MediaKind {
    /// The `media_type` the viewer's API uses.
    pub fn media_type(self) -> &'static str {
        match self {
            MediaKind::Image => "image",
            MediaKind::Video => "video",
        }
    }
}

/// A video that streams rather than being saved: what yt-dlp needs to find
/// where it plays from, and what it told about it when described.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StreamSource {
    /// The page or file yt-dlp reads the video from.
    pub url: String,
    /// The page that linked a file, for servers that refuse requests from
    /// nowhere.
    pub referrer: Option<String>,
    /// The catalog's quality cap; see [`UrlCatalog::max_video_height`].
    pub max_video_height: Option<u32>,
    pub duration_seconds: Option<f32>,
    pub width: Option<u32>,
    pub height: Option<u32>,
    /// Human-readable title reported by yt-dlp when available.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub title: Option<String>,
}

/// One downloaded file.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FetchedItem {
    /// The file shown: the media itself, or a streamed video's thumbnail.
    pub path: PathBuf,
    pub media_kind: MediaKind,
    /// What was downloaded: the image address, or what yt-dlp was given.
    pub media_url: String,
    /// The page it was found on.
    pub page_url: String,
    /// For a link preview, the page the link opens.
    pub links_to: Option<String>,
    /// Set for a video that streams, whose `path` is its thumbnail.
    pub stream: Option<StreamSource>,
    pub hierarchy: UrlHierarchy,
    /// The number that replaced the catalog URL's `*`, if it has one.
    pub page_number: Option<u32>,
}

/// A fetched catalog: every item its pages show, in crawl order.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FetchedCatalog {
    pub catalog: UrlCatalog,
    pub directory: PathBuf,
    pub items: Vec<FetchedItem>,
}

/// What a fetch reports as it goes.
#[derive(Debug, Clone)]
pub enum FetchEvent {
    Progress(String),
    /// Something failed that the fetch carried on past.
    Warning(String),
    /// A file joined the catalog. Boxed, as an item dwarfs a message.
    Item(Box<FetchedItem>),
}

#[derive(Debug)]
pub enum FetchError {
    InvalidUrl(String),
    Io(std::io::Error),
    Cancelled,
}

impl fmt::Display for FetchError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            FetchError::InvalidUrl(message) => formatter.write_str(message),
            FetchError::Io(error) => write!(formatter, "Could not store downloads: {error}"),
            FetchError::Cancelled => formatter.write_str("The fetch was cancelled."),
        }
    }
}

impl std::error::Error for FetchError {}

impl From<std::io::Error> for FetchError {
    fn from(error: std::io::Error) -> Self {
        FetchError::Io(error)
    }
}

/// How catalogs are fetched, the same for every catalog of a server.
#[derive(Debug, Clone)]
pub struct FetchOptions {
    /// Holds one folder per catalog.
    pub cache_dir: PathBuf,
    /// Older cache roots to consult when a catalog has no usable local manifest.
    pub fallback_cache_dirs: Vec<PathBuf>,
    /// The yt-dlp executable; a bare name is looked up on `PATH`.
    pub yt_dlp: PathBuf,
    /// The gallery-dl executable; a bare name is looked up on `PATH`.
    pub gallery_dl: PathBuf,
    /// The browser whose cookies requests carry, read through yt-dlp; `None`
    /// fetches signed out.
    pub cookies_from_browser: Option<String>,
}

impl FetchOptions {
    pub fn new(cache_dir: impl Into<PathBuf>) -> Self {
        Self {
            cache_dir: cache_dir.into(),
            fallback_cache_dirs: Vec::new(),
            yt_dlp: PathBuf::from("yt-dlp"),
            gallery_dl: PathBuf::from("gallery-dl"),
            cookies_from_browser: Some(DEFAULT_COOKIE_BROWSER.to_owned()),
        }
    }
}

/// The folder a catalog's downloads live in. Search depth and page range
/// only change which pages are read, so they share it; videos downloaded
/// whole or as previews, or at another quality, differ, so they do not.
pub fn catalog_directory(cache_dir: &Path, catalog: &UrlCatalog) -> PathBuf {
    let identity = match catalog.max_video_height {
        // The identity catalogs had before the quality option, whose
        // default it matches, so their downloads stay found.
        UrlCatalog::DEFAULT_MAX_VIDEO_HEIGHT => {
            format!("{}\n{}", catalog.url.trim(), catalog.save_videos_to_disk)
        }
        height => format!(
            "{}\n{}\n{}",
            catalog.url.trim(),
            catalog.save_videos_to_disk,
            height.map_or_else(|| "best".to_owned(), |height| height.to_string())
        ),
    };
    let digest = Sha256::digest(identity.as_bytes());
    let hash: String = digest[..8]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let readable: String = catalog_label(catalog.url.trim())
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() {
                character
            } else {
                '_'
            }
        })
        .take(48)
        .collect();
    cache_dir.join(format!("{readable}-{hash}"))
}

/// A catalog URL as its items name it: without the scheme or a trailing
/// slash.
pub fn catalog_label(url: &str) -> String {
    let without_scheme = url.split_once("://").map_or(url, |(_, rest)| rest);
    without_scheme.trim_end_matches('/').to_owned()
}

/// Where on its site a page is, for the narrowest hierarchy level.
fn page_label(url: &Url) -> String {
    match url.query() {
        Some(query) => format!("{}?{query}", url.path()),
        None => url.path().to_owned(),
    }
}

/// One page a search starts from.
struct StartPage {
    url: Url,
    number: Option<u32>,
    label: String,
}

fn start_page(catalog: &UrlCatalog, number: Option<u32>) -> Result<StartPage, FetchError> {
    let text = match number {
        Some(number) => catalog.url.trim().replace('*', &number.to_string()),
        None => catalog.url.trim().to_owned(),
    };
    let url = Url::parse(&text)
        .ok()
        .filter(|url| matches!(url.scheme(), "http" | "https"))
        .ok_or_else(|| FetchError::InvalidUrl(format!("Not a web address: {text}")))?;
    Ok(StartPage {
        url,
        number,
        label: number.map_or_else(
            || "start page".to_owned(),
            |number| format!("page {number}"),
        ),
    })
}

/// What searching from one start page found.
struct SearchOutcome {
    /// The start page itself could not be read.
    start_failed: bool,
    /// Files the start page itself added to the catalog, linked pages aside:
    /// a numbered page past the last one adds none.
    start_page_items: usize,
}

struct Fetch<'a> {
    catalog: &'a UrlCatalog,
    options: &'a FetchOptions,
    cancel: &'a AtomicBool,
    on_event: &'a mut dyn FnMut(FetchEvent),
    client: reqwest::blocking::Client,
    cookies: Option<BrowserCookies>,
    browser: ScrollingBrowser,
    images: FileStore,
    /// Link preview thumbnails and clips.
    previews: FileStore,
    video_directory: PathBuf,
    /// One folder per page of gallery-dl downloads.
    gallery_directory: PathBuf,
    gallery_dl_missing_reported: bool,
    /// The catalog's folder, where saved copies are recorded.
    directory: PathBuf,
    catalog_label: String,
    visited_pages: HashSet<Url>,
    /// Every numbered start page of the catalog. A depth search never
    /// follows a link to one: it is searched as its own page, under its own
    /// number.
    numbered_start_pages: HashSet<Url>,
    seen_media: HashSet<Url>,
    /// Pages a link preview was taken for: hover clip addresses often carry
    /// a token that changes on every page load, the page they open does not.
    previewed_pages: HashSet<Url>,
    item_paths: HashSet<PathBuf>,
    /// Stream URLs emitted without a cached thumbnail file, deduplicated apart
    /// from file paths so multiple thumbnail-less streams are all kept.
    seen_streams: HashSet<String>,
    items: Vec<FetchedItem>,
    page_step: u32,
    page_limit_reported: bool,
    reached_any_page: bool,
}

impl Fetch<'_> {
    fn cancelled(&self) -> bool {
        self.cancel.load(Ordering::Relaxed)
    }

    fn check_cancelled(&self) -> Result<(), FetchError> {
        if self.cancelled() {
            Err(FetchError::Cancelled)
        } else {
            Ok(())
        }
    }

    fn progress(&mut self, message: String) {
        (self.on_event)(FetchEvent::Progress(message));
    }

    fn warn(&mut self, message: String) {
        (self.on_event)(FetchEvent::Warning(message));
    }

    fn at_item_limit(&self) -> bool {
        self.catalog
            .max_items
            .is_some_and(|limit| self.items.len() >= limit as usize)
    }

    fn search_depth(&self) -> u32 {
        self.catalog.search_depth.min(UrlCatalog::MAX_SEARCH_DEPTH)
    }

    fn run(&mut self) -> Result<(), FetchError> {
        if !self.catalog.is_paged() {
            let start = start_page(self.catalog, None)?;
            self.search_from(&start)?;
            return Ok(());
        }
        let first = self.catalog.first_page;
        let page_limit = self.catalog.page_limit.clamp(1, UrlCatalog::MAX_PAGE_LIMIT);
        let step = self.page_step.max(1);
        let starts = (0..page_limit)
            .filter_map(|index| first.checked_add(index.checked_mul(step)?))
            .map(|number| start_page(self.catalog, Some(number)))
            .collect::<Result<Vec<_>, _>>()?;
        self.numbered_start_pages = starts.iter().map(|start| start.url.clone()).collect();
        for start in &starts {
            self.check_cancelled()?;
            let outcome = self.search_from(start)?;
            if self.at_item_limit() {
                break;
            }
            // Past the last page, sites answer with an error, an empty page,
            // or the last real page again.
            if outcome.start_failed || outcome.start_page_items == 0 {
                let number = start.number.expect("numbered start pages have a number");
                let message = format!("Stopped at page {number}: it shows nothing new.");
                self.progress(message);
                break;
            }
        }
        Ok(())
    }

    /// Reads `start` and every same-site page within the search depth.
    fn search_from(&mut self, start: &StartPage) -> Result<SearchOutcome, FetchError> {
        let mut outcome = SearchOutcome {
            start_failed: false,
            start_page_items: 0,
        };
        let mut queue = VecDeque::from([(start.url.clone(), 0u32)]);
        while let Some((page_url, depth)) = queue.pop_front() {
            self.check_cancelled()?;
            if self.at_item_limit() {
                break;
            }
            if self.visited_pages.len() >= MAX_PAGES_PER_CATALOG {
                if !self.page_limit_reported {
                    self.page_limit_reported = true;
                    self.warn(format!(
                        "Read the first {MAX_PAGES_PER_CATALOG} pages of {} and stopped there.",
                        self.catalog_label
                    ));
                }
                break;
            }
            if !self.visited_pages.insert(page_url.clone()) {
                continue;
            }
            self.progress(format!("Reading {page_url}"));
            let source = if self.catalog.scroll_for_more {
                let cancel = self.cancel;
                self.browser
                    .fetch_scrolled(&page_url, self.cookies.as_ref(), &|| {
                        cancel.load(Ordering::Relaxed)
                    })
            } else {
                fetch_html(&self.client, &page_url)
            };
            let hierarchy = UrlHierarchy {
                catalog: self.catalog_label.clone(),
                page: start.label.clone(),
                linked_page: page_label(&page_url),
            };
            let (links, final_url, is_page) = match source {
                Ok(PageSource::Html { html, final_url }) => {
                    (page_links(&html, &final_url), final_url, true)
                }
                Ok(PageSource::Media { is_video }) => {
                    // The address is a file, not a page: it is the catalog.
                    let mut links = PageLinks::default();
                    if is_video {
                        links.videos.push(page_url.clone());
                    } else {
                        links.images.push(page_url.clone());
                    }
                    (links, page_url.clone(), false)
                }
                Err(error) => {
                    self.warn(format!("Could not read {page_url}: {error}"));
                    // A site's API may still be available to a site extractor.
                    let before = self.items.len();
                    self.collect_page_media(
                        &page_url,
                        &PageLinks::default(),
                        &hierarchy,
                        start.number,
                        true,
                    )?;
                    let added = self.items.len() - before;
                    self.reached_any_page |= added > 0;
                    if depth == 0 {
                        outcome.start_page_items = added;
                        outcome.start_failed = added == 0;
                    }
                    continue;
                }
            };
            self.reached_any_page = true;
            let items_before = self.items.len();
            self.collect_page_media(&final_url, &links, &hierarchy, start.number, is_page)?;
            if depth == 0 {
                outcome.start_page_items = self.items.len() - items_before;
            }
            if depth < self.search_depth() {
                for link in links.pages {
                    if same_site(&start.url, &link)
                        && safe_to_follow(&link)
                        && !self.visited_pages.contains(&link)
                        && !self.numbered_start_pages.contains(&link)
                    {
                        queue.push_back((link, depth + 1));
                    }
                }
            }
        }
        Ok(outcome)
    }

    /// Downloads everything `links` shows that no earlier page did. `is_page`
    /// is false when the address was a media file rather than a page.
    fn collect_page_media(
        &mut self,
        page_url: &Url,
        links: &PageLinks,
        hierarchy: &UrlHierarchy,
        page_number: Option<u32>,
        is_page: bool,
    ) -> Result<(), FetchError> {
        let gallery_found = if is_page {
            self.collect_gallery_images(page_url, hierarchy, page_number)?
        } else {
            false
        };
        let seen = &mut self.seen_media;
        let mut fresh = |urls: &[Url]| -> Vec<Url> {
            urls.iter()
                .filter(|url| seen.insert((*url).clone()))
                .cloned()
                .collect()
        };
        // gallery-dl already saved the originals a site extractor knows.
        // The HTML image list would only add the same pictures again, often
        // as smaller copies.
        let images = if gallery_found {
            Vec::new()
        } else {
            fresh(&links.images)
        };
        let videos = fresh(&links.videos);
        let embeds = fresh(&links.embeds);
        let previewed = &mut self.previewed_pages;
        let previews: Vec<&LinkPreview> = links
            .previews
            .iter()
            .filter(|preview| previewed.insert(preview.target.clone()))
            .collect();

        // The page itself goes to the site extractors (a channel, a post, a
        // gallery a site extractor knows) first. When one of them finds
        // media, the video files and streams the page names are that media
        // again, in other qualities, so only its embedded players remain;
        // otherwise those go to every extractor too.
        let mut video_jobs: Vec<(VideoTarget, Option<usize>)> = Vec::new();
        let mut video_outcomes: Vec<VideoOutcome> = Vec::new();
        let mut page_found_media = false;
        if is_page {
            let target = VideoTarget {
                url: page_url.clone(),
                extractors: Extractors::SiteSpecific,
                referrer: None,
            };
            video_jobs.push((target, None));
            video_outcomes = self.run_yt_dlp(&video_jobs);
            self.check_cancelled()?;
            page_found_media = video_outcomes
                .iter()
                .any(|outcome| !outcome.found.is_empty());
        }
        let page_videos = if page_found_media { Vec::new() } else { videos };
        let checked_jobs = video_jobs.len();
        for url in page_videos.into_iter().chain(embeds) {
            let target = VideoTarget {
                url,
                extractors: Extractors::All,
                referrer: Some(page_url.clone()),
            };
            video_jobs.push((target, None));
        }
        // A preview shows its clip when the clip is a plain file, else its
        // thumbnail, and a stream clip only when it has no thumbnail.
        let mut preview_files: Vec<(usize, Url, DirectKind)> = Vec::new();
        for (index, preview) in previews.iter().enumerate() {
            match (&preview.video, &preview.image) {
                (Some(clip), _) if is_direct_video(clip) => {
                    preview_files.push((index, clip.clone(), DirectKind::Video));
                }
                (_, Some(thumbnail)) => {
                    preview_files.push((index, thumbnail.clone(), DirectKind::Image));
                }
                (Some(stream), None) => {
                    let target = VideoTarget {
                        url: stream.clone(),
                        extractors: Extractors::All,
                        referrer: Some(page_url.clone()),
                    };
                    video_jobs.push((target, Some(index)));
                }
                (None, None) => {}
            }
        }

        let image_requests: Vec<(Url, DirectKind)> = images
            .iter()
            .map(|url| (url.clone(), DirectKind::Image))
            .collect();
        let image_outcomes =
            self.images
                .fetch_all(&self.client, &image_requests, page_url, self.cancel);
        let preview_outcomes = self.fetch_preview_files(&previews, &mut preview_files, page_url);
        self.check_cancelled()?;
        video_outcomes.extend(self.run_yt_dlp(&video_jobs[checked_jobs..]));
        self.check_cancelled()?;

        let mut previewed_files: Vec<Vec<NewItem>> = vec![Vec::new(); previews.len()];
        for ((target, preview), outcome) in video_jobs.iter().zip(video_outcomes) {
            if let Some(error) = outcome.error {
                self.warn(error);
            }
            for found in outcome.found {
                let item = self.found_item(found, &target.url);
                match preview {
                    Some(index) => previewed_files[*index].push(item),
                    None => self.add_item(item, page_url, None, hierarchy, page_number),
                }
            }
        }
        for (url, outcome) in images.iter().zip(image_outcomes) {
            match outcome {
                FileOutcome::Stored(path) => self.add_item(
                    NewItem {
                        path,
                        media_kind: MediaKind::Image,
                        media_url: url.clone(),
                        stream: None,
                    },
                    page_url,
                    None,
                    hierarchy,
                    page_number,
                ),
                FileOutcome::Rejected | FileOutcome::Cancelled => {}
                FileOutcome::Failed(error) => self.warn(format!("Image download failed: {error}")),
            }
        }
        for ((index, url, kind), outcome) in preview_files.into_iter().zip(preview_outcomes) {
            match outcome {
                FileOutcome::Stored(path) => {
                    let media_kind = match kind {
                        DirectKind::Image => MediaKind::Image,
                        DirectKind::Video => MediaKind::Video,
                    };
                    previewed_files[index].push(NewItem {
                        path,
                        media_kind,
                        media_url: url,
                        stream: None,
                    });
                }
                FileOutcome::Rejected | FileOutcome::Cancelled => {}
                FileOutcome::Failed(error) => {
                    self.warn(format!("Link preview download failed: {error}"))
                }
            }
        }
        let preview_hierarchy = hierarchy.with_suffix(LINKED_PAGES_SUFFIX);
        for (preview, items) in previews.iter().zip(previewed_files) {
            for item in items {
                self.add_item(
                    item,
                    page_url,
                    Some(&preview.target),
                    &preview_hierarchy,
                    page_number,
                );
            }
        }
        Ok(())
    }

    /// Downloads the file each preview shows. A clip that does not arrive
    /// falls back to the preview's thumbnail, which then replaces it in
    /// `files`. Outcomes come back in the order of `files`.
    fn fetch_preview_files(
        &mut self,
        previews: &[&LinkPreview],
        files: &mut [(usize, Url, DirectKind)],
        referrer: &Url,
    ) -> Vec<FileOutcome> {
        let requests: Vec<(Url, DirectKind)> = files
            .iter()
            .map(|(_, url, kind)| (url.clone(), *kind))
            .collect();
        let mut outcomes = self
            .previews
            .fetch_all(&self.client, &requests, referrer, self.cancel);
        let fallbacks: Vec<(usize, Url)> = files
            .iter()
            .zip(&outcomes)
            .enumerate()
            .filter_map(|(at, ((index, _, kind), outcome))| {
                let thumbnail = previews[*index].image.as_ref()?;
                (*kind == DirectKind::Video && matches!(outcome, FileOutcome::Failed(_)))
                    .then(|| (at, thumbnail.clone()))
            })
            .collect();
        let fallback_requests: Vec<(Url, DirectKind)> = fallbacks
            .iter()
            .map(|(_, thumbnail)| (thumbnail.clone(), DirectKind::Image))
            .collect();
        let fallback_outcomes =
            self.previews
                .fetch_all(&self.client, &fallback_requests, referrer, self.cancel);
        for ((at, thumbnail), outcome) in fallbacks.into_iter().zip(fallback_outcomes) {
            files[at].1 = thumbnail;
            files[at].2 = DirectKind::Image;
            outcomes[at] = outcome;
        }
        outcomes
    }

    /// Saves images gallery-dl's site extractors find at `page_url`. True
    /// when at least one image joined the catalog.
    fn collect_gallery_images(
        &mut self,
        page_url: &Url,
        hierarchy: &UrlHierarchy,
        page_number: Option<u32>,
    ) -> Result<bool, FetchError> {
        self.check_cancelled()?;
        let remaining = self.remaining_item_slots();
        if remaining == 0 {
            return Ok(false);
        }
        let directory = self
            .gallery_directory
            .join(download::url_file_stem(page_url));
        let gallery_dl = GalleryDl {
            executable: &self.options.gallery_dl,
            cookies: self.cookies.as_ref(),
        };
        let cancel = self.cancel;
        let cancelled = || cancel.load(Ordering::Relaxed);
        let outcome = gallery_dl.save(
            page_url,
            &directory,
            &directory.join("archive.sqlite"),
            remaining,
            &cancelled,
        );
        self.check_cancelled()?;
        if outcome.missing {
            if !self.gallery_dl_missing_reported {
                self.gallery_dl_missing_reported = true;
                if let Some(error) = outcome.error {
                    self.warn(format!("{error}; reading images from the page instead."));
                }
            }
            return Ok(false);
        }
        if let Some(error) = outcome.error {
            self.warn(error);
        }
        let found_any = !outcome.found.is_empty();
        for image in outcome.found {
            if !self.seen_media.insert(image.media_url.clone()) {
                continue;
            }
            self.add_item(
                NewItem {
                    path: image.path,
                    media_kind: MediaKind::Image,
                    media_url: image.media_url,
                    stream: None,
                },
                page_url,
                None,
                hierarchy,
                page_number,
            );
        }
        Ok(found_any)
    }

    fn remaining_item_slots(&self) -> u32 {
        match self.catalog.max_items {
            Some(limit) => limit.saturating_sub(self.items.len() as u32),
            None => DEFAULT_IMAGE_LIMIT,
        }
    }

    /// Runs yt-dlp on every job, several at a time: saving the videos when
    /// the catalog keeps them on disk, else describing them to stream.
    /// Outcomes come back in the order of `jobs`.
    fn run_yt_dlp(&self, jobs: &[(VideoTarget, Option<usize>)]) -> Vec<VideoOutcome> {
        let yt_dlp = YtDlp {
            executable: &self.options.yt_dlp,
            cookies: self.cookies.as_ref(),
        };
        let cancel = self.cancel;
        let cancelled = || cancel.load(Ordering::Relaxed);
        let height = self.catalog.max_video_height;
        let save_videos = self.catalog.save_videos_to_disk;
        let directory = &self.video_directory;
        parallel_map(jobs, VIDEO_DOWNLOAD_WORKERS, |(target, _)| {
            if cancelled() {
                VideoOutcome::default()
            } else if save_videos {
                yt_dlp.save(target, directory, height, &cancelled)
            } else {
                yt_dlp.describe(target, directory, height, &cancelled)
            }
        })
    }

    /// The item a file yt-dlp produced for `target` makes. A streamed video
    /// the user saved earlier shows as that saved copy.
    fn found_item(&self, found: yt_dlp::FoundMedia, target: &Url) -> NewItem {
        if let Some(stream) = &found.stream {
            if let Some(saved) = saved::saved_copy(&self.directory, &stream.url) {
                return NewItem {
                    path: saved,
                    media_kind: MediaKind::Video,
                    media_url: target.clone(),
                    stream: None,
                };
            }
        }
        let media_kind = if found.stream.is_none() && is_image_file(&found.path) {
            MediaKind::Image
        } else {
            MediaKind::Video
        };
        NewItem {
            path: found.path,
            media_kind,
            media_url: target.clone(),
            stream: found.stream,
        }
    }

    fn add_item(
        &mut self,
        new: NewItem,
        page_url: &Url,
        links_to: Option<&Url>,
        hierarchy: &UrlHierarchy,
        page_number: Option<u32>,
    ) {
        if self.at_item_limit() {
            return;
        }
        // One file found from several pages belongs to the first. Streamed
        // items without a thumbnail have no local path and deduplicate by
        // stream URL instead.
        if !new.path.as_os_str().is_empty() {
            if !self.item_paths.insert(new.path.clone()) {
                return;
            }
        } else if let Some(stream) = &new.stream {
            if !self.seen_streams.insert(stream.url.clone()) {
                return;
            }
        } else {
            return;
        }
        // A page's own small media go beside the rest; link previews are
        // all small and already have a folder of their own. A streamed
        // video's size is the format yt-dlp picked, not its thumbnail's,
        // unless yt-dlp could not tell; then the thumbnail, often a frame of
        // it, stands in.
        let size = match &new.stream {
            Some(stream) => stream.width.zip(stream.height).or_else(|| {
                (!new.path.as_os_str().is_empty())
                    .then(|| media_size(&new.path, MediaKind::Image))
                    .flatten()
            }),
            None => media_size(&new.path, new.media_kind),
        };
        let hierarchy = match links_to {
            _ if self.catalog.as_folder => hierarchy.as_one_folder(),
            None if size.is_some_and(|(width, height)| width.min(height) < LOW_RESOLUTION_SIDE) => {
                hierarchy.with_suffix(LOW_RESOLUTION_SUFFIX)
            }
            _ => hierarchy.clone(),
        };
        let item = FetchedItem {
            path: new.path,
            media_kind: new.media_kind,
            media_url: new.media_url.to_string(),
            page_url: page_url.to_string(),
            links_to: links_to.map(Url::to_string),
            stream: new.stream,
            hierarchy,
            page_number,
        };
        (self.on_event)(FetchEvent::Item(Box::new(item.clone())));
        self.items.push(item);
    }
}

/// A file joining the catalog, before its place in the hierarchy is known.
#[derive(Clone)]
struct NewItem {
    path: PathBuf,
    media_kind: MediaKind,
    media_url: Url,
    stream: Option<StreamSource>,
}

/// A downloaded file's width and height: read from an image's header, or
/// asked of ffprobe for a video. `None` when neither can tell, and such a
/// file is not judged low resolution.
fn media_size(path: &Path, media_kind: MediaKind) -> Option<(u32, u32)> {
    if media_kind == MediaKind::Image || is_image_file(path) {
        let size = imagesize::size(path).ok()?;
        return Some((size.width.try_into().ok()?, size.height.try_into().ok()?));
    }
    let entries = format!(
        "stream=width,height:{}",
        spatial_api::FFPROBE_DISPLAY_MATRIX_ENTRIES
    );
    let output = std::process::Command::new("ffprobe")
        .args([
            "-v",
            "error",
            "-select_streams",
            "V:0",
            "-show_entries",
            &entries,
            "-of",
            "json",
        ])
        .arg(path)
        .output()
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).ok()?;
    let stream = report["streams"].get(0)?;
    spatial_api::ffprobe_stream_displayed_dimensions(stream)
}

/// Whether `url` is a video file stored as it is, rather than a stream or a
/// format yt-dlp has to remux.
fn is_direct_video(url: &Url) -> bool {
    link_kind(url) == LinkKind::Video
        && url.path().rsplit_once('.').is_some_and(|(_, extension)| {
            DIRECT_VIDEO_EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str())
        })
}

#[derive(Serialize, Deserialize)]
struct Manifest {
    version: u32,
    items: Vec<FetchedItem>,
}

fn read_manifest(directory: &Path) -> Vec<FetchedItem> {
    let Ok(root) = directory.canonicalize() else {
        return Vec::new();
    };
    let Ok(contents) = fs::read_to_string(directory.join(MANIFEST_FILE_NAME)) else {
        return Vec::new();
    };
    serde_json::from_str::<Manifest>(&contents)
        .ok()
        .filter(|manifest| manifest.version == MANIFEST_VERSION)
        .map(|manifest| manifest.items)
        .unwrap_or_default()
        .into_iter()
        .filter(|item| {
            (item.path.as_os_str().is_empty() && item.stream.is_some())
                || item
                    .path
                    .canonicalize()
                    .is_ok_and(|path| path.starts_with(&root) && path.is_file())
        })
        .collect()
}

fn cached_catalog(
    catalog: &UrlCatalog,
    directory: &Path,
    options: &FetchOptions,
    page_step: u32,
) -> Option<(PathBuf, Vec<FetchedItem>)> {
    std::iter::once(directory.to_path_buf())
        .chain(
            options
                .fallback_cache_dirs
                .iter()
                .map(|root| catalog_directory(root, catalog)),
        )
        .find_map(|dir| {
            let mut items = read_manifest(&dir);
            if catalog.is_paged() {
                let step = page_step.max(1);
                items.retain(|item| {
                    item.page_number.is_some_and(|number| {
                        number
                            .checked_sub(catalog.first_page)
                            .is_some_and(|offset| {
                                offset % step == 0 && offset / step < catalog.page_limit
                            })
                    })
                });
            }
            items.truncate(catalog.max_items.map_or(usize::MAX, |limit| limit as usize));
            (!items.is_empty()).then(|| (dir, shown_as(items, catalog)))
        })
}

/// `items` from a catalog's manifest as `catalog` shows them: the manifest
/// is the same files whichever way the catalog shows.
fn shown_as(mut items: Vec<FetchedItem>, catalog: &UrlCatalog) -> Vec<FetchedItem> {
    if catalog.as_folder {
        for item in &mut items {
            item.hierarchy = item.hierarchy.as_one_folder();
        }
    }
    items
}

fn write_manifest(directory: &Path, items: &[FetchedItem]) -> std::io::Result<()> {
    let manifest = Manifest {
        version: MANIFEST_VERSION,
        items: items.to_vec(),
    };
    let contents = serde_json::to_string_pretty(&manifest).map_err(std::io::Error::other)?;
    use std::io::Write as _;
    let mut staging = tempfile::NamedTempFile::new_in(directory)?;
    staging.write_all(contents.as_bytes())?;
    staging.persist(directory.join(MANIFEST_FILE_NAME))?;
    Ok(())
}

/// Fetches `catalog`'s media into its folder under the cache directory.
///
/// Blocks until done; `cancel` stops it between steps, killing a running
/// yt-dlp or gallery-dl. Events arrive through `on_event` as the fetch goes.
pub fn fetch_catalog(
    catalog: &UrlCatalog,
    options: &FetchOptions,
    cancel: &AtomicBool,
    on_event: &mut dyn FnMut(FetchEvent),
) -> Result<FetchedCatalog, FetchError> {
    fetch_catalog_stepped(catalog, 1, options, cancel, on_event)
}

/// Fetches `catalog`'s media using `page_step` between numbered start pages.
pub fn fetch_catalog_stepped(
    catalog: &UrlCatalog,
    page_step: u32,
    options: &FetchOptions,
    cancel: &AtomicBool,
    on_event: &mut dyn FnMut(FetchEvent),
) -> Result<FetchedCatalog, FetchError> {
    // Validates the address before anything touches the disk.
    start_page(catalog, catalog.is_paged().then_some(catalog.first_page))?;
    let directory = catalog_directory(&options.cache_dir, catalog);
    // A page browsed away from shows what it had when last fetched, without
    // being read again.
    if catalog.as_folder {
        if let Some((directory, saved)) = cached_catalog(catalog, &directory, options, page_step) {
            on_event(FetchEvent::Progress(format!(
                "Showing the {} items of {} fetched before.",
                saved.len(),
                catalog_label(catalog.url.trim())
            )));
            return Ok(FetchedCatalog {
                catalog: catalog.clone(),
                directory,
                items: saved,
            });
        }
    }
    let video_directory = directory.join("videos");
    fs::create_dir_all(&video_directory)?;
    let gallery_directory = directory.join("galleries");
    fs::create_dir_all(&gallery_directory)?;
    let images = FileStore::open(directory.join("images"))?;
    let previews = FileStore::open(directory.join("previews"))?;

    let cookies = match &options.cookies_from_browser {
        Some(browser) => match BrowserCookies::export(&options.yt_dlp, browser) {
            Ok(cookies) => {
                on_event(FetchEvent::Progress(format!(
                    "Using {} {browser} cookies.",
                    cookies.len()
                )));
                Some(cookies)
            }
            Err(error) => {
                on_event(FetchEvent::Warning(format!(
                    "{error}; fetching signed out."
                )));
                None
            }
        },
        None => None,
    };
    let client = http_client(cookies.as_ref()).map_err(FetchError::InvalidUrl)?;

    let mut fetch = Fetch {
        catalog,
        options,
        cancel,
        on_event,
        client,
        cookies,
        browser: ScrollingBrowser::default(),
        images,
        previews,
        video_directory,
        gallery_directory,
        gallery_dl_missing_reported: false,
        directory: directory.clone(),
        catalog_label: catalog_label(catalog.url.trim()),
        visited_pages: HashSet::new(),
        numbered_start_pages: HashSet::new(),
        seen_media: HashSet::new(),
        previewed_pages: HashSet::new(),
        item_paths: HashSet::new(),
        seen_streams: HashSet::new(),
        items: Vec::new(),
        page_step: page_step.max(1),
        page_limit_reported: false,
        reached_any_page: false,
    };
    fetch.run()?;

    fetch.check_cancelled()?;
    let (directory, items) = if fetch.reached_any_page {
        write_manifest(&directory, &fetch.items)?;
        (directory, fetch.items)
    } else if let Some((directory, saved)) = cached_catalog(catalog, &directory, options, page_step)
    {
        (fetch.on_event)(FetchEvent::Warning(format!(
            "No page of {} could be read; showing the {} items fetched last time.",
            fetch.catalog_label,
            saved.len()
        )));
        (directory, saved)
    } else {
        (directory, Vec::new())
    };
    Ok(FetchedCatalog {
        catalog: catalog.clone(),
        directory,
        items,
    })
}

/// The browser cookies `options` name, for a request on the user's behalf
/// outside a fetch; `None` when it names none or they cannot be read, which
/// only signs the request out.
fn cookies_for_request(options: &FetchOptions) -> Option<BrowserCookies> {
    let browser = options.cookies_from_browser.as_deref()?;
    BrowserCookies::export(&options.yt_dlp, browser)
        .inspect_err(|error| eprintln!("{error}; continuing signed out."))
        .ok()
}

/// Returns the recorded saved copy for `source_url` inside `catalog_directory`
/// if that file still exists on disk.
pub fn saved_copy(catalog_directory: &Path, source_url: &str) -> Option<PathBuf> {
    saved::saved_copy(catalog_directory, source_url)
}

/// Where `item` of the catalog in `catalog_directory` plays from: a saved
/// copy or the current stream address for a streamed video, else its own
/// file.
pub fn resolve_stream(
    item: &FetchedItem,
    catalog_directory: &Path,
    options: &FetchOptions,
) -> Result<MediaStream, String> {
    let local = |path: &Path| MediaStream {
        video: MediaInput {
            url: path.display().to_string(),
            http_headers: Vec::new(),
        },
        audio: None,
    };
    let Some(source) = &item.stream else {
        return Ok(local(&item.path));
    };
    if let Some(saved) = saved::saved_copy(catalog_directory, &source.url) {
        return Ok(local(&saved));
    }
    let cookies = cookies_for_request(options);
    YtDlp {
        executable: &options.yt_dlp,
        cookies: cookies.as_ref(),
    }
    .resolve(source)
}

/// Saves a copy of `item` of the catalog in `catalog_directory`: into a
/// folder for its site under `destination`, or into the catalog's own folder
/// for `None`. A streamed video downloads whole at its catalog's quality
/// and is recorded, so later fetches and playback use the copy; anything
/// else is already a file and is copied. Answers with the saved file.
pub fn save_media(
    item: &FetchedItem,
    catalog_directory: &Path,
    destination: Option<&Path>,
    options: &FetchOptions,
    cancel: &AtomicBool,
) -> Result<PathBuf, String> {
    save_media_with_progress(item, catalog_directory, destination, options, cancel, None)
}

/// Receives fractional progress when the downloader knows the download size.
pub type DownloadProgress = Arc<dyn Fn(f32) + Send + Sync>;

pub fn save_media_with_progress(
    item: &FetchedItem,
    catalog_directory: &Path,
    destination: Option<&Path>,
    options: &FetchOptions,
    cancel: &AtomicBool,
    progress: Option<DownloadProgress>,
) -> Result<PathBuf, String> {
    let folder = match (destination, &item.stream) {
        (Some(destination), _) => destination.join(site_folder_name(&item.page_url)),
        (None, Some(_)) => catalog_directory.join("videos"),
        // Already in the cache.
        (None, None) => return Ok(item.path.clone()),
    };
    fs::create_dir_all(&folder)
        .map_err(|error| format!("Could not make {}: {error}", folder.display()))?;
    let Some(source) = &item.stream else {
        return save_copy(&item.path, &folder, &saved_file_name(item));
    };
    if let Some(saved) = saved::saved_copy(catalog_directory, &source.url) {
        if saved.parent() == Some(folder.as_path()) {
            return Ok(saved);
        }
    }
    let cookies = cookies_for_request(options);
    let saved = YtDlp {
        executable: &options.yt_dlp,
        cookies: cookies.as_ref(),
    }
    .save_source(
        source,
        &folder,
        &|| cancel.load(Ordering::Relaxed),
        progress,
    )?;
    saved::remember_saved(catalog_directory, &source.url, &saved)
        .map_err(|error| format!("Saved {} but could not record it: {error}", saved.display()))?;
    Ok(saved)
}

/// The folder a site's saved media go in: its host without `www.`.
fn site_folder_name(page_url: &str) -> String {
    let host = Url::parse(page_url)
        .ok()
        .and_then(|url| url.host_str().map(str::to_owned))
        .unwrap_or_else(|| "web".to_owned());
    safe_file_name(host.strip_prefix("www.").unwrap_or(&host))
}

/// A copy's file name: the last part of the address it came from when that
/// names a file of the same kind, else the cached file's own name.
/// Copies `file` into `folder` as `name`, or as `name (2)`, `name (3)` and
/// so on when another file has the name; a copy already there is reused.
fn save_copy(file: &Path, folder: &Path, name: &str) -> Result<PathBuf, String> {
    let (stem, extension) = match name.rsplit_once('.') {
        Some((stem, extension)) if !stem.is_empty() => (stem, format!(".{extension}")),
        _ => (name, String::new()),
    };
    for number in 1.. {
        let copy = match number {
            1 => folder.join(name),
            number => folder.join(format!("{stem} ({number}){extension}")),
        };
        if !copy.exists() {
            fs::copy(file, &copy)
                .map_err(|error| format!("Could not save {}: {error}", copy.display()))?;
            return Ok(copy);
        }
        if same_contents(file, &copy) {
            return Ok(copy);
        }
    }
    unreachable!("some numbered name is free")
}

/// Whether the files at `first` and `second` hold the same bytes.
fn same_contents(first: &Path, second: &Path) -> bool {
    let size = |path: &Path| fs::metadata(path).map(|metadata| metadata.len()).ok();
    size(first).is_some()
        && size(first) == size(second)
        && matches!((fs::read(first), fs::read(second)), (Ok(a), Ok(b)) if a == b)
}

fn saved_file_name(item: &FetchedItem) -> String {
    let cached = item
        .path
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| "media".to_owned());
    let extension = item
        .path
        .extension()
        .map(|extension| extension.to_string_lossy().to_ascii_lowercase());
    let from_address = Url::parse(&item.media_url).ok().and_then(|url| {
        let last = url.path_segments()?.next_back()?.to_owned();
        let (_, last_extension) = last.rsplit_once('.')?;
        (Some(last_extension.to_ascii_lowercase()) == extension).then_some(last)
    });
    safe_file_name(&from_address.unwrap_or(cached))
}

/// `name` with only characters every file system takes.
fn safe_file_name(name: &str) -> String {
    name.chars()
        .map(|character| {
            if character.is_alphanumeric() || matches!(character, '.' | '-' | '_' | ' ') {
                character
            } else {
                '_'
            }
        })
        .collect::<String>()
        .trim()
        .to_owned()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_catalog_folder_depends_on_its_address_and_download_mode_only() {
        let cache = Path::new("cache");
        let catalog = UrlCatalog::new("https://example.com/gallery/*");
        let deeper = UrlCatalog {
            search_depth: 3,
            page_limit: 5,
            scroll_for_more: true,
            ..catalog.clone()
        };
        let full = UrlCatalog {
            save_videos_to_disk: true,
            ..catalog.clone()
        };
        assert_eq!(
            catalog_directory(cache, &catalog),
            catalog_directory(cache, &deeper)
        );
        assert_ne!(
            catalog_directory(cache, &catalog),
            catalog_directory(cache, &full)
        );
        for height in [Some(1080), None] {
            let other_quality = UrlCatalog {
                max_video_height: height,
                ..catalog.clone()
            };
            assert_ne!(
                catalog_directory(cache, &catalog),
                catalog_directory(cache, &other_quality)
            );
        }
        let name = catalog_directory(cache, &catalog);
        let name = name.file_name().unwrap().to_str().unwrap();
        assert!(name.starts_with("example_com_gallery__-"), "{name}");
    }

    #[test]
    fn numbered_start_pages_replace_the_star() {
        let catalog = UrlCatalog::new("https://example.com/list?page=*&sort=new");
        let page = start_page(&catalog, Some(4)).unwrap();
        assert_eq!(
            page.url.as_str(),
            "https://example.com/list?page=4&sort=new"
        );
        assert_eq!(page.label, "page 4");
        assert!(start_page(&UrlCatalog::new("ftp://example.com"), None).is_err());
        assert!(start_page(&UrlCatalog::new("not a url"), None).is_err());
    }

    #[test]
    fn labels_drop_the_scheme_and_keep_the_place_on_the_site() {
        assert_eq!(catalog_label("https://example.com/a/"), "example.com/a");
        let url = Url::parse("https://example.com/post/3?view=full").unwrap();
        assert_eq!(page_label(&url), "/post/3?view=full");
    }

    /// A PNG header of `side` x `side` pixels: all the size check reads.
    fn png_header(side: u32) -> Vec<u8> {
        let mut bytes = b"\x89PNG\r\n\x1a\n\x00\x00\x00\x0dIHDR".to_vec();
        bytes.extend(side.to_be_bytes());
        bytes.extend(side.to_be_bytes());
        bytes.extend([8, 6, 0, 0, 0, 0, 0, 0, 0]);
        bytes
    }

    /// Serves numbered gallery pages, each linking to the next, with one
    /// image apiece; pages past the last answer 404. `/watch` shows image 3
    /// and links galleries 1 and 2 with a thumbnail and a hover clip each;
    /// clips are served only to requests naming a referrer, and clip 2 is
    /// missing.
    fn serve_gallery(last_page: u32) -> String {
        use std::io::{BufRead, BufReader, Write};
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let address = format!("http://{}", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            // Stop at the first failed accept: one that keeps failing would
            // spin this thread (#53).
            for stream in listener.incoming().map_while(Result::ok) {
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut request_line = String::new();
                reader.read_line(&mut request_line).unwrap();
                let path = request_line
                    .split_whitespace()
                    .nth(1)
                    .unwrap_or("/")
                    .to_owned();
                let mut line = String::new();
                let mut has_referrer = false;
                while reader.read_line(&mut line).is_ok_and(|read| read > 2) {
                    has_referrer |= line.to_ascii_lowercase().starts_with("referer:");
                    line.clear();
                }
                let number = |prefix: &str| {
                    path.strip_prefix(prefix)
                        .and_then(|rest| rest.trim_end_matches(".png").parse::<u32>().ok())
                        .filter(|number| (1..=last_page).contains(number))
                };
                let (status, content_type, body) = if let Some(page) = number("/gallery/") {
                    let html = format!(
                        r#"<html><body><img src="/image/{page}.png"><a href="/gallery/{}">next</a></body></html>"#,
                        page + 1
                    );
                    ("200 OK", "text/html", html.into_bytes())
                } else if number("/image/").is_some() {
                    ("200 OK", "image/png", png_header(512))
                } else if path == "/image/small.png" {
                    ("200 OK", "image/png", png_header(200))
                } else if path == "/watch" {
                    let html = r#"<html><body><img src="/image/3.png"><img src="/image/small.png">
                        <a href="/gallery/1"><img src="/image/1.png" data-preview="/clip/1.webm"></a>
                        <a href="/gallery/2"><img src="/image/2.png" data-preview="/clip/2.webm"></a>
                        </body></html>"#;
                    ("200 OK", "text/html", html.as_bytes().to_vec())
                } else if path == "/clip/1.webm" && has_referrer {
                    ("200 OK", "video/webm", b"\x1a\x45\xdf\xa3 clip".to_vec())
                } else if path == "/clip/1.webm" {
                    ("403 Forbidden", "text/plain", b"no referrer".to_vec())
                } else {
                    ("404 Not Found", "text/plain", b"missing".to_vec())
                };
                let mut stream = stream;
                let _ = write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                );
                let _ = stream.write_all(&body);
            }
        });
        address
    }

    #[test]
    fn a_capped_crawl_publishes_the_manifest_without_cancelling() {
        let address = serve_gallery(3);
        let cache = tempfile::tempdir().unwrap();
        let mut options = FetchOptions::new(cache.path());
        options.yt_dlp = cache.path().join("missing-yt-dlp");
        options.gallery_dl = cache.path().join("missing-gallery-dl");
        options.cookies_from_browser = None;
        let mut catalog = UrlCatalog::new(format!("{address}/gallery/*"));
        catalog.max_items = Some(1);
        let cancel = AtomicBool::new(false);
        let fetched = fetch_catalog(&catalog, &options, &cancel, &mut |_| {}).unwrap();
        assert!(!cancel.load(Ordering::Relaxed));
        assert_eq!(fetched.items.len(), 1);
        assert_eq!(read_manifest(&fetched.directory), fetched.items);
    }

    #[test]
    fn a_folder_reads_its_legacy_cache_manifest_without_fetching() {
        let cache = tempfile::tempdir().unwrap();
        let old = cache.path().join(UrlCatalog::LEGACY_CACHE_SUBDIRECTORY);
        let mut catalog = UrlCatalog::new("http://127.0.0.1:9/gallery/*");
        catalog.as_folder = true;
        let dir = catalog_directory(&old, &catalog);
        fs::create_dir_all(&dir).unwrap();
        let path = dir.join("item.jpg");
        fs::write(&path, b"cached image").unwrap();
        let item = FetchedItem {
            path,
            media_kind: MediaKind::Image,
            media_url: "http://127.0.0.1:9/item.jpg".into(),
            page_url: "http://127.0.0.1:9/gallery/1".into(),
            links_to: None,
            stream: None,
            hierarchy: UrlHierarchy {
                catalog: "Gallery".into(),
                page: "1".into(),
                linked_page: "Gallery".into(),
            },
            page_number: Some(1),
        };
        write_manifest(&dir, std::slice::from_ref(&item)).unwrap();
        let mut options = FetchOptions::new(cache.path().join("current"));
        options.fallback_cache_dirs.push(old);
        let result =
            fetch_catalog(&catalog, &options, &AtomicBool::new(false), &mut |_| {}).unwrap();
        assert_eq!(result.directory, dir);
        assert_eq!(result.items, shown_as(vec![item], &catalog));
        assert!(!options.cache_dir.exists());
    }

    #[test]
    fn numbered_pages_are_each_their_own_page_even_when_linked_from_the_last() {
        let address = serve_gallery(3);
        let cache = tempfile::tempdir().unwrap();
        let options = FetchOptions {
            cache_dir: cache.path().to_owned(),
            fallback_cache_dirs: Vec::new(),
            // No video can be found on these pages; a missing yt-dlp only
            // warns.
            yt_dlp: cache.path().join("no-yt-dlp"),
            gallery_dl: cache.path().join("no-gallery-dl"),
            cookies_from_browser: None,
        };
        let catalog = UrlCatalog {
            search_depth: 1,
            ..UrlCatalog::new(format!("{address}/gallery/*"))
        };
        let fetched =
            fetch_catalog(&catalog, &options, &AtomicBool::new(false), &mut |_| {}).unwrap();

        let pages: Vec<(&str, Option<u32>)> = fetched
            .items
            .iter()
            .map(|item| (item.hierarchy.page.as_str(), item.page_number))
            .collect();
        assert_eq!(
            pages,
            [
                ("page 1", Some(1)),
                ("page 2", Some(2)),
                ("page 3", Some(3))
            ]
        );
        assert!(fetched
            .items
            .iter()
            .all(|item| item.media_kind == MediaKind::Image && item.path.is_file()));
    }

    #[test]
    fn link_previews_form_a_folder_beside_the_page_and_fall_back_to_thumbnails() {
        let address = serve_gallery(3);
        let cache = tempfile::tempdir().unwrap();
        let options = FetchOptions {
            cache_dir: cache.path().to_owned(),
            fallback_cache_dirs: Vec::new(),
            yt_dlp: cache.path().join("no-yt-dlp"),
            gallery_dl: cache.path().join("no-gallery-dl"),
            cookies_from_browser: None,
        };
        let catalog = UrlCatalog::new(format!("{address}/watch"));
        let fetched =
            fetch_catalog(&catalog, &options, &AtomicBool::new(false), &mut |_| {}).unwrap();

        let summary: Vec<(&str, MediaKind, Option<String>)> = fetched
            .items
            .iter()
            .map(|item| {
                let name = item.path.extension().unwrap().to_str().unwrap();
                (name, item.media_kind, item.links_to.clone())
            })
            .collect();
        assert_eq!(
            summary,
            [
                ("png", MediaKind::Image, None),
                ("png", MediaKind::Image, None),
                (
                    "webm",
                    MediaKind::Video,
                    Some(format!("{address}/gallery/1"))
                ),
                (
                    "png",
                    MediaKind::Image,
                    Some(format!("{address}/gallery/2"))
                ),
            ]
        );
        let linked_pages: Vec<&str> = fetched
            .items
            .iter()
            .map(|item| item.hierarchy.linked_page.as_str())
            .collect();
        assert_eq!(
            linked_pages,
            [
                "/watch",
                "/watch · low resolution",
                "/watch · linked pages",
                "/watch · linked pages"
            ]
        );
    }

    #[test]
    fn a_page_browsed_away_from_shows_its_last_fetch_without_reading_it_again() {
        let address = serve_gallery(3);
        let cache = tempfile::tempdir().unwrap();
        let options = FetchOptions {
            cache_dir: cache.path().to_owned(),
            fallback_cache_dirs: Vec::new(),
            yt_dlp: cache.path().join("no-yt-dlp"),
            gallery_dl: cache.path().join("no-gallery-dl"),
            cookies_from_browser: None,
        };
        let catalog = UrlCatalog::new(format!("{address}/watch"));
        let fetched =
            fetch_catalog(&catalog, &options, &AtomicBool::new(false), &mut |_| {}).unwrap();

        let folded = UrlCatalog {
            as_folder: true,
            ..catalog
        };
        let mut messages = Vec::new();
        let shown = fetch_catalog(&folded, &options, &AtomicBool::new(false), &mut |event| {
            if let FetchEvent::Progress(message) = event {
                messages.push(message);
            }
        })
        .unwrap();

        assert_eq!(shown.directory, fetched.directory);
        let paths = |items: &[FetchedItem]| -> Vec<PathBuf> {
            items.iter().map(|item| item.path.clone()).collect()
        };
        assert_eq!(paths(&shown.items), paths(&fetched.items));
        assert!(shown.items.iter().all(|item| {
            item.hierarchy.page == EARLIER_PAGE_LABEL
                && item.hierarchy.linked_page == EARLIER_PAGE_LABEL
        }));
        assert_eq!(messages.len(), 1);
        assert!(messages[0].contains("fetched before"), "{messages:?}");
    }

    #[test]
    fn a_saved_copy_takes_a_free_name_unless_the_same_file_is_there() {
        let folder = tempfile::tempdir().unwrap();
        let source = tempfile::tempdir().unwrap();
        let first = source.path().join("first.jpg");
        let second = source.path().join("second.jpg");
        fs::write(&first, b"first").unwrap();
        fs::write(&second, b"second").unwrap();

        let saved_first = save_copy(&first, folder.path(), "image.jpg").unwrap();
        let saved_second = save_copy(&second, folder.path(), "image.jpg").unwrap();
        let saved_again = save_copy(&first, folder.path(), "image.jpg").unwrap();

        assert_eq!(saved_first, folder.path().join("image.jpg"));
        assert_eq!(saved_second, folder.path().join("image (2).jpg"));
        assert_eq!(saved_again, saved_first);
        assert_eq!(fs::read(&saved_second).unwrap(), b"second");
    }

    #[test]
    fn a_manifest_round_trips_and_drops_files_that_are_gone() {
        let directory =
            std::env::temp_dir().join(format!("url_catalog_manifest_{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let present = directory.join("present.png");
        fs::write(&present, b"x").unwrap();
        let item = |path: PathBuf| FetchedItem {
            path,
            media_kind: MediaKind::Image,
            media_url: "https://example.com/a.png".to_owned(),
            page_url: "https://example.com/".to_owned(),
            links_to: None,
            stream: None,
            hierarchy: UrlHierarchy {
                catalog: "example.com".to_owned(),
                page: "start page".to_owned(),
                linked_page: "/".to_owned(),
            },
            page_number: None,
        };
        write_manifest(
            &directory,
            &[item(present.clone()), item(directory.join("gone.png"))],
        )
        .unwrap();
        assert_eq!(read_manifest(&directory), vec![item(present)]);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn stepped_pages_skip_by_step_and_preserve_page_numbers() {
        let address = serve_gallery(5);
        let cache = tempfile::tempdir().unwrap();
        let options = FetchOptions {
            cache_dir: cache.path().to_owned(),
            fallback_cache_dirs: Vec::new(),
            yt_dlp: cache.path().join("no-yt-dlp"),
            gallery_dl: cache.path().join("no-gallery-dl"),
            cookies_from_browser: None,
        };
        let catalog = UrlCatalog {
            first_page: 1,
            page_limit: 3,
            ..UrlCatalog::new(format!("{address}/gallery/*"))
        };
        let fetched =
            fetch_catalog_stepped(&catalog, 2, &options, &AtomicBool::new(false), &mut |_| {})
                .unwrap();

        let pages: Vec<Option<u32>> = fetched.items.iter().map(|item| item.page_number).collect();
        assert_eq!(pages, [Some(1), Some(3), Some(5)]);
    }

    #[cfg(unix)]
    #[test]
    fn yt_dlp_entries_are_emitted_even_when_thumbnail_fetch_fails() {
        use std::os::unix::fs::PermissionsExt;

        let address = serve_gallery(1);
        let cache = tempfile::tempdir().unwrap();
        let fake_yt_dlp = cache.path().join("fake-yt-dlp");
        let script = format!(
            "#!/bin/sh\n\
             printf '%s\\n' '{{\"webpage_url\":\"{address}/video/1\",\"title\":\"Clip One\",\"duration\":42.5,\"width\":1280,\"height\":720,\"filename\":\"missing1.mp4\",\"url\":\"{address}/missing-stream-1.mp4\"}}'\n\
             printf '%s\\n' '{{\"webpage_url\":\"{address}/video/2\",\"title\":\"Clip Two\",\"duration\":15.0,\"filename\":\"missing2.mp4\",\"url\":\"{address}/missing-stream-2.mp4\"}}'\n"
        );
        fs::write(&fake_yt_dlp, script).unwrap();
        let mut perms = fs::metadata(&fake_yt_dlp).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&fake_yt_dlp, perms).unwrap();

        let options = FetchOptions {
            cache_dir: cache.path().to_owned(),
            fallback_cache_dirs: Vec::new(),
            yt_dlp: fake_yt_dlp,
            gallery_dl: cache.path().join("no-gallery-dl"),
            cookies_from_browser: None,
        };
        let catalog = UrlCatalog::new(format!("{address}/gallery/1"));
        let mut warnings = Vec::new();
        let fetched = fetch_catalog(&catalog, &options, &AtomicBool::new(false), &mut |event| {
            if let FetchEvent::Warning(message) = event {
                warnings.push(message);
            }
        })
        .unwrap();

        let streamed: Vec<&FetchedItem> = fetched
            .items
            .iter()
            .filter(|item| item.stream.is_some())
            .collect();
        assert_eq!(streamed.len(), 2);
        assert!(streamed[0].path.as_os_str().is_empty());
        assert_eq!(
            streamed[0].stream.as_ref().unwrap().title.as_deref(),
            Some("Clip One")
        );
        assert!(streamed[1].path.as_os_str().is_empty());
        assert_eq!(
            streamed[1].stream.as_ref().unwrap().title.as_deref(),
            Some("Clip Two")
        );
        assert!(!warnings.is_empty());

        // Manifest preserves stream-only items without thumbnails across reloads.
        let reloaded = read_manifest(&fetched.directory);
        let reloaded_streams = reloaded.iter().filter(|item| item.stream.is_some()).count();
        assert_eq!(reloaded_streams, 2);
    }

    #[cfg(unix)]
    fn executable_script(path: &Path, script: &str) {
        use std::os::unix::fs::PermissionsExt;

        fs::write(path, script).unwrap();
        let mut perms = fs::metadata(path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(path, perms).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn gallery_dl_images_replace_the_page_thumbnails() {
        let address = serve_gallery(1);
        let cache = tempfile::tempdir().unwrap();
        let fake_gallery_dl = cache.path().join("fake-gallery-dl");
        executable_script(
            &fake_gallery_dl,
            "#!/bin/sh\n\
             directory=\n\
             while [ $# -gt 0 ]; do\n\
               case \"$1\" in\n\
                 --directory) directory=$2; shift 2 ;;\n\
                 --) shift; break ;;\n\
                 *) shift ;;\n\
               esac\n\
             done\n\
             mkdir -p \"$directory\"\n\
             printf 'original' > \"$directory/site_1.jpg\"\n\
             printf '%s\\t%s\\n' \"$directory/site_1.jpg\" \"http://cdn.example.test/1.jpg\"\n",
        );

        let options = FetchOptions {
            cache_dir: cache.path().to_owned(),
            fallback_cache_dirs: Vec::new(),
            yt_dlp: cache.path().join("no-yt-dlp"),
            gallery_dl: fake_gallery_dl,
            cookies_from_browser: None,
        };
        let catalog = UrlCatalog::new(format!("{address}/gallery/1"));
        let fetched =
            fetch_catalog(&catalog, &options, &AtomicBool::new(false), &mut |_| {}).unwrap();

        assert_eq!(fetched.items.len(), 1);
        assert_eq!(fetched.items[0].media_kind, MediaKind::Image);
        assert_eq!(fetched.items[0].media_url, "http://cdn.example.test/1.jpg");
        assert!(fetched.items[0].path.ends_with("site_1.jpg"));
        assert!(fetched.items[0].path.is_file());
    }

    #[test]
    fn missing_gallery_dl_warns_once_and_falls_back_to_page_images() {
        let address = serve_gallery(3);
        let cache = tempfile::tempdir().unwrap();
        let options = FetchOptions {
            cache_dir: cache.path().to_owned(),
            fallback_cache_dirs: Vec::new(),
            yt_dlp: cache.path().join("no-yt-dlp"),
            gallery_dl: cache.path().join("no-gallery-dl"),
            cookies_from_browser: None,
        };
        let catalog = UrlCatalog::new(format!("{address}/gallery/*"));
        let mut warnings = Vec::new();
        let fetched = fetch_catalog(&catalog, &options, &AtomicBool::new(false), &mut |event| {
            if let FetchEvent::Warning(message) = event {
                warnings.push(message);
            }
        })
        .unwrap();

        let gallery_warnings: Vec<&String> = warnings
            .iter()
            .filter(|warning| warning.contains("gallery-dl"))
            .collect();
        assert_eq!(gallery_warnings.len(), 1, "{warnings:?}");
        assert!(
            gallery_warnings[0].contains("reading images from the page instead"),
            "{gallery_warnings:?}"
        );
        assert_eq!(fetched.items.len(), 3);
        assert!(fetched
            .items
            .iter()
            .all(|item| item.media_kind == MediaKind::Image && item.path.is_file()));
    }

    #[cfg(unix)]
    #[test]
    fn yt_dlp_save_fetch_records_a_download_archive() {
        let address = serve_gallery(1);
        let cache = tempfile::tempdir().unwrap();
        let fake_yt_dlp = cache.path().join("fake-yt-dlp");
        let args_path = cache.path().join("yt-dlp-args.txt");
        executable_script(
            &fake_yt_dlp,
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\n",
                args_path.display()
            ),
        );

        let options = FetchOptions {
            cache_dir: cache.path().to_owned(),
            fallback_cache_dirs: Vec::new(),
            yt_dlp: fake_yt_dlp,
            gallery_dl: cache.path().join("no-gallery-dl"),
            cookies_from_browser: None,
        };
        let catalog = UrlCatalog {
            save_videos_to_disk: true,
            ..UrlCatalog::new(format!("{address}/gallery/1"))
        };
        let fetched =
            fetch_catalog(&catalog, &options, &AtomicBool::new(false), &mut |_| {}).unwrap();

        let archive = fetched.directory.join("videos").join(format!(
            "{}.archive",
            download::url_file_stem(&Url::parse(&catalog.url).unwrap())
        ));
        let recorded = fs::read_to_string(&args_path).unwrap();
        let lines: Vec<&str> = recorded.lines().collect();
        let flag = lines
            .iter()
            .position(|line| *line == "--download-archive")
            .and_then(|at| lines.get(at + 1).copied());
        assert_eq!(flag, archive.to_str(), "{recorded}");
    }
}
