//! What a page links to: its images, its videos and streams, the players it
//! embeds, the other pages it links, and the previews it shows of them.

use std::collections::HashSet;
use std::sync::LazyLock;

use regex::Regex;
use reqwest::Url;
use scraper::{ElementRef, Html, Selector};

pub(crate) const IMAGE_EXTENSIONS: [&str; 6] = ["jpg", "jpeg", "png", "webp", "gif", "bmp"];
/// Video files and the playlists of stream formats (HLS, DASH), which
/// yt-dlp downloads as one file.
pub(crate) const VIDEO_EXTENSIONS: [&str; 9] = [
    "mp4", "webm", "mov", "mkv", "m4v", "avi", "ogv", "m3u8", "mpd",
];
/// Attributes lazy-loading scripts keep the real image address in.
const IMAGE_SOURCE_ATTRIBUTES: [&str; 6] = [
    "src",
    "data-src",
    "data-original",
    "data-lazy-src",
    "data-full",
    "data-url",
];
const META_IMAGE_PROPERTIES: [&str; 2] = ["og:image", "twitter:image"];
const META_VIDEO_PROPERTIES: [&str; 3] = ["og:video", "og:video:url", "og:video:secure_url"];

/// Every address named in scripts and inline data, whole. Those whose path
/// ends in [`SCRIPTED_VIDEO_EXTENSIONS`] are the stream playlists and video
/// files many players build their `<video>` element from at run time; an
/// extension further in, as in `clip.mp4/master.m3u8` or a thumbnail
/// rendered from `clip.mp4/plain/...`, names something else.
static SCRIPTED_URL: LazyLock<Regex> = LazyLock::new(|| {
    Regex::new(r#"https?://[^\s"'<>\\]+"#).expect("scripted address pattern is valid")
});
const SCRIPTED_VIDEO_EXTENSIONS: [&str; 4] = ["m3u8", "mpd", "mp4", "webm"];

/// What a link points at, judged by its file extension.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LinkKind {
    Image,
    Video,
    Page,
}

pub(crate) fn link_kind(url: &Url) -> LinkKind {
    let path = url.path().to_ascii_lowercase();
    let extension = path.rsplit_once('.').map(|(_, extension)| extension);
    match extension {
        Some(extension) if IMAGE_EXTENSIONS.contains(&extension) => LinkKind::Image,
        Some(extension) if VIDEO_EXTENSIONS.contains(&extension) => LinkKind::Video,
        _ => LinkKind::Page,
    }
}

/// A link to another page that previews it, the way video sites and
/// galleries show the pages they link to: a thumbnail, a clip that plays on
/// hover, or both.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LinkPreview {
    /// The page the link opens.
    pub target: Url,
    pub image: Option<Url>,
    pub video: Option<Url>,
}

/// Everything one page leads to, each list in page order without repeats.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct PageLinks {
    /// The page's own images, outside its link previews.
    pub images: Vec<Url>,
    /// The page's own video files and stream playlists.
    pub videos: Vec<Url>,
    /// Embedded players (`<iframe>`), for yt-dlp's site extractors.
    pub embeds: Vec<Url>,
    pub pages: Vec<Url>,
    /// One per linked page, in the order the page first shows it.
    pub previews: Vec<LinkPreview>,
}

#[derive(Default)]
struct Collector {
    links: PageLinks,
    seen: HashSet<Url>,
    /// The media of link previews, which belong to the preview rather than
    /// to the page's own images and videos.
    claimed: HashSet<Url>,
}

impl Collector {
    fn push(&mut self, kind: LinkKind, url: Url) {
        if kind != LinkKind::Page && self.claimed.contains(&url) {
            return;
        }
        if !self.seen.insert(url.clone()) {
            return;
        }
        match kind {
            LinkKind::Image => self.links.images.push(url),
            LinkKind::Video => self.links.videos.push(url),
            LinkKind::Page => self.links.pages.push(url),
        }
    }

    fn push_embed(&mut self, url: Url) {
        if !self.claimed.contains(&url) && self.seen.insert(url.clone()) {
            self.links.embeds.push(url);
        }
    }
}

fn selector(css: &str) -> Selector {
    Selector::parse(css).expect("static selector is valid")
}

/// Resolves `raw` against `base`, keeping only web addresses and dropping
/// the fragment, which never names a different resource.
fn resolve(base: &Url, raw: &str) -> Option<Url> {
    let raw = raw.trim();
    if raw.is_empty() || raw.starts_with("data:") || raw.starts_with("javascript:") {
        return None;
    }
    let mut url = base.join(raw).ok()?;
    if !matches!(url.scheme(), "http" | "https") {
        return None;
    }
    url.set_fragment(None);
    Some(url)
}

/// The widest candidate of a `srcset`: the one a large screen would load.
fn largest_srcset_candidate(srcset: &str) -> Option<&str> {
    srcset
        .split(',')
        .filter_map(|candidate| {
            let mut parts = candidate.split_whitespace();
            let url = parts.next()?;
            let width = parts
                .next()
                .and_then(|descriptor| {
                    descriptor
                        .strip_suffix('w')
                        .or_else(|| descriptor.strip_suffix('x'))
                })
                .and_then(|number| number.parse::<f32>().ok())
                .unwrap_or(1.0);
            Some((url, width))
        })
        .max_by(|left, right| left.1.total_cmp(&right.1))
        .map(|(url, _)| url)
}

/// Whether `element` is the thumbnail of a link to the full-size image,
/// which is downloaded instead.
fn links_to_full_image(element: ElementRef, base: &Url) -> bool {
    element
        .ancestors()
        .filter_map(ElementRef::wrap)
        .filter(|ancestor| ancestor.value().name() == "a")
        .filter_map(|anchor| anchor.value().attr("href"))
        .filter_map(|href| resolve(base, href))
        .any(|target| link_kind(&target) == LinkKind::Image)
}

/// The address an `<img>` or `<picture>` `<source>` shows: the largest of its
/// `srcset`, else the attribute a lazy-loading script keeps it in.
fn image_source<'a>(element: ElementRef<'a>) -> Option<&'a str> {
    let attributes = element.value();
    let from_srcset = ["srcset", "data-srcset"]
        .into_iter()
        .filter_map(|name| attributes.attr(name))
        .find_map(largest_srcset_candidate);
    from_srcset
        .or_else(|| {
            IMAGE_SOURCE_ATTRIBUTES
                .into_iter()
                .filter_map(|name| attributes.attr(name))
                .find(|value| !value.trim().is_empty() && !value.starts_with("data:"))
        })
        .filter(|source| !is_vector_image(source))
}

/// Whether `source` names an SVG: icons and logos, which the viewer cannot
/// show and a catalog does not want.
fn is_vector_image(source: &str) -> bool {
    let path = source.split(['?', '#']).next().unwrap_or_default();
    path.to_ascii_lowercase().ends_with(".svg")
}

/// Every link of `document` to another page that shows media inside it,
/// merged per linked page, and every media address those links hold.
///
/// The thumbnail is the link's first image; the clip is the first video
/// address in any attribute of the link or what it contains, since hover
/// clips live in attributes such as `data-preview` or `data-mediabook`.
fn link_previews(document: &Html, base: &Url, page_url: &Url) -> (Vec<LinkPreview>, HashSet<Url>) {
    let mut previews: Vec<LinkPreview> = Vec::new();
    let mut claimed = HashSet::new();
    for anchor in document.select(&selector("a[href]")) {
        let Some(target) = anchor
            .value()
            .attr("href")
            .and_then(|href| resolve(base, href))
        else {
            continue;
        };
        if link_kind(&target) != LinkKind::Page || target == *page_url {
            continue;
        }
        let mut image = None;
        let mut video = None;
        for element in anchor.descendants().filter_map(ElementRef::wrap) {
            if matches!(element.value().name(), "img" | "source") {
                if let Some(url) = image_source(element).and_then(|source| resolve(base, source)) {
                    claimed.insert(url.clone());
                    image.get_or_insert(url);
                }
            }
            for (_, value) in element.value().attrs() {
                let Some(url) = resolve(base, value) else {
                    continue;
                };
                match link_kind(&url) {
                    LinkKind::Video => {
                        claimed.insert(url.clone());
                        video.get_or_insert(url);
                    }
                    LinkKind::Image => {
                        claimed.insert(url);
                    }
                    LinkKind::Page => {}
                }
            }
        }
        if image.is_none() && video.is_none() {
            continue;
        }
        // A site often links one page from several places, say a
        // thumbnail and a title; they make one preview.
        match previews.iter_mut().find(|preview| preview.target == target) {
            Some(preview) => {
                preview.image = preview.image.take().or(image);
                preview.video = preview.video.take().or(video);
            }
            None => previews.push(LinkPreview {
                target,
                image,
                video,
            }),
        }
    }
    (previews, claimed)
}

/// The address a page's relative links resolve against: its own `<base>`,
/// else where it was read from.
fn document_base(document: &Html, page_url: &Url) -> Url {
    document
        .select(&selector("base[href]"))
        .next()
        .and_then(|element| element.value().attr("href"))
        .and_then(|href| page_url.join(href).ok())
        .unwrap_or_else(|| page_url.clone())
}

/// Reads every link of `html`, resolved against `page_url` (or the page's
/// own `<base>`).
pub(crate) fn page_links(html: &str, page_url: &Url) -> PageLinks {
    let document = Html::parse_document(html);
    let base = document_base(&document, page_url);
    let (previews, claimed) = link_previews(&document, &base, page_url);
    let mut collector = Collector {
        claimed,
        ..Collector::default()
    };
    collector.links.previews = previews;

    for property in META_IMAGE_PROPERTIES
        .into_iter()
        .chain(META_VIDEO_PROPERTIES)
    {
        let css =
            format!(r#"meta[property="{property}"][content], meta[name="{property}"][content]"#);
        for element in document.select(&selector(&css)) {
            if let Some(url) = element
                .value()
                .attr("content")
                .and_then(|content| resolve(&base, content))
            {
                let kind = if META_VIDEO_PROPERTIES.contains(&property) {
                    LinkKind::Video
                } else {
                    LinkKind::Image
                };
                // An `og:video` is often a player page rather than a file.
                if kind == LinkKind::Video && link_kind(&url) != LinkKind::Video {
                    collector.push_embed(url);
                } else {
                    collector.push(kind, url);
                }
            }
        }
    }

    for element in document.select(&selector("img, picture source")) {
        if links_to_full_image(element, &base) {
            continue;
        }
        if let Some(url) = image_source(element).and_then(|source| resolve(&base, source)) {
            collector.push(LinkKind::Image, url);
        }
    }

    for element in document.select(&selector("video[src], video source[src], a[href]")) {
        let attributes = element.value();
        let Some(url) = attributes
            .attr("src")
            .or_else(|| attributes.attr("href"))
            .and_then(|raw| resolve(&base, raw))
        else {
            continue;
        };
        let kind = if attributes.name() == "a" {
            link_kind(&url)
        } else {
            LinkKind::Video
        };
        collector.push(kind, url);
    }

    for element in document.select(&selector("iframe[src]")) {
        if let Some(url) = element
            .value()
            .attr("src")
            .and_then(|raw| resolve(&base, raw))
        {
            collector.push_embed(url);
        }
    }

    // Scripts escape slashes and ampersands in their JSON, and attributes
    // escape ampersands as HTML; a token's query breaks without them.
    let unescaped = html
        .replace("\\/", "/")
        .replace("\\u0026", "&")
        .replace("&amp;", "&");
    for found in SCRIPTED_URL.find_iter(&unescaped) {
        let Ok(url) = Url::parse(found.as_str()) else {
            continue;
        };
        let path = url.path().to_ascii_lowercase();
        let extension = path.rsplit_once('.').map(|(_, extension)| extension);
        if extension.is_some_and(|extension| SCRIPTED_VIDEO_EXTENSIONS.contains(&extension)) {
            collector.push(LinkKind::Video, url);
        }
    }

    collector.links
}

/// The host a site is known by, without a leading `www.`.
fn site_host(url: &Url) -> Option<&str> {
    url.host_str()
        .map(|host| host.strip_prefix("www.").unwrap_or(host))
}

/// Whether `link` is on the same site as `start`, so the crawl may follow it.
pub(crate) fn same_site(start: &Url, link: &Url) -> bool {
    site_host(start).is_some() && site_host(start) == site_host(link)
}

/// Words in a link that changes state on the site rather than showing a
/// page, written without separators. The crawl carries the user's sign-in
/// cookies, so following one could sign them out or worse.
const STATE_CHANGING_WORDS: [&str; 6] = [
    "logout",
    "signout",
    "logoff",
    "signoff",
    "unsubscribe",
    "delete",
];

/// Whether following `link` only reads a page. Separators are dropped
/// first, so `log-out`, `sign_out` and `logOff` all count.
pub(crate) fn safe_to_follow(link: &Url) -> bool {
    let target: String = format!("{}?{}", link.path(), link.query().unwrap_or_default())
        .to_lowercase()
        .chars()
        .filter(|character| !matches!(character, '-' | '_' | '.' | '%'))
        .collect();
    !STATE_CHANGING_WORDS
        .iter()
        .any(|word| target.contains(word))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn url(text: &str) -> Url {
        Url::parse(text).unwrap()
    }

    #[test]
    fn reads_images_videos_embeds_and_pages_in_page_order() {
        let html = r#"<html><head>
            <meta property="og:image" content="/cover.jpg">
            </head><body>
            <img src="thumb-only.png">
            <a href="/full/one.jpg"><img src="/thumbs/one.jpg"></a>
            <img data-src="lazy.webp" src="data:image/gif;base64,AAAA">
            <img srcset="small.jpg 320w, large.jpg 1280w, medium.jpg 640w">
            <video><source src="clip.mp4"></video>
            <a href="stream/master.m3u8">watch</a>
            <iframe src="https://player.example.net/embed/42"></iframe>
            <a href="/gallery/2#top">next</a>
            <a href="mailto:someone@example.com">mail</a>
            <img src="/icons/logo.svg?v=2">
            <div data-player="https://cdn.example.com/main.mp4?a=1&amp;b=2"></div>
            <script>var config = {"hls":"https:\/\/cdn.example.com\/live\/index.m3u8?token=1&s=2"};</script>
            <script>var formats = [{"videoUrl":"https:\/\/cdn.example.com\/hls\/720P.mp4\/master.m3u8?h=x"}];</script>
            <img data-image="https://cdn.example.com/videos/original_1.mp4/plain/rs:fit:320:180/vts:188?hmac=1">
            </body></html>"#;
        let links = page_links(html, &url("https://example.com/gallery/1"));

        assert_eq!(
            links.images,
            [
                "https://example.com/cover.jpg",
                "https://example.com/gallery/thumb-only.png",
                "https://example.com/gallery/lazy.webp",
                "https://example.com/gallery/large.jpg",
                "https://example.com/full/one.jpg",
            ]
            .map(url)
        );
        assert_eq!(
            links.videos,
            [
                "https://example.com/gallery/clip.mp4",
                "https://example.com/gallery/stream/master.m3u8",
                "https://cdn.example.com/main.mp4?a=1&b=2",
                "https://cdn.example.com/live/index.m3u8?token=1&s=2",
                "https://cdn.example.com/hls/720P.mp4/master.m3u8?h=x",
            ]
            .map(url)
        );
        assert_eq!(links.embeds, [url("https://player.example.net/embed/42")]);
        assert_eq!(links.pages, [url("https://example.com/gallery/2")]);
    }

    #[test]
    fn links_showing_media_become_previews_of_the_pages_they_open() {
        let html = r#"<html><body>
            <video src="/main.mp4"></video>
            <a href="/watch?v=1" class="thumb">
              <img src="https://cdn.example.com/1.jpg/plain/rs:fit:320"
                   data-mediabook="https://cdn.example.com/1_preview.webm?token=a">
            </a>
            <a href="/watch?v=1">The first video</a>
            <a href="/watch?v=2"><img data-src="https://cdn.example.com/2.jpg"></a>
            <a href="/watch?v=3">No media</a>
            <script>var hover = "https://cdn.example.com/1_preview.webm?token=a";</script>
            </body></html>"#;
        let links = page_links(html, &url("https://example.com/watch?v=0"));

        assert_eq!(
            links.previews,
            [
                LinkPreview {
                    target: url("https://example.com/watch?v=1"),
                    image: Some(url("https://cdn.example.com/1.jpg/plain/rs:fit:320")),
                    video: Some(url("https://cdn.example.com/1_preview.webm?token=a")),
                },
                LinkPreview {
                    target: url("https://example.com/watch?v=2"),
                    image: Some(url("https://cdn.example.com/2.jpg")),
                    video: None,
                },
            ]
        );
        // A preview's media are not the page's own.
        assert!(links.images.is_empty());
        assert_eq!(links.videos, [url("https://example.com/main.mp4")]);
        assert_eq!(links.pages.len(), 3);
    }

    #[test]
    fn follows_only_reading_links_on_the_same_site() {
        let start = url("https://www.example.com/a");
        assert!(same_site(&start, &url("https://example.com/b")));
        assert!(!same_site(&start, &url("https://cdn.example.org/b")));
        assert!(safe_to_follow(&url("https://example.com/gallery?page=2")));
        assert!(!safe_to_follow(&url("https://example.com/account/logout")));
        assert!(!safe_to_follow(&url(
            "https://example.com/post?action=delete&id=4"
        )));
        assert!(!safe_to_follow(&url("https://example.com/user/log_off")));
        assert!(!safe_to_follow(&url("https://example.com/Sign-Off")));
    }

    #[test]
    fn classifies_links_by_extension_case_insensitively() {
        assert_eq!(link_kind(&url("https://e.com/A.JPG?x=1")), LinkKind::Image);
        assert_eq!(
            link_kind(&url("https://e.com/v/manifest.mpd")),
            LinkKind::Video
        );
        assert_eq!(link_kind(&url("https://e.com/post/12")), LinkKind::Page);
    }
}

/// The largest page read, which also bounds the text of the addresses taken
/// from it: a long `<base>` would otherwise multiply a page's short links.
const MAX_GALLERY_BYTES: usize = 4 << 20;
const MAX_ADDRESS_BYTES: usize = 8192;

/// What an anonymous gallery crawl reads from one page.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GalleryPage {
    /// The largest known version of every image, in page order without repeats.
    pub originals: Vec<Url>,
    /// Direct video files linked from the page, in page order without repeats.
    pub videos: Vec<Url>,
    /// The page that continues this one.
    pub next: Option<Url>,
}

/// Reads the images of a gallery page and the link to the page after it,
/// without invoking catalog traversal.
pub fn gallery_page(html: &str, page_url: &Url) -> GalleryPage {
    if html.len() > MAX_GALLERY_BYTES {
        return GalleryPage::default();
    }
    let document = Html::parse_document(html);
    let base = document_base(&document, page_url);
    let links = page_links(html, page_url);
    GalleryPage {
        originals: gallery_originals(&document, &base),
        videos: links.videos,
        next: next_page(&document, &base, page_url),
    }
}

fn gallery_originals(document: &Html, base: &Url) -> Vec<Url> {
    let mut seen = HashSet::new();
    let mut total = 0;
    document
        .select(&selector("a[href],img,picture source"))
        .filter_map(|el| {
            let attr = |k| el.value().attr(k);
            if el.value().name() == "a" {
                return resolve(base, attr("href")?).filter(|u| link_kind(u) == LinkKind::Image);
            }
            if links_to_full_image(el, base) {
                return None;
            }
            [
                "data-original",
                "data-full",
                "data-original-src",
                "data-large",
                "data-zoom-image",
            ]
            .into_iter()
            .filter_map(attr)
            .chain(
                ["data-srcset", "srcset"]
                    .into_iter()
                    .filter_map(attr)
                    .filter_map(largest_srcset_candidate),
            )
            .chain(
                ["data-lazy-src", "data-src", "data-url", "src"]
                    .into_iter()
                    .filter_map(attr),
            )
            .filter(|s| !is_vector_image(s))
            .find_map(|s| resolve(base, s))
        })
        .filter(|url| url.as_str().len() <= MAX_ADDRESS_BYTES && seen.insert(url.clone()))
        .take_while(|url| {
            total += url.as_str().len();
            total <= MAX_GALLERY_BYTES
        })
        .collect()
}

/// What sites write on the link to the following page, once reduced to its
/// lowercase words.
const NEXT_LABELS: [&str; 8] = [
    "next",
    "next page",
    "go to next page",
    "next posts",
    "older",
    "older posts",
    "older entries",
    "load more",
];
/// Classes of that link or of the element around it.
const NEXT_CLASSES: [&str; 9] = [
    "next",
    "next-page",
    "next_page",
    "nextpage",
    "page-next",
    "pager-next",
    "pager__item--next",
    "pagination-next",
    "pagination__next",
];
/// Query fields that number the pages of a listing.
const PAGE_FIELDS: [&str; 7] = ["page", "p", "pg", "paged", "pageno", "pagenum", "pn"];

/// The same-site link that continues `page_url`: what the page declares with
/// `rel="next"`, else the pagination link most clearly meant as the next one.
fn next_page(document: &Html, base: &Url, page_url: &Url) -> Option<Url> {
    let mut current = page_url.clone();
    current.set_fragment(None);
    document
        .select(&selector("link[rel][href], a[href]"))
        .filter(|element| !is_disabled(*element))
        .filter_map(|element| {
            let target = resolve(base, element.value().attr("href")?)?;
            let follows = target != current
                && target.as_str().len() <= MAX_ADDRESS_BYTES
                && link_kind(&target) == LinkKind::Page
                && same_site(&current, &target)
                && safe_to_follow(&target);
            let rank = follows.then(|| next_link_rank(element, &target, &current))??;
            Some((rank, target))
        })
        // The first of equally ranked links wins, in page order.
        .min_by_key(|(rank, _)| *rank)
        .map(|(_, target)| target)
}

/// How clearly `element` is the link to the next page, the clearest first.
fn next_link_rank(element: ElementRef, target: &Url, current: &Url) -> Option<u8> {
    let attributes = element.value();
    let declared = attributes.attr("rel").is_some_and(|rel| {
        rel.split_ascii_whitespace()
            .any(|token| token.eq_ignore_ascii_case("next"))
    });
    if attributes.name() == "link" {
        return declared.then_some(0);
    }
    if declared {
        return Some(1);
    }

    let text = element.text().collect::<String>();
    let text = text.trim();
    let labels: Vec<String> = ["aria-label", "title", "alt"]
        .into_iter()
        .filter_map(|name| attributes.attr(name))
        .chain(
            element
                .descendants()
                .filter_map(ElementRef::wrap)
                .filter_map(|inner| inner.value().attr("alt")),
        )
        .chain([text])
        .map(label_words)
        .collect();
    if labels
        .iter()
        .any(|label| NEXT_LABELS.contains(&label.as_str()))
    {
        return Some(2);
    }
    if with_parent(element).any(|element| has_class(element, &NEXT_CLASSES)) {
        return Some(3);
    }
    if is_numbered_successor(text, target, current) {
        return Some(5);
    }
    // Sites also draw "last page" and "previous" as arrows, and say so in a label.
    let points_elsewhere = labels.iter().any(|label| {
        label
            .split(' ')
            .any(|word| matches!(word, "last" | "first" | "previous" | "prev"))
    });
    match text {
        _ if points_elsewhere => None,
        "›" | "→" | "❯" | ">" => Some(4),
        "»" | ">>" => Some(6),
        _ => None,
    }
}

/// The lowercase words of a label, without the arrows and counts around them.
fn label_words(label: &str) -> String {
    label
        .to_lowercase()
        .split(|character: char| !character.is_alphabetic())
        .filter(|word| !word.is_empty())
        .collect::<Vec<_>>()
        .join(" ")
}

fn with_parent(element: ElementRef<'_>) -> impl Iterator<Item = ElementRef<'_>> {
    std::iter::once(element).chain(element.parent().and_then(ElementRef::wrap))
}

fn has_class(element: ElementRef, names: &[&str]) -> bool {
    element
        .value()
        .classes()
        .any(|class| names.iter().any(|name| name.eq_ignore_ascii_case(class)))
}

/// Whether a pagination control is drawn but leads nowhere, as on the last page.
fn is_disabled(element: ElementRef) -> bool {
    with_parent(element).any(|element| {
        element.value().attr("aria-disabled") == Some("true") || has_class(element, &["disabled"])
    })
}

/// Whether a link reading `text` opens the page numbered one after `current`,
/// the rest of the address being the same. A listing's addresses count from
/// zero or from one, and its first page is often left unnumbered.
fn is_numbered_successor(text: &str, target: &Url, current: &Url) -> bool {
    let Ok(shown) = text.parse::<u64>() else {
        return false;
    };
    let (listing, Some(number)) = split_page_number(target) else {
        return false;
    };
    let (current_listing, current_number) = split_page_number(current);
    listing == current_listing
        && (shown == number || number.checked_add(1) == Some(shown))
        && match current_number {
            Some(current) => current.checked_add(1) == Some(number),
            None => shown == 2,
        }
}

/// The path segments and query fields of `url` without its page number, and
/// that number.
fn split_page_number(url: &Url) -> (Vec<String>, Option<u64>) {
    let mut number = None;
    let mut listing: Vec<String> = Vec::new();
    for segment in url.path().split('/').filter(|segment| !segment.is_empty()) {
        if listing.last().is_some_and(|last| last == "page") {
            if let Ok(page) = segment.parse() {
                listing.pop();
                number = Some(page);
                continue;
            }
        }
        listing.push(segment.to_owned());
    }
    for (name, value) in url.query_pairs() {
        match value.parse() {
            Ok(page) if PAGE_FIELDS.contains(&name.as_ref()) => number = Some(page),
            // A path segment never holds a question mark, so fields stay apart.
            _ => listing.push(format!("?{name}={value}")),
        }
    }
    (listing, number)
}

#[cfg(test)]
mod gallery_tests {
    use super::*;

    const PAGE: &str = "https://example.org/gallery/";

    fn next_of(html: &str, page: &str) -> Option<String> {
        gallery_page(html, &Url::parse(page).unwrap())
            .next
            .map(String::from)
    }

    #[test]
    fn prefers_originals_and_keeps_every_image() {
        let base = Url::parse(PAGE).unwrap();
        let gallery = (0..502)
            .map(|i| format!("<img src='/{i}.png'>"))
            .collect::<String>();
        let page = gallery_page(&gallery, &base);
        assert_eq!(page.originals.len(), 502);
        assert_eq!(page.originals[501].path(), "/501.png");
        assert_eq!(page.next, None);
        let html = r#"<a href="full.png"><img src="thumb.png"></a>
 <img src="thumb.jpg" data-original="/big.jpg" srcset="small.jpg 1x">
 <img data-lazy-src="lazy.webp" src="placeholder.png">
 <img srcset="small.png 200w, large.png 1200w"><img src="more.png">"#;
        assert_eq!(
            gallery_page(html, &base).originals,
            ["full.png", "/big.jpg", "lazy.webp", "large.png", "more.png"]
                .map(|s| base.join(s).unwrap())
        );
    }

    #[test]
    fn a_long_base_cannot_multiply_the_addresses_of_a_page() {
        let html = format!(
            "<base href='/{}/'>{}",
            "a".repeat(8000),
            (0..2000)
                .map(|i| format!("<img src='{i}.png'>"))
                .collect::<String>()
        );
        let page = gallery_page(&html, &Url::parse(PAGE).unwrap());
        let total: usize = page.originals.iter().map(|url| url.as_str().len()).sum();
        assert!(!page.originals.is_empty() && total <= MAX_GALLERY_BYTES);
    }

    #[test]
    fn finds_the_next_page_however_the_site_marks_it() {
        for (html, expected) in [
            (r#"<link rel="next" href="?page=2">"#, "?page=2"),
            (r#"<link rel="prefetch NEXT" href="/g/2#top">"#, "/g/2"),
            (r#"<a rel="nofollow next" href="/g/2">more</a>"#, "/g/2"),
            (r#"<a href="/g/2">Next &raquo;</a>"#, "/g/2"),
            (
                r#"<a href="/g/2" aria-label="Next page"><svg/></a>"#,
                "/g/2",
            ),
            (r#"<a href="/g/2"><img alt="Next" src="a.svg"></a>"#, "/g/2"),
            (
                r#"<li class="pager-next"><a href="/g/2">+</a></li>"#,
                "/g/2",
            ),
            (r#"<a href="/g/2">&rsaquo;</a>"#, "/g/2"),
            (r#"<base href="/b/"><a rel="next" href="2">x</a>"#, "/b/2"),
            // A declared link outranks an earlier, less certain one.
            (
                r#"<a class="next" href="/slide">x</a><link rel="next" href="/g/2">"#,
                "/g/2",
            ),
            // The last page, also drawn as an arrow, is not the next one.
            (
                r#"<a href="?pid=99" alt="last page">&rsaquo;</a><a href="?pid=42" alt="next">&gt;</a>"#,
                "?pid=42",
            ),
            (
                r#"<a href="?page=2">2</a><a href="?page=3">3</a><a href="?page=9">&raquo;</a>"#,
                "?page=2",
            ),
        ] {
            let base = Url::parse(PAGE).unwrap();
            assert_eq!(
                next_of(html, PAGE),
                Some(base.join(expected).unwrap().into()),
                "{html}"
            );
        }
    }

    #[test]
    fn numbered_links_continue_the_same_listing() {
        let links = r#"<a href="/g?q=a&page=1">1</a><a href="/g?q=a&page=3">3</a>
            <a href="/other?q=a&page=3">3</a><a href="/g?q=b&page=3">3</a>
            <a href="/g?q=a&page=4">4</a>"#;
        assert_eq!(
            next_of(links, "https://example.org/g?q=a&page=2").as_deref(),
            Some("https://example.org/g?q=a&page=3")
        );
        // Counting from zero: the link reading 2 opens page=1.
        assert_eq!(
            next_of(
                r#"<a href="/g?page=2">3</a><a href="/g?page=1">2</a>"#,
                "https://example.org/g"
            )
            .as_deref(),
            Some("https://example.org/g?page=1")
        );
        assert_eq!(
            next_of(
                r#"<a href="/g/page/4/">4</a>"#,
                "https://example.org/g/page/3"
            )
            .as_deref(),
            Some("https://example.org/g/page/4/")
        );
        // A neighbouring post is not a page of this listing.
        assert_eq!(
            next_of(
                r#"<a href="/?p=124">A day out</a><a href="/?p=124">7</a>"#,
                "https://example.org/?p=123"
            ),
            None
        );
    }

    #[test]
    fn never_follows_unsafe_foreign_or_inert_next_links() {
        for html in [
            r#"<a rel="next" href="https://elsewhere.example/2">Next</a>"#,
            r#"<a rel="next" href="/logout?page=2">Next</a>"#,
            r#"<a rel="next" href="javascript:go(2)">Next</a>"#,
            r##"<a class="next" href="#">Next</a>"##,
            r#"<a rel="next" href="/gallery/">Next</a>"#,
            r#"<a rel="next" href="/photo.jpg">Next</a>"#,
            r#"<li class="next disabled"><a href="/g/2">Next</a></li>"#,
            r#"<a href="/g/2" aria-disabled="true">Next</a>"#,
            r#"<a href="/g/0">&lsaquo; Previous</a><a href="/about">About</a>"#,
            r#"<link rel="prev" href="/g/0"><link rel="stylesheet" href="/next">"#,
        ] {
            assert_eq!(next_of(html, PAGE), None, "{html}");
        }
        // An unusable declaration does not hide a usable link.
        assert_eq!(
            next_of(
                r#"<link rel="next" href="https://elsewhere.example/2"><a href="/g/2">Next</a>"#,
                PAGE
            )
            .as_deref(),
            Some("https://example.org/g/2")
        );
    }
}
