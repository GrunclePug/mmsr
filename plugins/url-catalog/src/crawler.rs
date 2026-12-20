//! Anonymous discovery has its own transport. Catalog cookies, scripts and
//! external downloaders never participate in a crawl.
use anyhow::{ensure, Context, Result};
use reqwest::Url;
use spatial_api::*;
use spatial_sdk::{CancelToken, CrawlerHandler, PluginContext};
use std::{io::Write, path::Path, sync::Arc};

// The host's tests compile this file in place, where only a path relative to
// it finds its modules.
#[path = "crawler/pages.rs"]
mod pages;
#[path = "crawler/transport.rs"]
mod transport;
use pages::{Cursor, Page, KEPT_PAGES};
use transport::{abandonable, check_url, deadline, download, PARSERS};

pub struct Crawler;
fn schema(id: &str, alias: &str) -> SourceSchema {
    let mut schema = crate::source_schema(id, alias);
    schema.description =
        "Crawl public pages anonymously for images and direct video files. Use {query} for search terms and * for page numbers. Without *, the crawl follows \"next page\" links.".into();
    schema.uses_browser_cookies = false;
    schema
        .widgets
        .retain(|w| matches!(w.id(), "url" | "page_start" | "page_end" | "page_step"));
    schema.widgets.insert(
        1,
        ControlWidget::Select {
            id: "crawler".into(),
            label: "Crawler".into(),
            detail: Some("Choose which media to collect from public pages".into()),
            value: "auto".into(),
            options: [
                ("auto", "Images and videos"),
                ("images", "Images only"),
                ("videos", "Videos only"),
            ]
            .into_iter()
            .map(|(value, label)| ControlOption {
                value: value.into(),
                label: label.into(),
                detail: None,
            })
            .collect(),
            disabled: false,
            submits: false,
            searchable: false,
            compact: false,
            placeholder: None,
            submit_action: None,
            persist: Default::default(),
        },
    );
    schema.numeric_presets.clear();
    schema.widgets.push(ControlWidget::Slider {
        id: "min_megapixels".into(),
        label: "Minimum image megapixels".into(),
        value: 1.5,
        minimum: 0.,
        maximum: 50.,
        step: 0.25,
        detail: None,
        disabled: false,
        submits: false,
        editable: true,
        unit: None,
        submit_action: None,
        meter_style: None,
        persist: Default::default(),
    });
    schema
}
fn check_raw(raw: &str) -> Result<()> {
    let (_, rest) = raw.split_once("://").context("Expected HTTP(S) URL")?;
    ensure!(
        !rest
            .split(['/', '?', '#'])
            .next()
            .unwrap_or_default()
            .contains('@')
            && !raw.contains('\\'),
        "User information is forbidden"
    );
    check_url(&Url::parse(raw)?)
}
fn num(config: &ControlValues, key: &str, default: f64) -> Result<f64> {
    let Some(v) = config.get(key) else {
        return Ok(default);
    };
    v.as_number()
        .filter(|n| n.is_finite() && *n >= 0. && *n <= 1_000_000.)
        .context("Invalid numeric field")
}
fn url_template(config: &ControlValues) -> Result<String> {
    let url = config.get("url").context("Missing URL")?.as_text();
    Ok(url.trim().to_owned())
}
/// Whether the pages are numbered by the template rather than followed.
fn is_numbered(template: &str) -> bool {
    template.contains('*')
}
fn page_numbers(config: &ControlValues, template: &str) -> Result<Vec<u32>> {
    let first = num(config, "page_start", 1.)?;
    let last = num(config, "page_end", first)?;
    let step = num(config, "page_step", 1.)?;
    ensure!(
        step >= 1. && first <= last && [step, first, last].iter().all(|v| v.fract() == 0.),
        "Invalid page range"
    );
    Ok((first as u32..=last as u32)
        .step_by(step as usize)
        .take(if is_numbered(template) { 30 } else { 1 })
        .collect())
}
fn expand(config: &ControlValues, query: &str) -> Result<Vec<String>> {
    let template = url_template(config)?;
    ensure!(
        template.len() <= 8192 && query.len() <= 2048,
        "URL or query too long"
    );
    ensure!(
        !template.contains("{query}") || !query.trim().is_empty(),
        "Enter search terms"
    );
    let (scheme, rest) = template.split_once("://").context("Expected HTTP(S) URL")?;
    let authority = rest.split(['/', '?', '#']).next().unwrap_or_default();
    ensure!(
        matches!(scheme.to_ascii_lowercase().as_str(), "http" | "https")
            && !authority.is_empty()
            && !authority.contains(['{', '*', '@'])
            && !template.contains(char::is_control)
            && !template.contains('\\'),
        "Use a fixed public hostname"
    );
    let path = rest[authority.len()..].split(['?', '#']).next().unwrap();
    let dot = |s: &str| {
        matches!(
            s.to_ascii_lowercase().replace("%2e", ".").as_str(),
            "." | ".."
        )
    };
    ensure!(
        !(path.split('/').any(dot)
            || path.contains("{query}") && query.trim().split(['/', '\\']).any(dot)),
        "Dot segments are not allowed in a path"
    );
    let base = Url::parse(&template.replace("{query}", "term").replace('*', "1"))?;
    check_url(&base)?;
    let mut encoded = String::new();
    for b in query.trim().bytes() {
        if b.is_ascii_alphanumeric() || b"-_~".contains(&b) {
            encoded.push(b as char)
        } else {
            encoded.push_str(&format!("%{b:02X}"))
        }
    }
    let numbers = page_numbers(config, &template)?;
    let template = template.replace("{query}", &encoded);
    numbers
        .into_iter()
        .map(|n| {
            let url = template.replace('*', &n.to_string());
            let expanded = Url::parse(&url)?;
            check_url(&expanded)?;
            ensure!(
                expanded.scheme() == base.scheme()
                    && expanded.host() == base.host()
                    && expanded.port() == base.port()
                    && expanded.username() == base.username()
                    && expanded.password() == base.password()
                    && expanded.path().split('/').count() == base.path().split('/').count(),
                "Expansion changed URL structure"
            );
            Ok(url)
        })
        .collect()
}
/// The pages a pool reads and the images it keeps, as one line.
fn summarize(config: &ControlValues) -> Result<String> {
    let template = url_template(config)?;
    let mut parts = vec![if is_numbered(&template) {
        match page_numbers(config, &template)?[..] {
            [first, second, .., last] if second - first > 1 => {
                format!("pages {first}–{last}, every {}", second - first)
            }
            [first, last] if last - first > 1 => format!("pages {first} and {last}"),
            [first, .., last] => format!("pages {first}–{last}"),
            [only] => format!("page {only}"),
            [] => unreachable!("a checked range has a first page"),
        }
    } else {
        "follows \"next page\" links".into()
    }];
    let mode = crawler_mode(config)?;
    if mode == "images" {
        parts.push("images only".into());
    }
    if mode == "videos" {
        parts.push("videos only".into());
    }
    let short_side = num(config, "min_short_side", 1024.)?;
    if mode != "videos" && short_side > 0. {
        parts.push(format!("image ≥ {short_side} px"));
    }
    let video_side = num(config, "min_video_short_side", 480.)?;
    if mode != "images" && video_side > 0. {
        parts.push(format!("video ≥ {video_side} px"));
    }
    let megapixels = num(config, "min_megapixels", 1.5)?;
    if mode != "videos" && megapixels > 0. {
        parts.push(format!("≥ {megapixels} MP"));
    }
    Ok(parts.join(" · "))
}
pub fn validate(mut config: ControlValues) -> CrawlerValidateResult {
    let display_identity = url_template(&config).unwrap_or_default();
    let summary = (|| {
        for (key, default) in [
            ("min_short_side", 1024.),
            ("min_video_short_side", 480.),
            ("min_megapixels", 1.5),
        ] {
            let value = num(&config, key, default)?;
            config.insert(key.into(), ControlValue::Number(value));
        }
        expand(&config, "search")?;
        config.insert("url".into(), ControlValue::Text(display_identity.clone()));
        summarize(&config)
    })();
    let (summary, error) = match summary {
        Ok(summary) => (summary, None),
        Err(e) => (String::new(), Some(e.to_string())),
    };
    CrawlerValidateResult {
        valid: error.is_none(),
        normalized: config,
        uses_query: display_identity.contains("{query}"),
        display_identity,
        summary,
        error,
    }
}

/// Downloads and reads the page `cursor` points at.
fn read_page(
    cursor: &Cursor,
    url: &Url,
    numbered_pages: Option<usize>,
    mode: &str,
    budget: CrawlBudget,
    usage: &mut CrawlUsage,
    cancel: &CancelToken,
) -> Result<Page> {
    let (answered, gallery) = if is_direct_image_url(url) || is_direct_video_url(url) {
        (url.clone(), only_media(url))
    } else {
        let deadline = deadline(budget);
        let (answered, bytes) = download(url.clone(), budget, MAX_PAGE_BYTES, usage, cancel)?;
        if numbered_pages.is_none() && cursor.has_visited(&answered) {
            // A site that sends visitors past its end back to an earlier page.
            return Ok(Page::default());
        }
        let gallery =
            if imagesize::blob_size(&bytes).is_ok() || discovery_video_format(&bytes).is_some() {
                only_media(&answered)
            } else {
                let page_url = answered.clone();
                abandonable(&PARSERS, cancel, deadline, move || {
                    url_catalog::gallery_page(&String::from_utf8_lossy(&bytes), &page_url)
                })?
            };
        (answered, gallery)
    };
    Ok(Page {
        originals: gallery
            .originals
            .into_iter()
            .chain(gallery.videos.into_iter().filter(is_direct_video_url))
            // Skip known mismatches before pagination spends the candidate budget.
            // Extensionless links still need the byte check in fetch.
            .filter(|url| match mode {
                "videos" => !is_direct_image_url(url),
                "images" => !is_direct_video_url(url),
                _ => true,
            })
            .filter(|url| check_url(url).is_ok())
            .map(String::from)
            .collect(),
        next: if let Some(count) = numbered_pages {
            cursor.numbered_successor(count)
        } else {
            cursor.followed_successor(url, &answered, gallery.next)
        },
    })
}
fn only_media(url: &Url) -> url_catalog::GalleryPage {
    url_catalog::GalleryPage {
        originals: vec![url.clone()],
        videos: Vec::new(),
        next: None,
    }
}
fn extension(url: &Url) -> String {
    url.path()
        .rsplit('.')
        .next()
        .unwrap_or_default()
        .to_ascii_lowercase()
}
fn is_direct_image_url(url: &Url) -> bool {
    matches!(extension(url).as_str(), "jpg" | "jpeg" | "png" | "webp")
}
fn is_direct_video_url(url: &Url) -> bool {
    matches!(
        extension(url).as_str(),
        "mp4" | "webm" | "mkv" | "mov" | "m4v" | "avi"
    )
}
fn crawler_mode(config: &ControlValues) -> Result<&'static str> {
    match config.get("crawler") {
        None => Ok("auto"),
        Some(ControlValue::Text(mode)) => match mode.as_str() {
            "auto" => Ok("auto"),
            "videos" => Ok("videos"),
            "images" => Ok("images"),
            _ => anyhow::bail!("Unknown crawler mode"),
        },
        _ => anyhow::bail!("Expected a crawler mode"),
    }
}
pub fn enumerate(
    p: CrawlerEnumerateParams,
    cancel: &CancelToken,
) -> Result<CrawlerEnumerateResult> {
    let resolved_urls = expand(&p.pool.config, &p.query)?;
    let numbered = is_numbered(&url_template(&p.pool.config)?);
    let mut result = CrawlerEnumerateResult {
        pages_total: numbered.then_some(resolved_urls.len() as u32),
        resolved_urls,
        candidates: vec![],
        next_cursor: None,
        next_is_continuation: false,
        usage: Default::default(),
    };
    if p.preview_only {
        return Ok(result);
    }
    let limit = p.limit.min(p.budget.candidates).min(500) as usize;
    ensure!(limit > 0, "Candidate budget exhausted");
    let mut cursor = Cursor::decode(p.cursor.as_deref())?;
    let url = cursor.url(&result.resolved_urls)?;
    let page = if let Some(token) = cursor.kept {
        let Some(page) = KEPT_PAGES.lock().unwrap().get(token, &url) else {
            // The page must be downloaded again, which the host has not
            // reserved budget for: hand back a cursor that says so.
            cursor.kept = None;
            result.next_cursor = Some(cursor.encode()?);
            return Ok(result);
        };
        page
    } else {
        ensure!(p.budget.pages > 0, "Page budget exhausted");
        result.usage.pages = 1;
        Arc::new(read_page(
            &cursor,
            &url,
            numbered.then_some(result.resolved_urls.len()),
            crawler_mode(&p.pool.config)?,
            p.budget,
            &mut result.usage,
            cancel,
        )?)
    };

    result.candidates = page
        .originals
        .iter()
        .skip(cursor.offset)
        .take(limit)
        .map(|url| CrawlCandidate {
            url: url.clone(),
            preview_url: None,
            provider_data: Default::default(),
        })
        .collect();
    result.usage.candidates = result.candidates.len() as u32;
    let offset = cursor.offset + result.candidates.len();
    result.next_is_continuation = offset < page.originals.len();
    result.next_cursor = if result.next_is_continuation {
        let token = cursor
            .kept
            .unwrap_or_else(|| KEPT_PAGES.lock().unwrap().keep(url, Arc::clone(&page)));
        Some(cursor.continued(offset, token))
    } else {
        if let Some(token) = cursor.kept {
            KEPT_PAGES.lock().unwrap().release(token);
        }
        page.next.clone()
    }
    .map(|cursor| cursor.encode())
    .transpose()?;
    Ok(result)
}
pub fn fetch(
    dir: &Path,
    p: CrawlerFetchParams,
    cancel: &CancelToken,
) -> Result<CrawlerFetchResult> {
    let original = p.variant == FetchVariant::Original;
    let raw = if original {
        &p.candidate.url
    } else {
        p.candidate.preview_url.as_ref().unwrap_or(&p.candidate.url)
    };
    let mut usage = CrawlUsage::default();
    let result = (|| {
        check_raw(raw)?;
        download(
            Url::parse(raw)?,
            p.budget,
            if original {
                MAX_ORIGINAL_BYTES
            } else {
                MAX_PREVIEW_BYTES
            },
            &mut usage,
            cancel,
        )
    })();
    cancel.check()?;
    let (_, bytes) = match result {
        Ok(data) => data,
        Err(e) => {
            return Ok(CrawlerFetchResult::Skipped {
                reason: e.to_string(),
                usage,
            })
        }
    };
    let video = discovery_video_format(&bytes).is_some();
    let is_image = bytes.starts_with(b"\xff\xd8\xff")
        || bytes.starts_with(b"\x89PNG\r\n\x1a\n")
        || (bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP"));
    if !video && !is_image {
        return Ok(CrawlerFetchResult::Skipped {
            reason: "Unsupported media format".into(),
            usage,
        });
    }
    let mode = crawler_mode(&p.pool.config)?;
    if (video && mode == "images") || (!video && mode == "videos") {
        return Ok(CrawlerFetchResult::Skipped {
            reason: "Media type excluded by crawler".into(),
            usage,
        });
    }
    // The host probes the original and checks the video floor before staging.
    if original && !video {
        let Ok(size) = imagesize::blob_size(&bytes) else {
            return Ok(CrawlerFetchResult::Skipped {
                reason: "Unreadable image header".into(),
                usage,
            });
        };
        if !(1..=50_000_000).contains(&size.width.saturating_mul(size.height)) {
            return Ok(CrawlerFetchResult::Skipped {
                reason: "Image exceeds dimension limit".into(),
                usage,
            });
        }
        if (size.width.min(size.height) as f64) < num(&p.pool.config, "min_short_side", 1024.)?
            || (size.width as f64) * (size.height as f64)
                < num(&p.pool.config, "min_megapixels", 1.5)? * 1e6
        {
            return Ok(CrawlerFetchResult::Skipped {
                reason: format!("{} × {} below pool minimum", size.width, size.height),
                usage,
            });
        }
    }
    cancel.check()?;
    let dir = dir.join(DISCOVERY_TRANSFER);
    ensure!(
        p.transfer_id.starts_with("fetch-")
            && p.transfer_id
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'-')
            && !dir.symlink_metadata()?.is_symlink(),
        "Invalid transfer id"
    );
    // Never recreate a directory withdrawn by the host on cancellation.
    let dir = dir.join(&p.transfer_id);
    ensure!(
        !dir.symlink_metadata()?.is_symlink(),
        "Invalid transfer directory"
    );
    let mut file = tempfile::NamedTempFile::new_in(dir)?;
    file.write_all(&bytes)?;
    cancel.check()?;
    let (_, path) = file.keep()?;
    Ok(CrawlerFetchResult::Fetched {
        artifact: TemporaryArtifact {
            relative_path: path.file_name().unwrap().to_string_lossy().into_owned(),
        },
        usage,
    })
}
impl CrawlerHandler for Crawler {
    fn schema(&self, ctx: &PluginContext, cancel: &CancelToken) -> Result<SourceSchema> {
        cancel.check()?;
        Ok(schema(ctx.plugin_id(), ctx.alias()))
    }
    fn validate(
        &self,
        _: &PluginContext,
        cancel: &CancelToken,
        p: CrawlerValidateParams,
    ) -> Result<CrawlerValidateResult> {
        cancel.check()?;
        Ok(validate(p.config))
    }
    fn enumerate(
        &self,
        _: &PluginContext,
        cancel: &CancelToken,
        p: CrawlerEnumerateParams,
    ) -> Result<CrawlerEnumerateResult> {
        enumerate(p, cancel)
    }
    fn fetch(
        &self,
        ctx: &PluginContext,
        cancel: &CancelToken,
        p: CrawlerFetchParams,
    ) -> Result<CrawlerFetchResult> {
        fetch(ctx.data_dir(), p, cancel)
    }
}

#[cfg(test)]
mod discovery_tests {
    use super::transport::{public, Body};
    use super::*;
    use std::{
        io::Read,
        net::{TcpListener, TcpStream},
        sync::atomic::{AtomicU64, AtomicUsize, Ordering},
        time::{Duration, Instant},
    };
    fn config(url: &str) -> ControlValues {
        ControlValues::from([("url".into(), ControlValue::Text(url.into()))])
    }
    #[test]
    fn discovery_schema_defaults_paging_and_escaping() {
        let form = schema("test", "test");
        assert!(form.widgets.len() <= 12);
        assert!(!form.uses_browser_cookies);
        let crawler = form.widgets.iter().find(|w| w.id() == "crawler").unwrap();
        assert_eq!(crawler.label(), "Crawler");
        assert!(!form.description.contains("gallery-dl"));
        assert!(matches!(crawler, ControlWidget::Select { options, .. } if options.len() == 3));
        let mut bad = config("https://example.org/");
        bad.insert("crawler".into(), ControlValue::Text("unknown".into()));
        assert!(!validate(bad).valid);
        assert!(!form.widgets.iter().any(|w| w.id() == "min_short_side"));
        assert!(!form
            .widgets
            .iter()
            .any(|w| w.id() == "min_video_short_side"));
        assert!(form.widgets.iter().any(|w| w.id() == "min_megapixels"));
        assert!(form.visible_when.contains_key("page_start"));
        let mut input = config("https://example.org/*?q={query}");
        input.insert("page_end".into(), ControlValue::Number(5.));
        input.insert("page_step".into(), ControlValue::Number(2.));
        let v = validate(input);
        assert!(v.valid && v.uses_query);
        assert_eq!(v.normalized["min_short_side"].as_number(), Some(1024.));
        assert_eq!(v.normalized["min_video_short_side"].as_number(), Some(480.));
        assert_eq!(v.normalized["min_megapixels"].as_number(), Some(1.5));
        assert!(expand(&v.normalized, " ").is_err());
        assert_eq!(
            expand(&v.normalized, "a +&/*?#").unwrap(),
            [1, 3, 5].map(|n| format!("https://example.org/{n}?q=a%20%2B%26%2F%2A%3F%23"))
        );
    }
    #[test]
    fn discovery_template_authority_and_path_are_fixed() {
        for raw in [
            "https:////{query}/gallery",
            "https://*/a",
            "https://example.org:*/",
            "https://example.org/%2E./x",
            "https://{query}@example.org/a",
        ] {
            assert!(!validate(config(raw)).valid, "{raw}");
        }
        for term in [".", "..", "../secret", "a/../b"] {
            assert!(
                expand(&config("https://example.org/{query}/gallery"), term).is_err(),
                "{term}"
            );
        }
        assert!(expand(&config("https://example.org/?q={query}"), "..").is_ok());
    }
    #[test]
    fn discovery_public_addresses_and_anonymous_only() {
        for raw in [
            "0.0.0.0",
            "127.0.0.1",
            "10.1.2.3",
            "172.31.2.3",
            "192.168.0.2",
            "100.64.0.1",
            "169.254.169.254",
            "224.0.0.1",
            "192.0.2.12",
            "198.18.0.1",
            "255.255.255.255",
            "::",
            "::1",
            "fc00::1",
            "fe80::1",
            "ff02::2",
            "::ffff:127.0.0.1",
            "2001:db8::1",
            "2002:7f00:1::1",
        ] {
            assert!(!public(raw.parse().unwrap()), "{raw}")
        }
        for raw in ["1.1.1.1", "2606:4700:4700::1111"] {
            assert!(public(raw.parse().unwrap()))
        }
        for raw in [
            "http://@example.org",
            "http://user@example.org",
            "https://u:p@example.org",
            "file:///tmp/image",
            "http://10.0.0.1/gallery",
            "http://[::1]",
            "http://{query}.example.org",
        ] {
            assert!(!validate(config(raw)).valid, "{raw}")
        }
    }
    #[test]
    fn discovery_every_redirect_rechecked() {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let url = Url::parse(&format!("http://{}", listener.local_addr().unwrap())).unwrap();
        let server = std::thread::spawn(move || {
            let (mut socket, _) = listener.accept().unwrap();
            let mut buf = [0; 2048];
            let n = socket.read(&mut buf).unwrap();
            assert!(String::from_utf8_lossy(&buf[..n])
                .to_lowercase()
                .contains(&format!(
                    "user-agent: {}",
                    url_catalog::USER_AGENT.to_lowercase()
                )));
            assert!(!String::from_utf8_lossy(&buf[..n])
                .to_lowercase()
                .contains("cookie:"));
            socket.write_all(b"HTTP/1.1 302 Found\r\nLocation: http://192.168.0.1/\r\nContent-Length: 0\r\n\r\n").unwrap();
        });
        let err = download(
            url,
            CrawlBudget::default(),
            MAX_PAGE_BYTES,
            &mut CrawlUsage::default(),
            &CancelToken::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("Non-public"), "{err}");
        server.join().unwrap();
    }
    #[test]
    fn discovery_fetch_reports_skips_for_transport_and_body_failures() {
        let scratch = tempfile::tempdir().unwrap();
        let cancel = CancelToken::default();
        let fetch_url = |url: String| {
            fetch(
                scratch.path(),
                CrawlerFetchParams {
                    pool: SourceEntry {
                        plugin_id: "fixture".into(),
                        entry_id: "row".into(),
                        config: Default::default(),
                    },
                    candidate: CrawlCandidate {
                        url,
                        preview_url: None,
                        provider_data: Default::default(),
                    },
                    transfer_id: "fetch-fixture".into(),
                    variant: FetchVariant::Original,
                    budget: CrawlBudget {
                        bytes: 16,
                        ..Default::default()
                    },
                },
                &cancel,
            )
        };
        for response in [
            "HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Length: 17\r\n\r\n",
            "HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n01234567890123456",
            "HTTP/1.1 302 Found\r\nLocation: http://192.168.1.1/\r\nContent-Length: 0\r\n\r\n",
            "HTTP/1.1 200 OK\r\nContent-Length: 4\r\n\r\nGIF8",
        ] {
            let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
            let url = format!("http://{}/image.png", listener.local_addr().unwrap());
            let server = std::thread::spawn(move || {
                let (mut socket, _) = listener.accept().unwrap();
                let mut buffer = [0; 2048];
                let _ = socket.read(&mut buffer).unwrap();
                socket.write_all(response.as_bytes()).unwrap();
            });
            let CrawlerFetchResult::Skipped { reason, usage } = fetch_url(url).unwrap() else {
                panic!("expected skip")
            };
            assert!(!reason.is_empty());
            if response.contains("Connection: close") {
                assert_eq!(usage.bytes, 16);
            }
            server.join().unwrap();
        }
        cancel.cancel();
        assert!(fetch_url("https://example.org/".into()).is_err());
    }
    #[test]
    fn discovery_decoded_stream_bounds() {
        for max in [MAX_PAGE_BYTES, MAX_PREVIEW_BYTES, MAX_ORIGINAL_BYTES] {
            let (mut body, read) = (Body::new(max), AtomicU64::new(0));
            let chunk = vec![0; 1 << 20];
            for _ in 0..max / chunk.len() as u64 {
                body.push(&chunk, &read).unwrap();
            }
            let rest = max % chunk.len() as u64;
            body.push(&chunk[..rest as usize], &read).unwrap();
            assert_eq!(read.load(Ordering::SeqCst), max);
            assert!(body.push(&[0], &read).is_err());
            assert_eq!(read.load(Ordering::SeqCst), max);
        }
    }

    const PNG: &[u8] = b"\x89PNG\r\n\x1a\n\0\0\0\rIHDR\0\0\x08\0\0\0\x08\0\x08\x02\0\0\0";
    /// A loopback site with keep-alive, counting what reaches it.
    struct Site {
        base: String,
        connections: Arc<AtomicUsize>,
        requests: Arc<AtomicUsize>,
    }
    impl Site {
        fn new(respond: impl Fn(&str) -> Vec<u8> + Send + Sync + 'static) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let site = Self {
                base: format!("http://{}", listener.local_addr().unwrap()),
                connections: Default::default(),
                requests: Default::default(),
            };
            let (connections, requests) = (site.connections.clone(), site.requests.clone());
            let respond = Arc::new(respond);
            std::thread::spawn(move || {
                // Stop at the first failed accept. Once the test binary
                // starts to exit, Windows std calls WSACleanup and every
                // accept fails at once: serving on spawned a thread per
                // failure until the machine ran out of memory (#44).
                for socket in listener.incoming() {
                    let Ok(mut socket) = socket else { return };
                    connections.fetch_add(1, Ordering::SeqCst);
                    let (requests, respond) = (requests.clone(), respond.clone());
                    std::thread::spawn(move || {
                        while let Some(path) = request_path(&mut socket) {
                            requests.fetch_add(1, Ordering::SeqCst);
                            if socket.write_all(&respond(&path)).is_err() {
                                return;
                            }
                        }
                    });
                }
            });
            site
        }
        fn url(&self, path: &str) -> String {
            format!("{}{path}", self.base)
        }
        fn requests(&self) -> usize {
            self.requests.load(Ordering::SeqCst)
        }
    }
    fn request_path(socket: &mut TcpStream) -> Option<String> {
        let mut head = Vec::new();
        let mut byte = [0];
        while !head.ends_with(b"\r\n\r\n") {
            if socket.read(&mut byte).ok()? == 0 {
                return None;
            }
            head.push(byte[0]);
        }
        let head = String::from_utf8(head).unwrap();
        Some(head.split(' ').nth(1)?.to_owned())
    }
    fn ok(body: impl AsRef<[u8]>) -> Vec<u8> {
        let body = body.as_ref();
        let mut reply =
            format!("HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n", body.len()).into_bytes();
        reply.extend_from_slice(body);
        reply
    }
    fn redirect(to: &str) -> Vec<u8> {
        format!("HTTP/1.1 302 Found\r\nLocation: {to}\r\nContent-Length: 0\r\n\r\n").into_bytes()
    }
    fn pool(config: ControlValues) -> SourceEntry {
        SourceEntry {
            plugin_id: "fixture".into(),
            entry_id: "row".into(),
            config,
        }
    }
    fn params(
        config: &ControlValues,
        cursor: Option<String>,
        limit: u32,
    ) -> CrawlerEnumerateParams {
        CrawlerEnumerateParams {
            pool: pool(config.clone()),
            query: String::new(),
            cursor,
            limit,
            budget: Default::default(),
            preview_only: false,
        }
    }
    /// Enumerates to the end, as the host does.
    fn crawl(config: &ControlValues, limit: u32) -> Vec<CrawlerEnumerateResult> {
        let mut replies: Vec<CrawlerEnumerateResult> = vec![];
        loop {
            let cursor = replies.last().and_then(|reply| reply.next_cursor.clone());
            if !replies.is_empty() && cursor.is_none() {
                return replies;
            }
            assert!(replies.len() < 20, "enumeration does not end");
            let reply = enumerate(params(config, cursor, limit), &CancelToken::default()).unwrap();
            replies.push(reply);
        }
    }
    fn paths(replies: &[CrawlerEnumerateResult]) -> Vec<String> {
        replies
            .iter()
            .flat_map(|reply| &reply.candidates)
            .map(|candidate| Url::parse(&candidate.url).unwrap().path().to_owned())
            .collect()
    }
    fn fetch_one(dir: &Path, url: String, cancel: &CancelToken) -> Result<CrawlerFetchResult> {
        std::fs::create_dir_all(dir.join(DISCOVERY_TRANSFER).join("fetch-1"))?;
        fetch(
            dir,
            CrawlerFetchParams {
                transfer_id: "fetch-1".into(),
                pool: pool(Default::default()),
                candidate: CrawlCandidate {
                    url,
                    preview_url: None,
                    provider_data: Default::default(),
                },
                variant: FetchVariant::Original,
                budget: Default::default(),
            },
            cancel,
        )
    }

    #[test]
    fn discovery_follows_next_links_until_a_cycle() {
        let site = Site::new(|path| match path {
            "/g" => ok("<img src='/1.png'><link rel=next href='/g?page=2'>"),
            "/g?page=2" => {
                ok("<img src='/2.png'><a href='/g?page=1'>1</a><a href='/g?page=3'>3</a>")
            }
            "/g?page=3" => ok("<img src='/3.png'><a rel=next href='/g#again'>Next</a>"),
            _ => panic!("unexpected {path}"),
        });
        let config = config(&site.url("/g"));
        let replies = crawl(&config, 50);
        assert_eq!(paths(&replies), ["/1.png", "/2.png", "/3.png"]);
        assert_eq!((replies.len(), site.requests()), (3, 3));
        for reply in &replies {
            assert_eq!(reply.pages_total, None);
            assert_eq!(reply.usage.pages, 1);
            assert!(reply.usage.bytes > 0 && !reply.next_is_continuation);
        }
    }
    #[test]
    fn discovery_ends_when_a_next_page_redirects_to_a_visited_one() {
        let site = Site::new(|path| match path {
            "/g" => ok("<img src='/1.png'><a rel=next href='/g?page=2'>Next</a>"),
            "/g?page=2" => redirect("/g"),
            _ => panic!("unexpected {path}"),
        });
        let replies = crawl(&config(&site.url("/g")), 50);
        assert_eq!(paths(&replies), ["/1.png"]);
        assert_eq!(replies.len(), 2);
    }
    #[test]
    fn discovery_numbered_pages_are_counted_and_never_followed() {
        let site = Site::new(|path| {
            ok(format!(
                "<img src='{path}.png'><a rel=next href='/elsewhere'>Next</a>"
            ))
        });
        let mut config = config(&site.url("/*"));
        config.insert("page_end".into(), ControlValue::Number(3.));
        let replies = crawl(&config, 50);
        assert_eq!(paths(&replies), ["/1.png", "/2.png", "/3.png"]);
        assert!(replies.iter().all(|reply| reply.pages_total == Some(3)));
    }
    fn mp4_bytes(width: u32, height: u32) -> Option<Vec<u8>> {
        let dir = tempfile::tempdir().ok()?;
        let path = dir.path().join("clip.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                &format!("color=c=red:s={width}x{height}"),
                "-frames:v",
                "1",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&path)
            .status()
            .ok()?;
        if !status.success() {
            return None;
        }
        std::fs::read(&path).ok()
    }
    #[test]
    fn discovery_filters_known_media_before_spending_candidates() {
        let site = Site::new(|_| {
            ok("<img src='/one.jpg'><img src='/two.jpg'><video src='/clip.mp4'></video>")
        });
        let mut pool = config(&site.url("/mixed"));
        pool.insert("crawler".into(), ControlValue::Text("videos".into()));
        let replies = crawl(&pool, 1);
        assert_eq!(paths(&replies), ["/clip.mp4"]);
        assert_eq!(replies.len(), 1);
        pool.insert("crawler".into(), ControlValue::Text("images".into()));
        assert_eq!(paths(&crawl(&pool, 1)), ["/one.jpg", "/two.jpg"]);
    }
    #[test]
    fn discovery_finds_direct_video_files_and_respects_the_crawler_mode() {
        let Some(clip) = mp4_bytes(64, 64) else {
            return;
        };
        let served = clip.clone();
        let site = Site::new(move |path| match path {
            "/g" => ok("<video src='/clip.mp4'></video>"),
            "/clip.mp4" => ok(served.clone()),
            _ => panic!("unexpected {path}"),
        });
        let mut listed = config(&site.url("/g"));
        listed.insert("min_video_short_side".into(), ControlValue::Number(32.));
        let replies = crawl(&listed, 50);
        assert_eq!(paths(&replies), ["/clip.mp4"]);
        // A direct video URL is a candidate without downloading a page.
        assert_eq!(
            paths(&crawl(&config(&site.url("/clip.mp4")), 50)),
            ["/clip.mp4"]
        );

        let scratch = tempfile::tempdir().unwrap();
        let cancel = CancelToken::default();
        let get = |mode: &str| {
            std::fs::create_dir_all(scratch.path().join(DISCOVERY_TRANSFER).join("fetch-1"))
                .unwrap();
            let mut config = config(&site.url("/g"));
            config.insert("crawler".into(), ControlValue::Text(mode.into()));
            fetch(
                scratch.path(),
                CrawlerFetchParams {
                    pool: pool(config),
                    candidate: CrawlCandidate {
                        url: site.url("/clip.mp4"),
                        preview_url: None,
                        provider_data: Default::default(),
                    },
                    transfer_id: "fetch-1".into(),
                    variant: FetchVariant::Original,
                    budget: Default::default(),
                },
                &cancel,
            )
            .unwrap()
        };
        let CrawlerFetchResult::Fetched { .. } = get("videos") else {
            panic!("video crawler should transfer video for host verification")
        };
        let CrawlerFetchResult::Skipped { reason, .. } = get("images") else {
            panic!("image crawler must skip a video")
        };
        assert!(reason.contains("excluded by crawler"), "{reason}");
        assert_eq!(site.requests(), 3);
    }
    #[test]
    fn discovery_preview_downloads_nothing() {
        let site = Site::new(|_| panic!("a preview must not download"));
        for (path, total, urls) in [("/g", None, 1), ("/*", Some(4), 4)] {
            let mut config = config(&site.url(path));
            config.insert("page_end".into(), ControlValue::Number(4.));
            let mut params = params(&config, None, 500);
            params.preview_only = true;
            let reply = enumerate(params, &CancelToken::default()).unwrap();
            assert_eq!(reply.resolved_urls.len(), urls);
            assert_eq!(reply.pages_total, total);
            assert_eq!(reply.usage, CrawlUsage::default());
            assert!(reply.candidates.is_empty() && reply.next_cursor.is_none());
        }
        assert_eq!(site.requests(), 0);
    }
    #[test]
    fn discovery_continuations_cost_nothing() {
        let site = Site::new(|path| match path {
            "/g" => ok((0..150)
                .map(|i| format!("<img src='/{i}.png'>"))
                .chain(["<a rel=next href='/g/2'>Next</a>".into()])
                .collect::<String>()),
            "/g/2" => ok("<img src='/last.png'>"),
            _ => panic!("unexpected {path}"),
        });
        let config = config(&site.url("/g"));
        let mut cursor = None;
        let mut replies = vec![];
        for slice in 0..3 {
            let mut params = params(&config, cursor, 50);
            if slice > 0 {
                // A continuation needs no budget but its candidates.
                (params.budget.pages, params.budget.bytes) = (0, 0);
            }
            let reply = enumerate(params, &CancelToken::default()).unwrap();
            assert_eq!(site.requests(), 1);
            assert_eq!(reply.next_is_continuation, slice < 2);
            assert_eq!(reply.usage.candidates, 50);
            assert_eq!(reply.usage.pages, u32::from(slice == 0));
            assert_eq!(reply.usage.bytes > 0, slice == 0);
            cursor = reply.next_cursor.clone();
            replies.push(reply);
        }
        let reply = enumerate(params(&config, cursor, 50), &CancelToken::default()).unwrap();
        assert_eq!((site.requests(), reply.usage.pages), (2, 1));
        assert!(reply.next_cursor.is_none());
        replies.push(reply);
        let expected = (0..150)
            .map(|i| format!("/{i}.png"))
            .chain(["/last.png".into()]);
        assert!(paths(&replies).into_iter().eq(expected));
    }
    #[test]
    fn discovery_lost_page_is_read_again_on_a_paid_cursor() {
        let site = Site::new(|_| ok("<img src='/1.png'><img src='/2.png'><img src='/3.png'>"));
        let config = config(&site.url("/g"));
        let cancel = CancelToken::default();
        let first = enumerate(params(&config, None, 1), &cancel).unwrap();
        let mut cursor = Cursor::decode(first.next_cursor.as_deref()).unwrap();
        KEPT_PAGES.lock().unwrap().release(cursor.kept.unwrap());
        // A worker that restarted may hold another page under this token.
        let other = Url::parse("https://example.org/").unwrap();
        cursor.kept = Some(KEPT_PAGES.lock().unwrap().keep(other, Default::default()));

        let lost = params(&config, Some(cursor.encode().unwrap()), 5);
        let lost = enumerate(lost, &cancel).unwrap();
        assert_eq!(lost.usage, CrawlUsage::default());
        assert!(lost.candidates.is_empty() && !lost.next_is_continuation);
        assert_eq!(site.requests(), 1);
        let rest = enumerate(params(&config, lost.next_cursor, 5), &cancel).unwrap();
        assert_eq!((rest.usage.pages, site.requests()), (1, 2));
        assert!(rest.next_cursor.is_none());
        assert_eq!(paths(&[rest]), ["/2.png", "/3.png"]);
    }
    #[test]
    fn discovery_connections_are_reused_and_every_hop_checked() {
        let site = Site::new(|path| match path {
            "/moved.png" => redirect("/image.png"),
            "/private.png" => redirect("http://192.168.0.1/image.png"),
            "/loop.png" => redirect("/loop.png"),
            "/gone.png" => b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n".to_vec(),
            _ => ok(PNG),
        });
        let scratch = tempfile::tempdir().unwrap();
        let cancel = CancelToken::default();
        let get = |url: String| fetch_one(scratch.path(), url, &cancel).unwrap();
        for path in ["/a.png", "/b.png", "/moved.png", "/c.png"] {
            let CrawlerFetchResult::Fetched { usage, .. } = get(site.url(path)) else {
                panic!("expected {path}")
            };
            assert_eq!(usage.bytes, PNG.len() as u64);
        }
        for (path, expected) in [
            ("/private.png", "Non-public"),
            ("/loop.png", "Too many redirects"),
            ("/gone.png", "404"),
        ] {
            let CrawlerFetchResult::Skipped { reason, .. } = get(site.url(path)) else {
                panic!("expected {path} to be skipped")
            };
            assert!(reason.contains(expected), "{reason}");
        }
        let CrawlerFetchResult::Skipped { reason, .. } = get("http://10.0.0.1/a.png".into()) else {
            panic!("expected skip")
        };
        assert!(reason.contains("Non-public"), "{reason}");
        assert_eq!(site.requests(), 5 + 1 + 6 + 1);
        assert_eq!(site.connections.load(Ordering::SeqCst), 1);
    }
    #[test]
    fn discovery_cancel_ends_stalled_headers_and_bodies() {
        let site = Site::new(|path| {
            if path == "/headers.png" {
                std::thread::sleep(Duration::from_secs(30));
            }
            // The rest of the promised body never comes.
            b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nstart".to_vec()
        });
        let scratch = tempfile::tempdir().unwrap();
        for path in ["/headers.png", "/body.png"] {
            let cancel = CancelToken::default();
            let canceller = cancel.clone();
            let before = site.requests();
            let requests = site.requests.clone();
            let trigger = std::thread::spawn(move || {
                while requests.load(Ordering::SeqCst) == before {
                    std::thread::sleep(Duration::from_millis(5));
                }
                std::thread::sleep(Duration::from_millis(100));
                canceller.cancel();
                Instant::now()
            });
            let error = fetch_one(scratch.path(), site.url(path), &cancel).unwrap_err();
            let ended = Instant::now();
            let failure = error.downcast_ref::<spatial_sdk::RpcFailure>().unwrap();
            assert_eq!(
                failure.code,
                spatial_sdk::protocol::RpcError::CANCELLED,
                "{path}"
            );
            let cancelled = trigger.join().unwrap();
            assert!(ended.saturating_duration_since(cancelled) < Duration::from_secs(1));
        }
    }
    /// Both ends are watched: the caller returning says nothing about a read
    /// that goes on behind its back, which the server sees as an open socket.
    #[test]
    fn discovery_cancel_closes_every_connection_of_the_transfer() {
        for (path, reply) in [
            ("/headers.png", ""),
            (
                "/body.png",
                "HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nstart",
            ),
            (
                "/chunked.png",
                "HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nstart\r\n",
            ),
        ] {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let base = format!("http://{}", listener.local_addr().unwrap());
            let cancel = CancelToken::default();
            let canceller = cancel.clone();
            let server = std::thread::spawn(move || {
                // Answering neither until both are here makes them two
                // connections, in whichever order they arrive.
                let mut sockets = [(); 2].map(|()| {
                    let (mut socket, _) = listener.accept().unwrap();
                    (request_path(&mut socket).unwrap(), socket)
                });
                sockets.sort_by_key(|(requested, _)| requested == path);
                let [mut idle, mut stalled] = sockets.map(|(_, socket)| socket);
                idle.write_all(&ok(PNG)).unwrap();
                stalled.write_all(reply.as_bytes()).unwrap();
                std::thread::sleep(Duration::from_millis(200));
                for socket in [&idle, &stalled] {
                    // Still open, with nothing more to read.
                    socket.set_nonblocking(true).unwrap();
                    let error = socket.peek(&mut [0]).unwrap_err();
                    assert_eq!(error.kind(), std::io::ErrorKind::WouldBlock, "{path}");
                    socket.set_nonblocking(false).unwrap();
                }
                canceller.cancel();
                let cancelled = Instant::now();
                for mut socket in [stalled, idle] {
                    let timeout = Some(Duration::from_secs(8));
                    socket.set_read_timeout(timeout).unwrap();
                    // The end of the stream or a reset, but not a timeout.
                    let ended = match socket.read(&mut [0]) {
                        Ok(n) => n == 0,
                        Err(e) => e.kind() == std::io::ErrorKind::ConnectionReset,
                    };
                    assert!(ended, "{path}: still open");
                }
                cancelled.elapsed()
            });
            let get = |path: &str, cancel: &CancelToken| {
                let url = Url::parse(&format!("{base}{path}")).unwrap();
                let mut usage = CrawlUsage::default();
                download(url, CrawlBudget::default(), 1000, &mut usage, cancel)
            };
            std::thread::scope(|scope| {
                scope.spawn(|| get("/other.png", &CancelToken::default()).unwrap());
                scope.spawn(|| get(path, &cancel).unwrap_err());
            });
            let closed = server.join().unwrap();
            assert!(closed < Duration::from_secs(1), "{path}: {closed:?}");
        }
    }
    #[test]
    fn discovery_stalled_body_is_skipped_with_the_bytes_it_sent() {
        let site = Site::new(|_| b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nstart".to_vec());
        let scratch = tempfile::tempdir().unwrap();
        let mut usage = CrawlUsage::default();
        let budget = CrawlBudget {
            millis: 300,
            ..Default::default()
        };
        let url = Url::parse(&site.url("/a.png")).unwrap();
        let cancel = CancelToken::default();
        let error = download(url, budget, 1000, &mut usage, &cancel).unwrap_err();
        assert_eq!(error.to_string(), "Crawl timed out");
        assert_eq!(usage.bytes, 5);

        std::fs::create_dir_all(scratch.path().join(DISCOVERY_TRANSFER).join("fetch-1")).unwrap();
        let result = fetch(
            scratch.path(),
            CrawlerFetchParams {
                transfer_id: "fetch-1".into(),
                pool: pool(Default::default()),
                candidate: CrawlCandidate {
                    url: site.url("/a.png"),
                    preview_url: None,
                    provider_data: Default::default(),
                },
                variant: FetchVariant::Original,
                budget,
            },
            &cancel,
        );
        let CrawlerFetchResult::Skipped { usage, .. } = result.unwrap() else {
            panic!("expected skip")
        };
        assert_eq!(usage.bytes, 5);
    }
    #[test]
    fn discovery_validate_describes_the_pool() {
        let describe = |url: &str, fields: &[(&str, f64)]| {
            let mut config = config(url);
            for (key, value) in fields {
                config.insert((*key).into(), ControlValue::Number(*value));
            }
            validate(config)
        };
        let url = "https://gallery.example/search?q={query}&page=*";
        let v = describe(&format!("  {url} "), &[("page_end", 5.)]);
        assert!(v.valid && v.uses_query);
        assert_eq!(v.display_identity, url);
        assert_eq!(v.normalized["url"].as_text(), url);
        assert_eq!(
            v.summary,
            "pages 1–5 · image ≥ 1024 px · video ≥ 480 px · ≥ 1.5 MP"
        );

        let v = describe("https://gallery.example/new", &[("page_end", 5.)]);
        assert!(v.valid && !v.uses_query);
        assert_eq!(v.display_identity, "https://gallery.example/new");
        assert_eq!(
            v.summary,
            "follows \"next page\" links · image ≥ 1024 px · video ≥ 480 px · ≥ 1.5 MP"
        );

        let off = [
            ("min_short_side", 0.),
            ("min_video_short_side", 0.),
            ("min_megapixels", 0.),
        ];
        for (range, expected) in [
            (vec![], "page 1"),
            (vec![("page_start", 2.), ("page_end", 3.)], "pages 2–3"),
            // Only the pages a crawl will read are promised.
            (vec![("page_end", 100.)], "pages 1–30"),
            (
                vec![("page_end", 10.), ("page_step", 3.)],
                "pages 1–10, every 3",
            ),
            (vec![("page_end", 4.), ("page_step", 3.)], "pages 1 and 4"),
        ] {
            let fields: Vec<_> = range.into_iter().chain(off).collect();
            assert_eq!(describe("https://e.example/*", &fields).summary, expected);
        }
        let v = describe("https://10.0.0.1/{query}", &[]);
        assert!(!v.valid && v.error.is_some());
        assert_eq!(v.display_identity, "https://10.0.0.1/{query}");
        assert_eq!(v.summary, "");
    }
}
