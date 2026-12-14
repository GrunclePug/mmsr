//! Anonymous discovery has its own transport. Catalog cookies, scripts and
//! external downloaders never participate in a crawl.
use anyhow::{bail, ensure, Context, Result};
use reqwest::{blocking::Client, Url};
use spatial_api::*;
use spatial_sdk::{CancelToken, CrawlerHandler, PluginContext};
use std::{
    io::{Read, Write},
    net::{IpAddr, SocketAddr},
    path::Path,
    time::{Duration, Instant},
};

pub struct Crawler;
fn schema(id: &str, alias: &str) -> SourceSchema {
    let mut schema = crate::source_schema(id, alias);
    schema.description =
        "Image gallery. Use {query} for search terms and * for page numbers.".into();
    schema.uses_browser_cookies = false;
    schema
        .widgets
        .retain(|w| matches!(w.id(), "url" | "page_start" | "page_end" | "page_step"));
    schema.numeric_presets.clear();
    for (id, label, value, maximum, step) in [
        (
            "min_short_side",
            "Minimum short side (px)",
            1024.,
            16384.,
            128.,
        ),
        ("min_megapixels", "Minimum megapixels", 1.5, 50., 0.25),
    ] {
        schema.widgets.push(ControlWidget::Slider {
            id: id.into(),
            label: label.into(),
            value,
            minimum: 0.,
            maximum,
            step,
            detail: None,
            disabled: false,
            submits: false,
            editable: true,
            unit: None,
            submit_action: None,
            meter_style: None,
            persist: Default::default(),
        });
    }
    schema
}
fn public(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(v) => {
            let [a, b, c, _] = v.octets();
            !matches!(a, 0 | 10 | 127 | 224..=255)
                && !matches!(
                    (a, b),
                    (100, 64..=127) | (169, 254) | (172, 16..=31) | (192, 168) | (198, 18..=19)
                )
                && !matches!(
                    (a, b, c),
                    (192, 0, 0 | 2) | (192, 88, 99) | (198, 51, 100) | (203, 0, 113)
                )
        }
        IpAddr::V6(v) => {
            let [a, b, ..] = v.segments();
            (0x2000..=0x3fff).contains(&a)
                && !matches!(
                    (a, b),
                    (0x2001, 0..=0x1ff | 0xdb8) | (0x2002, _) | (0x3fff, 0..=0xfff)
                )
        }
    }
}
fn check_url(url: &Url) -> Result<()> {
    ensure!(
        matches!(url.scheme(), "http" | "https")
            && url.host().is_some()
            && url.username().is_empty()
            && url.password().is_none()
            && url.as_str().len() <= 8192,
        "Expected anonymous HTTP(S) URL"
    );
    if let Ok(ip) = url.host_str().unwrap().trim_matches(['[', ']']).parse() {
        ensure!(allowed(ip), "Non-public address")
    }
    Ok(())
}
fn allowed(ip: IpAddr) -> bool {
    #[cfg(test)]
    if ip == IpAddr::V4(std::net::Ipv4Addr::LOCALHOST) {
        return true;
    }
    public(ip)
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
fn expand(config: &ControlValues, query: &str) -> Result<Vec<String>> {
    let template = config.get("url").context("Missing URL")?.as_text();
    let template = template.trim();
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
    let template = template.replace("{query}", &encoded);
    let first = num(config, "page_start", 1.)?;
    let last = num(config, "page_end", first)?;
    let step = num(config, "page_step", 1.)?;
    ensure!(
        step >= 1. && first <= last && [step, first, last].iter().all(|v| v.fract() == 0.),
        "Invalid page range"
    );
    (first as u32..=last as u32)
        .step_by(step as usize)
        .take(if template.contains('*') { 30 } else { 1 })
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
pub fn validate(mut config: ControlValues) -> CrawlerValidateResult {
    let result = (|| -> Result<()> {
        for (key, default) in [("min_short_side", 1024.), ("min_megapixels", 1.5)] {
            let value = num(&config, key, default)?;
            config.insert(key.into(), ControlValue::Number(value));
        }
        expand(&config, "search")?;
        Ok(())
    })();
    let summary = config
        .get("url")
        .map(ControlValue::as_text)
        .unwrap_or_default();
    CrawlerValidateResult {
        valid: result.is_ok(),
        normalized: config,
        uses_query: summary.contains("{query}"),
        summary,
        error: result.err().map(|e| e.to_string()),
    }
}

fn read_body(
    mut reader: impl Read,
    limit: u64,
    cancel: &CancelToken,
    deadline: Instant,
    usage: &mut CrawlUsage,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut buf = [0; 16384];
    loop {
        cancel.check()?;
        ensure!(Instant::now() < deadline, "Crawl timed out");
        let max = (limit - out.len() as u64 + 1).min(buf.len() as u64) as usize;
        let n = reader.read(&mut buf[..max])?;
        usage.bytes = (out.len() as u64 + n as u64).min(limit);
        if n == 0 {
            return Ok(out);
        }
        ensure!((out.len() + n) as u64 <= limit, "Body exceeds crawl budget");
        out.extend_from_slice(&buf[..n]);
    }
}
fn download(
    mut url: Url,
    budget: CrawlBudget,
    cap: u64,
    usage: &mut CrawlUsage,
    cancel: &CancelToken,
) -> Result<(Url, Vec<u8>)> {
    let deadline = Instant::now() + Duration::from_millis(budget.millis.min(120_000));
    let limit = cap.min(budget.bytes);
    for hop in 0..=5 {
        cancel.check()?;
        check_url(&url)?;
        let addresses: Vec<SocketAddr> = url.socket_addrs(|| None)?;
        ensure!(
            !addresses.is_empty() && addresses.iter().all(|a| allowed(a.ip())),
            "Non-public network destination"
        );
        let timeout = deadline.saturating_duration_since(Instant::now());
        ensure!(!timeout.is_zero(), "Crawl timed out");
        // A single-use client pins the validated answers to this hop. The URL
        // retains its DNS name for Host and certificate verification.
        let client = Client::builder()
            .user_agent(url_catalog::USER_AGENT)
            .no_proxy()
            .redirect(reqwest::redirect::Policy::none())
            .timeout(timeout.min(Duration::from_secs(20)))
            .resolve_to_addrs(url.host_str().unwrap(), &addresses)
            .build()?;
        let response = client.get(url.clone()).send()?;
        if response.status().is_redirection() {
            ensure!(hop < 5, "Too many redirects");
            let location = response
                .headers()
                .get(reqwest::header::LOCATION)
                .context("Missing redirect target")?
                .to_str()?;
            url = url.join(location)?;
            continue;
        }
        ensure!(response.status().is_success(), "HTTP {}", response.status());
        ensure!(
            response.content_length().is_none_or(|n| n <= limit),
            "Body exceeds crawl budget"
        );
        return Ok((url, read_body(response, limit, cancel, deadline, usage)?));
    }
    bail!("Too many redirects")
}
pub fn enumerate(
    p: CrawlerEnumerateParams,
    cancel: &CancelToken,
) -> Result<CrawlerEnumerateResult> {
    let urls = expand(&p.pool.config, &p.query)?;
    let mut result = CrawlerEnumerateResult {
        resolved_urls: urls,
        candidates: vec![],
        next_cursor: None,
        usage: Default::default(),
    };
    if p.preview_only {
        return Ok(result);
    }
    ensure!(p.budget.pages > 0, "Page budget exhausted");
    let cursor = p.cursor.as_deref().unwrap_or("0");
    let (page, offset) = cursor.split_once(':').unwrap_or((cursor, "0"));
    let index = page.parse::<usize>()?;
    let offset = offset.parse::<usize>()?;
    let url = Url::parse(
        result
            .resolved_urls
            .get(index)
            .context("Invalid page cursor")?,
    )?;
    let limit = p.limit.min(p.budget.candidates).min(500) as usize;
    let originals = if matches!(
        url.path()
            .rsplit('.')
            .next()
            .unwrap_or_default()
            .to_ascii_lowercase()
            .as_str(),
        "jpg" | "jpeg" | "png" | "webp"
    ) {
        vec![url]
    } else {
        let (base, bytes) = download(url, p.budget, MAX_PAGE_BYTES, &mut result.usage, cancel)?;
        if imagesize::blob_size(&bytes).is_ok() {
            vec![base]
        } else {
            url_catalog::gallery_originals_page(
                &String::from_utf8_lossy(&bytes),
                &base,
                offset,
                limit + 1,
            )
        }
    };
    result.next_cursor = if originals.len() > limit && limit > 0 {
        Some(format!("{index}:{}", offset + limit))
    } else {
        (index + 1 < result.resolved_urls.len()).then(|| (index + 1).to_string())
    };
    result.candidates = originals
        .into_iter()
        .take(limit)
        .filter(|u| check_url(u).is_ok())
        .map(|u| CrawlCandidate {
            url: u.to_string(),
            preview_url: None,
            provider_data: Default::default(),
        })
        .collect();
    result.usage.pages = 1;
    result.usage.candidates = result.candidates.len() as u32;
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
    if !(bytes.starts_with(b"\xff\xd8\xff")
        || bytes.starts_with(b"\x89PNG\r\n\x1a\n")
        || bytes.starts_with(b"RIFF") && bytes.get(8..12) == Some(b"WEBP"))
    {
        return Ok(CrawlerFetchResult::Skipped {
            reason: "Unsupported image format".into(),
            usage,
        });
    }
    if original {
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
    use super::*;
    fn config(url: &str) -> ControlValues {
        ControlValues::from([("url".into(), ControlValue::Text(url.into()))])
    }
    #[test]
    fn discovery_schema_defaults_paging_and_escaping() {
        let form = schema("test", "test");
        assert!(form.widgets.len() <= 12);
        assert!(!form.uses_browser_cookies);
        let mut input = config("https://example.org/*?q={query}");
        input.insert("page_end".into(), ControlValue::Number(5.));
        input.insert("page_step".into(), ControlValue::Number(2.));
        let v = validate(input);
        assert!(v.valid && v.uses_query);
        assert_eq!(v.normalized["min_short_side"].as_number(), Some(1024.));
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
            assert!(read_body(
                std::io::repeat(0).take(max + 1),
                max,
                &CancelToken::default(),
                Instant::now() + Duration::from_secs(10),
                &mut CrawlUsage::default()
            )
            .is_err());
        }
    }
}
