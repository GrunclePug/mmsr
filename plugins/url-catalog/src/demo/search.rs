//! Anonymous DuckDuckGo Images searches. If the site requests human
//! verification, let the user complete it in a fresh, temporary browser
//! profile and read only the results of the requested image searches.

use std::sync::{mpsc, Arc, LazyLock};
use std::time::{Duration, Instant};

use anyhow::{bail, ensure, Context, Result};
use headless_chrome::{Browser, Tab};
use regex::Regex;
use reqwest::Url;
use serde_json::Value;
use spatial_sdk::CancelToken;

use super::{download, Candidate};

const HOME: &str = "https://duckduckgo.com/";
const RESULTS: &str = "https://duckduckgo.com/i.js";
const SEARCH_BYTES: u64 = 4 << 20;
const PHOTOS: &str = ",,,type:photo,,";

fn query(animal: &str) -> String {
    format!("{animal} wildlife photography")
}

pub(super) fn page_url(animal: &str) -> Url {
    Url::parse_with_params(
        HOME,
        &[
            ("q", query(animal).as_str()),
            ("ia", "images"),
            ("iax", "images"),
            ("kp", "1"),
            ("iaf", "type:photo"),
        ],
    )
    .expect("fixed DuckDuckGo search endpoint")
}

#[derive(Default)]
pub(super) struct Search {
    window: Option<(Browser, Arc<Tab>)>,
}

impl Search {
    pub(super) fn images(
        &mut self,
        animal: &str,
        cancel: &CancelToken,
        mut progress: impl FnMut(&str) -> Result<()>,
    ) -> Result<Vec<Candidate>> {
        let query = query(animal);
        if self.window.is_none() {
            let page = Url::parse_with_params(HOME, &[("q", &query)])?;
            let html = download(page, SEARCH_BYTES, cancel)?;
            let url = results_url(&query, &html)?;
            let body = download(url, SEARCH_BYTES, cancel)?;
            if let Some(images) = parse_results(&body)? {
                return Ok(images);
            }
            cancel.check()?;
            progress(
                "DuckDuckGo needs verification. Complete it in the temporary browser window.",
            )?;
            let browser = url_catalog::open_browser(false)
                .map_err(anyhow::Error::msg)
                .context("DuckDuckGo needs verification in Chrome or Edge")?;
            let tab = browser.new_tab()?;
            self.window = Some((browser, tab));
        }
        let (browser, tab) = self.window.as_ref().unwrap();
        browser_images(browser, tab, animal, cancel, progress)
    }
}

fn results_url(query: &str, page: &[u8]) -> Result<Url> {
    static QUERY_ID: LazyLock<Regex> =
        LazyLock::new(|| Regex::new(r#"\bvqd["']?\s*[:=]\s*["']([^"']{1,256})["']"#).unwrap());
    let text = String::from_utf8_lossy(page);
    let captures = QUERY_ID
        .captures(&text)
        .context("DuckDuckGo did not return an image search ID")?;
    Ok(Url::parse_with_params(
        RESULTS,
        &[
            ("q", query),
            ("vqd", &captures[1]),
            ("o", "json"),
            ("l", "us-en"),
            ("p", "1"),
            ("f", PHOTOS),
        ],
    )?)
}

fn image_url(value: &Value) -> Option<Url> {
    let url = Url::parse(value.as_str()?).ok()?;
    crate::crawler::transport::check_url(&url).ok()?;
    Some(url)
}

/// None asks for human verification. An empty results list is a valid search.
fn parse_results(body: &[u8]) -> Result<Option<Vec<Candidate>>> {
    ensure!(
        body.len() as u64 <= SEARCH_BYTES,
        "Image search reply too large"
    );
    let reply: Value =
        serde_json::from_slice(body).context("Invalid DuckDuckGo image search reply")?;
    if reply.get("challenge").is_some() {
        return Ok(None);
    }
    let results = reply["results"]
        .as_array()
        .context("Missing DuckDuckGo image results")?;
    Ok(Some(
        results
            .iter()
            .filter_map(|row| {
                let original = image_url(&row["image"])?;
                // Prefer the search provider's small image to avoid transferring a
                // full-resolution original to make a small demo tile.
                let download = image_url(&row["thumbnail"]).unwrap_or_else(|| original.clone());
                Some(Candidate { original, download })
            })
            .take(super::PER_ANIMAL)
            .collect(),
    ))
}

fn matching_search(url: &str, query: &str) -> bool {
    Url::parse(url).is_ok_and(|url| {
        url.scheme() == "https"
            && url.host_str() == Some("duckduckgo.com")
            && url.path() == "/i.js"
            && url.query_pairs().any(|(k, v)| k == "q" && v == query)
    })
}

fn browser_images(
    browser: &Browser,
    tab: &Tab,
    animal: &str,
    cancel: &CancelToken,
    progress: impl FnMut(&str) -> Result<()>,
) -> Result<Vec<Candidate>> {
    let page = page_url(animal);
    let (tx, rx) = mpsc::channel();
    let expected = query(animal);
    tab.register_response_handling(
        "animal-demo",
        Box::new(move |response, body| {
            if matching_search(&response.response.url, &expected) {
                let _ = tx.send(body().and_then(|data| parse_results(data.body.as_bytes())));
            }
        }),
    )?;
    tab.navigate_to(page.as_str())?;
    wait_for_results(rx, cancel, progress, || {
        browser
            .get_tabs()
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .iter()
            .any(|t| t.get_target_id() == tab.get_target_id())
    })
}

fn wait_for_results(
    rx: mpsc::Receiver<Result<Option<Vec<Candidate>>>>,
    cancel: &CancelToken,
    mut progress: impl FnMut(&str) -> Result<()>,
    window_open: impl Fn() -> bool,
) -> Result<Vec<Candidate>> {
    let mut deadline = Instant::now() + Duration::from_secs(30);
    let mut verifying = false;
    loop {
        cancel.check()?;
        ensure!(
            Instant::now() < deadline,
            "DuckDuckGo image search timed out"
        );
        ensure!(window_open(), "Verification window closed");
        match rx.recv_timeout(Duration::from_millis(100)) {
            Ok(answer) => match answer? {
                Some(images) => return Ok(images),
                None if !verifying => {
                    progress(
                        "Complete DuckDuckGo verification in the browser to continue loading.",
                    )?;
                    verifying = true;
                    deadline = Instant::now() + Duration::from_secs(180);
                }
                None => (),
            },
            Err(mpsc::RecvTimeoutError::Timeout) => (),
            Err(mpsc::RecvTimeoutError::Disconnected) => bail!("DuckDuckGo verification stopped"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verification_waits_for_results_and_honors_close_and_cancel() {
        let cancel = CancelToken::default();
        let (tx, rx) = mpsc::channel();
        tx.send(Ok(None)).unwrap();
        tx.send(Ok(None)).unwrap();
        tx.send(parse_results(
            br#"{"results":[{"image":"https://example.com/new.jpg"}]}"#,
        ))
        .unwrap();
        let mut prompts = 0;
        let results = wait_for_results(
            rx,
            &cancel,
            |_| {
                prompts += 1;
                Ok(())
            },
            || true,
        )
        .unwrap();
        assert_eq!(prompts, 1);
        assert_eq!(results.len(), 1);

        let (_tx, rx) = mpsc::channel();
        let error = wait_for_results(rx, &cancel, |_| unreachable!(), || false).unwrap_err();
        assert!(error.to_string().contains("closed"));
        let (tx, rx) = mpsc::channel();
        tx.send(Ok(None)).unwrap();
        assert!(wait_for_results(
            rx,
            &cancel,
            |_| {
                cancel.cancel();
                Ok(())
            },
            || true
        )
        .is_err());
    }

    #[test]
    fn search_uses_the_same_encoded_query_and_photo_filter() {
        let animal = "Red fox";
        let q = query(animal);
        let page = page_url(animal);
        assert_eq!(page.host_str(), Some("duckduckgo.com"));
        assert!(page.query_pairs().any(|(k, v)| k == "q" && v == q));
        assert!(page.query_pairs().any(|(k, v)| k == "ia" && v == "images"));
        for html in [
            br#"window.vqd='sample-id';"#.as_slice(),
            br#"{"vqd":"sample-id"}"#,
        ] {
            let url = results_url(&q, html).unwrap();
            assert!(matching_search(url.as_str(), &q));
            assert!(!matching_search(url.as_str(), "another search"));
            assert!(!matching_search(
                &url.as_str().replace("duckduckgo.com", "example.org"),
                &q
            ));
            assert!(url
                .query_pairs()
                .any(|(k, v)| k == "vqd" && v == "sample-id"));
            assert!(url
                .query_pairs()
                .any(|(k, v)| k == "f" && v.contains("type:photo")));
        }
        assert!(results_url(&q, b"No image search ID").is_err());
    }

    #[test]
    fn results_distinguish_verification_errors_and_valid_public_images() {
        assert!(parse_results(br#"{"challenge":{}}"#).unwrap().is_none());
        assert!(parse_results(br#"{"results":[]}"#)
            .unwrap()
            .unwrap()
            .is_empty());
        assert!(parse_results(b"<html>not results</html>").is_err());
        let mut rows = vec![
            serde_json::json!({"image": "file:///private.jpg"}),
            serde_json::json!({"image": "http://192.168.1.2/local"}),
            serde_json::json!({"image": "https://example.com/photo.jpg", "thumbnail": "https://example.org/small.jpg"}),
            serde_json::json!({"image": "https://example.com/second.png", "thumbnail": "data:application/json,none"}),
        ];
        rows.extend(
            (0..50).map(|n| serde_json::json!({"image": format!("https://example.com/{n}")})),
        );
        let reply = serde_json::json!({"results":rows}).to_string();
        let images = parse_results(reply.as_bytes()).unwrap().unwrap();
        assert_eq!(images.len(), 35);
        assert_eq!(images[0].original.as_str(), "https://example.com/photo.jpg");
        assert_eq!(images[0].download.as_str(), "https://example.org/small.jpg");
        assert_eq!(images[1].download, images[1].original);
    }
}
