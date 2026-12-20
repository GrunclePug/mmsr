//! Reading a page's HTML: one request, or a headless browser scrolled until
//! the page stops growing, for pages that load more content as they scroll.

use std::ffi::OsStr;
use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use encoding_rs::{Encoding, UTF_8};
use headless_chrome::protocol::cdp::Network::CookieParam;
use headless_chrome::{Browser, LaunchOptions};
use reqwest::blocking::Client;
use reqwest::header::{ACCEPT, CONTENT_TYPE};
use reqwest::Url;
use spatial_api::MAX_PAGE_BYTES;

use crate::cookies::BrowserCookies;

/// Page requests present as a desktop browser; many sites serve bots an
/// empty shell or nothing at all.
pub const USER_AGENT: &str =
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64; rv:133.0) Gecko/20100101 Firefox/133.0";
const REQUEST_TIMEOUT: Duration = Duration::from_secs(30);
/// How long a scroll waits for the content it triggers to arrive.
const SCROLL_SETTLE: Duration = Duration::from_millis(1500);
/// Scrolls in a row that must leave the page height unchanged before the
/// page counts as fully loaded, since a slow response can miss one wait.
const STILL_SCROLLS_TO_STOP: u32 = 2;
/// Bounds an endless feed.
const MAX_SCROLLS: u32 = 60;
/// A headless browser drops its connection after this long without events;
/// scrolling a long page stays well inside it.
const BROWSER_IDLE_TIMEOUT: Duration = Duration::from_secs(300);

/// What a URL answered with.
pub(crate) enum PageSource {
    /// A web page, with the address it ended up at after redirects.
    Html { html: String, final_url: Url },
    /// The URL is a media file itself rather than a page.
    Media { is_video: bool },
}

pub(crate) fn http_client(cookies: Option<&BrowserCookies>) -> Result<Client, String> {
    let mut builder = Client::builder()
        .user_agent(USER_AGENT)
        .timeout(REQUEST_TIMEOUT);
    if let Some(cookies) = cookies {
        builder = builder.cookie_provider(Arc::new(cookies.jar()));
    }
    builder
        .build()
        .map_err(|error| format!("Could not set up web requests: {error}"))
}

/// Fetches `url` with one request.
pub(crate) fn fetch_html(client: &Client, url: &Url) -> Result<PageSource, String> {
    let response = client
        .get(url.clone())
        // Keep one deadline across all reads of the streamed body.
        .timeout(REQUEST_TIMEOUT)
        .header(ACCEPT, "text/html,application/xhtml+xml;q=0.9,*/*;q=0.8")
        .send()
        .and_then(|response| response.error_for_status())
        .map_err(|error| error.to_string())?;
    let content_type = response
        .headers()
        .get(CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .unwrap_or_default()
        .to_ascii_lowercase();
    if content_type.starts_with("video/")
        || content_type.contains("mpegurl")
        || content_type.contains("dash+xml")
    {
        return Ok(PageSource::Media { is_video: true });
    }
    if content_type.starts_with("image/") {
        return Ok(PageSource::Media { is_video: false });
    }
    let final_url = response.url().clone();
    // reqwest decompresses as we read. Content-Length can describe a much
    // smaller compressed body, or be absent altogether.
    let mut bytes = Vec::new();
    response
        .take(MAX_PAGE_BYTES + 1)
        .read_to_end(&mut bytes)
        .map_err(|error| error.to_string())?;
    if bytes.len() as u64 > MAX_PAGE_BYTES {
        return Err(format!(
            "HTML page exceeds the {} MiB limit after decompression",
            MAX_PAGE_BYTES >> 20
        ));
    }

    // Match Response::text's charset, BOM and replacement-character handling.
    let encoding = content_type
        .parse::<mime::Mime>()
        .ok()
        .and_then(|mime| Encoding::for_label(mime.get_param(mime::CHARSET)?.as_str().as_bytes()))
        .unwrap_or(UTF_8);
    let (html, _, _) = encoding.decode(&bytes);
    Ok(PageSource::Html {
        html: html.into_owned(),
        final_url,
    })
}

/// A headless Chrome or Edge, started on first use and shared by every page
/// of a fetch.
#[derive(Default)]
pub(crate) struct ScrollingBrowser {
    browser: Option<Browser>,
}

impl ScrollingBrowser {
    fn browser(&mut self) -> Result<&Browser, String> {
        if self.browser.is_none() {
            let options = LaunchOptions::default_builder()
                .headless(true)
                // headless_chrome defaults to accepting any certificate; the
                // browser carries the user's sign-in cookies, so a forged one
                // must fail the page instead.
                .ignore_certificate_errors(false)
                .path(Some(browser_executable()?))
                .window_size(Some((1600, 2000)))
                .idle_browser_timeout(BROWSER_IDLE_TIMEOUT)
                .args(vec![OsStr::new("--mute-audio")])
                .build()
                .map_err(|error| format!("Could not configure the headless browser: {error}"))?;
            let browser = Browser::new(options)
                .map_err(|error| format!("Could not start the headless browser: {error}"))?;
            self.browser = Some(browser);
        }
        Ok(self.browser.as_ref().expect("browser started above"))
    }

    /// Opens `url`, scrolls to the bottom until the page stops growing, and
    /// returns everything it then shows.
    pub fn fetch_scrolled(
        &mut self,
        url: &Url,
        cookies: Option<&BrowserCookies>,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<PageSource, String> {
        let tab = self
            .browser()?
            .new_tab()
            .map_err(|error| format!("Could not open a browser tab: {error}"))?;
        let result = (|| {
            tab.set_user_agent(USER_AGENT, None, None)
                .map_err(|error| error.to_string())?;
            if let (Some(cookies), Some(host)) = (cookies, url.host_str()) {
                let params = cookie_params(cookies, host);
                if !params.is_empty() {
                    tab.call_method(headless_chrome::protocol::cdp::Network::SetCookies {
                        cookies: params,
                    })
                    .map_err(|error| format!("Could not hand cookies to the browser: {error}"))?;
                }
            }
            tab.navigate_to(url.as_str())
                .and_then(|tab| tab.wait_until_navigated())
                .map_err(|error| error.to_string())?;
            let mut last_height = page_height(&tab)?;
            let mut still_scrolls = 0;
            for _ in 0..MAX_SCROLLS {
                if cancelled() {
                    break;
                }
                tab.evaluate("window.scrollTo(0, document.body.scrollHeight)", false)
                    .map_err(|error| error.to_string())?;
                thread::sleep(SCROLL_SETTLE);
                let height = page_height(&tab)?;
                if height <= last_height {
                    still_scrolls += 1;
                    if still_scrolls >= STILL_SCROLLS_TO_STOP {
                        break;
                    }
                } else {
                    still_scrolls = 0;
                    last_height = height;
                }
            }
            let html = tab.get_content().map_err(|error| error.to_string())?;
            let final_url = Url::parse(&tab.get_url()).unwrap_or_else(|_| url.clone());
            Ok(PageSource::Html { html, final_url })
        })();
        let _ = tab.close(false);
        result
    }
}

fn page_height(tab: &headless_chrome::Tab) -> Result<f64, String> {
    let height = tab
        .evaluate("document.body ? document.body.scrollHeight : 0", false)
        .map_err(|error| error.to_string())?;
    Ok(height
        .value
        .and_then(|value| value.as_f64())
        .unwrap_or_default())
}

/// The cookies for `host`, as the browser protocol takes them.
fn cookie_params(cookies: &BrowserCookies, host: &str) -> Vec<CookieParam> {
    cookies
        .for_host(host)
        .filter_map(|cookie| {
            let scheme = if cookie.secure { "https" } else { "http" };
            let mut param = serde_json::json!({
                "name": cookie.name,
                "value": cookie.value,
                "url": format!("{scheme}://{}{}", cookie.domain.trim_start_matches('.'), cookie.path),
                "path": cookie.path,
                "secure": cookie.secure,
                "httpOnly": cookie.http_only,
            });
            // The URL alone makes a cookie host-only; a domain cookie also
            // names its domain, so subdomains receive it.
            if cookie.include_subdomains {
                param["domain"] = cookie.domain.clone().into();
            }
            if cookie.expires > 0 {
                param["expires"] = cookie.expires.into();
            }
            serde_json::from_value(param).ok()
        })
        .collect()
}

/// Chrome, or Edge, which every Windows install has.
fn browser_executable() -> Result<PathBuf, String> {
    if let Ok(path) = headless_chrome::browser::default_executable() {
        return Ok(path);
    }
    let edge_paths = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    ];
    edge_paths
        .into_iter()
        .map(PathBuf::from)
        .find(|path| path.exists())
        .ok_or_else(|| {
            "Scrolling pages needs Chrome or Edge installed (or the CHROME variable naming one)."
                .to_owned()
        })
}

#[cfg(test)]
mod tests {
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;

    use flate2::{write::GzEncoder, Compression};

    use super::*;

    fn fetch_page(headers: &str, body: &[u8]) -> Result<PageSource, String> {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = Url::parse(&format!("http://{}/", listener.local_addr().unwrap())).unwrap();
        let client = Client::builder()
            .no_proxy()
            .timeout(REQUEST_TIMEOUT)
            .build()
            .unwrap();
        thread::scope(|scope| {
            scope.spawn(|| {
                let (mut stream, _) = listener.accept().unwrap();
                for line in BufReader::new(&stream).lines() {
                    if line.unwrap().is_empty() {
                        break;
                    }
                }
                write!(
                    stream,
                    "HTTP/1.1 200 OK\r\n{headers}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                ).unwrap();
                stream.write_all(body).unwrap();
            });
            fetch_html(&client, &url)
        })
    }

    #[test]
    fn rejects_gzip_page_one_byte_over_the_decompressed_limit() {
        let mut gzip = GzEncoder::new(Vec::new(), Compression::fast());
        gzip.write_all(&vec![b'x'; MAX_PAGE_BYTES as usize + 1])
            .unwrap();
        let body = gzip.finish().unwrap();
        assert!((body.len() as u64) < MAX_PAGE_BYTES);
        let result = fetch_page("Content-Type: text/html\r\nContent-Encoding: gzip", &body);
        let Err(error) = result else {
            panic!("accepted an oversized compressed page");
        };
        assert!(error.contains("4 MiB"), "{error}");
    }

    #[test]
    fn a_byte_order_mark_overrides_the_declared_charset() {
        let page = fetch_page(
            "Content-Type: text/html; charset=windows-1252",
            b"\xef\xbb\xbfhello",
        )
        .unwrap();
        let PageSource::Html { html, .. } = page else {
            panic!("expected HTML");
        };
        assert_eq!(html, "hello");
    }

    #[test]
    fn accepts_exact_limit_and_decodes_the_declared_charset() {
        let mut body = vec![b'a'; MAX_PAGE_BYTES as usize];
        body[0] = 0x80;
        let page = fetch_page("Content-Type: text/html; charset=\"windows-1252\"", &body).unwrap();
        let PageSource::Html { html, .. } = page else {
            panic!("expected HTML");
        };
        assert!(html.starts_with('€'));
        assert_eq!(html.chars().count() as u64, MAX_PAGE_BYTES);
    }
}
