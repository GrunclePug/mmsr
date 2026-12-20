//! A browser's cookies, so pages and videos load as they do when signed in.
//!
//! yt-dlp already knows how to read every major browser's cookie store, so
//! this asks it to write them out once per fetch in the Netscape cookie file
//! format, which yt-dlp then reads back on every later call and which this
//! module parses for page requests and the headless browser. Chromium-based
//! browsers on Windows encrypt their cookies in a way yt-dlp cannot always
//! read, which is why a Firefox-based browser is the default.
//!
//! Besides yt-dlp's own browser names this takes `zen`: the Zen browser is a
//! Firefox fork that keeps Firefox's cookie store, but yt-dlp does not know
//! where, so it is handed Zen's profile folder as a Firefox profile.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use reqwest::cookie::Jar;
use reqwest::Url;
use tempfile::TempDir;

/// One cookie of a Netscape cookie file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Cookie {
    /// As the file writes it, possibly with a leading dot.
    pub domain: String,
    /// The cookie also goes to the domain's subdomains. False for a cookie
    /// set without a `Domain` attribute, which only its own host receives.
    pub include_subdomains: bool,
    pub path: String,
    pub secure: bool,
    pub http_only: bool,
    /// Seconds since the epoch; 0 for a session cookie.
    pub expires: i64,
    pub name: String,
    pub value: String,
}

impl Cookie {
    fn host(&self) -> &str {
        self.domain.trim_start_matches('.')
    }

    /// Whether a request to `host` carries this cookie.
    pub fn applies_to(&self, host: &str) -> bool {
        let own = self.host();
        host == own || (self.include_subdomains && host.ends_with(&format!(".{own}")))
    }
}

/// Cookies exported from a browser, held in a file inside a private
/// temporary directory (only the current user may open it) that is deleted
/// when this is dropped: it holds live sign-in sessions.
pub(crate) struct BrowserCookies {
    pub(crate) directory: TempDir,
    pub(crate) cookies: Vec<Cookie>,
}

const COOKIE_FILE_NAME: &str = "cookies.txt";

impl BrowserCookies {
    /// Exports `browser`'s cookies through yt-dlp.
    pub fn export(yt_dlp: &Path, browser: &str) -> Result<Self, String> {
        let directory = tempfile::Builder::new()
            .prefix("url_catalog_cookies_")
            .tempdir()
            .map_err(|error| {
                format!("Could not make a private folder for {browser} cookies: {error}")
            })?;
        let file = directory.path().join(COOKIE_FILE_NAME);
        let source = yt_dlp_browser_argument(browser)?;
        // yt-dlp saves its cookie jar when it exits, even after failing on
        // the URL, so a URL it cannot fetch exports without any network use.
        let output = Command::new(yt_dlp)
            .args(["--ignore-config", "--quiet", "--no-warnings"])
            .arg("--cookies-from-browser")
            .arg(&source)
            .arg("--cookies")
            .arg(&file)
            .args(["--skip-download", "about:blank"])
            .stdin(Stdio::null())
            .output()
            .map_err(|error| format!("Could not run yt-dlp to read {browser} cookies: {error}"))?;
        let contents = fs::read_to_string(&file).map_err(|_| {
            let stderr = String::from_utf8_lossy(&output.stderr);
            let reason = stderr
                .lines()
                .rev()
                .find(|line| !line.contains("about"))
                .unwrap_or("no cookie file was written");
            format!("Could not read {browser} cookies: {reason}")
        })?;
        Ok(BrowserCookies {
            directory,
            cookies: parse_cookie_file(&contents),
        })
    }

    /// The cookie file, for yt-dlp's `--cookies`.
    pub fn file(&self) -> PathBuf {
        self.directory.path().join(COOKIE_FILE_NAME)
    }

    pub fn len(&self) -> usize {
        self.cookies.len()
    }

    /// A jar for page requests. It sends a cookie only where the browser
    /// would by domain: a host-only cookie to its own host, a domain cookie
    /// also to the domain's subdomains.
    pub fn jar(&self) -> Jar {
        let jar = Jar::default();
        for cookie in &self.cookies {
            let scheme = if cookie.secure { "https" } else { "http" };
            let Ok(url) = Url::parse(&format!("{scheme}://{}{}", cookie.host(), cookie.path))
            else {
                continue;
            };
            // No `Domain` attribute is what makes a cookie host-only.
            let mut header = format!("{}={}; Path={}", cookie.name, cookie.value, cookie.path);
            if cookie.include_subdomains {
                header.push_str(&format!("; Domain={}", cookie.host()));
            }
            if cookie.secure {
                header.push_str("; Secure");
            }
            jar.add_cookie_str(&header, &url);
        }
        jar
    }

    /// The cookies a request to `host` carries.
    pub fn for_host<'a>(&'a self, host: &'a str) -> impl Iterator<Item = &'a Cookie> + 'a {
        self.cookies
            .iter()
            .filter(move |cookie| cookie.applies_to(host))
    }

    /// The `Cookie` header value a browser would send to `url`: its host's
    /// cookies whose path the URL is under, the secure ones over HTTPS
    /// only. `None` when it would send none.
    pub fn header_for(&self, url: &Url) -> Option<String> {
        let host = url.host_str()?;
        let https = url.scheme() == "https";
        let pairs: Vec<String> = self
            .for_host(host)
            .filter(|cookie| url.path().starts_with(&cookie.path) && (https || !cookie.secure))
            .map(|cookie| format!("{}={}", cookie.name, cookie.value))
            .collect();
        (!pairs.is_empty()).then(|| pairs.join("; "))
    }
}

/// The value yt-dlp's `--cookies-from-browser` takes for `browser`.
fn yt_dlp_browser_argument(browser: &str) -> Result<String, String> {
    if browser != ZEN_BROWSER {
        return Ok(browser.to_owned());
    }
    let profile = zen_default_profile()?;
    Ok(format!("firefox:{}", profile.display()))
}

/// The name that selects the Zen browser.
const ZEN_BROWSER: &str = "zen";

/// Where Zen keeps its profiles: beside Firefox's on each platform.
fn zen_directory() -> Option<PathBuf> {
    if cfg!(target_os = "linux") {
        dirs::home_dir().map(|home| home.join(".zen"))
    } else {
        // `%APPDATA%` on Windows, `~/Library/Application Support` on macOS.
        dirs::config_dir().map(|config| config.join("zen"))
    }
}

/// The Zen profile in use: the one Zen's install opens, else the one marked
/// default.
fn zen_default_profile() -> Result<PathBuf, String> {
    let directory = zen_directory().ok_or("Found no folder Zen could keep its profiles in.")?;
    let profiles = fs::read_to_string(directory.join("profiles.ini")).map_err(|_| {
        format!(
            "Zen does not look installed: no {}",
            directory.join("profiles.ini").display()
        )
    })?;
    let path =
        default_profile_path(&profiles).ok_or("Zen's profiles.ini names no default profile.")?;
    let profile = directory.join(path);
    if profile.join("cookies.sqlite").is_file() {
        Ok(profile)
    } else {
        Err(format!(
            "Zen's default profile has no cookies: {}",
            profile.display()
        ))
    }
}

/// The default profile's path in a Firefox-style `profiles.ini`.
///
/// An `[Install...]` section names the profile that install opens; Zen and
/// Firefox prefer it over a `[Profile...]` section marked `Default=1`, which
/// can be an older profile. A relative path is relative to the file's
/// folder; joining an absolute one to that folder leaves it as it is.
fn default_profile_path(contents: &str) -> Option<String> {
    // Each section's name and its `key=value` lines.
    let mut sections: Vec<(&str, Vec<(&str, &str)>)> = Vec::new();
    for line in contents.lines().map(str::trim) {
        if let Some(name) = line
            .strip_prefix('[')
            .and_then(|line| line.strip_suffix(']'))
        {
            sections.push((name, Vec::new()));
        } else if let (Some((_, entries)), Some(entry)) =
            (sections.last_mut(), line.split_once('='))
        {
            entries.push(entry);
        }
    }
    let value = |entries: &[(&str, &str)], wanted: &str| {
        entries
            .iter()
            .find(|(key, _)| *key == wanted)
            .map(|(_, value)| value.to_string())
    };
    let install_default = sections
        .iter()
        .filter(|(name, _)| name.starts_with("Install"))
        .find_map(|(_, entries)| value(entries, "Default"));
    let marked_default = || {
        sections
            .iter()
            .filter(|(name, _)| name.starts_with("Profile"))
            .find(|(_, entries)| value(entries, "Default").as_deref() == Some("1"))
            .and_then(|(_, entries)| value(entries, "Path"))
    };
    install_default.or_else(marked_default)
}

/// Parses the Netscape cookie file format: one tab-separated cookie per
/// line, `#` comments, and a `#HttpOnly_` prefix marking HTTP-only cookies.
pub(crate) fn parse_cookie_file(contents: &str) -> Vec<Cookie> {
    const HTTP_ONLY_PREFIX: &str = "#HttpOnly_";
    contents
        .lines()
        .filter_map(|line| {
            let (line, http_only) = match line.strip_prefix(HTTP_ONLY_PREFIX) {
                Some(rest) => (rest, true),
                None if line.starts_with('#') => return None,
                None => (line, false),
            };
            let fields: Vec<&str> = line.split('\t').collect();
            let [domain, include_subdomains, path, secure, expires, name, value] = fields[..]
            else {
                return None;
            };
            Some(Cookie {
                domain: domain.to_owned(),
                include_subdomains: include_subdomains.eq_ignore_ascii_case("TRUE"),
                path: path.to_owned(),
                secure: secure.eq_ignore_ascii_case("TRUE"),
                http_only,
                expires: expires.parse().unwrap_or(0),
                name: name.to_owned(),
                value: value.to_owned(),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_cookies_and_http_only_markers_and_skips_comments() {
        let contents = "# Netscape HTTP Cookie File\n\
            .example.com\tTRUE\t/\tTRUE\t1734123282\tsession\tabc\n\
            #HttpOnly_media.example.com\tFALSE\t/a\tFALSE\t0\ttoken\txyz\n\
            broken line\n";
        let cookies = parse_cookie_file(contents);
        assert_eq!(cookies.len(), 2);
        assert_eq!(cookies[0].name, "session");
        assert!(cookies[0].secure && !cookies[0].http_only);
        assert_eq!(cookies[1].domain, "media.example.com");
        assert!(cookies[1].http_only && !cookies[1].secure);
        assert_eq!(cookies[1].path, "/a");
    }

    #[test]
    fn a_cookie_applies_to_its_domain_and_subdomains_only() {
        let cookie = parse_cookie_file(".example.com\tTRUE\t/\tFALSE\t0\tn\tv").remove(0);
        assert!(cookie.applies_to("example.com"));
        assert!(cookie.applies_to("img.example.com"));
        assert!(!cookie.applies_to("badexample.com"));
        assert!(!cookie.applies_to("example.com.evil.net"));
    }

    #[test]
    fn the_zen_profile_is_the_one_its_install_opens() {
        let profiles = "[InstallF0DC299D809B9700]\nDefault=Profiles/abc.Default (release)\nLocked=1\n\n\
            [Profile1]\nName=default\nIsRelative=1\nPath=Profiles/old.default\nDefault=1\n\n\
            [Profile0]\nName=Default (release)\nIsRelative=1\nPath=Profiles/abc.Default (release)\n";
        assert_eq!(
            default_profile_path(profiles).as_deref(),
            Some("Profiles/abc.Default (release)")
        );
        // Without an install section, the profile marked default.
        let profiles = "[Profile0]\nPath=Profiles/a\n\n[Profile1]\nPath=Profiles/b\nDefault=1\n";
        assert_eq!(
            default_profile_path(profiles).as_deref(),
            Some("Profiles/b")
        );
        assert_eq!(default_profile_path("[General]\nVersion=2\n"), None);
        assert_eq!(yt_dlp_browser_argument("firefox").as_deref(), Ok("firefox"));
    }

    #[test]
    fn a_host_only_cookie_never_reaches_subdomains() {
        let cookie = parse_cookie_file("example.com\tFALSE\t/\tTRUE\t0\tsession\tv").remove(0);
        assert!(cookie.applies_to("example.com"));
        assert!(!cookie.applies_to("user.example.com"));

        let cookies = BrowserCookies {
            directory: tempfile::tempdir().unwrap(),
            cookies: vec![cookie],
        };
        let jar = cookies.jar();
        let header = |url: &str| {
            use reqwest::cookie::CookieStore;
            jar.cookies(&Url::parse(url).unwrap())
                .map(|value| value.to_str().unwrap().to_owned())
        };
        assert_eq!(
            header("https://example.com/a").as_deref(),
            Some("session=v")
        );
        assert_eq!(header("https://user.example.com/a"), None);
    }
}
