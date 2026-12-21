use std::collections::BTreeMap;
use std::path::PathBuf;

use anyhow::{bail, Result};
use reqwest::Url;
use sha2::{Digest, Sha256};
use spatial_api::{
    ControlOption, ControlPanel, ControlSection, ControlValue, ControlValues, ControlWidget,
    PanelLayoutHint, SourceSchema, UrlCatalog, VisibleWhen,
};
use spatial_plugin_protocol::SourceValidateResult;
use url_catalog::DEFAULT_COOKIE_BROWSER;

pub const PLUGIN_ID: &str = "builtin:url-catalog";
pub const SOURCE_ID: &str = "url-catalog";
pub const DEFAULT_MAX_FETCH_BYTES: u64 = 256 * 1024 * 1024;
pub const DEFAULT_MAX_CACHE_MIB: u64 = 2048;
pub const MAX_PAGE_STEP: u32 = 1000;

const VIDEO_HEIGHT_OPTIONS: &[(&str, &str)] = &[
    ("360", "Up to 360p"),
    ("480", "Up to 480p"),
    ("720", "Up to 720p"),
    ("1080", "Up to 1080p"),
    ("1440", "Up to 1440p"),
    ("2160", "Up to 2160p"),
    ("best", "Best available"),
];

const COOKIE_BROWSER_OPTIONS: &[(&str, &str)] = &[
    ("zen", "Zen"),
    ("firefox", "Firefox"),
    ("chrome", "Chrome"),
    ("chromium", "Chromium"),
    ("edge", "Edge"),
    ("brave", "Brave"),
    ("safari", "Safari"),
    ("none", "Signed out (no cookies)"),
];

/// Plugin-level runtime settings configured via `plugin.configure`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PluginSettings {
    pub default_cookie_browser: Option<String>,
    pub yt_dlp_path: PathBuf,
    pub gallery_dl_path: PathBuf,
    pub custom_crawler_command: Option<String>,
    pub cache_dir: Option<PathBuf>,
    pub max_cache_mib: u64,
    pub max_fetch_bytes: u64,
}

impl Default for PluginSettings {
    fn default() -> Self {
        Self {
            default_cookie_browser: Some(DEFAULT_COOKIE_BROWSER.to_owned()),
            yt_dlp_path: PathBuf::from("yt-dlp"),
            gallery_dl_path: PathBuf::from("gallery-dl"),
            custom_crawler_command: None,
            cache_dir: None,
            max_cache_mib: DEFAULT_MAX_CACHE_MIB,
            max_fetch_bytes: DEFAULT_MAX_FETCH_BYTES,
        }
    }
}

impl PluginSettings {
    pub fn from_control_values(values: &ControlValues) -> Self {
        let mut settings = Self::default();
        if let Some(browser) = values.get("default_cookie_browser") {
            let trimmed = browser.as_text();
            let trimmed = trimmed.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("none") {
                settings.default_cookie_browser = None;
            } else {
                settings.default_cookie_browser = Some(trimmed.to_owned());
            }
        }
        if let Some(path) = values.get("yt_dlp_path") {
            let trimmed = path.as_text();
            let trimmed = trimmed.trim();
            if !trimmed.is_empty() {
                settings.yt_dlp_path = PathBuf::from(trimmed);
            }
        }
        if let Some(path) = values.get("gallery_dl_path") {
            let trimmed = path.as_text();
            let trimmed = trimmed.trim();
            if !trimmed.is_empty() {
                settings.gallery_dl_path = PathBuf::from(trimmed);
            }
        }
        if let Some(command) = values.get("custom_crawler_command") {
            let trimmed = command.as_text();
            let trimmed = trimmed.trim();
            settings.custom_crawler_command = (!trimmed.is_empty()).then(|| trimmed.to_owned());
        }
        if let Some(dir) = values.get("cache_dir") {
            let trimmed = dir.as_text();
            let trimmed = trimmed.trim();
            if trimmed.is_empty() {
                settings.cache_dir = None;
            } else {
                settings.cache_dir = Some(PathBuf::from(trimmed));
            }
        }
        if let Some(mib) = values
            .get("max_cache_mib")
            .and_then(ControlValue::as_number)
            .filter(|v| v.is_finite() && *v >= 0.0)
        {
            settings.max_cache_mib = mib.round() as u64;
        }
        if let Some(bytes) = values
            .get("max_fetch_bytes")
            .and_then(ControlValue::as_number)
            .filter(|v| v.is_finite() && *v >= 1.0)
        {
            settings.max_fetch_bytes = bytes.round() as u64;
        } else if let Some(mib) = values
            .get("max_fetch_mib")
            .and_then(ControlValue::as_number)
            .filter(|v| v.is_finite() && *v >= 1.0)
        {
            settings.max_fetch_bytes = (mib.round() as u64).saturating_mul(1024 * 1024);
        }
        settings
    }

    pub fn fingerprint(&self) -> String {
        let payload = serde_json::json!({
            "default_cookie_browser": self.default_cookie_browser,
            "yt_dlp_path": self.yt_dlp_path.to_string_lossy(),
            "gallery_dl_path": self.gallery_dl_path.to_string_lossy(),
            "custom_crawler_command": self.custom_crawler_command,
            "cache_dir": self.cache_dir.as_ref().map(|p| p.to_string_lossy().into_owned()),
            "max_cache_mib": self.max_cache_mib,
            "max_fetch_bytes": self.max_fetch_bytes,
        });
        let digest = Sha256::digest(payload.to_string().as_bytes());
        hex::encode(&digest[..8])
    }
}

/// Builds the Schema v2 configuration panel for plugin settings.
pub fn config_panel(settings: &ControlValues) -> ControlPanel {
    let parsed = PluginSettings::from_control_values(settings);
    let cookie_value = parsed
        .default_cookie_browser
        .clone()
        .unwrap_or_else(|| "none".to_owned());
    let cache_dir_value = parsed
        .cache_dir
        .as_ref()
        .map(|p| p.to_string_lossy().into_owned())
        .unwrap_or_default();
    let max_fetch_mib = (parsed.max_fetch_bytes / (1024 * 1024)).max(1) as f64;

    let mut cookie_options: Vec<ControlOption> = COOKIE_BROWSER_OPTIONS
        .iter()
        .map(|(value, label)| ControlOption {
            value: (*value).to_owned(),
            label: (*label).to_owned(),
            detail: None,
        })
        .collect();
    if !cookie_options.iter().any(|opt| opt.value == cookie_value) {
        cookie_options.push(ControlOption {
            value: cookie_value.clone(),
            label: cookie_value.clone(),
            detail: Some("Custom".to_owned()),
        });
    }

    ControlPanel {
        title: "URL Catalog".to_owned(),
        summary: "URL Catalog plugin settings".to_owned(),
        layout_hint: PanelLayoutHint::Standard,
        widgets: vec![ControlWidget::Sections {
            id: "url_catalog_config".to_owned(),
            sections: vec![
                ControlSection {
                    id: "fetching".to_owned(),
                    label: "Fetching & Credentials".to_owned(),
                    badge: None,
                    error: None,
                    accent: Default::default(),
                    submit_action: None,
                    children: vec![
                        ControlWidget::Select {
                            id: "default_cookie_browser".to_owned(),
                            label: "Default cookie browser".to_owned(),
                            detail: Some(
                                "Browser profile used to authenticate page and video fetches"
                                    .to_owned(),
                            ),
                            value: cookie_value,
                            options: cookie_options,
                            disabled: false,
                            submits: true,
                            searchable: false,
                            compact: false,
                            placeholder: None,
                            submit_action: None,
                            persist: Default::default(),
                        },
                        ControlWidget::Text {
                            id: "yt_dlp_path".to_owned(),
                            label: "yt-dlp executable".to_owned(),
                            detail: Some(
                                "Executable name on PATH or absolute path to yt-dlp".to_owned(),
                            ),
                            value: parsed.yt_dlp_path.to_string_lossy().into_owned(),
                            disabled: false,
                            submits: true,
                            placeholder: Some("yt-dlp".to_owned()),
                            prefix: None,
                            clearable: false,
                            submit_on_enter: true,
                            commit_mode: Default::default(),
                            submit_action: None,
                            persist: Default::default(),
                        },
                        ControlWidget::Text {
                            id: "gallery_dl_path".to_owned(),
                            label: "gallery-dl executable".to_owned(),
                            detail: Some(
                                "Executable name on PATH or absolute path to gallery-dl".to_owned(),
                            ),
                            value: parsed.gallery_dl_path.to_string_lossy().into_owned(),
                            disabled: false,
                            submits: true,
                            placeholder: Some("gallery-dl".to_owned()),
                            prefix: None,
                            clearable: false,
                            submit_on_enter: true,
                            commit_mode: Default::default(),
                            submit_action: None,
                            persist: Default::default(),
                        },
                        ControlWidget::Text {
                            id: "custom_crawler_command".to_owned(),
                            label: "Custom crawler command".to_owned(),
                            detail: Some(
                                "Local command template run when a Discover pool selects Custom. Prints one media URL per line; {url} is replaced or appended."
                                    .to_owned(),
                            ),
                            value: parsed.custom_crawler_command.unwrap_or_default(),
                            disabled: false,
                            submits: true,
                            placeholder: Some("e.g. gallery-dl -G {url}".to_owned()),
                            prefix: None,
                            clearable: true,
                            submit_on_enter: true,
                            commit_mode: Default::default(),
                            submit_action: None,
                            persist: Default::default(),
                        },
                    ],
                },
                ControlSection {
                    id: "cache".to_owned(),
                    label: "Cache & Fetch Limits".to_owned(),
                    badge: None,
                    error: None,
                    accent: Default::default(),
                    submit_action: None,
                    children: vec![
                        ControlWidget::Text {
                            id: "cache_dir".to_owned(),
                            label: "Cache directory override".to_owned(),
                            detail: Some(
                                "Leave empty to store catalog cache inside plugin data directory"
                                    .to_owned(),
                            ),
                            value: cache_dir_value,
                            disabled: false,
                            submits: true,
                            placeholder: Some("Default plugin cache directory".to_owned()),
                            prefix: None,
                            clearable: true,
                            submit_on_enter: true,
                            commit_mode: Default::default(),
                            submit_action: None,
                            persist: Default::default(),
                        },
                        ControlWidget::Slider {
                            id: "max_cache_mib".to_owned(),
                            label: "Max cache size".to_owned(),
                            detail: Some(
                                "Fetched cache budget at startup (0 is unlimited)".to_owned(),
                            ),
                            value: parsed.max_cache_mib as f64,
                            minimum: 0.0,
                            maximum: 65536.0,
                            step: 64.0,
                            disabled: false,
                            submits: true,
                            unit: Some("MiB".to_owned()),
                            editable: true,
                            submit_action: None,
                            meter_style: None,
                            persist: Default::default(),
                        },
                        ControlWidget::Slider {
                            id: "max_fetch_mib".to_owned(),
                            label: "Max media.fetch size".to_owned(),
                            detail: Some(
                                "Maximum size of a bounded local copy fetched for enrichers"
                                    .to_owned(),
                            ),
                            value: max_fetch_mib,
                            minimum: 1.0,
                            maximum: 4096.0,
                            step: 1.0,
                            disabled: false,
                            submits: true,
                            unit: Some("MiB".to_owned()),
                            editable: true,
                            submit_action: None,
                            meter_style: None,
                            persist: Default::default(),
                        },
                    ],
                },
            ],
        }],
        ..ControlPanel::default()
    }
}

/// Emits the Schema v2 source entry form schema for `source.schema`.
pub fn source_schema(plugin_id: &str, alias: &str) -> SourceSchema {
    let mut schema = web_source_schema(plugin_id, alias);
    schema.description = concat!(
        "Enter a web page or gallery (* marks the page number). ",
        "Animal demo searches DuckDuckGo Images for up to 1,000 photos when you load it. ",
        "A browser window may open for verification."
    )
    .into();
    let web = VisibleWhen::NotEquals {
        field: "catalog".into(),
        value: UrlCatalog::ANIMAL_DEMO.into(),
    };
    for widget in &schema.widgets {
        let rule = match schema.visible_when.remove(widget.id()) {
            Some(rule) => VisibleWhen::All {
                predicates: vec![web.clone(), rule],
            },
            None => web.clone(),
        };
        schema.visible_when.insert(widget.id().into(), rule);
    }
    schema.widgets.insert(
        0,
        ControlWidget::Segmented {
            id: "catalog".into(),
            label: "Catalog".into(),
            detail: None,
            value: "web".into(),
            options: vec![
                ControlOption {
                    value: "web".into(),
                    label: "Web page".into(),
                    detail: None,
                },
                ControlOption {
                    value: UrlCatalog::ANIMAL_DEMO.into(),
                    label: "Animal demo".into(),
                    detail: Some(
                        "Load up to 35 photos per animal from DuckDuckGo Images. The demo caches up to 1,000 images at 512 pixels or smaller.".into(),
                    ),
                },
            ],
            disabled: false,
            submits: false,
            accent: Default::default(),
            submit_action: None,
            persist: Default::default(),
        },
    );
    schema
}

/// Web fields shared with Discover, which has no demo catalog.
pub fn web_source_schema(plugin_id: &str, alias: &str) -> SourceSchema {
    let mut cookie_options = vec![ControlOption {
        value: "default".to_owned(),
        label: "Plugin default".to_owned(),
        detail: None,
    }];
    cookie_options.extend(
        COOKIE_BROWSER_OPTIONS
            .iter()
            .map(|(value, label)| ControlOption {
                value: (*value).to_owned(),
                label: (*label).to_owned(),
                detail: None,
            }),
    );

    let video_options = VIDEO_HEIGHT_OPTIONS
        .iter()
        .map(|(value, label)| ControlOption {
            value: (*value).to_owned(),
            label: (*label).to_owned(),
            detail: None,
        })
        .collect();

    let paging_visible = VisibleWhen::Contains {
        field: "url".to_owned(),
        value: "*".to_owned(),
    };
    let mut visible_when = BTreeMap::new();
    visible_when.insert("page_start".to_owned(), paging_visible.clone());
    visible_when.insert("page_end".to_owned(), paging_visible.clone());
    visible_when.insert("page_step".to_owned(), paging_visible);

    SourceSchema {
        plugin_id: if plugin_id.is_empty() {
            PLUGIN_ID.to_owned()
        } else {
            plugin_id.to_owned()
        },
        alias: if alias.is_empty() {
            SOURCE_ID.to_owned()
        } else {
            alias.to_owned()
        },
        label: "Web URL".to_owned(),
        description:
            "Images, videos, and streams from a web page or numbered gallery (* marks the page number). gallery-dl and yt-dlp handle sites they know; other pages are read directly."
                .to_owned(),
        widgets: vec![
            ControlWidget::Text {
                id: "url".to_owned(),
                label: "URL".to_owned(),
                detail: Some("Web page or numbered gallery template (* marks the page number)".to_owned()),
                value: String::new(),
                disabled: false,
                submits: false,
                placeholder: Some("https://example.com/gallery/*".to_owned()),
                prefix: None,
                clearable: true,
                submit_on_enter: true,
                commit_mode: Default::default(),
                submit_action: None,
                persist: Default::default(),
            },
            ControlWidget::Slider {
                id: "search_depth".to_owned(),
                label: "Search depth".to_owned(),
                detail: Some("Levels of same-site links to follow (0 = this page only)".to_owned()),
                value: f64::from(UrlCatalog::DEFAULT_SEARCH_DEPTH),
                minimum: 0.0,
                maximum: f64::from(UrlCatalog::MAX_SEARCH_DEPTH),
                step: 1.0,
                disabled: false,
                submits: false,
                unit: None,
                editable: true,
                submit_action: None,
                meter_style: None,
                persist: Default::default(),
            },
            ControlWidget::Slider {
                id: "page_start".to_owned(),
                label: "First page".to_owned(),
                detail: Some("First page number substituted for *".to_owned()),
                value: f64::from(UrlCatalog::DEFAULT_FIRST_PAGE),
                minimum: 0.0,
                maximum: 10_000.0,
                step: 1.0,
                disabled: false,
                submits: false,
                unit: None,
                editable: true,
                submit_action: None,
                meter_style: None,
                persist: Default::default(),
            },
            ControlWidget::Slider {
                id: "page_end".to_owned(),
                label: "Last page".to_owned(),
                detail: Some("Last page number substituted for *".to_owned()),
                value: f64::from(UrlCatalog::DEFAULT_PAGE_LIMIT),
                minimum: 0.0,
                maximum: 10_000.0,
                step: 1.0,
                disabled: false,
                submits: false,
                unit: None,
                editable: true,
                submit_action: None,
                meter_style: None,
                persist: Default::default(),
            },
            ControlWidget::Slider {
                id: "page_step".to_owned(),
                label: "Page step".to_owned(),
                detail: Some("Increment between consecutive page numbers".to_owned()),
                value: 1.0,
                minimum: 1.0,
                maximum: 100.0,
                step: 1.0,
                disabled: false,
                submits: false,
                unit: None,
                editable: true,
                submit_action: None,
                meter_style: None,
                persist: Default::default(),
            },
            ControlWidget::Slider {
                id: "max_items".to_owned(),
                label: "Max items".to_owned(),
                detail: Some("Maximum items to emit from this catalog (0 = unlimited)".to_owned()),
                value: 0.0,
                minimum: 0.0,
                maximum: 10_000.0,
                step: 10.0,
                disabled: false,
                submits: false,
                unit: None,
                editable: true,
                submit_action: None,
                meter_style: None,
                persist: Default::default(),
            },
            ControlWidget::Select {
                id: "max_video_height".to_owned(),
                label: "Video quality".to_owned(),
                detail: Some("Maximum video height to pick when streaming or downloading".to_owned()),
                value: "720".to_owned(),
                options: video_options,
                disabled: false,
                submits: false,
                searchable: false,
                compact: false,
                placeholder: None,
                submit_action: None,
                persist: Default::default(),
            },
            ControlWidget::Toggle {
                id: "save_videos_to_disk".to_owned(),
                label: "Save videos to disk".to_owned(),
                detail: Some("Download whole videos during ingest instead of streaming".to_owned()),
                value: false,
                disabled: false,
                submits: false,
                submit_action: None,
                persist: Default::default(),
            },
            ControlWidget::Toggle {
                id: "scroll_for_more".to_owned(),
                label: "Pages load more when scrolled".to_owned(),
                detail: Some(
                    "Open pages in a headless browser and scroll until content stops growing"
                        .to_owned(),
                ),
                value: false,
                disabled: false,
                submits: false,
                submit_action: None,
                persist: Default::default(),
            },
            ControlWidget::Select {
                id: "cookies_from_browser".to_owned(),
                label: "Browser cookies".to_owned(),
                detail: Some("Override which browser profile supplies cookies for this URL".to_owned()),
                value: "default".to_owned(),
                options: cookie_options,
                disabled: false,
                submits: false,
                searchable: false,
                compact: false,
                placeholder: None,
                submit_action: None,
                persist: Default::default(),
            },
        ],
        visible_when,
        numeric_presets: BTreeMap::from([
            ("page_end".into(), vec![1., 2., 3., 5., 10., 20., 50., 100., 200., 500., 1000.]),
            ("max_items".into(), vec![0., 10., 20., 50., 100., 200., 500., 1000., 2000., 5000., 10000.]),
        ]),
        uses_browser_cookies: true,
    }
}

/// Validates that `raw` is a well-formed `http://` or `https://` URL.
pub fn validate_http_url(raw: &str) -> Result<Url, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("URL must not be empty".to_owned());
    }
    if trimmed
        .chars()
        .any(|ch| ch.is_whitespace() || ch.is_control())
    {
        return Err("URL must not contain whitespace or control characters".to_owned());
    }
    let parsed = Url::parse(trimmed).map_err(|error| format!("Invalid URL: {error}"))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        return Err(format!(
            "Unsupported URL scheme `{}`: only http:// and https:// are allowed",
            parsed.scheme()
        ));
    }
    if parsed.host_str().is_none_or(str::is_empty) {
        return Err("URL must include a host name".to_owned());
    }
    Ok(parsed)
}

/// Parsed and validated catalog entry ready for ingestion.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParsedCatalogEntry {
    pub catalog: UrlCatalog,
    pub page_step: u32,
    pub max_items: Option<usize>,
    pub cookies_from_browser: Option<String>,
}

/// Validates and normalizes a dynamic source configuration (`source.validate`).
pub fn validate_source_config(config: &ControlValues) -> SourceValidateResult {
    if UrlCatalog::is_animal_demo(config) {
        // Keep the preset independent of the URL draft, credentials and paging limits.
        return SourceValidateResult {
            valid: true,
            normalized: Some(ControlValues::from([(
                "catalog".into(),
                ControlValue::Text(UrlCatalog::ANIMAL_DEMO.into()),
            )])),
            error: None,
        };
    }
    match normalize_and_parse(config, None) {
        Ok((normalized, _)) => SourceValidateResult {
            valid: true,
            normalized: Some(normalized),
            error: None,
        },
        Err(error) => SourceValidateResult {
            valid: false,
            normalized: None,
            error: Some(error),
        },
    }
}

/// Parses a `SourceEntry.config` into a [`ParsedCatalogEntry`].
pub fn parse_catalog_entry(
    config: &ControlValues,
    default_cookie_browser: Option<&str>,
) -> Result<ParsedCatalogEntry> {
    let (_, entry) =
        normalize_and_parse(config, default_cookie_browser).map_err(|msg| anyhow::anyhow!(msg))?;
    Ok(entry)
}

/// Default config map for a URL catalog entry.
pub fn default_entry_config(url: &str) -> ControlValues {
    let mut values = ControlValues::new();
    values.insert("url".to_owned(), ControlValue::Text(url.to_owned()));
    values.insert(
        "search_depth".to_owned(),
        ControlValue::Number(f64::from(UrlCatalog::DEFAULT_SEARCH_DEPTH)),
    );
    values.insert("max_items".to_owned(), ControlValue::Number(0.0));
    values.insert(
        "max_video_height".to_owned(),
        ControlValue::Text("720".to_owned()),
    );
    values.insert("save_videos_to_disk".to_owned(), ControlValue::Bool(false));
    values.insert("scroll_for_more".to_owned(), ControlValue::Bool(false));
    values.insert(
        "cookies_from_browser".to_owned(),
        ControlValue::Text("default".to_owned()),
    );
    values.insert("as_folder".to_owned(), ControlValue::Bool(false));
    values
}

fn parse_u32_field(config: &ControlValues, key: &str, default: u32) -> Result<u32, String> {
    let Some(value) = config.get(key) else {
        return Ok(default);
    };
    let Some(num) = value.as_number() else {
        return Err(format!("`{key}` must be a number"));
    };
    if !num.is_finite() || num < 0.0 || num.fract() != 0.0 || num > f64::from(u32::MAX) {
        return Err(format!("`{key}` must be a non-negative integer"));
    }
    Ok(num as u32)
}

fn normalize_and_parse(
    config: &ControlValues,
    default_cookie_browser: Option<&str>,
) -> Result<(ControlValues, ParsedCatalogEntry), String> {
    let raw_url = match config.get("url") {
        Some(ControlValue::Text(text)) => text.trim(),
        Some(_) => return Err("`url` must be a string".to_owned()),
        None => return Err("Missing required `url` field".to_owned()),
    };
    if raw_url.is_empty() {
        return Err("URL must not be empty".to_owned());
    }
    if raw_url
        .chars()
        .any(|ch| ch.is_whitespace() || ch.is_control())
    {
        return Err("URL must not contain whitespace or control characters".to_owned());
    }

    let search_depth = parse_u32_field(config, "search_depth", UrlCatalog::DEFAULT_SEARCH_DEPTH)?;
    if search_depth > UrlCatalog::MAX_SEARCH_DEPTH {
        return Err(format!(
            "`search_depth` must be between 0 and {}",
            UrlCatalog::MAX_SEARCH_DEPTH
        ));
    }

    let max_items_raw = parse_u32_field(config, "max_items", 0)?;
    let max_items = (max_items_raw > 0).then_some(max_items_raw as usize);

    let save_videos_to_disk = config
        .get("save_videos_to_disk")
        .is_some_and(ControlValue::as_bool);
    let scroll_for_more = config
        .get("scroll_for_more")
        .is_some_and(ControlValue::as_bool);
    let as_folder = config.get("as_folder").is_some_and(ControlValue::as_bool);

    let height_raw = config
        .get("max_video_height")
        .map(ControlValue::as_text)
        .unwrap_or_else(|| "720".to_owned());
    let height_trimmed = height_raw.trim().to_ascii_lowercase();
    let (height_norm, max_video_height) = if matches!(height_trimmed.as_str(), "best" | "" | "0") {
        ("best".to_owned(), None)
    } else if let Ok(height) = height_trimmed.parse::<u32>() {
        if !matches!(height, 360 | 480 | 720 | 1080 | 1440 | 2160) {
            return Err(format!(
                "Unsupported `max_video_height` value `{height}`: expected 360, 480, 720, 1080, 1440, 2160, or best"
            ));
        }
        (height.to_string(), Some(height))
    } else {
        return Err(format!(
            "Invalid `max_video_height` value `{height_raw}`: expected a resolution or `best`"
        ));
    };

    let cookie_raw = config
        .get("cookies_from_browser")
        .map(ControlValue::as_text)
        .unwrap_or_else(|| "default".to_owned());
    let cookie_trimmed = cookie_raw.trim().to_owned();
    if cookie_trimmed.chars().any(char::is_control) {
        return Err("`cookies_from_browser` must not contain control characters".to_owned());
    }
    let cookie_norm = if cookie_trimmed.is_empty() {
        "default".to_owned()
    } else {
        cookie_trimmed
    };
    let resolved_cookies = if cookie_norm.eq_ignore_ascii_case("default") {
        default_cookie_browser.map(str::to_owned)
    } else if cookie_norm.eq_ignore_ascii_case("none") {
        None
    } else {
        Some(cookie_norm.clone())
    };

    let normalized_url;
    let raw_url = if raw_url.contains("://") {
        raw_url
    } else {
        let authority = raw_url.split(['/', '?', '#']).next().unwrap_or_default();
        let looks_like_host = !authority.is_empty()
            && (authority.starts_with('[')
                || authority.split_once(':').is_none_or(|(_, port)| {
                    !port.is_empty() && port.bytes().all(|byte| byte.is_ascii_digit())
                }));
        if !looks_like_host {
            return Err("Enter an HTTP or HTTPS address".to_owned());
        }
        normalized_url = format!("https://{raw_url}");
        &normalized_url
    };
    let is_paged = raw_url.contains('*');
    let (first_page, page_end, page_step, page_limit) = if is_paged {
        let page_start = if config.contains_key("page_start") {
            parse_u32_field(config, "page_start", UrlCatalog::DEFAULT_FIRST_PAGE)?
        } else {
            parse_u32_field(config, "first_page", UrlCatalog::DEFAULT_FIRST_PAGE)?
        };
        let page_step = parse_u32_field(config, "page_step", 1)?;
        if page_step == 0 || page_step > MAX_PAGE_STEP {
            return Err(format!("`page_step` must be between 1 and {MAX_PAGE_STEP}"));
        }
        let page_end = if config.contains_key("page_end") {
            parse_u32_field(config, "page_end", UrlCatalog::DEFAULT_PAGE_LIMIT)?
        } else if config.contains_key("page_limit") {
            let limit = parse_u32_field(config, "page_limit", UrlCatalog::DEFAULT_PAGE_LIMIT)?;
            if limit == 0 {
                return Err("`page_limit` must be at least 1".to_owned());
            }
            page_start
                .checked_add((limit - 1).saturating_mul(page_step))
                .ok_or_else(|| "Paging range overflows maximum page number".to_owned())?
        } else {
            page_start.saturating_add(UrlCatalog::DEFAULT_PAGE_LIMIT - 1)
        };
        if page_end < page_start {
            return Err(format!(
                "`page_end` ({page_end}) must be greater than or equal to `page_start` ({page_start})"
            ));
        }
        let page_count = u64::from(page_end - page_start) / u64::from(page_step) + 1;
        if page_count > u64::from(UrlCatalog::MAX_PAGE_LIMIT) {
            return Err(format!(
                "Paging range covers {page_count} pages, exceeding the limit of {}",
                UrlCatalog::MAX_PAGE_LIMIT
            ));
        }
        // Validate the template with both start and end page numbers substituted.
        let prefix = raw_url.split_once("://").map(|(scheme, _)| scheme);
        if prefix.is_some_and(|scheme| scheme.contains('*')) {
            return Err("URL scheme must not contain `*`".to_owned());
        }
        validate_http_url(&raw_url.replace('*', &page_start.to_string()))?;
        validate_http_url(&raw_url.replace('*', &page_end.to_string()))?;
        (page_start, page_end, page_step, page_count as u32)
    } else {
        validate_http_url(raw_url)?;
        (
            UrlCatalog::DEFAULT_FIRST_PAGE,
            UrlCatalog::DEFAULT_PAGE_LIMIT,
            1,
            UrlCatalog::DEFAULT_PAGE_LIMIT,
        )
    };

    let mut normalized = ControlValues::new();
    normalized.insert("url".to_owned(), ControlValue::Text(raw_url.to_owned()));
    normalized.insert(
        "search_depth".to_owned(),
        ControlValue::Number(f64::from(search_depth)),
    );
    if is_paged {
        normalized.insert(
            "page_start".to_owned(),
            ControlValue::Number(f64::from(first_page)),
        );
        normalized.insert(
            "page_end".to_owned(),
            ControlValue::Number(f64::from(page_end)),
        );
        normalized.insert(
            "page_step".to_owned(),
            ControlValue::Number(f64::from(page_step)),
        );
    }
    normalized.insert(
        "max_items".to_owned(),
        ControlValue::Number(f64::from(max_items_raw)),
    );
    normalized.insert(
        "max_video_height".to_owned(),
        ControlValue::Text(height_norm),
    );
    normalized.insert(
        "save_videos_to_disk".to_owned(),
        ControlValue::Bool(save_videos_to_disk),
    );
    normalized.insert(
        "scroll_for_more".to_owned(),
        ControlValue::Bool(scroll_for_more),
    );
    normalized.insert(
        "cookies_from_browser".to_owned(),
        ControlValue::Text(cookie_norm),
    );
    if as_folder {
        normalized.insert("as_folder".to_owned(), ControlValue::Bool(true));
    }

    let catalog = UrlCatalog {
        url: raw_url.to_owned(),
        search_depth,
        first_page,
        page_limit,
        save_videos_to_disk,
        max_video_height,
        scroll_for_more,
        as_folder,
        max_items: (max_items_raw > 0).then_some(max_items_raw),
        ..UrlCatalog::default()
    };

    Ok((
        normalized,
        ParsedCatalogEntry {
            catalog,
            page_step,
            max_items,
            cookies_from_browser: resolved_cookies,
        },
    ))
}

/// Ensures `url` is valid `http://` or `https://` for external opening.
pub fn require_http_url(raw: &str) -> Result<String> {
    let parsed = validate_http_url(raw).map_err(|msg| anyhow::anyhow!(msg))?;
    if !matches!(parsed.scheme(), "http" | "https") {
        bail!("Only http:// and https:// URLs are allowed");
    }
    Ok(raw.trim().to_owned())
}

#[cfg(test)]
mod legacy_tests {
    use super::*;

    #[test]
    fn bare_hosts_are_normalized_and_numbered_forms_expose_presets() {
        for (input, expected) in [
            ("example.com/page/*", "https://example.com/page/*"),
            ("example.com:8080/page", "https://example.com:8080/page"),
            ("http://example.com/page/*", "http://example.com/page/*"),
            ("https://example.com/page/*", "https://example.com/page/*"),
        ] {
            let response = validate_source_config(&default_entry_config(input));
            assert!(response.valid, "{response:?}");
            let values = response.normalized.unwrap();
            assert_eq!(values["url"].as_text(), expected);
            if input.contains('*') {
                let schema = source_schema("", "");
                let displayed: Vec<_> = schema
                    .widgets
                    .iter()
                    .filter(|widget| {
                        schema
                            .visible_when
                            .get(widget.id())
                            .is_none_or(|rule| rule.evaluate(&values))
                    })
                    .map(|widget| widget.id())
                    .collect();
                assert_eq!(displayed.len(), 11);
                assert!(
                    displayed.contains(&"scroll_for_more")
                        && displayed.contains(&"cookies_from_browser")
                );
                assert_eq!(schema.numeric_presets["page_end"].first(), Some(&1.));
                assert!(schema.numeric_presets["page_end"].contains(&50.));
                assert!(schema.numeric_presets["max_items"].contains(&500.));
            }
        }
    }

    #[test]
    fn migrated_quality_and_current_url_source_fields_validate_and_round_trip() {
        for (raw_height, expected) in [("null", "best"), ("1080", "1080")] {
            let catalog: UrlCatalog = serde_json::from_str(&format!(
                r#"{{"url":"https://example.test/*","max_video_height":{raw_height}}}"#
            ))
            .unwrap();
            let config = catalog.to_source_entry().config;
            assert_eq!(config["max_video_height"].as_text(), expected);
            assert!(validate_source_config(&config).valid);
        }

        let catalog = UrlCatalog {
            first_page: 7,
            page_limit: 5,
            page_end: Some(16),
            page_step: Some(2),
            max_items: Some(100),
            cookies_from_browser: Some("none".into()),
            search_depth: 1,
            save_videos_to_disk: true,
            scroll_for_more: true,
            as_folder: true,
            max_video_height: None,
            ..UrlCatalog::new("https://example.test/*")
        };
        let mut entry = catalog.to_source_entry();
        entry.config = validate_source_config(&entry.config).normalized.unwrap();
        assert_eq!(UrlCatalog::from_source_entry(&entry), Some(catalog));
    }
}
