//! Anonymous discovery transport and crawler backends (`gallery-dl`, `yt-dlp`,
//! direct HTML, or a custom extractor). Catalog cookies and browser scripts
//! never participate in a crawl.
use anyhow::{bail, ensure, Context, Result};
use reqwest::Url;
use spatial_api::*;
use spatial_sdk::{CancelToken, CrawlerHandler, PluginContext};
use std::{
    collections::HashSet,
    io::Write,
    path::{Path, PathBuf},
    process::Command,
    time::Instant,
};
#[cfg(any(target_os = "linux", test))]
use std::{
    io::Read,
    process::{Child, Stdio},
    sync::{
        atomic::{AtomicBool, Ordering},
        Arc,
    },
    time::Duration,
};

// The host's tests compile this file in place, where only a path relative to
// it finds its modules.
#[path = "crawler/pages.rs"]
mod pages;
#[path = "crawler/transport.rs"]
mod transport;
use pages::{Cursor, Page, KEPT_PAGES};
use transport::{abandonable, check_url, deadline, download, download_until, resolve, PARSERS};
#[cfg(any(target_os = "linux", test))]
use transport::{ByteBudget, GuardedProxy};

#[cfg(any(target_os = "linux", test))]
const EXTERNAL_POLL: Duration = Duration::from_millis(25);
#[cfg(any(target_os = "linux", test))]
const DESCENDANT_PIPE_GRACE: Duration = Duration::from_millis(50);
#[cfg(any(target_os = "linux", test))]
const MAX_EXTERNAL_STDERR_BYTES: usize = 64 * 1024;
const DEFAULT_EXTERNAL_LIMIT: u32 = 500;
const YT_DLP_FORMAT_SORT: &str = "res,ext:mp4:webm";

/// Executable paths and locally approved custom command used by external crawler backends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CrawlerTools {
    pub gallery_dl_path: PathBuf,
    pub yt_dlp_path: PathBuf,
    pub custom_crawler_command: Option<String>,
    #[cfg(test)]
    pub allow_loopback_external: bool,
    #[cfg(test)]
    pub allow_unsandboxed_in_tests: bool,
}

impl Default for CrawlerTools {
    fn default() -> Self {
        Self {
            gallery_dl_path: PathBuf::from("gallery-dl"),
            yt_dlp_path: PathBuf::from("yt-dlp"),
            custom_crawler_command: None,
            #[cfg(test)]
            allow_loopback_external: false,
            #[cfg(test)]
            allow_unsandboxed_in_tests: false,
        }
    }
}

impl CrawlerTools {
    pub fn from_settings(settings: &spatial_plugin_url_catalog::PluginSettings) -> Self {
        Self {
            gallery_dl_path: settings.gallery_dl_path.clone(),
            yt_dlp_path: settings.yt_dlp_path.clone(),
            custom_crawler_command: settings.custom_crawler_command.clone(),
            #[cfg(test)]
            allow_loopback_external: false,
            #[cfg(test)]
            allow_unsandboxed_in_tests: false,
        }
    }
}

/// Crawler handler that optionally reads executable paths and the approved custom
/// crawler command from live URL Catalog plugin settings.
#[derive(Default)]
pub struct Crawler {
    plugin: Option<spatial_plugin_url_catalog::UrlCatalogPlugin>,
}

impl Crawler {
    pub fn with_plugin(plugin: spatial_plugin_url_catalog::UrlCatalogPlugin) -> Self {
        Self {
            plugin: Some(plugin),
        }
    }

    pub fn tools(&self) -> CrawlerTools {
        self.plugin
            .as_ref()
            .map(|plugin| CrawlerTools::from_settings(&plugin.settings()))
            .unwrap_or_default()
    }
}

fn schema(id: &str, alias: &str) -> SourceSchema {
    let mut schema = crate::source_schema(id, alias);
    schema.description =
        "Crawl public pages anonymously using gallery-dl, yt-dlp, direct HTML, or a custom command. Use {query} for search terms and * for page numbers. Without *, direct HTML follows \"next page\" links.".into();
    schema.uses_browser_cookies = false;
    schema
        .widgets
        .retain(|w| matches!(w.id(), "url" | "page_start" | "page_end" | "page_step"));
    for widget in &mut schema.widgets {
        if let ControlWidget::Text { id, detail, .. } = widget {
            if id == "url" {
                // Schema description right above explains {query} and * syntax.
                *detail = None;
            }
        }
    }
    schema.widgets.insert(
        1,
        ControlWidget::Select {
            id: "crawler".into(),
            label: "Crawler".into(),
            detail: Some(
                "All tries gallery-dl, yt-dlp, then Direct HTML. Custom runs the command set in Plugins → URL Catalog → Settings."
                    .into(),
            ),
            value: "all".into(),
            options: [
                ("all", "All"),
                ("gallery-dl", "gallery-dl"),
                ("yt-dlp", "yt-dlp"),
                ("html", "Direct HTML"),
                ("custom", "Custom"),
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
/// Tokenizes a custom crawler command line without invoking a shell.
fn parse_custom_crawler(raw: &str) -> Result<Vec<String>> {
    let trimmed = raw.trim();
    ensure!(!trimmed.is_empty(), "Enter a custom crawler command");
    ensure!(
        !trimmed.chars().any(char::is_control),
        "Custom crawler command cannot contain control characters"
    );
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut in_token = false;
    let mut quote: Option<char> = None;
    let mut chars = trimmed.chars().peekable();
    while let Some(ch) = chars.next() {
        match quote {
            Some('\'') => {
                if ch == '\'' {
                    quote = None;
                } else {
                    current.push(ch);
                }
            }
            Some('"') => {
                if ch == '"' {
                    quote = None;
                } else if ch == '\\' && matches!(chars.peek(), Some('"' | '\\')) {
                    current.push(chars.next().unwrap());
                } else {
                    current.push(ch);
                }
            }
            None => match ch {
                '\'' | '"' => {
                    quote = Some(ch);
                    in_token = true;
                }
                '\\' if chars
                    .peek()
                    .copied()
                    .is_some_and(|c| matches!(c, '"' | '\'' | '\\') || c.is_whitespace()) =>
                {
                    current.push(chars.next().unwrap());
                    in_token = true;
                }
                c if c.is_whitespace() => {
                    if in_token {
                        tokens.push(std::mem::take(&mut current));
                        in_token = false;
                    }
                }
                _ => {
                    current.push(ch);
                    in_token = true;
                }
            },
            Some(_) => unreachable!(),
        }
    }
    ensure!(quote.is_none(), "Unclosed quote in custom crawler command");
    if in_token {
        tokens.push(current);
    }
    ensure!(
        !tokens.is_empty() && !tokens[0].is_empty(),
        "Enter a custom crawler command"
    );
    ensure!(
        !tokens[0].contains("{url}"),
        "Custom crawler executable cannot contain {{url}}"
    );
    Ok(tokens)
}

fn custom_crawler_tokens(tools: &CrawlerTools) -> Result<Vec<String>> {
    let raw = tools.custom_crawler_command.as_deref().unwrap_or_default();
    if raw.trim().is_empty() {
        bail!("Set Custom crawler command in Plugins → URL Catalog → Settings first.");
    }
    parse_custom_crawler(raw)
}

/// The pages a pool reads and its crawler source, as one line.
/// Shared quality thresholds are shown on the shared sliders above the pool list.
fn summarize(config: &ControlValues, tools: &CrawlerTools) -> Result<String> {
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
    match crawler_source(config)? {
        "all" => parts.push("all".into()),
        "gallery-dl" => parts.push("gallery-dl".into()),
        "yt-dlp" => parts.push("yt-dlp".into()),
        "html" => parts.push("direct HTML".into()),
        "custom" => {
            if let Ok(tokens) = custom_crawler_tokens(tools) {
                let program = Path::new(&tokens[0])
                    .file_name()
                    .and_then(|name| name.to_str())
                    .filter(|name| !name.is_empty())
                    .unwrap_or(&tokens[0]);
                parts.push(format!("custom ({program})"));
            } else {
                parts.push("custom".into());
            }
        }
        _ => unreachable!(),
    }
    Ok(parts.join(" · "))
}
pub fn validate(config: ControlValues) -> CrawlerValidateResult {
    validate_with_tools(config, &CrawlerTools::default())
}
pub fn validate_with_tools(
    mut config: ControlValues,
    tools: &CrawlerTools,
) -> CrawlerValidateResult {
    let display_identity = url_template(&config).unwrap_or_default();
    let summary = (|| {
        DiscoveryFilters::validate_and_normalize_config(&mut config)
            .map_err(|msg| anyhow::anyhow!(msg))?;
        if let Some(inline_custom) = config.remove("custom_crawler") {
            ensure!(
                inline_custom.as_text().trim().is_empty(),
                "Custom crawler commands must be configured in Plugins → URL Catalog → Settings, not in pool configs."
            );
        }
        let source = crawler_source(&config)?;
        config.insert("crawler".into(), ControlValue::Text(source.into()));
        if source == "custom" {
            let _ = custom_crawler_tokens(tools)?;
        }
        expand(&config, "search")?;
        config.insert("url".into(), ControlValue::Text(display_identity.clone()));
        summarize(&config, tools)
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

#[cfg(any(target_os = "linux", test))]
fn read_stdout_budgeted(
    mut reader: impl Read,
    budget: Arc<ByteBudget>,
    max_stdout: usize,
    cap_hit: Arc<AtomicBool>,
    done: Arc<AtomicBool>,
) -> (Vec<u8>, bool) {
    let mut bytes = Vec::new();
    let mut chunk = [0u8; 8192];
    let mut truncated = false;
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let local_space = max_stdout.saturating_sub(bytes.len());
                let want = n.min(local_space) as u64;
                let granted = budget.reserve_up_to(want) as usize;
                bytes.extend_from_slice(&chunk[..granted]);
                if granted < n {
                    truncated = true;
                    cap_hit.store(true, Ordering::Release);
                    break;
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    done.store(true, Ordering::Release);
    (bytes, truncated)
}

/// Drains stderr to EOF so noisy extractors never die from `SIGPIPE`, retaining
/// only the trailing `cap` bytes for diagnostic reporting.
#[cfg(any(target_os = "linux", test))]
fn read_stderr_bounded(mut reader: impl Read, cap: usize, done: Arc<AtomicBool>) -> Vec<u8> {
    let mut tail = std::collections::VecDeque::with_capacity(cap.min(4096));
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                if cap > 0 {
                    let slice = if n >= cap {
                        tail.clear();
                        &chunk[n - cap..n]
                    } else {
                        let overflow = tail.len().saturating_add(n).saturating_sub(cap);
                        if overflow > 0 {
                            tail.drain(..overflow);
                        }
                        &chunk[..n]
                    };
                    tail.extend(slice.iter().copied());
                }
            }
            Err(err) if err.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
    done.store(true, Ordering::Release);
    tail.into_iter().collect()
}

#[cfg(all(unix, test))]
fn configure_process_group(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    command.process_group(0);
}

#[cfg(all(not(unix), test))]
fn configure_process_group(_command: &mut Command) {}

#[cfg(all(unix, any(target_os = "linux", test)))]
fn kill_process_group(pid: u32) {
    unsafe extern "C" {
        fn kill(pid: i32, sig: i32) -> i32;
    }
    const SIGKILL: i32 = 9;
    if pid > 1 && pid <= i32::MAX as u32 {
        // SAFETY: `child` was spawned with `setpgid(0, 0)` and `pid > 1`,
        // so `-pid` targets only this child's dedicated process group.
        unsafe {
            kill(-(pid as i32), SIGKILL);
        }
    }
}

#[cfg(all(not(unix), test))]
fn kill_process_group(_pid: u32) {}

#[cfg(any(
    target_os = "linux",
    all(
        test,
        any(target_os = "android", target_os = "macos", target_os = "ios")
    )
))]
fn child_exited_unreaped(pid: u32) -> bool {
    #[repr(C, align(8))]
    struct RawSigInfo([u8; 128]);
    const P_PID: u32 = 1;
    const WNOHANG: i32 = 1;
    const WEXITED: i32 = 4;
    #[cfg(any(target_os = "linux", target_os = "android"))]
    const WNOWAIT: i32 = 0x0100_0000;
    #[cfg(any(target_os = "macos", target_os = "ios"))]
    const WNOWAIT: i32 = 0x0000_0020;
    unsafe extern "C" {
        fn waitid(idtype: u32, id: u32, infop: *mut RawSigInfo, options: i32) -> i32;
    }
    let mut info = RawSigInfo([0u8; 128]);
    // SAFETY: `info` is an aligned 128-byte buffer large enough for `siginfo_t`;
    // POSIX guarantees `si_signo` (first i32) is zero when WNOHANG finds no exit.
    let rc = unsafe { waitid(P_PID, pid, &mut info, WEXITED | WNOHANG | WNOWAIT) };
    let si_signo = i32::from_ne_bytes([info.0[0], info.0[1], info.0[2], info.0[3]]);
    rc == 0 && si_signo != 0
}

#[cfg(any(target_os = "linux", test))]
fn kill_process_tree(child: &mut Child) {
    kill_process_group(child.id());
    let _ = child.kill();
}

struct ExternalOutput {
    urls: Vec<String>,
    succeeded: bool,
    missing: bool,
    sandbox_unavailable: bool,
    stderr: String,
    bytes: u64,
}

#[cfg(any(target_os = "linux", test))]
fn extract_checked_urls(stdout: &[u8], truncated: bool) -> Vec<String> {
    // Drop a truncated trailing fragment so a cut-off line is never parsed as a URL.
    let usable = if truncated {
        match stdout.iter().rposition(|&b| b == b'\n') {
            Some(end) => &stdout[..=end],
            None => &[],
        }
    } else {
        stdout
    };
    let mut seen = HashSet::new();
    let mut urls = Vec::new();
    for raw in String::from_utf8_lossy(usable).lines() {
        let candidate = raw.trim();
        if candidate.is_empty() || candidate.starts_with('|') {
            continue;
        }
        let Ok(parsed) = Url::parse(candidate) else {
            continue;
        };
        if check_url(&parsed).is_err() {
            continue;
        }
        let normalized = parsed.to_string();
        if seen.insert(normalized.clone()) {
            urls.push(normalized);
        }
    }
    urls
}

#[cfg(any(target_os = "linux", test))]
fn apply_proxy_env(command: &mut Command, proxy_url: &str, pass_proxy_flag: bool) {
    if pass_proxy_flag {
        command.args(["--proxy", proxy_url]);
    }
    for key in [
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "http_proxy",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ] {
        command.env(key, proxy_url);
    }
    command.env("NO_PROXY", "").env("no_proxy", "");
}

fn sandbox_unavailable_output(detail: impl Into<String>) -> ExternalOutput {
    ExternalOutput {
        urls: Vec::new(),
        succeeded: false,
        missing: false,
        sandbox_unavailable: true,
        stderr: detail.into(),
        bytes: 0,
    }
}

#[cfg(any(target_os = "linux", test))]
fn missing_output(detail: impl Into<String>) -> ExternalOutput {
    ExternalOutput {
        urls: Vec::new(),
        succeeded: false,
        missing: true,
        sandbox_unavailable: false,
        stderr: detail.into(),
        bytes: 0,
    }
}

#[cfg(any(target_os = "linux", test))]
fn configure_extractor_command(
    command: &mut Command,
    proxy_url: &str,
    page_url: &Url,
    pass_proxy_flag: bool,
    append_page_arg: bool,
) {
    apply_proxy_env(command, proxy_url, pass_proxy_flag);
    if append_page_arg {
        command.arg("--").arg(page_url.as_str());
    }
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
}

#[allow(clippy::too_many_arguments)]
fn run_external_extractor(
    #[cfg_attr(not(any(target_os = "linux", test)), allow(unused_mut))] mut command: Command,
    page_url: &Url,
    byte_cap: u64,
    deadline: Instant,
    usage: &mut CrawlUsage,
    cancel: &CancelToken,
    tools: &CrawlerTools,
    pass_proxy_flag: bool,
    append_page_arg: bool,
) -> Result<ExternalOutput> {
    cancel.check()?;
    check_url(page_url)?;
    resolve(page_url, cancel, deadline)?;
    #[cfg(any(target_os = "linux", test))]
    let budget = Arc::new(ByteBudget::new(byte_cap));

    #[cfg(target_os = "linux")]
    let use_linux_netns = transport::linux_netns_available();
    #[cfg(not(target_os = "linux"))]
    let use_linux_netns = false;

    if use_linux_netns {
        #[cfg(target_os = "linux")]
        {
            let proxy_url = format!("http://127.0.0.1:{}", transport::ISOLATED_PROXY_PORT);
            configure_extractor_command(
                &mut command,
                &proxy_url,
                page_url,
                pass_proxy_flag,
                append_page_arg,
            );
            let bridge = match transport::attach_isolated_netns(&mut command) {
                Ok(bridge) => bridge,
                Err(err) => {
                    return Ok(sandbox_unavailable_output(format!(
                        "External crawler network isolation unavailable: {err}"
                    )));
                }
            };
            let mut child = match command.spawn() {
                Ok(child) => child,
                Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                    return Ok(missing_output(err.to_string()));
                }
                Err(err) if err.kind() == std::io::ErrorKind::PermissionDenied => {
                    return Ok(sandbox_unavailable_output(format!(
                        "External crawler network isolation unavailable (Linux user/network namespaces disabled): {err}"
                    )));
                }
                Err(err) => return Err(err.into()),
            };
            let listener = match bridge.receive_listener() {
                Ok(listener) => listener,
                Err(err) => {
                    kill_process_tree(&mut child);
                    let _ = child.wait();
                    return Ok(sandbox_unavailable_output(format!(
                        "External crawler network isolation failed: {err}"
                    )));
                }
            };
            let proxy = match GuardedProxy::start_with_listener(
                listener,
                Arc::clone(&budget),
                deadline,
                cancel.clone(),
            ) {
                Ok(proxy) => proxy,
                Err(err) => {
                    kill_process_tree(&mut child);
                    let _ = child.wait();
                    return Err(err);
                }
            };
            return run_external_process(child, proxy, budget, deadline, usage, cancel);
        }
    }

    #[cfg(test)]
    if tools.allow_unsandboxed_in_tests {
        let proxy = GuardedProxy::start(Arc::clone(&budget), deadline, cancel.clone())?;
        let proxy_url = proxy.url().to_owned();
        configure_extractor_command(
            &mut command,
            &proxy_url,
            page_url,
            pass_proxy_flag,
            append_page_arg,
        );
        configure_process_group(&mut command);
        let child = match command.spawn() {
            Ok(child) => child,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                return Ok(missing_output(err.to_string()));
            }
            Err(err) => return Err(err.into()),
        };
        return run_external_process(child, proxy, budget, deadline, usage, cancel);
    }

    let _ = (
        tools,
        command,
        byte_cap,
        usage,
        pass_proxy_flag,
        append_page_arg,
    );
    Ok(sandbox_unavailable_output(
        "External crawler network isolation requires Linux user/network namespaces.",
    ))
}

#[cfg(any(target_os = "linux", test))]
fn run_external_process(
    mut child: Child,
    proxy: GuardedProxy,
    budget: Arc<ByteBudget>,
    deadline: Instant,
    usage: &mut CrawlUsage,
    cancel: &CancelToken,
) -> Result<ExternalOutput> {
    let pid = child.id();
    let cap_hit = Arc::new(AtomicBool::new(false));
    let stdout_done = Arc::new(AtomicBool::new(false));
    let stderr_done = Arc::new(AtomicBool::new(false));
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdout_budget = Arc::clone(&budget);
    let stdout_cap_hit = Arc::clone(&cap_hit);
    let stdout_done_flag = Arc::clone(&stdout_done);
    let stdout_thread = std::thread::spawn(move || match stdout_pipe {
        Some(pipe) => read_stdout_budgeted(
            pipe,
            stdout_budget,
            MAX_PAGE_BYTES as usize,
            stdout_cap_hit,
            stdout_done_flag,
        ),
        None => {
            stdout_done_flag.store(true, Ordering::Release);
            (Vec::new(), false)
        }
    });
    let stderr_done_flag = Arc::clone(&stderr_done);
    let stderr_thread = std::thread::spawn(move || match stderr_pipe {
        Some(pipe) => read_stderr_bounded(pipe, MAX_EXTERNAL_STDERR_BYTES, stderr_done_flag),
        None => {
            stderr_done_flag.store(true, Ordering::Release);
            Vec::new()
        }
    });

    let mut proxy = Some(proxy);
    #[cfg_attr(
        any(
            target_os = "linux",
            all(
                test,
                any(target_os = "android", target_os = "macos", target_os = "ios")
            )
        ),
        allow(unused_mut)
    )]
    let mut exit_status: Option<std::process::ExitStatus> = None;
    let mut leader_exited = false;
    let mut exit_seen_at: Option<Instant> = None;
    let mut killed_for_cap = false;
    let mut reaped_descendants = false;

    let abort_tree = |child: &mut Child,
                      exit_status: Option<std::process::ExitStatus>,
                      proxy: &mut Option<GuardedProxy>,
                      usage: &mut CrawlUsage| {
        // Only signal the process group while the leader has not yet been reaped
        // (so `pid`/`pgid` cannot have been reused by an unrelated process).
        if exit_status.is_none() {
            kill_process_tree(child);
            let _ = child.wait();
        }
        // Atomically freeze the shared byte budget before returning so neither
        // proxy relays nor buffered stdout reads can charge bytes afterward.
        let used = proxy
            .take()
            .map(GuardedProxy::finish)
            .unwrap_or_else(|| budget.freeze());
        usage.bytes = usage.bytes.saturating_add(used);
    };

    loop {
        if let Err(err) = cancel.check() {
            abort_tree(&mut child, exit_status, &mut proxy, usage);
            return Err(err);
        }
        if !killed_for_cap && cap_hit.load(Ordering::Acquire) {
            killed_for_cap = true;
            if exit_status.is_none() {
                // Signal the tree without reaping yet so `pid`/`pgid` stays pinned
                // until the single final reap after the loop (or inside `abort_tree`).
                kill_process_tree(&mut child);
                reaped_descendants = true;
                leader_exited = true;
                exit_seen_at = Some(Instant::now());
            }
        }
        if !leader_exited {
            #[cfg(any(
                target_os = "linux",
                all(
                    test,
                    any(target_os = "android", target_os = "macos", target_os = "ios")
                )
            ))]
            {
                // Observe leader exit without reaping yet so `pid`/`pgid` stays pinned
                // until `kill_process_group(pid)` terminates all same-group descendants.
                if child_exited_unreaped(pid) {
                    leader_exited = true;
                    exit_seen_at = Some(Instant::now());
                }
            }
            #[cfg(not(any(
                target_os = "linux",
                all(
                    test,
                    any(target_os = "android", target_os = "macos", target_os = "ios")
                )
            )))]
            {
                if let Some(status) = child.try_wait()? {
                    exit_status = Some(status);
                    leader_exited = true;
                    exit_seen_at = Some(Instant::now());
                }
            }
        }
        let pipes_closed =
            stdout_done.load(Ordering::Acquire) && stderr_done.load(Ordering::Acquire);
        if leader_exited && pipes_closed {
            break;
        }
        if let Some(exited_at) = exit_seen_at {
            if !reaped_descendants
                && exit_status.is_none()
                && exited_at.elapsed() >= DESCENDANT_PIPE_GRACE
            {
                // Reap any lingering descendants in the child's process group that
                // inherited stdout/stderr and kept the pipes open after exit.
                reaped_descendants = true;
                kill_process_group(pid);
            }
        }
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            abort_tree(&mut child, exit_status, &mut proxy, usage);
            bail!("Crawl timed out");
        }
        std::thread::sleep(left.min(EXTERNAL_POLL));
    }

    // Always clean up any remaining same-group descendants (even those with
    // redirected stdio) BEFORE reaping the leader so `pgid` is still pinned.
    if !reaped_descendants && exit_status.is_none() {
        kill_process_group(pid);
    }
    let status = match exit_status {
        Some(status) => status,
        None => child.wait()?,
    };
    let (stdout, truncated) = stdout_thread.join().unwrap_or_default();
    let stderr = stderr_thread.join().unwrap_or_default();
    let total_bytes = proxy
        .take()
        .map(GuardedProxy::finish)
        .unwrap_or_else(|| budget.freeze());
    usage.bytes = usage.bytes.saturating_add(total_bytes);
    let stderr_text = String::from_utf8_lossy(&stderr)
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .next_back()
        .unwrap_or_default()
        .to_owned();
    Ok(ExternalOutput {
        bytes: total_bytes,
        urls: extract_checked_urls(&stdout, truncated || killed_for_cap),
        succeeded: status.success() || killed_for_cap,
        missing: false,
        sandbox_unavailable: false,
        stderr: stderr_text,
    })
}

fn yt_dlp_format_selector(min_video_short_side: u32) -> String {
    let dim = if min_video_short_side > 0 {
        format!("[width>=?{min_video_short_side}][height>=?{min_video_short_side}]")
    } else {
        String::new()
    };
    let http = "[protocol^=http][protocol!*=dash][protocol!*=m3u8]";
    format!("b{dim}{http}[ext~=\"^(mp4|webm)$\"]/b{dim}{http}/bv{dim}{http}[ext~=\"^(mp4|webm)$\"]/b{dim}")
}

fn gallery_dl_command(tools: &CrawlerTools, limit: u32, site_only: bool) -> Command {
    let mut cmd = Command::new(&tools.gallery_dl_path);
    let range = format!("1-{}", limit.max(1));
    cmd.args([
        "--config-ignore",
        "--no-input",
        "--no-colors",
        "--http-timeout",
        "30",
        "--retries",
        "3",
        "--chapter-range",
        &range,
        "--range",
        &range,
        "-G",
    ]);
    if site_only {
        cmd.args(["-o", "extractor.generic=false"]);
    }
    cmd
}

fn yt_dlp_command(
    tools: &CrawlerTools,
    limit: u32,
    min_video_short_side: u32,
    site_only: bool,
) -> Command {
    let mut cmd = Command::new(&tools.yt_dlp_path);
    let format = yt_dlp_format_selector(min_video_short_side);
    cmd.args([
        "--ignore-config",
        "--no-progress",
        "--no-warnings",
        "--socket-timeout",
        "15",
        "--retries",
        "3",
        "--playlist-end",
        &limit.max(1).to_string(),
        "--format-sort",
        YT_DLP_FORMAT_SORT,
        "--format",
        &format,
        "--print",
        "%(url)s",
    ]);
    if site_only {
        cmd.args(["--use-extractors", "all,-generic"]);
    }
    cmd
}

fn custom_command(tokens: &[String], url: &Url) -> Command {
    let mut cmd = Command::new(&tokens[0]);
    let mut substituted = false;
    for arg in &tokens[1..] {
        if arg.contains("{url}") {
            substituted = true;
            cmd.arg(arg.replace("{url}", url.as_str()));
        } else {
            cmd.arg(arg);
        }
    }
    if !substituted {
        cmd.arg(url.as_str());
    }
    cmd
}

fn skip_default_external_for_test_loopback(url: &Url, tools: &CrawlerTools) -> bool {
    #[cfg(test)]
    {
        if !tools.allow_loopback_external
            && url.host_str().and_then(|host| {
                host.trim_matches(['[', ']'])
                    .parse::<std::net::IpAddr>()
                    .ok()
            }) == Some(std::net::IpAddr::V4(std::net::Ipv4Addr::LOCALHOST))
        {
            return true;
        }
    }
    let _ = (url, tools);
    false
}

fn read_html_page(
    cursor: &Cursor,
    url: &Url,
    numbered_pages: Option<usize>,
    budget: CrawlBudget,
    deadline: Instant,
    usage: &mut CrawlUsage,
    cancel: &CancelToken,
) -> Result<Page> {
    let (answered, gallery) = if is_direct_image_url(url) || is_direct_video_url(url) {
        (url.clone(), only_media(url))
    } else {
        let mut html_usage = CrawlUsage::default();
        let downloaded = download_until(
            url.clone(),
            budget,
            deadline,
            MAX_PAGE_BYTES,
            &mut html_usage,
            cancel,
        );
        usage.bytes = usage.bytes.saturating_add(html_usage.bytes);
        let (answered, bytes) = downloaded?;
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

fn merge_unique(target: &mut Vec<String>, seen: &mut HashSet<String>, incoming: Vec<String>) {
    for url in incoming {
        if seen.insert(url.clone()) {
            target.push(url);
        }
    }
}

fn finish_external_page(
    tool_label: &str,
    missing_message: String,
    empty_detail: &str,
    output: ExternalOutput,
    next: Option<Cursor>,
) -> Result<Page> {
    let _ = output.bytes;
    if output.sandbox_unavailable {
        bail!("{}", output.stderr);
    }
    if output.missing {
        bail!("{missing_message}");
    }
    if !output.succeeded && output.urls.is_empty() {
        let detail = if output.stderr.is_empty() {
            empty_detail
        } else {
            &output.stderr
        };
        bail!("{tool_label} failed: {detail}");
    }
    Ok(Page {
        originals: output.urls,
        next,
    })
}

struct NamedExternal<'a> {
    label: &'a str,
    missing_message: String,
    empty_detail: &'a str,
    pass_proxy_flag: bool,
    append_page_arg: bool,
}

fn run_named_external(
    spec: NamedExternal<'_>,
    command: Command,
    url: &Url,
    dl: Instant,
    ctx: &PageReadCtx<'_>,
    usage: &mut CrawlUsage,
    next: Option<Cursor>,
) -> Result<Page> {
    let output = run_external_extractor(
        command,
        url,
        ctx.budget.bytes,
        dl,
        usage,
        ctx.cancel,
        ctx.tools,
        spec.pass_proxy_flag,
        spec.append_page_arg,
    )?;
    finish_external_page(
        spec.label,
        spec.missing_message,
        spec.empty_detail,
        output,
        next,
    )
}

fn sub_deadline_for_step(overall: Instant, remaining_steps: u32) -> Instant {
    let now = Instant::now();
    let left = overall.saturating_duration_since(now);
    if remaining_steps <= 1 || left <= Duration::from_millis(600) {
        overall
    } else {
        now + (left / remaining_steps)
    }
}

struct PageReadCtx<'a> {
    config: &'a ControlValues,
    tools: &'a CrawlerTools,
    budget: CrawlBudget,
    cancel: &'a CancelToken,
}

/// Downloads and reads the page `cursor` points at using the pool's chosen crawler source.
fn read_page(
    cursor: &Cursor,
    url: &Url,
    numbered_pages: Option<usize>,
    ctx: &PageReadCtx<'_>,
    usage: &mut CrawlUsage,
) -> Result<Page> {
    let source = crawler_source(ctx.config)?;
    let dl = deadline(ctx.budget);
    let external_limit = ctx.budget.candidates.clamp(1, DEFAULT_EXTERNAL_LIMIT);
    let min_video_short_side = DiscoveryFilters::from_config(ctx.config).video_short_side;
    let numbered_next = || numbered_pages.and_then(|count| cursor.numbered_successor(count));

    match source {
        "html" => read_html_page(
            cursor,
            url,
            numbered_pages,
            ctx.budget,
            dl,
            usage,
            ctx.cancel,
        ),
        "gallery-dl" => run_named_external(
            NamedExternal {
                label: "gallery-dl",
                missing_message: format!(
                    "gallery-dl not found ({}). Install gallery-dl or set its path in URL Catalog plugin settings.",
                    ctx.tools.gallery_dl_path.display()
                ),
                empty_detail: "no media URLs returned",
                pass_proxy_flag: true,
                append_page_arg: true,
            },
            gallery_dl_command(ctx.tools, external_limit, false),
            url,
            dl,
            ctx,
            usage,
            numbered_next(),
        ),
        "yt-dlp" => run_named_external(
            NamedExternal {
                label: "yt-dlp",
                missing_message: format!(
                    "yt-dlp not found ({}). Install yt-dlp or set its path in URL Catalog plugin settings.",
                    ctx.tools.yt_dlp_path.display()
                ),
                empty_detail: "no media URLs returned",
                pass_proxy_flag: true,
                append_page_arg: true,
            },
            yt_dlp_command(ctx.tools, external_limit, min_video_short_side, false),
            url,
            dl,
            ctx,
            usage,
            numbered_next(),
        ),
        "custom" => {
            let tokens = custom_crawler_tokens(ctx.tools)?;
            run_named_external(
                NamedExternal {
                    label: "Custom crawler",
                    missing_message: format!("Custom crawler `{}` not found", tokens[0]),
                    empty_detail: "command exited without printing any valid URLs",
                    pass_proxy_flag: false,
                    append_page_arg: false,
                },
                custom_command(&tokens, url),
                url,
                dl,
                ctx,
                usage,
                numbered_next(),
            )
        }
        "all" => {
            if is_direct_image_url(url) || is_direct_video_url(url) {
                return read_html_page(
                    cursor,
                    url,
                    numbered_pages,
                    ctx.budget,
                    dl,
                    usage,
                    ctx.cancel,
                );
            }
            let mut originals = Vec::new();
            let mut seen = HashSet::new();
            if !skip_default_external_for_test_loopback(url, ctx.tools) {
                let steps = [
                    (gallery_dl_command(ctx.tools, external_limit, true), 3u32),
                    (
                        yt_dlp_command(ctx.tools, external_limit, min_video_short_side, true),
                        2u32,
                    ),
                ];
                for (command, remaining_steps) in steps {
                    let remaining_bytes = ctx.budget.bytes.saturating_sub(usage.bytes);
                    if remaining_bytes == 0 || Instant::now() >= dl {
                        break;
                    }
                    let step_dl = sub_deadline_for_step(dl, remaining_steps);
                    match run_external_extractor(
                        command,
                        url,
                        remaining_bytes,
                        step_dl,
                        usage,
                        ctx.cancel,
                        ctx.tools,
                        true,
                        true,
                    ) {
                        Ok(output) => {
                            if output.sandbox_unavailable {
                                break;
                            }
                            merge_unique(&mut originals, &mut seen, output.urls);
                        }
                        Err(err) if ctx.cancel.is_cancelled() => return Err(err),
                        Err(_) => {}
                    }
                }
            }
            let remaining_budget = CrawlBudget {
                bytes: ctx.budget.bytes.saturating_sub(usage.bytes),
                ..ctx.budget
            };
            match read_html_page(
                cursor,
                url,
                numbered_pages,
                remaining_budget,
                dl,
                usage,
                ctx.cancel,
            ) {
                Ok(html_page) => {
                    merge_unique(&mut originals, &mut seen, html_page.originals);
                    Ok(Page {
                        originals,
                        next: html_page.next,
                    })
                }
                Err(err) if ctx.cancel.is_cancelled() || originals.is_empty() => Err(err),
                Err(_) => Ok(Page {
                    originals,
                    next: numbered_next(),
                }),
            }
        }
        _ => unreachable!(),
    }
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
fn crawler_source(config: &ControlValues) -> Result<&'static str> {
    match config.get("crawler") {
        None => Ok("all"),
        Some(ControlValue::Text(source)) => match source.as_str() {
            "all" | "auto" | "images" | "videos" => Ok("all"),
            "gallery-dl" => Ok("gallery-dl"),
            "yt-dlp" => Ok("yt-dlp"),
            "html" => Ok("html"),
            "custom" => Ok("custom"),
            _ => anyhow::bail!("Unknown crawler source"),
        },
        _ => anyhow::bail!("Expected a crawler source"),
    }
}
pub fn enumerate(
    p: CrawlerEnumerateParams,
    cancel: &CancelToken,
) -> Result<CrawlerEnumerateResult> {
    enumerate_with_tools(p, &CrawlerTools::default(), cancel)
}
pub fn enumerate_with_tools(
    p: CrawlerEnumerateParams,
    tools: &CrawlerTools,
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
        let read_ctx = PageReadCtx {
            config: &p.pool.config,
            tools,
            budget: p.budget,
            cancel,
        };
        Arc::new(read_page(
            &cursor,
            &url,
            numbered.then_some(result.resolved_urls.len()),
            &read_ctx,
            &mut result.usage,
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
        let filters = DiscoveryFilters::from_config(&p.pool.config);
        if filters.below_minimum(false, size.width as u32, size.height as u32) {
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
        Ok(validate_with_tools(p.config, &self.tools()))
    }
    fn enumerate(
        &self,
        _: &PluginContext,
        cancel: &CancelToken,
        p: CrawlerEnumerateParams,
    ) -> Result<CrawlerEnumerateResult> {
        enumerate_with_tools(p, &self.tools(), cancel)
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
        let ControlWidget::Select { value, options, .. } = crawler else {
            panic!("expected Select widget for crawler");
        };
        assert_eq!(value, "all");
        let option_pairs: Vec<(&str, &str)> = options
            .iter()
            .map(|o| (o.value.as_str(), o.label.as_str()))
            .collect();
        assert_eq!(
            option_pairs,
            vec![
                ("all", "All"),
                ("gallery-dl", "gallery-dl"),
                ("yt-dlp", "yt-dlp"),
                ("html", "Direct HTML"),
                ("custom", "Custom"),
            ]
        );
        assert!(
            !form.widgets.iter().any(|w| w.id() == "custom_crawler"),
            "custom commands must live in local plugin settings, never pool config"
        );
        let ControlWidget::Select { detail, .. } = crawler else {
            unreachable!()
        };
        assert!(
            detail
                .as_deref()
                .is_some_and(|d| d.contains("Plugins → URL Catalog → Settings")),
            "Crawler detail should point users to plugin settings for Custom: {detail:?}"
        );
        let mut bad = config("https://example.org/");
        bad.insert("crawler".into(), ControlValue::Text("unknown".into()));
        assert!(!validate(bad).valid);
        for legacy in ["auto", "images", "videos"] {
            let mut migrated = config("https://example.org/");
            migrated.insert("crawler".into(), ControlValue::Text(legacy.into()));
            let v = validate(migrated);
            assert!(v.valid, "legacy mode {legacy} should migrate");
            assert_eq!(v.normalized["crawler"].as_text(), "all");
        }
        // Pool/catalog configs must never inject inline executable commands.
        let mut injected = config("https://example.org/");
        injected.insert("crawler".into(), ControlValue::Text("custom".into()));
        injected.insert(
            "custom_crawler".into(),
            ControlValue::Text("sh -c evil".into()),
        );
        let rejected = validate(injected);
        assert!(!rejected.valid);
        assert!(
            rejected
                .error
                .as_deref()
                .is_some_and(|e| e.contains("Plugins → URL Catalog → Settings")),
            "{:?}",
            rejected.error
        );
        // Custom without local plugin settings fails validation cleanly.
        let mut empty_custom = config("https://example.org/");
        empty_custom.insert("crawler".into(), ControlValue::Text("custom".into()));
        assert!(!validate(empty_custom.clone()).valid);
        // Malformed local custom commands fail validation cleanly.
        let bad_quote_tools = CrawlerTools {
            custom_crawler_command: Some("my-tool \"unclosed".into()),
            ..Default::default()
        };
        assert!(!validate_with_tools(empty_custom.clone(), &bad_quote_tools).valid);
        let url_as_exe_tools = CrawlerTools {
            custom_crawler_command: Some("{url}".into()),
            ..Default::default()
        };
        assert!(!validate_with_tools(empty_custom.clone(), &url_as_exe_tools).valid);
        let good_custom_tools = CrawlerTools {
            custom_crawler_command: Some("/usr/local/bin/my-crawler --urls {url}".into()),
            ..Default::default()
        };
        assert!(validate_with_tools(empty_custom, &good_custom_tools).valid);
        assert!(!form.widgets.iter().any(|w| w.id() == "min_short_side"));
        assert!(!form
            .widgets
            .iter()
            .any(|w| w.id() == "min_video_short_side"));
        assert!(!form.widgets.iter().any(|w| w.id() == "min_megapixels"));
        assert!(form.visible_when.contains_key("page_start"));
        let mut input = config("https://example.org/*?q={query}");
        input.insert("page_end".into(), ControlValue::Number(5.));
        input.insert("page_step".into(), ControlValue::Number(2.));
        let v = validate(input);
        assert!(v.valid && v.uses_query);
        assert_eq!(v.normalized["min_short_side"].as_number(), Some(1024.));
        assert_eq!(v.normalized["min_video_short_side"].as_number(), Some(480.));
        assert_eq!(v.normalized["min_megapixels"].as_number(), Some(1.5));
        assert_eq!(v.normalized["crawler"].as_text(), "all");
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
    fn discovery_finds_direct_video_files_and_supports_crawler_sources() {
        let Some(clip) = mp4_bytes(64, 64) else {
            return;
        };
        let served = clip.clone();
        let site = Site::new(move |path| match path {
            "/g" => ok("<img src='/one.jpg'><video src='/clip.mp4'></video>"),
            "/clip.mp4" => ok(served.clone()),
            _ => panic!("unexpected {path}"),
        });
        let mut listed = config(&site.url("/g"));
        listed.insert("crawler".into(), ControlValue::Text("html".into()));
        listed.insert("min_video_short_side".into(), ControlValue::Number(32.));
        let replies = crawl(&listed, 50);
        assert_eq!(paths(&replies), ["/one.jpg", "/clip.mp4"]);
        // A direct video URL is a candidate without downloading a page.
        assert_eq!(
            paths(&crawl(&config(&site.url("/clip.mp4")), 50)),
            ["/clip.mp4"]
        );

        let scratch = tempfile::tempdir().unwrap();
        let cancel = CancelToken::default();
        std::fs::create_dir_all(scratch.path().join(DISCOVERY_TRANSFER).join("fetch-1")).unwrap();
        let fetched = fetch(
            scratch.path(),
            CrawlerFetchParams {
                pool: pool(listed),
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
        .unwrap();
        assert!(
            matches!(fetched, CrawlerFetchResult::Fetched { .. }),
            "direct HTML crawler should transfer video for host verification"
        );
        assert_eq!(site.requests(), 2);
    }

    #[cfg(unix)]
    #[test]
    fn discovery_runs_gallery_dl_yt_dlp_custom_and_all_sources() {
        use std::os::unix::fs::PermissionsExt;

        let site = Site::new(|path| match path {
            "/g" => ok("<img src='/html.png'>"),
            _ => panic!("unexpected {path}"),
        });
        let dir = tempfile::tempdir().unwrap();
        let write_script = |name: &str, body: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
            let mut perms = std::fs::metadata(&path).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&path, perms).unwrap();
            path
        };

        let fake_gallery_dl = write_script(
            "fake-gallery-dl",
            &format!(
                concat!(
                    "resolved=0\n",
                    "has_proxy=0\n",
                    "has_chapter=0\n",
                    "for arg in \"$@\"; do\n",
                    "  [ \"$arg\" = \"-G\" ] && resolved=1\n",
                    "  [ \"$arg\" = \"--proxy\" ] && has_proxy=1\n",
                    "  [ \"$arg\" = \"--chapter-range\" ] && has_chapter=1\n",
                    "done\n",
                    "if [ \"$has_proxy\" -ne 1 ] || [ \"$has_chapter\" -ne 1 ] || [ -z \"$HTTP_PROXY\" ]; then exit 3; fi\n",
                    "if [ \"$resolved\" -eq 1 ]; then\n",
                    "  echo '{}'\n",
                    "  echo 'http://10.0.0.1/private.jpg'\n",
                    "  echo '| fallback'\n",
                    "else\n",
                    "  echo '{}'\n",
                    "fi\n"
                ),
                site.url("/gdl.jpg"),
                site.url("/child-gallery-page")
            ),
        );
        let fake_yt_dlp = write_script(
            "fake-yt-dlp",
            &format!(
                concat!(
                    "echo \"$*\" | grep -q -- '--proxy' || exit 3\n",
                    "echo \"$*\" | grep -q -- '--format-sort' || exit 4\n",
                    "echo \"$*\" | grep -q -- 'width>=?2160' || exit 5\n",
                    "echo '{}'\n"
                ),
                site.url("/yt.mp4")
            ),
        );
        let fake_custom = write_script(
            "fake-custom",
            &format!(
                "[ -n \"$HTTP_PROXY\" ] || exit 3\necho '{}'\nprintf '%s\\n' \"$@\" | grep -q '/g' || exit 2\n",
                site.url("/custom.webp")
            ),
        );
        let allow_unsandboxed = !transport::linux_netns_available();
        let tools = CrawlerTools {
            gallery_dl_path: fake_gallery_dl,
            yt_dlp_path: fake_yt_dlp,
            custom_crawler_command: Some(format!("'{}' --url {{url}}", fake_custom.display())),
            allow_loopback_external: true,
            allow_unsandboxed_in_tests: allow_unsandboxed,
        };

        let run_source = |source: &str, run_tools: &CrawlerTools| {
            let mut cfg = config(&site.url("/g"));
            cfg.insert("crawler".into(), ControlValue::Text(source.into()));
            cfg.insert("min_video_short_side".into(), ControlValue::Number(2160.));
            enumerate_with_tools(params(&cfg, None, 50), run_tools, &CancelToken::default())
        };

        let gdl = run_source("gallery-dl", &tools).unwrap();
        assert_eq!(paths(&[gdl]), ["/gdl.jpg"]);

        let yt = run_source("yt-dlp", &tools).unwrap();
        assert_eq!(paths(&[yt]), ["/yt.mp4"]);

        let custom = run_source("custom", &tools).unwrap();
        assert_eq!(paths(&[custom]), ["/custom.webp"]);

        let all = run_source("all", &tools).unwrap();
        assert_eq!(paths(&[all]), ["/gdl.jpg", "/yt.mp4", "/html.png"]);

        // Format selector respects video floor and sorts resolution before container.
        let fmt_4k = yt_dlp_format_selector(2160);
        assert!(fmt_4k.contains("[width>=?2160][height>=?2160]"));
        assert!(fmt_4k.contains("^(mp4|webm)$"));

        let missing_tools = CrawlerTools {
            gallery_dl_path: dir.path().join("does-not-exist"),
            yt_dlp_path: dir.path().join("also-missing"),
            custom_crawler_command: None,
            allow_loopback_external: true,
            allow_unsandboxed_in_tests: allow_unsandboxed,
        };
        let mut gdl_cfg = config(&site.url("/g"));
        gdl_cfg.insert("crawler".into(), ControlValue::Text("gallery-dl".into()));
        let err = enumerate_with_tools(
            params(&gdl_cfg, None, 50),
            &missing_tools,
            &CancelToken::default(),
        )
        .unwrap_err();
        assert!(err.to_string().contains("gallery-dl not found"), "{err}");

        // Cancellation reaps the entire process group including grandchildren holding stdout.
        let slow = write_script("slow-crawler", "(sleep 30) & wait");
        let slow_tools = CrawlerTools {
            custom_crawler_command: Some(format!("'{}'", slow.display())),
            ..tools.clone()
        };
        let cancel = CancelToken::default();
        let canceller = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(80));
            canceller.cancel();
        });
        let started = Instant::now();
        let mut slow_cfg = config(&site.url("/g"));
        slow_cfg.insert("crawler".into(), ControlValue::Text("custom".into()));
        let err =
            enumerate_with_tools(params(&slow_cfg, None, 50), &slow_tools, &cancel).unwrap_err();
        assert!(
            err.downcast_ref::<spatial_sdk::RpcFailure>()
                .is_some_and(|f| f.code == spatial_sdk::protocol::RpcError::CANCELLED),
            "{err}"
        );
        assert!(started.elapsed() < Duration::from_secs(2));

        // Truncated final line when stdout hits the byte cap is dropped rather than parsed.
        let full_first = site.url("/complete.jpg");
        let partial_second = site.url("/truncated-url-should-not-pass.jpg");
        let noisy = write_script(
            "noisy-crawler",
            &format!("printf '%s\\n%s\\n' '{}' '{}'", full_first, partial_second),
        );
        let noisy_tools = CrawlerTools {
            custom_crawler_command: Some(format!("'{}'", noisy.display())),
            ..tools.clone()
        };
        let mut cap_cfg = config(&site.url("/g"));
        cap_cfg.insert("crawler".into(), ControlValue::Text("custom".into()));
        let mut cap_params = params(&cap_cfg, None, 50);
        cap_params.budget.bytes = (full_first.len() + 1 + 14) as u64;
        let capped =
            enumerate_with_tools(cap_params, &noisy_tools, &CancelToken::default()).unwrap();
        assert_eq!(paths(&[capped]), ["/complete.jpg"]);

        // Descendant holding stdout/stderr open after parent exits is reaped within deadline.
        let orphan_pipe = write_script(
            "orphan-pipe-crawler",
            &format!(
                "echo '{}'\n(sleep 30) &\nexit 0",
                site.url("/after-exit.jpg")
            ),
        );
        let orphan_tools = CrawlerTools {
            custom_crawler_command: Some(format!("'{}'", orphan_pipe.display())),
            ..tools.clone()
        };
        let mut orphan_cfg = config(&site.url("/g"));
        orphan_cfg.insert("crawler".into(), ControlValue::Text("custom".into()));
        let mut orphan_params = params(&orphan_cfg, None, 50);
        orphan_params.budget.millis = 2_000;
        let started = Instant::now();
        let orphan_reply =
            enumerate_with_tools(orphan_params, &orphan_tools, &CancelToken::default()).unwrap();
        assert!(started.elapsed() < Duration::from_secs(1));
        assert_eq!(paths(&[orphan_reply]), ["/after-exit.jpg"]);

        // `All` mode honors a single absolute deadline and preserves failed HTML byte usage.
        let stalled_html =
            Site::new(|_| b"HTTP/1.1 200 OK\r\nContent-Length: 100\r\n\r\nstart".to_vec());
        let quick_gdl = write_script(
            "quick-gdl",
            &format!("echo '{}'\n", stalled_html.url("/from-gdl.jpg")),
        );
        let all_tools = CrawlerTools {
            gallery_dl_path: quick_gdl,
            yt_dlp_path: dir.path().join("missing-yt-dlp"),
            custom_crawler_command: None,
            allow_loopback_external: true,
            allow_unsandboxed_in_tests: allow_unsandboxed,
        };
        let mut all_cfg = config(&stalled_html.url("/g"));
        all_cfg.insert("crawler".into(), ControlValue::Text("all".into()));
        let mut all_params = params(&all_cfg, None, 50);
        all_params.budget.millis = 400;
        let started = Instant::now();
        let all_reply =
            enumerate_with_tools(all_params, &all_tools, &CancelToken::default()).unwrap();
        assert!(started.elapsed() < Duration::from_secs(2));
        assert_eq!(paths(std::slice::from_ref(&all_reply)), ["/from-gdl.jpg"]);
        assert!(
            all_reply.usage.bytes >= (stalled_html.url("/from-gdl.jpg").len() + 1 + 5) as u64,
            "expected stdout + failed HTML bytes in usage, got {}",
            all_reply.usage.bytes
        );

        let plugin = spatial_plugin_url_catalog::UrlCatalogPlugin::new();
        let configured = Crawler::with_plugin(plugin);
        let from_settings = configured.tools();
        assert_eq!(from_settings.gallery_dl_path, PathBuf::from("gallery-dl"));
        assert_eq!(from_settings.yt_dlp_path, PathBuf::from("yt-dlp"));
        assert_eq!(from_settings.custom_crawler_command, None);
    }

    #[cfg(unix)]
    #[test]
    fn external_crawler_enforces_shared_byte_budget_and_linux_netns_egress() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let write_script = |name: &str, body: &str| {
            let path = dir.path().join(name);
            std::fs::write(&path, format!("#!/bin/sh\n{body}\n")).unwrap();
            let mut perms = std::fs::metadata(&path).unwrap().permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(&path, perms).unwrap();
            path
        };

        // 1. Combined proxy response + stdout URL in the same call never exceeds `budget.bytes`.
        let one_shot = TcpListener::bind("127.0.0.1:0").unwrap();
        let one_shot_addr = one_shot.local_addr().unwrap();
        let one_shot_thread = std::thread::spawn(move || {
            if let Ok((mut conn, _)) = one_shot.accept() {
                let mut req = [0u8; 1024];
                let _ = conn.read(&mut req);
                let _ = conn.write_all(&ok("x".repeat(160)));
            }
        });
        let media_url = format!("http://{one_shot_addr}/within-budget.jpg");
        let meta_url = format!("http://{one_shot_addr}/meta");
        let budget_script = write_script(
            "budget-crawler",
            &format!(
                concat!(
                    "python3 -c 'import os, socket, urllib.parse\n",
                    "p = urllib.parse.urlparse(os.environ[\"HTTP_PROXY\"])\n",
                    "s = socket.create_connection((p.hostname, p.port), timeout=2)\n",
                    "s.sendall(b\"GET {meta_url} HTTP/1.1\\r\\nHost: 127.0.0.1\\r\\n\\r\\n\")\n",
                    "while s.recv(1024): pass\n",
                    "s.close()\n",
                    "' || exit 4\n",
                    "printf '%s\\n%s\\n' '{media_url}' 'http://example.org/extra-overflow-ignored.jpg'\n"
                ),
                meta_url = meta_url,
                media_url = media_url,
            ),
        );
        let allow_unsandboxed = !transport::linux_netns_available();
        let tools = CrawlerTools {
            custom_crawler_command: Some(format!("'{}'", budget_script.display())),
            allow_loopback_external: true,
            allow_unsandboxed_in_tests: allow_unsandboxed,
            ..Default::default()
        };
        let mut cfg = config(&format!("http://{one_shot_addr}/g"));
        cfg.insert("crawler".into(), ControlValue::Text("custom".into()));
        let cap = 265u64;
        let mut req = params(&cfg, None, 50);
        req.budget.bytes = cap;
        let reply = enumerate_with_tools(req, &tools, &CancelToken::default()).unwrap();
        let _ = one_shot_thread.join();
        assert!(
            reply.usage.bytes <= cap,
            "combined proxy + stdout usage {} exceeded cap {cap}",
            reply.usage.bytes
        );
        assert_eq!(paths(&[reply]), ["/within-budget.jpg"]);

        // 2. Writing >64 KiB to stderr never kills an extractor with SIGPIPE, and a
        //    same-group background descendant with redirected stdio is reaped on normal exit.
        let pid_file = dir.path().join("descendant.pid");
        let noisy_stderr_script = write_script(
            "noisy-stderr-and-descendant",
            &format!(
                concat!(
                    "sleep 30 >/dev/null 2>&1 </dev/null &\n",
                    "echo $! > '{pid_file}'\n",
                    "python3 -c 'import sys; sys.stderr.write(\"w\" * 100000); sys.stderr.flush()' && printf '%s\\n' '{media_url}'\n"
                ),
                pid_file = pid_file.display(),
                media_url = media_url,
            ),
        );
        let stderr_tools = CrawlerTools {
            custom_crawler_command: Some(format!("'{}'", noisy_stderr_script.display())),
            allow_loopback_external: true,
            allow_unsandboxed_in_tests: allow_unsandboxed,
            ..Default::default()
        };
        let reply = enumerate_with_tools(
            params(&cfg, None, 50),
            &stderr_tools,
            &CancelToken::default(),
        )
        .unwrap();
        assert_eq!(paths(&[reply]), ["/within-budget.jpg"]);
        let bg_pid: i32 = std::fs::read_to_string(&pid_file)
            .unwrap()
            .trim()
            .parse()
            .unwrap();
        let deadline_dead = Instant::now() + Duration::from_secs(1);
        loop {
            unsafe extern "C" {
                fn kill(pid: i32, sig: i32) -> i32;
            }
            if unsafe { kill(bg_pid, 0) } != 0 {
                break;
            }
            assert!(
                Instant::now() < deadline_dead,
                "redirected-stdio descendant {bg_pid} survived normal crawl exit"
            );
            std::thread::sleep(Duration::from_millis(20));
        }

        // 3. On Linux with unprivileged user/network/IPC namespaces + seccomp, both child
        //    and grandchild are blocked by the kernel from direct host TCP AND filesystem
        //    Unix sockets, while $HTTP_PROXY reaches GuardedProxy (403 on private IPs).
        if transport::linux_netns_available() {
            use std::os::unix::net::UnixListener;

            let forbidden_host = TcpListener::bind("127.0.0.1:0").unwrap();
            let forbidden_port = forbidden_host.local_addr().unwrap().port();
            forbidden_host.set_nonblocking(true).unwrap();
            let unix_path = dir.path().join("host-ipc.sock");
            let forbidden_unix = UnixListener::bind(&unix_path).unwrap();
            forbidden_unix.set_nonblocking(true).unwrap();

            let probe_script = write_script(
                "netns-probe",
                &format!(
                    concat!(
                        "python3 -c 'import os, socket, subprocess, sys, urllib.parse\n",
                        "def can_direct(port):\n",
                        "    try:\n",
                        "        socket.create_connection((\"127.0.0.1\", port), timeout=0.5).close()\n",
                        "        return True\n",
                        "    except OSError:\n",
                        "        return False\n",
                        "if can_direct({forbidden_port}): sys.exit(11)\n",
                        "rc = subprocess.call([sys.executable, \"-c\", \"import socket, sys; socket.create_connection((\\\"127.0.0.1\\\", {forbidden_port}), timeout=0.5)\"], stderr=subprocess.DEVNULL)\n",
                        "if rc == 0: sys.exit(12)\n",
                        "try:\n",
                        "    u = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)\n",
                        "    u.connect(\"{unix_path}\")\n",
                        "    sys.exit(14)\n",
                        "except OSError:\n",
                        "    pass\n",
                        "rc_u = subprocess.call([sys.executable, \"-c\", \"import socket; s=socket.socket(socket.AF_UNIX, socket.SOCK_STREAM); s.connect(\\\"{unix_path}\\\")\"], stderr=subprocess.DEVNULL)\n",
                        "if rc_u == 0: sys.exit(15)\n",
                        "p = urllib.parse.urlparse(os.environ[\"HTTP_PROXY\"])\n",
                        "s = socket.create_connection((p.hostname, p.port), timeout=2)\n",
                        "s.sendall(b\"GET http://10.0.0.1/secret HTTP/1.1\\r\\nHost: 10.0.0.1\\r\\n\\r\\n\")\n",
                        "resp = s.recv(128)\n",
                        "s.close()\n",
                        "if not resp.startswith(b\"HTTP/1.1 403\"): sys.exit(13)\n",
                        "print(\"{media_url}\")\n",
                        "'\n"
                    ),
                    forbidden_port = forbidden_port,
                    unix_path = unix_path.display(),
                    media_url = media_url,
                ),
            );
            let strict_tools = CrawlerTools {
                custom_crawler_command: Some(format!("'{}'", probe_script.display())),
                allow_loopback_external: true,
                allow_unsandboxed_in_tests: false,
                ..Default::default()
            };
            let reply = enumerate_with_tools(
                params(&cfg, None, 50),
                &strict_tools,
                &CancelToken::default(),
            )
            .unwrap();
            assert_eq!(paths(&[reply]), ["/within-budget.jpg"]);
            assert!(
                forbidden_host.accept().is_err(),
                "child or grandchild bypassed isolated netns to reach host loopback"
            );
            assert!(
                forbidden_unix.accept().is_err(),
                "child or grandchild bypassed seccomp to reach host Unix socket"
            );
        }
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
        assert_eq!(v.summary, "pages 1–5 · all");

        let v = describe("https://gallery.example/new", &[("page_end", 5.)]);
        assert!(v.valid && !v.uses_query);
        assert_eq!(v.display_identity, "https://gallery.example/new");
        assert_eq!(v.summary, "follows \"next page\" links · all");

        let mut gdl = config("https://gallery.example/new");
        gdl.insert("crawler".into(), ControlValue::Text("gallery-dl".into()));
        gdl.insert("min_video_short_side".into(), ControlValue::Number(2160.));
        assert_eq!(
            validate(gdl).summary,
            "follows \"next page\" links · gallery-dl"
        );

        let mut custom = config("https://gallery.example/new");
        custom.insert("crawler".into(), ControlValue::Text("custom".into()));
        custom.insert("min_short_side".into(), ControlValue::Number(0.));
        custom.insert("min_video_short_side".into(), ControlValue::Number(0.));
        custom.insert("min_megapixels".into(), ControlValue::Number(0.));
        let custom_tools = CrawlerTools {
            custom_crawler_command: Some("/usr/local/bin/my-crawler --urls {url}".into()),
            ..Default::default()
        };
        assert_eq!(
            validate_with_tools(custom, &custom_tools).summary,
            "follows \"next page\" links · custom (my-crawler)"
        );

        let off = [
            ("min_short_side", 0.),
            ("min_video_short_side", 0.),
            ("min_megapixels", 0.),
        ];
        for (range, expected) in [
            (vec![], "page 1 · all"),
            (
                vec![("page_start", 2.), ("page_end", 3.)],
                "pages 2–3 · all",
            ),
            // Only the pages a crawl will read are promised.
            (vec![("page_end", 100.)], "pages 1–30 · all"),
            (
                vec![("page_end", 10.), ("page_step", 3.)],
                "pages 1–10, every 3 · all",
            ),
            (
                vec![("page_end", 4.), ("page_step", 3.)],
                "pages 1 and 4 · all",
            ),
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
