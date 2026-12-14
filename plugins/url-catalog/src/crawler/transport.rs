//! The crawl's only way onto the network: anonymous, public addresses only,
//! and closed as soon as the host cancels.
use anyhow::{bail, ensure, Context, Result};
use reqwest::{Client, Url};
use spatial_api::{CrawlBudget, CrawlUsage};
use spatial_plugin_url_catalog::runtime;
use spatial_sdk::CancelToken;
use std::{
    net::{IpAddr, SocketAddr},
    sync::{
        atomic::{AtomicU64, AtomicUsize, Ordering},
        mpsc::{self, Receiver, RecvTimeoutError},
        Arc, Mutex,
    },
    time::{Duration, Instant},
};

const DNS_TIMEOUT: Duration = Duration::from_secs(4);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(2);
/// The longest wait for response headers, and for each further part of a body.
const SILENCE_TIMEOUT: Duration = Duration::from_secs(15);
const MAX_REDIRECTS: u32 = 5;
/// How soon a waiting call notices cancellation.
const CANCEL_POLL: Duration = Duration::from_millis(25);

const MAX_CLIENTS: usize = 64;
const CLIENT_IDLE: Duration = Duration::from_secs(60);
/// Shorter than the keep-alive of common servers (5 s and up), so that a
/// request is not sent on a connection the server is just closing.
const CONNECTION_IDLE: Duration = Duration::from_secs(4);
const MAX_IDLE_CONNECTIONS: usize = 8;

pub(super) fn public(ip: IpAddr) -> bool {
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

fn allowed(ip: IpAddr) -> bool {
    #[cfg(test)]
    if ip == IpAddr::V4(std::net::Ipv4Addr::LOCALHOST) {
        return true;
    }
    public(ip)
}

pub(super) fn check_url(url: &Url) -> Result<()> {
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

/// Threads for blocking work that nothing can interrupt. Abandoned work keeps
/// its place until it really ends, so stalls never pile up beyond `max`.
pub(super) struct Workers {
    busy: AtomicUsize,
    max: usize,
}
/// Lookups running at once. The system resolver (`getaddrinfo`) has no way to
/// be interrupted: an abandoned lookup ends at the resolver's own timeout.
static RESOLVERS: Workers = Workers::new(32);
/// Pages parsed at once. An abandoned parse ends when the page does.
pub(super) static PARSERS: Workers = Workers::new(32);

impl Workers {
    const fn new(max: usize) -> Self {
        Self {
            busy: AtomicUsize::new(0),
            max,
        }
    }

    /// Waits for a free place until `deadline` or cancellation.
    fn claim(&'static self, cancel: &CancelToken, deadline: Instant) -> Result<Place> {
        loop {
            cancel.check()?;
            // Counted before the check, so `drop` gives the place back either way.
            let others = self.busy.fetch_add(1, Ordering::AcqRel);
            let place = Place(self);
            if others < self.max {
                return Ok(place);
            }
            drop(place);
            let left = deadline.saturating_duration_since(Instant::now());
            ensure!(!left.is_zero(), "Crawl timed out");
            std::thread::sleep(left.min(CANCEL_POLL));
        }
    }
}
struct Place(&'static Workers);
impl Drop for Place {
    fn drop(&mut self) {
        self.0.busy.fetch_sub(1, Ordering::AcqRel);
    }
}

fn wait_for<T>(outcome: &Receiver<T>, cancel: &CancelToken, deadline: Instant) -> Result<T> {
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        let outcome = outcome.recv_timeout(left.min(CANCEL_POLL));
        cancel.check()?;
        match outcome {
            Ok(value) => return Ok(value),
            Err(RecvTimeoutError::Disconnected) => bail!("Crawl stopped unexpectedly"),
            Err(RecvTimeoutError::Timeout) => ensure!(!left.is_zero(), "Crawl timed out"),
        }
    }
}

/// Runs blocking `work` on its own thread and waits for it only until
/// `deadline` or cancellation. Abandoned work runs on and its outcome is
/// dropped, so this is not for connections: those go through `runtime`.
pub(super) fn abandonable<T: Send + 'static>(
    workers: &'static Workers,
    cancel: &CancelToken,
    deadline: Instant,
    work: impl FnOnce() -> T + Send + 'static,
) -> Result<T> {
    let place = workers.claim(cancel, deadline)?;
    let (reply, outcome) = mpsc::sync_channel(1);
    std::thread::Builder::new()
        .name("crawl-wait".into())
        .spawn(move || {
            let _place = place;
            // Fails only when the caller gave up on the outcome.
            let _ = reply.send(work());
        })?;
    wait_for(&outcome, cancel, deadline)
}

/// Accepts a host's addresses only if every one of them is public, so that no
/// choice among them can reach a private network.
pub(super) fn all_public(addresses: Vec<SocketAddr>) -> Result<Vec<SocketAddr>> {
    ensure!(
        !addresses.is_empty() && addresses.iter().all(|a| allowed(a.ip())),
        "Non-public network destination"
    );
    Ok(addresses)
}

fn resolve(url: &Url, cancel: &CancelToken, deadline: Instant) -> Result<Vec<SocketAddr>> {
    let host = url.clone();
    let addresses = abandonable(
        &RESOLVERS,
        cancel,
        deadline.min(Instant::now() + DNS_TIMEOUT),
        move || host.socket_addrs(|| None),
    )??;
    all_public(addresses)
}

/// Clients are shared by requests to the same host, port and validated
/// addresses. Every request resolves and validates its host again: an answer
/// that changed names another client, and a client only ever connects to the
/// addresses it was made for.
#[derive(Clone, PartialEq)]
struct Origin {
    host: String,
    port: u16,
    addresses: Vec<SocketAddr>,
}
struct Pooled {
    origin: Origin,
    client: Client,
    used: Instant,
}
/// Clients from least to most recently used.
struct Clients(Vec<Pooled>);
static CLIENTS: Mutex<Clients> = Mutex::new(Clients(Vec::new()));

impl Origin {
    fn new(url: &Url, addresses: &[SocketAddr]) -> Result<Self> {
        let mut origin = Self {
            host: url.host_str().context("Expected HTTP(S) URL")?.to_owned(),
            port: url
                .port_or_known_default()
                .context("Expected HTTP(S) URL")?,
            addresses: addresses.to_vec(),
        };
        // Resolvers rotate the order of the same answer.
        origin.addresses.sort_unstable();
        origin.addresses.dedup();
        Ok(origin)
    }
}

impl Clients {
    fn client(&mut self, origin: &Origin) -> Result<Client> {
        let pooled = match self.0.iter().position(|pooled| pooled.origin == *origin) {
            Some(index) => Pooled {
                used: Instant::now(),
                ..self.0.remove(index)
            },
            None => Pooled {
                // The URL keeps its DNS name for Host and certificate checks.
                client: Client::builder()
                    .user_agent(url_catalog::USER_AGENT)
                    .no_proxy()
                    .redirect(reqwest::redirect::Policy::none())
                    .connect_timeout(CONNECT_TIMEOUT)
                    .pool_idle_timeout(CONNECTION_IDLE)
                    .pool_max_idle_per_host(MAX_IDLE_CONNECTIONS)
                    .resolve_to_addrs(&origin.host, &origin.addresses)
                    .build()?,
                origin: origin.clone(),
                used: Instant::now(),
            },
        };
        let client = pooled.client.clone();
        self.0.push(pooled);
        let idle = self
            .0
            .partition_point(|pooled| pooled.used.elapsed() > CLIENT_IDLE);
        self.0
            .drain(..idle.max(self.0.len().saturating_sub(MAX_CLIENTS)));
        Ok(client)
    }

    /// Drops the client for `origin`, which closes its idle connections.
    /// Requests still running keep it to themselves.
    fn forget(&mut self, origin: &Origin) {
        self.0.retain(|pooled| pooled.origin != *origin);
    }
}

/// A body of at most `limit` decoded bytes.
pub(super) struct Body {
    bytes: Vec<u8>,
    limit: u64,
}
impl Body {
    pub(super) fn new(limit: u64) -> Self {
        Self {
            bytes: Vec::new(),
            limit,
        }
    }
    /// Adds `chunk`, keeping `read` at the count so far so that a failed or
    /// dropped body is still charged.
    pub(super) fn push(&mut self, chunk: &[u8], read: &AtomicU64) -> Result<()> {
        let length = self.bytes.len() as u64 + chunk.len() as u64;
        read.store(length.min(self.limit), Ordering::Release);
        ensure!(length <= self.limit, "Body exceeds crawl budget");
        self.bytes.extend_from_slice(chunk);
        Ok(())
    }
}

/// One request and its answer, without following a redirect.
async fn transfer(client: Client, url: Url, limit: u64, read: &AtomicU64) -> Result<Answer> {
    let mut response = runtime::within(SILENCE_TIMEOUT, client.get(url.clone()).send()).await?;
    if response.status().is_redirection() {
        let location = response
            .headers()
            .get(reqwest::header::LOCATION)
            .context("Missing redirect target")?;
        return Ok(Answer::Redirect(url.join(location.to_str()?)?));
    }
    ensure!(response.status().is_success(), "HTTP {}", response.status());
    ensure!(
        response.content_length().is_none_or(|n| n <= limit),
        "Body exceeds crawl budget"
    );
    let mut body = Body::new(limit);
    while let Some(chunk) = runtime::within(SILENCE_TIMEOUT, response.chunk()).await? {
        body.push(&chunk, read)?;
    }
    Ok(Answer::Body(body.bytes))
}

pub(super) fn deadline(budget: CrawlBudget) -> Instant {
    Instant::now() + Duration::from_millis(budget.millis.min(120_000))
}

enum Answer {
    Redirect(Url),
    Body(Vec<u8>),
}

/// Downloads `url`, and returns it with the address its redirects ended at.
/// Every hop is checked, resolved and pinned like the first.
pub(super) fn download(
    mut url: Url,
    budget: CrawlBudget,
    cap: u64,
    usage: &mut CrawlUsage,
    cancel: &CancelToken,
) -> Result<(Url, Vec<u8>)> {
    let deadline = deadline(budget);
    let limit = cap.min(budget.bytes);
    for _ in 0..=MAX_REDIRECTS {
        cancel.check()?;
        check_url(&url)?;
        let addresses = resolve(&url, cancel, deadline)?;
        let origin = Origin::new(&url, &addresses)?;
        let client = CLIENTS.lock().unwrap().client(&origin)?;
        let read = Arc::new(AtomicU64::new(0));
        let transfer = {
            let (url, read) = (url.clone(), Arc::clone(&read));
            runtime::start(async move { transfer(client, url, limit, &read).await })?
        };
        let answer = wait_for(&transfer.outcome, cancel, deadline);
        drop(transfer);
        usage.bytes = read.load(Ordering::Acquire);
        if cancel.is_cancelled() {
            CLIENTS.lock().unwrap().forget(&origin);
        }
        match answer?? {
            Answer::Redirect(target) => url = target,
            Answer::Body(body) => return Ok((url, body)),
        }
    }
    bail!("Too many redirects")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_private_answer_rejects_a_host() {
        let public: SocketAddr = "1.1.1.1:80".parse().unwrap();
        assert_eq!(all_public(vec![public]).unwrap(), [public]);
        for private in ["10.0.0.1:80", "[::ffff:10.0.0.1]:80", "[::1]:80"] {
            assert!(all_public(vec![public, private.parse().unwrap()]).is_err());
        }
        assert!(all_public(vec![]).is_err());
    }

    #[test]
    fn clients_are_shared_per_validated_origin_and_bounded() {
        let mut clients = Clients(Vec::new());
        let [a, b] = ["1.1.1.1:80", "1.0.0.1:80"].map(|raw| raw.parse::<SocketAddr>().unwrap());
        let url = Url::parse("http://example.org/x").unwrap();
        let mut client = |url: &Url, addresses: &[SocketAddr]| {
            let origin = Origin::new(url, addresses).unwrap();
            clients.client(&origin).unwrap();
            clients.0.len()
        };
        assert_eq!(client(&url, &[a, b]), 1);
        assert_eq!(client(&url, &[b, a]), 1);
        // A changed answer, port or name never reuses the pinned addresses.
        assert_eq!(client(&url, &[a]), 2);
        for (other, count) in [
            ("http://example.org:81/", 3),
            ("http://www.example.org/", 4),
        ] {
            assert_eq!(client(&Url::parse(other).unwrap(), &[a]), count);
        }
        for port in 1000..1000 + MAX_CLIENTS {
            let url = Url::parse(&format!("http://example.org:{port}/")).unwrap();
            client(&url, &[a]);
        }
        assert_eq!(clients.0.len(), MAX_CLIENTS);
        assert_eq!(clients.0[0].origin.port, 1000);

        for pooled in &mut clients.0 {
            pooled.used = Instant::now() - CLIENT_IDLE * 2;
        }
        let origin = Origin::new(&url, &[a]).unwrap();
        clients.client(&origin).unwrap();
        assert_eq!(clients.0.len(), 1);
        clients.forget(&origin);
        assert!(clients.0.is_empty());
    }

    #[test]
    fn a_stalled_wait_ends_on_cancel_and_on_its_deadline() {
        static STALLED: Workers = Workers::new(2);
        let stall = || std::thread::sleep(Duration::from_secs(2));
        let far = Instant::now() + Duration::from_secs(60);
        let cancel = CancelToken::default();
        let canceller = cancel.clone();
        let started = Instant::now();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(50));
            canceller.cancel();
        });
        let error = abandonable(&STALLED, &cancel, far, stall).unwrap_err();
        assert!(error.downcast_ref::<spatial_sdk::RpcFailure>().is_some());
        assert!(started.elapsed() < Duration::from_secs(1));

        let started = Instant::now();
        let soon = started + Duration::from_millis(50);
        let error = abandonable(&STALLED, &CancelToken::default(), soon, stall).unwrap_err();
        assert_eq!(error.to_string(), "Crawl timed out");
        assert!(started.elapsed() < Duration::from_secs(1));

        // Both abandoned threads still hold their places: no third one starts
        // until the first ends.
        let soon = Instant::now() + Duration::from_millis(50);
        let error = abandonable(&STALLED, &CancelToken::default(), soon, || ()).unwrap_err();
        assert_eq!(error.to_string(), "Crawl timed out");
        assert_eq!(STALLED.busy.load(Ordering::Acquire), 2);
        abandonable(&STALLED, &CancelToken::default(), far, || ()).unwrap();
    }
}
