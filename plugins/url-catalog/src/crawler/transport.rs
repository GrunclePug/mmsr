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

pub(super) fn resolve(
    url: &Url,
    cancel: &CancelToken,
    deadline: Instant,
) -> Result<Vec<SocketAddr>> {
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

/// Downloads `url` until `deadline`, returning the final URL after redirects.
/// Every hop is checked, resolved and pinned like the first.
pub(super) fn download_until(
    mut url: Url,
    budget: CrawlBudget,
    deadline: Instant,
    cap: u64,
    usage: &mut CrawlUsage,
    cancel: &CancelToken,
) -> Result<(Url, Vec<u8>)> {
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
        usage.bytes = usage.bytes.saturating_add(read.load(Ordering::Acquire));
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

/// Downloads `url`, and returns it with the address its redirects ended at.
/// Every hop is checked, resolved and pinned like the first.
pub(super) fn download(
    url: Url,
    budget: CrawlBudget,
    cap: u64,
    usage: &mut CrawlUsage,
    cancel: &CancelToken,
) -> Result<(Url, Vec<u8>)> {
    download_until(url, budget, deadline(budget), cap, usage, cancel)
}

#[cfg(target_os = "linux")]
pub(super) const ISOLATED_PROXY_PORT: u16 = 31280;

#[cfg(any(target_os = "linux", test))]
mod guarded_proxy {
    use super::{check_url, resolve, CONNECT_TIMEOUT, SILENCE_TIMEOUT};
    use anyhow::{bail, ensure, Result};
    use reqwest::Url;
    use spatial_sdk::CancelToken;
    use std::{
        io::{Read, Write},
        net::{Shutdown, SocketAddr, TcpListener, TcpStream},
        sync::{
            atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering},
            Arc,
        },
        time::{Duration, Instant},
    };

    const MAX_PROXY_CONNECTIONS: usize = 16;
    const MAX_PROXY_HEADER_BYTES: usize = 16 * 1024;
    const PROXY_POLL: Duration = Duration::from_millis(15);
    const PROXY_IO_SLICE: Duration = Duration::from_millis(100);

    const CLOSED_BIT: u64 = 1u64 << 63;

    /// Single atomic byte cap shared across `GuardedProxy` traffic and subprocess
    /// stdout capture so combined usage never exceeds the host's byte grant,
    /// rejected chunks are never charged, and `freeze()` finalizes accounting
    /// atomically before any subsequent crawl step spends the remaining grant.
    pub struct ByteBudget {
        used: AtomicU64,
        limit: u64,
    }

    impl ByteBudget {
        pub fn new(limit: u64) -> Self {
            Self {
                used: AtomicU64::new(0),
                limit: limit.min(CLOSED_BIT - 1),
            }
        }

        pub fn try_reserve(&self, n: u64) -> bool {
            let mut cur = self.used.load(Ordering::Acquire);
            loop {
                if (cur & CLOSED_BIT) != 0 {
                    return false;
                }
                let Some(next) = cur.checked_add(n) else {
                    return false;
                };
                if next > self.limit {
                    return false;
                }
                match self.used.compare_exchange_weak(
                    cur,
                    next,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return true,
                    Err(observed) => cur = observed,
                }
            }
        }

        pub fn reserve_up_to(&self, max_n: u64) -> u64 {
            let mut cur = self.used.load(Ordering::Acquire);
            loop {
                if (cur & CLOSED_BIT) != 0 {
                    return 0;
                }
                let avail = self.limit.saturating_sub(cur);
                let take = max_n.min(avail);
                if take == 0 {
                    return 0;
                }
                match self.used.compare_exchange_weak(
                    cur,
                    cur + take,
                    Ordering::AcqRel,
                    Ordering::Acquire,
                ) {
                    Ok(_) => return take,
                    Err(observed) => cur = observed,
                }
            }
        }

        /// Atomically stops all future reservations (proxy relays and stdout reader)
        /// and returns the finalized byte count.
        pub fn freeze(&self) -> u64 {
            self.used.fetch_or(CLOSED_BIT, Ordering::AcqRel) & !CLOSED_BIT
        }

        #[cfg(test)]
        pub fn used(&self) -> u64 {
            self.used.load(Ordering::Acquire) & !CLOSED_BIT
        }
    }

    struct ProxyState {
        self_addr: SocketAddr,
        shutdown: AtomicBool,
        budget: Arc<ByteBudget>,
        deadline: Instant,
        cancel: CancelToken,
        active: AtomicUsize,
    }

    impl ProxyState {
        fn stopped(&self) -> bool {
            self.shutdown.load(Ordering::Acquire)
                || self.cancel.is_cancelled()
                || Instant::now() >= self.deadline
        }

        fn charge(&self, n: u64) -> bool {
            self.budget.try_reserve(n)
        }
    }

    /// Ephemeral loopback HTTP/CONNECT egress proxy that enforces Discover's
    /// public-address, pinned-IP, anonymous-header, deadline, and byte-budget
    /// boundaries for external crawler subprocesses (`gallery-dl`, `yt-dlp`, custom).
    pub struct GuardedProxy {
        #[cfg(test)]
        url: String,
        state: Arc<ProxyState>,
        accept_thread: Option<std::thread::JoinHandle<()>>,
    }

    impl GuardedProxy {
        pub fn start_with_listener(
            listener: TcpListener,
            budget: Arc<ByteBudget>,
            deadline: Instant,
            cancel: CancelToken,
        ) -> Result<Self> {
            let self_addr = listener.local_addr()?;
            listener.set_nonblocking(true)?;
            let state = Arc::new(ProxyState {
                self_addr,
                shutdown: AtomicBool::new(false),
                budget,
                deadline,
                cancel,
                active: AtomicUsize::new(0),
            });
            let accept_state = Arc::clone(&state);
            let accept_thread = std::thread::Builder::new()
                .name("crawl-proxy".into())
                .spawn(move || proxy_accept_loop(listener, accept_state))?;
            Ok(Self {
                #[cfg(test)]
                url: format!("http://127.0.0.1:{}", self_addr.port()),
                state,
                accept_thread: Some(accept_thread),
            })
        }

        #[cfg(test)]
        pub fn start(
            budget: Arc<ByteBudget>,
            deadline: Instant,
            cancel: CancelToken,
        ) -> Result<Self> {
            let listener = TcpListener::bind("127.0.0.1:0")?;
            Self::start_with_listener(listener, budget, deadline, cancel)
        }

        #[cfg(test)]
        pub fn url(&self) -> &str {
            &self.url
        }

        #[cfg(test)]
        pub fn bytes_used(&self) -> u64 {
            self.state.budget.used()
        }

        /// Stops accepting new proxy connections, freezes the shared byte budget so
        /// no concurrent relay or pipe reader can charge additional bytes, drains
        /// active relays briefly, and returns finalized byte usage.
        pub fn finish(mut self) -> u64 {
            let finalized = self.state.budget.freeze();
            self.shutdown_now();
            finalized
        }

        fn shutdown_now(&mut self) {
            self.state.shutdown.store(true, Ordering::Release);
            if let Some(handle) = self.accept_thread.take() {
                let _ = handle.join();
            }
            let drain_until = Instant::now() + PROXY_IO_SLICE * 4;
            while self.state.active.load(Ordering::Acquire) > 0 && Instant::now() < drain_until {
                std::thread::sleep(PROXY_POLL);
            }
        }
    }

    impl Drop for GuardedProxy {
        fn drop(&mut self) {
            self.shutdown_now();
        }
    }

    fn is_retryable_io(err: &std::io::Error) -> bool {
        matches!(
            err.kind(),
            std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
        )
    }

    fn connect_validated_or_403(
        url: &Url,
        client: &TcpStream,
        state: &ProxyState,
    ) -> Option<TcpStream> {
        match connect_validated(url, state) {
            Ok(stream) => Some(stream),
            Err(_) => {
                let _ =
                    write_proxy_error(client, "403 Forbidden", "Blocked by public network policy");
                None
            }
        }
    }

    fn proxy_accept_loop(listener: TcpListener, state: Arc<ProxyState>) {
        while !state.stopped() {
            match listener.accept() {
                Ok((stream, _)) => {
                    let prev = state.active.fetch_add(1, Ordering::AcqRel);
                    if prev >= MAX_PROXY_CONNECTIONS {
                        state.active.fetch_sub(1, Ordering::AcqRel);
                        let _ = write_proxy_error(&stream, "503 Service Unavailable", "Proxy busy");
                        continue;
                    }
                    let conn_state = Arc::clone(&state);
                    let spawned = std::thread::Builder::new()
                        .name("crawl-proxy-conn".into())
                        .spawn(move || {
                            handle_proxy_connection(stream, &conn_state);
                            conn_state.active.fetch_sub(1, Ordering::AcqRel);
                        });
                    if spawned.is_err() {
                        state.active.fetch_sub(1, Ordering::AcqRel);
                    }
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(PROXY_POLL);
                }
                Err(_) => break,
            }
        }
    }

    fn write_proxy_error(mut stream: &TcpStream, status: &str, body: &str) -> std::io::Result<()> {
        let response = format!(
            "HTTP/1.1 {status}\r\nConnection: close\r\nContent-Length: {}\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(response.as_bytes())
    }

    fn read_proxy_headers(stream: &mut TcpStream, state: &ProxyState) -> Result<Vec<u8>> {
        let _ = stream.set_read_timeout(Some(PROXY_IO_SLICE));
        let mut buf = Vec::with_capacity(1024);
        let mut chunk = [0u8; 1024];
        let header_deadline = state.deadline.min(Instant::now() + SILENCE_TIMEOUT);
        while buf.len() < MAX_PROXY_HEADER_BYTES {
            if state.stopped() || Instant::now() >= header_deadline {
                bail!("Proxy request timed out");
            }
            match stream.read(&mut chunk) {
                Ok(0) => bail!("Unexpected EOF"),
                Ok(n) => {
                    let take = n.min(MAX_PROXY_HEADER_BYTES - buf.len());
                    buf.extend_from_slice(&chunk[..take]);
                    if buf.windows(4).any(|w| w == b"\r\n\r\n") {
                        return Ok(buf);
                    }
                }
                Err(err) if is_retryable_io(&err) => {}
                Err(err) => return Err(err.into()),
            }
        }
        bail!("Proxy request headers too large")
    }

    fn connect_validated(url: &Url, state: &ProxyState) -> Result<TcpStream> {
        check_url(url)?;
        let addresses = resolve(url, &state.cancel, state.deadline)?;
        let mut last_err = None;
        for addr in addresses {
            if addr == state.self_addr {
                bail!("Refused proxy self-connection");
            }
            let left = state.deadline.saturating_duration_since(Instant::now());
            ensure!(!left.is_zero() && !state.stopped(), "Crawl timed out");
            match TcpStream::connect_timeout(&addr, left.min(CONNECT_TIMEOUT)) {
                Ok(stream) => return Ok(stream),
                Err(err) => last_err = Some(err),
            }
        }
        Err(last_err
            .map(anyhow::Error::from)
            .unwrap_or_else(|| anyhow::anyhow!("Could not connect to validated host")))
    }

    fn relay_half(mut reader: TcpStream, mut writer: TcpStream, state: &ProxyState) {
        let _ = reader.set_read_timeout(Some(PROXY_IO_SLICE));
        let _ = writer.set_write_timeout(Some(PROXY_IO_SLICE));
        let mut buf = [0u8; 8192];
        while !state.stopped() {
            match reader.read(&mut buf) {
                Ok(0) => {
                    let _ = writer.shutdown(Shutdown::Write);
                    return;
                }
                Ok(n) => {
                    if !state.charge(n as u64) || writer.write_all(&buf[..n]).is_err() {
                        let _ = reader.shutdown(Shutdown::Both);
                        let _ = writer.shutdown(Shutdown::Both);
                        return;
                    }
                }
                Err(err) if is_retryable_io(&err) => {}
                Err(_) => {
                    let _ = reader.shutdown(Shutdown::Both);
                    let _ = writer.shutdown(Shutdown::Both);
                    return;
                }
            }
        }
        let _ = reader.shutdown(Shutdown::Both);
        let _ = writer.shutdown(Shutdown::Both);
    }

    fn handle_proxy_connection(mut client: TcpStream, state: &ProxyState) {
        let Ok(raw) = read_proxy_headers(&mut client, state) else {
            return;
        };
        let Some(end) = raw.windows(4).position(|w| w == b"\r\n\r\n") else {
            let _ = write_proxy_error(&client, "400 Bad Request", "Malformed request");
            return;
        };
        let Ok(head) = std::str::from_utf8(&raw[..end]) else {
            let _ = write_proxy_error(&client, "400 Bad Request", "Invalid header encoding");
            return;
        };
        let mut lines = head.split("\r\n");
        let Some(request_line) = lines.next() else {
            let _ = write_proxy_error(&client, "400 Bad Request", "Missing request line");
            return;
        };
        let mut parts = request_line.split_whitespace();
        let (Some(method), Some(target), Some(_version)) =
            (parts.next(), parts.next(), parts.next())
        else {
            let _ = write_proxy_error(&client, "400 Bad Request", "Invalid request line");
            return;
        };

        if method.eq_ignore_ascii_case("CONNECT") {
            let has_explicit_port = target
                .rsplit_once(':')
                .and_then(|(_, p)| p.parse::<u16>().ok())
                .is_some_and(|p| p > 0);
            let parsed = has_explicit_port
                .then(|| Url::parse(&format!("https://{target}/")).ok())
                .flatten()
                .filter(|u| {
                    u.port_or_known_default().is_some_and(|p| p > 0)
                        && u.path() == "/"
                        && u.query().is_none()
                        && u.fragment().is_none()
                });
            let Some(url) = parsed else {
                let _ = write_proxy_error(&client, "400 Bad Request", "Invalid CONNECT target");
                return;
            };
            let Some(upstream) = connect_validated_or_403(&url, &client, state) else {
                return;
            };
            if client
                .write_all(b"HTTP/1.1 200 Connection Established\r\n\r\n")
                .is_err()
            {
                return;
            }
            let (Ok(c_read), Ok(u_write)) = (client.try_clone(), upstream.try_clone()) else {
                return;
            };
            std::thread::scope(|scope| {
                let up_to_down = scope.spawn(|| relay_half(upstream, client, state));
                relay_half(c_read, u_write, state);
                let _ = up_to_down.join();
            });
            return;
        }

        if !matches!(method, "GET" | "HEAD") {
            let _ = write_proxy_error(&client, "405 Method Not Allowed", "Read-only proxy");
            return;
        }
        let Ok(url) = Url::parse(target) else {
            let _ = write_proxy_error(&client, "400 Bad Request", "Expected absolute URL");
            return;
        };
        let Some(mut upstream) = connect_validated_or_403(&url, &client, state) else {
            return;
        };
        let _ = upstream.set_write_timeout(Some(PROXY_IO_SLICE));
        let mut path = url.path().to_owned();
        if path.is_empty() {
            path.push('/');
        }
        if let Some(query) = url.query() {
            path.push('?');
            path.push_str(query);
        }
        let host_header = match (url.host_str(), url.port()) {
            (Some(host), Some(port)) => format!("{host}:{port}"),
            (Some(host), None) => host.to_owned(),
            _ => return,
        };
        let mut req =
            format!("{method} {path} HTTP/1.1\r\nHost: {host_header}\r\nConnection: close\r\n");
        for line in lines {
            let Some((name, value)) = line.split_once(':') else {
                continue;
            };
            let lower = name.trim().to_ascii_lowercase();
            if matches!(
                lower.as_str(),
                "host"
                    | "connection"
                    | "proxy-connection"
                    | "proxy-authorization"
                    | "keep-alive"
                    | "upgrade"
                    | "cookie"
                    | "authorization"
            ) {
                continue;
            }
            req.push_str(name.trim());
            req.push_str(": ");
            req.push_str(value.trim());
            req.push_str("\r\n");
        }
        req.push_str("\r\n");
        if upstream.write_all(req.as_bytes()).is_err() {
            return;
        }
        relay_half(upstream, client, state);
    }
}

#[cfg(any(target_os = "linux", test))]
pub(super) use guarded_proxy::{ByteBudget, GuardedProxy};

#[cfg(target_os = "linux")]
pub(super) struct IsolatedNetnsBridge {
    parent_fd: i32,
    child_fd: i32,
}

#[cfg(target_os = "linux")]
mod linux_netns {
    use super::{IsolatedNetnsBridge, ISOLATED_PROXY_PORT};
    use std::{
        ffi::c_void,
        io,
        net::TcpListener,
        os::unix::{io::FromRawFd, process::CommandExt},
        process::Command,
        sync::OnceLock,
    };

    const CLONE_NEWUSER: i32 = 0x1000_0000;
    const CLONE_NEWNET: i32 = 0x4000_0000;
    const CLONE_NEWIPC: i32 = 0x0800_0000;
    const AF_UNIX: i32 = 1;
    const AF_INET: i32 = 2;
    const AF_INET6: i32 = 10;
    const AF_NETLINK: i32 = 16;
    const SOCK_STREAM: i32 = 1;
    const SOCK_DGRAM: i32 = 2;
    const SOCK_CLOEXEC: i32 = 0x8_0000;
    const SOL_SOCKET: i32 = 1;
    const SO_REUSEADDR: i32 = 2;
    const SO_RCVTIMEO: i32 = 20;
    const SCM_RIGHTS: i32 = 1;
    const MSG_CMSG_CLOEXEC: i32 = 0x4000_0000;
    const SIOCSIFFLAGS: usize = 0x8914;
    const IFF_UP: i16 = 0x1;
    const IFF_RUNNING: i16 = 0x40;
    const O_WRONLY: i32 = 1;
    const O_CLOEXEC: i32 = 0x8_0000;
    const ENOENT: i32 = 2;
    const EACCES: u32 = 13;
    const PR_SET_SECCOMP: i32 = 22;
    const PR_SET_NO_NEW_PRIVS: i32 = 38;
    const SECCOMP_MODE_FILTER: usize = 2;
    const SYS_CLOSE_RANGE: isize = 436;
    const CLOSE_RANGE_CLOEXEC: u32 = 4;

    const BPF_LD: u16 = 0x00;
    const BPF_W: u16 = 0x00;
    const BPF_ABS: u16 = 0x20;
    const BPF_JMP: u16 = 0x05;
    const BPF_JEQ: u16 = 0x10;
    #[cfg(target_arch = "x86_64")]
    const BPF_JSET: u16 = 0x40;
    const BPF_K: u16 = 0x00;
    const BPF_RET: u16 = 0x06;
    const SECCOMP_RET_ALLOW: u32 = 0x7fff_0000;
    const SECCOMP_RET_ERRNO: u32 = 0x0005_0000;
    #[cfg(target_arch = "x86_64")]
    const X32_SYSCALL_BIT: u32 = 0x4000_0000;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct SockFilter {
        code: u16,
        jt: u8,
        jf: u8,
        k: u32,
    }

    #[repr(C)]
    struct SockFprog {
        len: u16,
        filter: *const SockFilter,
    }

    #[repr(C)]
    struct IoVec {
        iov_base: *mut c_void,
        iov_len: usize,
    }

    #[repr(C)]
    struct MsgHdr {
        msg_name: *mut c_void,
        msg_namelen: u32,
        #[cfg(target_pointer_width = "64")]
        _pad0: u32,
        msg_iov: *mut IoVec,
        #[cfg(all(target_env = "musl", target_pointer_width = "64"))]
        msg_iovlen: i32,
        #[cfg(all(target_env = "musl", target_pointer_width = "64"))]
        _pad_iov: i32,
        #[cfg(not(all(target_env = "musl", target_pointer_width = "64")))]
        msg_iovlen: usize,
        msg_control: *mut c_void,
        #[cfg(all(target_env = "musl", target_pointer_width = "64"))]
        msg_controllen: u32,
        #[cfg(all(target_env = "musl", target_pointer_width = "64"))]
        _pad_ctrl: u32,
        #[cfg(not(all(target_env = "musl", target_pointer_width = "64")))]
        msg_controllen: usize,
        msg_flags: i32,
        #[cfg(target_pointer_width = "64")]
        _pad1: i32,
    }

    #[repr(C)]
    struct CMsgHdr {
        #[cfg(all(target_env = "musl", target_pointer_width = "64"))]
        cmsg_len: u32,
        #[cfg(all(target_env = "musl", target_pointer_width = "64"))]
        _pad_len: u32,
        #[cfg(not(all(target_env = "musl", target_pointer_width = "64")))]
        cmsg_len: usize,
        cmsg_level: i32,
        cmsg_type: i32,
    }

    #[repr(C)]
    struct SockAddrIn {
        sin_family: u16,
        sin_port: u16,
        sin_addr: u32,
        sin_zero: [u8; 8],
    }

    #[repr(C)]
    struct IfReqFlags {
        ifr_name: [u8; 16],
        ifr_flags: i16,
        _pad: [u8; 22],
    }

    #[repr(C)]
    struct TimeVal {
        tv_sec: isize,
        tv_usec: isize,
    }

    unsafe extern "C" {
        fn unshare(flags: i32) -> i32;
        fn setpgid(pid: i32, pgid: i32) -> i32;
        fn geteuid() -> u32;
        fn getegid() -> u32;
        fn fork() -> i32;
        fn _exit(status: i32) -> !;
        fn waitpid(pid: i32, status: *mut i32, options: i32) -> i32;
        fn socketpair(domain: i32, ty: i32, protocol: i32, sv: *mut i32) -> i32;
        fn socket(domain: i32, ty: i32, protocol: i32) -> i32;
        fn setsockopt(fd: i32, level: i32, optname: i32, optval: *const c_void, optlen: u32)
            -> i32;
        fn bind(fd: i32, addr: *const SockAddrIn, addrlen: u32) -> i32;
        fn listen(fd: i32, backlog: i32) -> i32;
        fn ioctl(fd: i32, request: usize, ...) -> i32;
        fn sendmsg(fd: i32, msg: *const MsgHdr, flags: i32) -> isize;
        fn recvmsg(fd: i32, msg: *mut MsgHdr, flags: i32) -> isize;
        fn open(path: *const u8, flags: i32, ...) -> i32;
        fn write(fd: i32, buf: *const c_void, count: usize) -> isize;
        fn close(fd: i32) -> i32;
        fn prctl(option: i32, ...) -> i32;
        fn syscall(number: isize, ...) -> isize;
    }

    fn make_msghdr(iov: &mut IoVec, cbuf: &mut ControlBuf) -> MsgHdr {
        MsgHdr {
            msg_name: std::ptr::null_mut(),
            msg_namelen: 0,
            #[cfg(target_pointer_width = "64")]
            _pad0: 0,
            msg_iov: iov,
            #[cfg(all(target_env = "musl", target_pointer_width = "64"))]
            msg_iovlen: 1,
            #[cfg(all(target_env = "musl", target_pointer_width = "64"))]
            _pad_iov: 0,
            #[cfg(not(all(target_env = "musl", target_pointer_width = "64")))]
            msg_iovlen: 1,
            msg_control: cbuf.0.as_mut_ptr().cast(),
            #[cfg(all(target_env = "musl", target_pointer_width = "64"))]
            msg_controllen: CMSG_FD_SPACE as u32,
            #[cfg(all(target_env = "musl", target_pointer_width = "64"))]
            _pad_ctrl: 0,
            #[cfg(not(all(target_env = "musl", target_pointer_width = "64")))]
            msg_controllen: CMSG_FD_SPACE,
            msg_flags: 0,
            #[cfg(target_pointer_width = "64")]
            _pad1: 0,
        }
    }

    const fn seccomp_arch_and_socket_nr() -> Option<(u32, u32)> {
        #[cfg(target_arch = "x86_64")]
        {
            Some((0xc000_003e, 41))
        }
        #[cfg(target_arch = "aarch64")]
        {
            Some((0xc000_00b7, 198))
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            None
        }
    }

    /// Blocks unsupported syscall ABIs (including x32 on x86-64) and blocks
    /// `socket()` for every address family other than IP/netlink (so
    /// filesystem-backed `AF_UNIX`, `AF_PACKET`, `AF_VSOCK`, etc. fail with
    /// `EACCES` across the child and all descendants).
    fn install_socket_seccomp_filter() -> io::Result<()> {
        let Some((audit_arch, sys_socket)) = seccomp_arch_and_socket_nr() else {
            return Err(io::Error::new(
                io::ErrorKind::Unsupported,
                "seccomp socket filter unsupported on this architecture",
            ));
        };
        let deny = SECCOMP_RET_ERRNO | EACCES;
        let filter = [
            // 0: Load `seccomp_data.arch` (offset 4) and reject mismatched ABI.
            SockFilter {
                code: BPF_LD | BPF_W | BPF_ABS,
                jt: 0,
                jf: 0,
                k: 4,
            },
            // 1: Match expected `AUDIT_ARCH`, else deny (step 2).
            SockFilter {
                code: BPF_JMP | BPF_JEQ | BPF_K,
                jt: 1,
                jf: 0,
                k: audit_arch,
            },
            // 2: Deny unsupported arch / ABI.
            SockFilter {
                code: BPF_RET | BPF_K,
                jt: 0,
                jf: 0,
                k: deny,
            },
            // 3: Load `seccomp_data.nr` (offset 0).
            SockFilter {
                code: BPF_LD | BPF_W | BPF_ABS,
                jt: 0,
                jf: 0,
                k: 0,
            },
            // 4: On x86-64, reject x32 ABI syscalls (`nr & X32_SYSCALL_BIT != 0`)
            // which share `AUDIT_ARCH_X86_64` with native x86-64.
            #[cfg(target_arch = "x86_64")]
            SockFilter {
                code: BPF_JMP | BPF_JSET | BPF_K,
                jt: 6,
                jf: 0,
                k: X32_SYSCALL_BIT,
            },
            // 5 (4 on aarch64): Only inspect `SYS_socket`; allow other native syscalls.
            SockFilter {
                code: BPF_JMP | BPF_JEQ | BPF_K,
                jt: 0,
                jf: 4,
                k: sys_socket,
            },
            // 6: Load `seccomp_data.args[0]` low 32 bits (socket domain, offset 16).
            SockFilter {
                code: BPF_LD | BPF_W | BPF_ABS,
                jt: 0,
                jf: 0,
                k: 16,
            },
            // 7: Allow AF_INET -> jump +2 to allow (10).
            SockFilter {
                code: BPF_JMP | BPF_JEQ | BPF_K,
                jt: 2,
                jf: 0,
                k: AF_INET as u32,
            },
            // 8: Allow AF_INET6 -> jump +1 to allow (10).
            SockFilter {
                code: BPF_JMP | BPF_JEQ | BPF_K,
                jt: 1,
                jf: 0,
                k: AF_INET6 as u32,
            },
            // 9: Allow AF_NETLINK -> fall through to allow (10), else deny (11).
            SockFilter {
                code: BPF_JMP | BPF_JEQ | BPF_K,
                jt: 0,
                jf: 1,
                k: AF_NETLINK as u32,
            },
            // 10: Allow.
            SockFilter {
                code: BPF_RET | BPF_K,
                jt: 0,
                jf: 0,
                k: SECCOMP_RET_ALLOW,
            },
            // 11: Deny (`EACCES`).
            SockFilter {
                code: BPF_RET | BPF_K,
                jt: 0,
                jf: 0,
                k: deny,
            },
        ];
        let prog = SockFprog {
            len: filter.len() as u16,
            filter: filter.as_ptr(),
        };
        // SAFETY: `prctl(PR_SET_NO_NEW_PRIVS)` and `prctl(PR_SET_SECCOMP)` are
        // async-signal-safe syscalls taking a valid stack `SockFprog`.
        if unsafe { prctl(PR_SET_NO_NEW_PRIVS, 1usize, 0usize, 0usize, 0usize) } < 0 {
            return Err(io::Error::last_os_error());
        }
        if unsafe { prctl(PR_SET_SECCOMP, SECCOMP_MODE_FILTER, &raw const prog) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    /// Marks every descriptor >= 3 close-on-exec across the entire descriptor
    /// table via `close_range(CLOSE_RANGE_CLOEXEC)`, failing closed if the kernel
    /// refuses so no host file or IPC socket can leak into the exec'd extractor.
    fn mark_extra_fds_cloexec() -> io::Result<()> {
        // SAFETY: `close_range` with `CLOSE_RANGE_CLOEXEC` only sets `FD_CLOEXEC`.
        if unsafe { syscall(SYS_CLOSE_RANGE, 3u32, u32::MAX, CLOSE_RANGE_CLOEXEC) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    const fn cmsg_align(len: usize) -> usize {
        let align = std::mem::align_of::<usize>();
        (len + align - 1) & !(align - 1)
    }

    const CMSG_HDR_ALIGNED: usize = cmsg_align(std::mem::size_of::<CMsgHdr>());
    const CMSG_FD_LEN: usize = CMSG_HDR_ALIGNED + std::mem::size_of::<i32>();
    const CMSG_FD_SPACE: usize = CMSG_HDR_ALIGNED + cmsg_align(std::mem::size_of::<i32>());

    #[repr(C, align(8))]
    struct ControlBuf([u8; CMSG_FD_SPACE]);

    fn write_proc_file(path_nul: &[u8], data: &[u8], ignore_missing: bool) -> io::Result<()> {
        // SAFETY: `path_nul` is NUL-terminated and `data` is a valid byte slice.
        let fd = unsafe { open(path_nul.as_ptr(), O_WRONLY | O_CLOEXEC) };
        if fd < 0 {
            let err = io::Error::last_os_error();
            if ignore_missing && err.raw_os_error() == Some(ENOENT) {
                return Ok(());
            }
            return Err(err);
        }
        let written = unsafe { write(fd, data.as_ptr().cast(), data.len()) };
        let err = if written != data.len() as isize {
            Some(io::Error::last_os_error())
        } else {
            None
        };
        unsafe { close(fd) };
        match err {
            Some(e) => Err(e),
            None => Ok(()),
        }
    }

    fn format_id_map(id: u32) -> ([u8; 48], usize) {
        let line = format!("{id} {id} 1\n");
        let mut buf = [0u8; 48];
        let len = line.len().min(buf.len());
        buf[..len].copy_from_slice(&line.as_bytes()[..len]);
        (buf, len)
    }

    fn send_fd(sock: i32, fd: i32) -> io::Result<()> {
        let mut payload = [b'o'];
        let mut iov = IoVec {
            iov_base: payload.as_mut_ptr().cast(),
            iov_len: payload.len(),
        };
        let mut cbuf = ControlBuf([0u8; CMSG_FD_SPACE]);
        let hdr = CMsgHdr {
            #[cfg(all(target_env = "musl", target_pointer_width = "64"))]
            cmsg_len: CMSG_FD_LEN as u32,
            #[cfg(all(target_env = "musl", target_pointer_width = "64"))]
            _pad_len: 0,
            #[cfg(not(all(target_env = "musl", target_pointer_width = "64")))]
            cmsg_len: CMSG_FD_LEN,
            cmsg_level: SOL_SOCKET,
            cmsg_type: SCM_RIGHTS,
        };
        // SAFETY: `cbuf` is 8-byte aligned and sized to `CMSG_FD_SPACE`.
        unsafe {
            std::ptr::write(cbuf.0.as_mut_ptr().cast::<CMsgHdr>(), hdr);
            std::ptr::write(cbuf.0.as_mut_ptr().add(CMSG_HDR_ALIGNED).cast::<i32>(), fd);
        }
        let msg = make_msghdr(&mut iov, &mut cbuf);
        // SAFETY: `msg` points to stack-owned valid buffers for the syscall duration.
        if unsafe { sendmsg(sock, &msg, 0) } < 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    }

    fn recv_fd(sock: i32) -> io::Result<i32> {
        let timeout = TimeVal {
            tv_sec: 2,
            tv_usec: 0,
        };
        // SAFETY: `timeout` is a valid `timeval` struct.
        unsafe {
            setsockopt(
                sock,
                SOL_SOCKET,
                SO_RCVTIMEO,
                (&raw const timeout).cast(),
                std::mem::size_of::<TimeVal>() as u32,
            );
        }
        let mut payload = [0u8; 1];
        let mut iov = IoVec {
            iov_base: payload.as_mut_ptr().cast(),
            iov_len: payload.len(),
        };
        let mut cbuf = ControlBuf([0u8; CMSG_FD_SPACE]);
        let mut msg = make_msghdr(&mut iov, &mut cbuf);
        // SAFETY: `msg` points to stack-owned valid buffers; `MSG_CMSG_CLOEXEC`
        // atomically marks the received listener close-on-exec.
        let n = unsafe { recvmsg(sock, &mut msg, MSG_CMSG_CLOEXEC) };
        if n <= 0 {
            return Err(if n == 0 {
                io::Error::new(
                    io::ErrorKind::UnexpectedEof,
                    "isolated network namespace setup closed before passing proxy socket",
                )
            } else {
                io::Error::last_os_error()
            });
        }
        #[allow(clippy::unnecessary_cast)]
        if (msg.msg_controllen as usize) < CMSG_FD_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "missing SCM_RIGHTS control message from isolated netns",
            ));
        }
        // SAFETY: `cbuf` is aligned and `msg_controllen >= CMSG_FD_LEN`.
        let hdr = unsafe { std::ptr::read(cbuf.0.as_ptr().cast::<CMsgHdr>()) };
        #[allow(clippy::unnecessary_cast)]
        let cmsg_len = hdr.cmsg_len as usize;
        if hdr.cmsg_level != SOL_SOCKET || hdr.cmsg_type != SCM_RIGHTS || cmsg_len < CMSG_FD_LEN {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                "unexpected control message from isolated netns",
            ));
        }
        let fd = unsafe { std::ptr::read(cbuf.0.as_ptr().add(CMSG_HDR_ALIGNED).cast::<i32>()) };
        Ok(fd)
    }

    /// Enters an unprivileged user/network/IPC namespace, maps the caller's
    /// UID/GID, brings up `lo`, and binds the isolated loopback proxy listener.
    /// Shared by `linux_netns_available()` and `attach_isolated_netns()` so
    /// AppArmor / kernel restrictions on userns capabilities (such as Ubuntu
    /// 24.04's `apparmor_restrict_unprivileged_userns`) are detected during
    /// probing rather than failing mid-crawl.
    fn enter_isolated_netns(uid_map: &[u8], gid_map: &[u8]) -> io::Result<i32> {
        // SAFETY: async-signal-safe syscalls on stack buffers only.
        if unsafe { unshare(CLONE_NEWUSER | CLONE_NEWNET | CLONE_NEWIPC) } < 0 {
            return Err(io::Error::last_os_error());
        }
        write_proc_file(b"/proc/self/setgroups\0", b"deny", true)?;
        write_proc_file(b"/proc/self/uid_map\0", uid_map, false)?;
        write_proc_file(b"/proc/self/gid_map\0", gid_map, false)?;

        let ctl = unsafe { socket(AF_INET, SOCK_DGRAM | SOCK_CLOEXEC, 0) };
        if ctl < 0 {
            return Err(io::Error::last_os_error());
        }
        let mut ifr = IfReqFlags {
            ifr_name: [0u8; 16],
            ifr_flags: IFF_UP | IFF_RUNNING,
            _pad: [0u8; 22],
        };
        ifr.ifr_name[0] = b'l';
        ifr.ifr_name[1] = b'o';
        let ioctl_rc = unsafe { ioctl(ctl, SIOCSIFFLAGS, &mut ifr) };
        unsafe { close(ctl) };
        if ioctl_rc < 0 {
            return Err(io::Error::last_os_error());
        }

        let lst = unsafe { socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0) };
        if lst < 0 {
            return Err(io::Error::last_os_error());
        }
        let one: i32 = 1;
        unsafe {
            let _ = setsockopt(
                lst,
                SOL_SOCKET,
                SO_REUSEADDR,
                (&raw const one).cast(),
                std::mem::size_of::<i32>() as u32,
            );
        }
        let addr = SockAddrIn {
            sin_family: AF_INET as u16,
            sin_port: ISOLATED_PROXY_PORT.to_be(),
            sin_addr: u32::from_be_bytes([127, 0, 0, 1]).to_be(),
            sin_zero: [0u8; 8],
        };
        if unsafe { bind(lst, &addr, std::mem::size_of::<SockAddrIn>() as u32) } < 0
            || unsafe { listen(lst, 64) } < 0
        {
            let err = io::Error::last_os_error();
            unsafe { close(lst) };
            return Err(err);
        }
        Ok(lst)
    }

    pub fn linux_netns_available() -> bool {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            // Pre-format UID/GID map lines before fork so the child uses only
            // async-signal-safe syscalls and stack buffers.
            let (uid_map, uid_len) = format_id_map(unsafe { geteuid() });
            let (gid_map, gid_len) = format_id_map(unsafe { getegid() });
            // Probe in a short-lived single-threaded child so the current
            // multithreaded process is never modified.
            let pid = unsafe { fork() };
            if pid < 0 {
                return false;
            }
            if pid == 0 {
                let ok = match enter_isolated_netns(&uid_map[..uid_len], &gid_map[..gid_len]) {
                    Ok(lst) => {
                        unsafe { close(lst) };
                        mark_extra_fds_cloexec().is_ok() && install_socket_seccomp_filter().is_ok()
                    }
                    Err(_) => false,
                };
                unsafe { _exit(if ok { 0 } else { 1 }) };
            }
            let mut status = 0i32;
            let waited = unsafe { waitpid(pid, &mut status, 0) };
            waited == pid && (status & 0x7f) == 0 && ((status >> 8) & 0xff) == 0
        })
    }

    pub fn attach_isolated_netns(command: &mut Command) -> io::Result<IsolatedNetnsBridge> {
        let mut fds = [-1i32; 2];
        // SAFETY: `fds` points to a 2-element array of `i32`.
        if unsafe { socketpair(AF_UNIX, SOCK_STREAM | SOCK_CLOEXEC, 0, fds.as_mut_ptr()) } < 0 {
            return Err(io::Error::last_os_error());
        }
        let (parent_fd, child_fd) = (fds[0], fds[1]);
        // Pre-format UID/GID map lines before fork so `pre_exec` performs zero allocations.
        let (uid_map, uid_len) = format_id_map(unsafe { geteuid() });
        let (gid_map, gid_len) = format_id_map(unsafe { getegid() });

        // SAFETY: closure uses only async-signal-safe POSIX/Linux syscalls and stack buffers.
        unsafe {
            command.pre_exec(move || {
                let _ = close(parent_fd);
                if setpgid(0, 0) < 0 {
                    let _ = close(child_fd);
                    return Err(io::Error::last_os_error());
                }
                let lst = match enter_isolated_netns(&uid_map[..uid_len], &gid_map[..gid_len]) {
                    Ok(lst) => lst,
                    Err(err) => {
                        let _ = close(child_fd);
                        return Err(err);
                    }
                };
                let sent = send_fd(child_fd, lst);
                let _ = close(lst);
                let _ = close(child_fd);
                sent?;
                mark_extra_fds_cloexec()?;
                install_socket_seccomp_filter()
            });
        }
        Ok(IsolatedNetnsBridge {
            parent_fd,
            child_fd,
        })
    }

    impl IsolatedNetnsBridge {
        pub fn receive_listener(mut self) -> io::Result<TcpListener> {
            // Close the parent's copy of `child_fd` first so `recvmsg` sees EOF
            // immediately if the child fails before sending the socket.
            if self.child_fd >= 0 {
                unsafe { close(self.child_fd) };
                self.child_fd = -1;
            }
            let fd = recv_fd(self.parent_fd)?;
            // SAFETY: `fd` is a fresh listening TCP socket transferred over SCM_RIGHTS.
            Ok(unsafe { TcpListener::from_raw_fd(fd) })
        }
    }

    impl Drop for IsolatedNetnsBridge {
        fn drop(&mut self) {
            if self.parent_fd >= 0 {
                unsafe { close(self.parent_fd) };
                self.parent_fd = -1;
            }
            if self.child_fd >= 0 {
                unsafe { close(self.child_fd) };
                self.child_fd = -1;
            }
        }
    }
}

#[cfg(target_os = "linux")]
pub(super) use linux_netns::{attach_isolated_netns, linux_netns_available};

#[cfg(all(unix, not(target_os = "linux"), test))]
pub(super) fn linux_netns_available() -> bool {
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        io::{Read, Write},
        net::{TcpListener, TcpStream},
    };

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

    #[test]
    fn guarded_proxy_blocks_private_targets_and_charges_allowed_bytes() {
        let deadline = Instant::now() + Duration::from_secs(10);
        let budget = Arc::new(ByteBudget::new(64 * 1024));
        let proxy =
            GuardedProxy::start(Arc::clone(&budget), deadline, CancelToken::default()).unwrap();
        let proxy_addr = proxy.url().trim_start_matches("http://");

        // Private HTTP and HTTPS CONNECT targets are rejected with 403.
        for request in [
            "GET http://10.0.0.1/secret HTTP/1.1\r\nHost: 10.0.0.1\r\n\r\n",
            "GET http://169.254.169.254/latest/meta-data HTTP/1.1\r\nHost: 169.254.169.254\r\n\r\n",
            "CONNECT 10.0.0.1:443 HTTP/1.1\r\nHost: 10.0.0.1:443\r\n\r\n",
            "CONNECT [::1]:443 HTTP/1.1\r\nHost: [::1]:443\r\n\r\n",
        ] {
            let mut stream = TcpStream::connect(proxy_addr).unwrap();
            stream.write_all(request.as_bytes()).unwrap();
            let mut reply = String::new();
            stream.read_to_string(&mut reply).unwrap();
            assert!(
                reply.starts_with("HTTP/1.1 403 Forbidden"),
                "expected 403 for {request:?}, got {reply:?}"
            );
        }

        // Write methods are refused (read-only discovery proxy).
        let mut post_stream = TcpStream::connect(proxy_addr).unwrap();
        post_stream
            .write_all(b"POST http://1.1.1.1/upload HTTP/1.1\r\nHost: 1.1.1.1\r\n\r\n")
            .unwrap();
        let mut post_reply = String::new();
        post_stream.read_to_string(&mut post_reply).unwrap();
        assert!(post_reply.starts_with("HTTP/1.1 405"));

        // Allowed target (loopback under cfg(test)) forwards without Cookie and charges bytes.
        let origin = TcpListener::bind("127.0.0.1:0").unwrap();
        let origin_addr = origin.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut conn, _) = origin.accept().unwrap();
            let mut req = [0u8; 1024];
            let n = conn.read(&mut req).unwrap();
            let seen = String::from_utf8_lossy(&req[..n]).into_owned();
            conn.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 5\r\n\r\nhello")
                .unwrap();
            seen
        });
        let mut stream = TcpStream::connect(proxy_addr).unwrap();
        stream
            .write_all(
                format!(
                    "GET http://{origin_addr}/ok HTTP/1.1\r\nHost: {origin_addr}\r\nCookie: secret=1\r\n\r\n"
                )
                .as_bytes(),
            )
            .unwrap();
        let mut reply = String::new();
        stream.read_to_string(&mut reply).unwrap();
        assert!(reply.ends_with("hello"), "got {reply:?}");
        assert!(proxy.bytes_used() >= 5);
        let seen_req = server.join().unwrap();
        assert!(!seen_req.to_ascii_lowercase().contains("cookie:"));
        assert_eq!(proxy.finish(), budget.used());
    }

    #[test]
    fn byte_budget_never_exceeds_cap_or_charges_rejected_chunks() {
        let budget = ByteBudget::new(100);
        assert!(budget.try_reserve(60));
        assert_eq!(budget.used(), 60);
        // Oversized chunk is rejected without charging any bytes.
        assert!(!budget.try_reserve(41));
        assert_eq!(budget.used(), 60);
        // Exact remaining space still fits cleanly.
        assert!(budget.try_reserve(40));
        assert_eq!(budget.used(), 100);
        assert_eq!(budget.reserve_up_to(16), 0);
        assert_eq!(budget.used(), 100);

        // Once frozen, no subsequent reservation can charge additional bytes.
        let half = ByteBudget::new(100);
        assert!(half.try_reserve(25));
        assert_eq!(half.freeze(), 25);
        assert!(!half.try_reserve(1));
        assert_eq!(half.reserve_up_to(10), 0);
        assert_eq!(half.used(), 25);
    }
}
