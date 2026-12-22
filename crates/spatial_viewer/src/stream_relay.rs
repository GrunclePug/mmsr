//! A loopback relay between ffmpeg and the web, for streamed videos.
//!
//! Video hosts behind bot protection judge a client by its TLS handshake,
//! and some refuse ffmpeg's (the common Windows builds use GnuTLS) while
//! they serve an ordinary HTTP client. So ffmpeg and ffprobe never read a
//! web stream themselves: they read `http://127.0.0.1:<port>/<token>/<path>`
//! from this relay, which fetches `<origin>/<path>` with the viewer's own
//! client and the headers the server said the host expects (its referrer,
//! cookies, user agent), and passes the answer back, byte ranges included,
//! so seeking works as it does on the host.
//!
//! The path is kept as it is under the token, so a stream playlist's
//! relative segment addresses resolve back through the relay by
//! themselves; absolute ones are rewritten to it. Tokens are random, so no
//! other local program can borrow the user's cookies through the relay.

use std::collections::HashMap;
use std::hash::{BuildHasher, Hasher, RandomState};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use reqwest::blocking::Client;
use reqwest::header::{CONTENT_LENGTH, CONTENT_RANGE, CONTENT_TYPE, RANGE};
use spatial_api::MediaInput;

/// A web host that sends nothing for this long while its data is wanted is
/// hung up on, so a stalled one cannot hold a decode forever. Time ffmpeg
/// spends not reading, as while a video is paused, does not count. ffmpeg then
/// asks for the rest a few times (see `MediaLocation::input_arguments`).
const UPSTREAM_READ_TIMEOUT: Duration = Duration::from_secs(30);
/// How long ffmpeg may take to send its request once it has connected.
const REQUEST_READ_TIMEOUT: Duration = Duration::from_secs(30);
/// The most a request from ffmpeg may send before its body, which it never
/// has.
const MAX_REQUEST_HEAD_BYTES: u64 = 64 * 1024;
/// Response headers passed back to ffmpeg as the host sent them.
const PASSED_HEADERS: [reqwest::header::HeaderName; 3] =
    [CONTENT_TYPE, CONTENT_RANGE, CONTENT_LENGTH];
/// The name of the thread that accepts ffmpeg's connections.
const ACCEPT_THREAD_NAME: &str = "stream-relay";
/// The pause after an accept fails.
const ACCEPT_RETRY_INITIAL: Duration = Duration::from_millis(5);
/// The longest pause between accepts while they keep failing.
const ACCEPT_RETRY_MAX: Duration = Duration::from_secs(1);

/// One host the relay reads for ffmpeg, and how it asks it.
#[derive(Clone, Debug, PartialEq, Eq)]
struct Origin {
    /// `https://host[:port]`.
    base: String,
    http_headers: Vec<(String, String)>,
}

/// The running relay. Cloning shares it.
#[derive(Clone)]
pub struct StreamRelay {
    port: u16,
    origins: Arc<Mutex<HashMap<String, Origin>>>,
    random: RandomState,
}

impl StreamRelay {
    /// Starts the relay on a loopback port of its own.
    pub fn start() -> std::io::Result<Self> {
        Self::start_on(TcpListener::bind("127.0.0.1:0")?, UPSTREAM_READ_TIMEOUT)
    }

    /// Starts the relay on `listener`, giving up on hosts that send nothing for
    /// `upstream_timeout`.
    fn start_on(listener: TcpListener, upstream_timeout: Duration) -> std::io::Result<Self> {
        let relay = Self {
            port: listener.local_addr()?.port(),
            origins: Arc::default(),
            random: RandomState::new(),
        };
        // The blocking client applies its timeout to the wait for the response
        // head and then to each read of the body on its own, not to the whole
        // answer. One set on the request would be a deadline for all of it.
        // Over HTTP/2 the streams of a host share one connection and its
        // window, which paused videos fill until the others look silent.
        let client = Client::builder()
            .http1_only()
            .timeout(upstream_timeout)
            .build()
            .map_err(std::io::Error::other)?;
        let serving = relay.clone();
        std::thread::Builder::new()
            .name(ACCEPT_THREAD_NAME.to_owned())
            .spawn(move || {
                let mut retry = AcceptRetry::default();
                for connection in listener.incoming() {
                    let connection = match connection {
                        Ok(connection) => connection,
                        Err(error) => {
                            let pause = retry.failed();
                            if pause.starts_run {
                                report(format_args!("accepting failed, retrying: {error}"));
                            }
                            std::thread::sleep(pause.wait);
                            continue;
                        }
                    };
                    retry.accepted();
                    let (relay, client) = (serving.clone(), client.clone());
                    // Out of threads, the connection is dropped; it must not
                    // end the accept thread, as `thread::spawn` would.
                    let spawned = std::thread::Builder::new()
                        .name("stream-relay-connection".to_owned())
                        .spawn(move || {
                            if let Err(error) = relay.serve(connection, &client) {
                                report(format_args!("{error}"));
                            }
                        });
                    if let Err(error) = spawned {
                        report(format_args!("cannot serve a connection: {error}"));
                    }
                }
            })?;
        Ok(relay)
    }

    /// The address ffmpeg reads `input` at through the relay, with no
    /// headers of its own: the relay sends them. A local path stays as it
    /// is.
    pub fn relayed(&self, input: &MediaInput) -> MediaInput {
        let Some((base, rest)) = split_origin(&input.url) else {
            return input.clone();
        };
        let token = self.token_for(Origin {
            base: base.to_owned(),
            http_headers: input.http_headers.clone(),
        });
        MediaInput {
            url: format!("http://127.0.0.1:{}/{token}{rest}", self.port),
            http_headers: Vec::new(),
        }
    }

    /// The token of `origin`, registering it the first time.
    fn token_for(&self, origin: Origin) -> String {
        let mut origins = self
            .origins
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some((token, _)) = origins.iter().find(|(_, known)| **known == origin) {
            return token.clone();
        }
        let token = (0..2)
            .map(|half| {
                let mut hasher = self.random.build_hasher();
                hasher.write_usize(origins.len());
                hasher.write_u8(half);
                format!("{:016x}", hasher.finish())
            })
            .collect::<String>();
        origins.insert(token.clone(), origin);
        token
    }

    /// Answers one ffmpeg request: fetches the address it names upstream and
    /// passes the answer back.
    fn serve(&self, connection: TcpStream, client: &Client) -> std::io::Result<()> {
        connection.set_read_timeout(Some(REQUEST_READ_TIMEOUT))?;
        let mut reader = BufReader::new(connection.try_clone()?.take(MAX_REQUEST_HEAD_BYTES));
        let mut request_line = String::new();
        reader.read_line(&mut request_line)?;
        let mut range = None;
        let mut line = String::new();
        while reader.read_line(&mut line)? > 2 {
            if let Some((name, value)) = line.split_once(':') {
                if name.trim().eq_ignore_ascii_case("range") {
                    range = Some(value.trim().to_owned());
                }
            }
            line.clear();
        }
        let mut connection = connection;
        let target = request_line.split_whitespace().nth(1).unwrap_or("/");
        let Some((origin, rest)) = self.resolve(target) else {
            return respond(&mut connection, 404, "Not Found", &[], b"unknown stream");
        };
        let mut upstream = client.get(format!("{}{rest}", origin.base));
        for (name, value) in &origin.http_headers {
            upstream = upstream.header(name.as_str(), value.as_str());
        }
        if let Some(range) = range {
            upstream = upstream.header(RANGE, range);
        }
        let mut response = match upstream.send() {
            Ok(response) => response,
            Err(error) => {
                return respond(
                    &mut connection,
                    502,
                    "Bad Gateway",
                    &[],
                    error.to_string().as_bytes(),
                )
            }
        };
        let status = response.status();
        let mut headers: Vec<(String, String)> = PASSED_HEADERS
            .iter()
            .filter_map(|name| {
                let value = response.headers().get(name)?.to_str().ok()?;
                Some((name.as_str().to_owned(), value.to_owned()))
            })
            .collect();
        let reason = status.canonical_reason().unwrap_or("");
        // A partial answer is part of a playlist, which cannot be rewritten
        // alone; ffmpeg asks for playlists whole.
        if is_playlist(rest, &headers) && status == reqwest::StatusCode::OK {
            let mut text = String::new();
            response.read_to_string(&mut text)?;
            let rewritten = self.rewrite_playlist(&text, &origin);
            headers.retain(|(name, _)| !name.eq_ignore_ascii_case("content-length"));
            return respond(
                &mut connection,
                status.as_u16(),
                reason,
                &headers,
                rewritten.as_bytes(),
            );
        }
        write_head(&mut connection, status.as_u16(), reason, &headers)?;
        std::io::copy(&mut response, &mut connection)?;
        connection.flush()
    }

    /// The origin and the rest of the address a relay path names.
    fn resolve<'a>(&self, target: &'a str) -> Option<(Origin, &'a str)> {
        let without_slash = target.strip_prefix('/')?;
        let (token, rest) = without_slash
            .find(['/', '?'])
            .map_or((without_slash, ""), |at| without_slash.split_at(at));
        let origins = self
            .origins
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        Some((origins.get(token)?.clone(), rest))
    }

    /// `playlist` with every absolute address, in a line or a `URI="..."`
    /// attribute, moved onto the relay with `origin`'s headers. Another host
    /// gets them without the cookies, which belong to `origin`'s.
    fn rewrite_playlist(&self, playlist: &str, origin: &Origin) -> String {
        let relay = |address: &str| {
            let same_host = split_origin(address).is_some_and(|(base, _)| base == origin.base);
            let http_headers = origin
                .http_headers
                .iter()
                .filter(|(name, _)| same_host || !name.eq_ignore_ascii_case("cookie"))
                .cloned()
                .collect();
            self.relayed(&MediaInput {
                url: address.to_owned(),
                http_headers,
            })
            .url
        };
        playlist
            .lines()
            .map(|line| {
                if line.starts_with('#') {
                    rewrite_uri_attributes(line, &relay)
                } else if is_absolute(line.trim()) {
                    relay(line.trim())
                } else {
                    line.to_owned()
                }
            })
            .collect::<Vec<_>>()
            .join("\n")
    }
}

/// How long the relay waits before accepting again after accepts fail.
/// Waiting keeps a failure that lasts (no file descriptors left, or Windows
/// having shut its sockets down while the viewer exits) from spinning the
/// accept thread; never giving up lets the relay serve again once the
/// failure clears (#53). A connection reset before the relay took it costs
/// one short pause.
#[derive(Debug, Default)]
struct AcceptRetry {
    /// The next pause, while accepts are failing.
    next: Option<Duration>,
}

/// A pause before the next accept.
#[derive(Debug, PartialEq, Eq)]
struct AcceptPause {
    wait: Duration,
    /// Whether the failure starts a run of them, and so is worth reporting.
    starts_run: bool,
}

impl AcceptRetry {
    /// The pause after a failed accept, twice the last one up to
    /// [`ACCEPT_RETRY_MAX`].
    fn failed(&mut self) -> AcceptPause {
        let pause = AcceptPause {
            wait: self.next.unwrap_or(ACCEPT_RETRY_INITIAL),
            starts_run: self.next.is_none(),
        };
        self.next = Some((pause.wait * 2).min(ACCEPT_RETRY_MAX));
        pause
    }

    /// Ends a run of failures.
    fn accepted(&mut self) {
        self.next = None;
    }
}

/// Writes `message` to stderr. Unlike `eprintln!`, it cannot panic, and so
/// end the accept thread, when stderr is a closed pipe.
fn report(message: std::fmt::Arguments) {
    let _ = writeln!(std::io::stderr(), "Stream relay: {message}");
}

fn is_absolute(address: &str) -> bool {
    address.starts_with("https://") || address.starts_with("http://")
}

/// `https://host[:port]` and the path and query after it.
fn split_origin(url: &str) -> Option<(&str, &str)> {
    if !is_absolute(url) {
        return None;
    }
    let after_scheme = url.find("://")? + 3;
    let path_start = url[after_scheme..]
        .find(['/', '?'])
        .map_or(url.len(), |at| after_scheme + at);
    Some(url.split_at(path_start))
}

fn is_playlist(rest: &str, headers: &[(String, String)]) -> bool {
    let path = rest.split('?').next().unwrap_or_default();
    path.to_ascii_lowercase().ends_with(".m3u8")
        || headers.iter().any(|(name, value)| {
            name.eq_ignore_ascii_case("content-type")
                && value.to_ascii_lowercase().contains("mpegurl")
        })
}

/// `line` with each absolute `URI="..."` value passed through `relay`.
fn rewrite_uri_attributes(line: &str, relay: &impl Fn(&str) -> String) -> String {
    let mut rewritten = String::with_capacity(line.len());
    let mut rest = line;
    while let Some(start) = rest.find("URI=\"") {
        let value_start = start + "URI=\"".len();
        let Some(length) = rest[value_start..].find('"') else {
            break;
        };
        let value = &rest[value_start..value_start + length];
        rewritten.push_str(&rest[..value_start]);
        if is_absolute(value) {
            rewritten.push_str(&relay(value));
        } else {
            rewritten.push_str(value);
        }
        rest = &rest[value_start + length..];
    }
    rewritten.push_str(rest);
    rewritten
}

fn write_head(
    connection: &mut TcpStream,
    status: u16,
    reason: &str,
    headers: &[(String, String)],
) -> std::io::Result<()> {
    let mut head = format!("HTTP/1.1 {status} {reason}\r\n");
    for (name, value) in headers {
        head.push_str(&format!("{name}: {value}\r\n"));
    }
    head.push_str("Accept-Ranges: bytes\r\nConnection: close\r\n\r\n");
    connection.write_all(head.as_bytes())
}

fn respond(
    connection: &mut TcpStream,
    status: u16,
    reason: &str,
    headers: &[(String, String)],
    body: &[u8],
) -> std::io::Result<()> {
    let mut headers = headers.to_vec();
    headers.push(("Content-Length".to_owned(), body.len().to_string()));
    write_head(connection, status, reason, &headers)?;
    connection.write_all(body)?;
    connection.flush()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn input(url: &str) -> MediaInput {
        MediaInput {
            url: url.to_owned(),
            http_headers: vec![("Referer".to_owned(), "https://site.example/".to_owned())],
        }
    }

    /// A web host that answers one request with `answer`, and its address.
    fn upstream(
        answer: impl FnOnce(TcpStream) + Send + 'static,
    ) -> (String, std::thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/clip.mp4", listener.local_addr().unwrap());
        let serving = std::thread::spawn(move || {
            let (connection, _) = listener.accept().unwrap();
            let mut request = BufReader::new(connection.try_clone().unwrap());
            let mut line = String::new();
            while request.read_line(&mut line).unwrap() > 2 {
                line.clear();
            }
            answer(connection);
        });
        (url, serving)
    }

    /// Waits for the host at `url` to finish, also when nobody asked it.
    fn finish(url: &str, serving: std::thread::JoinHandle<()>) {
        let address = split_origin(url).unwrap().0.strip_prefix("http://");
        let _ = TcpStream::connect(address.unwrap());
        serving.join().unwrap();
    }

    /// Asks a relay that waits `timeout` for `url`, as ffmpeg does.
    fn ask(timeout: Duration, url: &str) -> TcpStream {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let relay = StreamRelay::start_on(listener, timeout).unwrap();
        let relayed = relay.relayed(&input(url)).url;
        let path = relayed.strip_prefix(&format!("http://127.0.0.1:{}", relay.port));
        let mut connection = TcpStream::connect(("127.0.0.1", relay.port)).unwrap();
        // Only reached by a relay that never answers or never hangs up.
        connection
            .set_read_timeout(Some(Duration::from_secs(60)))
            .unwrap();
        write!(connection, "GET {} HTTP/1.1\r\n\r\n", path.unwrap()).unwrap();
        connection
    }

    fn head(length: usize) -> String {
        format!("HTTP/1.1 200 OK\r\nContent-Length: {length}\r\n\r\n")
    }

    /// The bytes of the body in a whole answer of the relay.
    fn body_length(mut connection: TcpStream) -> usize {
        let mut answer = Vec::new();
        // An answer cut off is short, whether it ends or fails.
        let _ = connection.read_to_end(&mut answer);
        let end = answer.windows(4).position(|bytes| bytes == b"\r\n\r\n");
        answer.len() - (end.expect("the answer has a head") + 4)
    }

    /// Whether `check` holds for some timeout. A busy machine can keep a live
    /// host quiet for longer than a short one, so a failure is tried again
    /// with more slack; a relay that cuts live streams off fails them all.
    fn holds_with_slack(check: impl Fn(Duration) -> bool) -> bool {
        [250, 1000, 4000, 16_000]
            .into_iter()
            .any(|timeout| check(Duration::from_millis(timeout)))
    }

    #[test]
    fn a_host_that_goes_quiet_is_dropped() {
        for sent in [String::new(), head(100), head(100) + "part of it"] {
            let (hung_up, dropped) = std::sync::mpsc::channel();
            let (url, serving) = upstream(move |mut connection| {
                connection.write_all(sent.as_bytes()).unwrap();
                // Silent, but still connected, until the relay hangs up.
                let _ = connection.read(&mut [0]);
                hung_up.send(()).unwrap();
            });
            let mut answer = Vec::new();
            ask(Duration::from_secs(1), &url)
                .read_to_end(&mut answer)
                .expect("the relay ends its answer");
            dropped
                .recv_timeout(Duration::from_secs(60))
                .expect("the relay hangs up on the host");
            serving.join().unwrap();
        }
    }

    #[test]
    fn a_slow_host_that_keeps_sending_is_not_dropped() {
        const BYTES: usize = 16;
        assert!(holds_with_slack(|timeout| {
            let (url, serving) = upstream(move |mut connection| {
                let _ = connection.write_all(head(BYTES).as_bytes());
                // Twice the timeout in all, an eighth of it between bytes.
                for _ in 0..BYTES {
                    std::thread::sleep(timeout / 8);
                    let _ = connection.write_all(b"x");
                }
            });
            let received = body_length(ask(timeout, &url));
            finish(&url, serving);
            received == BYTES
        }));
    }

    #[test]
    fn a_paused_video_is_not_dropped() {
        // More than the sockets between the host and the reader can hold,
        // sent in small pieces: Windows takes one of any size at once.
        const BYTES: usize = 64 * 1024 * 1024;
        const PIECE: usize = 64 * 1024;
        assert!(holds_with_slack(|timeout| {
            let (sent_all, all_sent) = std::sync::mpsc::channel();
            let (url, serving) = upstream(move |mut connection| {
                let _ = connection.write_all(head(BYTES).as_bytes());
                for _ in 0..BYTES / PIECE {
                    let _ = connection.write_all(&[0; PIECE]);
                }
                sent_all.send(()).unwrap();
            });
            let paused = ask(timeout, &url);
            std::thread::sleep(timeout * 2);
            let host_is_held_up = all_sent.try_recv().is_err();
            let received = body_length(paused);
            finish(&url, serving);
            println!("{timeout:?}: held up {host_is_held_up}, {received} bytes received");
            host_is_held_up && received == BYTES
        }));
    }

    /// A web host that breaks off its first answer with `video` halfway, and
    /// then sends the rest only if it `recovers`.
    fn host_that_breaks_off(video: Vec<u8>, recovers: bool) -> String {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}/clip.y4m", listener.local_addr().unwrap());
        std::thread::spawn(move || {
            for connection in listener.incoming() {
                let mut connection = connection.unwrap();
                let mut request = BufReader::new(connection.try_clone().unwrap());
                let (mut line, mut start) = (String::new(), 0);
                while request.read_line(&mut line).unwrap() > 2 {
                    if let Some(range) = line.to_ascii_lowercase().strip_prefix("range: bytes=") {
                        start = range.split('-').next().unwrap().parse().unwrap();
                    }
                    line.clear();
                }
                let (length, rest) = (video.len(), &video[start..]);
                let (head, body) = match (start, recovers) {
                    (0, _) => (head(length), &rest[..length / 2]),
                    (_, true) => {
                        let part = format!("Content-Range: bytes {start}-{}/{length}", length - 1);
                        let head = head(rest.len()).replace("200 OK", "206 Partial Content");
                        (head.replacen("\r\n", &format!("\r\n{part}\r\n"), 1), rest)
                    }
                    (_, false) => ("HTTP/1.1 502 Bad Gateway\r\n\r\n".to_owned(), &[][..]),
                };
                let _ = connection.write_all(head.as_bytes());
                let _ = connection.write_all(body);
            }
        });
        url
    }

    #[test]
    fn a_video_that_breaks_off_goes_on_or_fails_but_does_not_just_end() {
        use crate::ffmpeg_pipe::{spawn_ffmpeg_stream, StreamEnd, StreamItem};
        use crate::media_decode::MediaLocation;

        const SIDE: usize = 64;
        const FRAMES: usize = 200;
        let is_installed = std::process::Command::new("ffmpeg")
            .arg("-version")
            .output();
        if is_installed.is_err() {
            eprintln!("Skipping without ffmpeg");
            return;
        }
        let mut video = format!("YUV4MPEG2 W{SIDE} H{SIDE} F25:1 Ip A1:1 Cmono\n").into_bytes();
        for frame in 0..FRAMES {
            video.extend(b"FRAME\n");
            video.extend([frame as u8; SIDE * SIDE]);
        }
        let relay = StreamRelay::start().unwrap();
        let play = |recovers| {
            let url = host_that_breaks_off(video.clone(), recovers);
            let mut arguments =
                MediaLocation::of_input(&relay.relayed(&input(&url))).input_arguments();
            arguments.extend(["-f", "rawvideo", "-pix_fmt", "gray", "pipe:1"].map(Into::into));
            let stream =
                spawn_ffmpeg_stream("test".to_owned(), arguments, SIDE * SIDE, 4, |frame| frame);
            let mut frames = 0;
            for item in stream.unwrap().records {
                match item {
                    StreamItem::Record(_) => frames += 1,
                    StreamItem::End(end) => return (frames, end),
                }
            }
            panic!("the stream says how it ended");
        };
        assert_eq!(play(true), (FRAMES, StreamEnd::Finished));
        let (frames, end) = play(false);
        assert!((1..FRAMES).contains(&frames), "{frames}");
        assert!(matches!(end, StreamEnd::Failed(_)), "{end:?}");
    }

    /// The CPU time, in clock ticks, that the relays' accept threads have
    /// used.
    #[cfg(target_os = "linux")]
    fn accept_thread_ticks() -> u64 {
        std::fs::read_dir("/proc/self/task")
            .unwrap()
            .flatten()
            .filter(|task| {
                std::fs::read_to_string(task.path().join("comm"))
                    .is_ok_and(|name| name.trim_end() == ACCEPT_THREAD_NAME)
            })
            .filter_map(|task| std::fs::read_to_string(task.path().join("stat")).ok())
            .map(|stat| {
                // utime and stime, the 14th and 15th fields: the 12th and
                // 13th after the parenthesized name.
                let (_, after_name) = stat.rsplit_once(')').unwrap();
                let mut times = after_name.split_whitespace().skip(11);
                let mut next = || times.next().unwrap().parse::<u64>().unwrap();
                next() + next()
            })
            .sum()
    }

    /// Shutting a listening socket down makes every later accept on it fail
    /// at once on Linux, as running out of file descriptors does, or Windows
    /// shutting its sockets down while the viewer exits (#53).
    #[cfg(target_os = "linux")]
    #[test]
    fn accepts_that_keep_failing_do_not_spin_the_accept_thread() {
        use std::os::fd::AsRawFd;
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let socket = listener.try_clone().unwrap();
        let _relay = StreamRelay::start_on(listener, UPSTREAM_READ_TIMEOUT).unwrap();
        // SAFETY: `socket` owns an open descriptor for the rest of the test.
        let shut = unsafe { libc::shutdown(socket.as_raw_fd(), libc::SHUT_RDWR) };
        assert_eq!(shut, 0);
        let before = accept_thread_ticks();
        std::thread::sleep(Duration::from_millis(500));
        let used = accept_thread_ticks() - before;
        // Clock ticks are hundredths of a second. Spinning uses about all
        // 50 of the half second, less what a busy machine takes from it;
        // waiting between accepts uses none.
        assert!(
            used < 10,
            "the accept thread used {used} ticks of CPU time in half a second"
        );
    }

    #[test]
    fn failed_accepts_wait_twice_as_long_each_time_up_to_a_second() {
        let mut retry = AcceptRetry::default();
        let pauses: Vec<AcceptPause> = (0..10).map(|_| retry.failed()).collect();
        let millis: Vec<u128> = pauses.iter().map(|pause| pause.wait.as_millis()).collect();
        assert_eq!(millis, [5, 10, 20, 40, 80, 160, 320, 640, 1000, 1000]);
        // Only the first failure of a run is reported.
        assert!(pauses[0].starts_run && pauses[1..].iter().all(|pause| !pause.starts_run));

        // An accepted connection ends the run.
        retry.accepted();
        assert_eq!(
            retry.failed(),
            AcceptPause {
                wait: ACCEPT_RETRY_INITIAL,
                starts_run: true
            }
        );
    }

    #[test]
    fn a_web_address_keeps_its_path_under_a_token_and_a_file_stays_put() {
        let relay = StreamRelay::start().unwrap();
        let relayed = relay.relayed(&input("https://cdn.example.com/hls/v/index.m3u8?h=1"));
        let prefix = format!("http://127.0.0.1:{}/", relay.port);
        let rest = relayed.url.strip_prefix(&prefix).unwrap();
        let (token, path) = rest.split_at(32);
        assert_eq!(path, "/hls/v/index.m3u8?h=1");
        assert!(relayed.http_headers.is_empty());
        // The same host and headers share a token; the path resolves back.
        let again = relay.relayed(&input("https://cdn.example.com/other.mp4"));
        assert!(again.url.contains(token));
        let segment = format!("/{token}/seg-1.ts?h=1");
        let (origin, rest) = relay.resolve(&segment).unwrap();
        assert_eq!(origin.base, "https://cdn.example.com");
        assert_eq!(rest, "/seg-1.ts?h=1");
        assert!(relay.resolve("/0123/seg.ts").is_none());

        let local = input("E:/videos/clip.mp4");
        assert_eq!(relay.relayed(&local), local);
    }

    #[test]
    fn playlists_move_absolute_addresses_onto_the_relay_and_keep_relative_ones() {
        let relay = StreamRelay::start().unwrap();
        let origin = Origin {
            base: "https://cdn.example.com".to_owned(),
            http_headers: Vec::new(),
        };
        let playlist = "#EXTM3U\n#EXT-X-MAP:URI=\"init.mp4?h=1\"\n#EXT-X-KEY:METHOD=AES-128,URI=\"https://keys.example.com/k\"\nseg-1.ts\nhttps://other.example.com/seg-2.ts";
        let rewritten = relay.rewrite_playlist(playlist, &origin);
        let lines: Vec<&str> = rewritten.lines().collect();
        assert_eq!(lines[1], "#EXT-X-MAP:URI=\"init.mp4?h=1\"");
        assert!(lines[2].contains("URI=\"http://127.0.0.1:") && lines[2].ends_with("/k\""));
        assert_eq!(lines[3], "seg-1.ts");
        assert!(lines[4].starts_with("http://127.0.0.1:") && lines[4].ends_with("/seg-2.ts"));
    }

    #[test]
    fn cookies_go_only_to_the_host_they_came_from() {
        let relay = StreamRelay::start().unwrap();
        let origin = Origin {
            base: "https://cdn.example.com".to_owned(),
            http_headers: vec![
                ("Referer".to_owned(), "https://site.example/".to_owned()),
                ("Cookie".to_owned(), "session=secret".to_owned()),
            ],
        };
        let playlist = "https://cdn.example.com/seg-1.ts\nhttps://elsewhere.example/seg-2.ts";
        let rewritten = relay.rewrite_playlist(playlist, &origin);
        let headers_of = |line: &str| {
            let rest = line.strip_prefix(&format!("http://127.0.0.1:{}", relay.port));
            relay.resolve(rest.unwrap()).unwrap().0.http_headers
        };
        let lines: Vec<&str> = rewritten.lines().collect();
        assert_eq!(headers_of(lines[0]), origin.http_headers);
        assert_eq!(
            headers_of(lines[1]),
            [("Referer".to_owned(), "https://site.example/".to_owned())]
        );
    }
}
