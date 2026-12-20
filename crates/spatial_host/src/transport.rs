use std::io::{self, Read, Write};
use std::path::Path;
use std::process::{Child, Command, Stdio};
use std::sync::mpsc::{self, SyncSender};
use std::thread;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use spatial_api::PluginRuntimeKind;
use spatial_plugin_protocol::{
    read_frame, write_binary_attachment, write_json_rpc, Frame, FrameError, FrameKind,
    MemoryBudget, RpcMessage,
};

use crate::catalog::Attachments;
use crate::registry::Plugin;

const ENV_ALLOWLIST: &[&str] = &[
    "PATH",
    "HOME",
    "USERPROFILE",
    "TMPDIR",
    "TEMP",
    "LANG",
    "LC_ALL",
    "SYSTEMROOT",
    "COMSPEC",
];

const EMBEDDINGS_ENV_ALLOWLIST: &[&str] =
    &["XDG_RUNTIME_DIR", "XDG_CACHE_HOME", "MEDIA_INDEX_SOCKET"];

fn worker_environment(plugin_id: &str) -> impl Iterator<Item = &'static str> {
    let is_embeddings = plugin_id == "builtin:embeddings";
    ENV_ALLOWLIST.iter().copied().chain(
        EMBEDDINGS_ENV_ALLOWLIST
            .iter()
            .copied()
            .filter(move |_| is_embeddings),
    )
}

pub enum Event {
    Connected(SyncSender<Packet>),
    Frame(Frame),
    Log(String),
    Closed(String),
}

pub struct Packet {
    pub message: RpcMessage,
    pub attachments: Attachments,
    pub msg_id: u64,
}

pub struct Process {
    child: Child,
    #[cfg(windows)]
    _job: windows::Job,
}

impl Process {
    pub fn exited(&mut self) -> io::Result<Option<std::process::ExitStatus>> {
        self.child.try_wait()
    }
}

impl Drop for Process {
    fn drop(&mut self) {
        #[cfg(unix)]
        // The child leads a dedicated process group established before exec.
        unsafe {
            libc::kill(-(self.child.id() as i32), libc::SIGKILL);
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// Where a registration's executable may come from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Origin {
    /// The copy of a `builtin:` plugin bundled with the host, whose native
    /// executable may sit next to the host's own.
    Bundled,
    /// Anything else, including an installed update of a built-in: only its
    /// own directory.
    Installed,
}

fn resolve_builtin_sibling(plugin: &Plugin) -> Option<std::path::PathBuf> {
    if !plugin.id.is_builtin()
        || !matches!(
            plugin.manifest.runtime,
            PluginRuntimeKind::Rust | PluginRuntimeKind::Go
        )
    {
        return None;
    }
    let rel = Path::new(&plugin.manifest.entry);
    let mut components = rel.components();
    let std::path::Component::Normal(name) = components.next()? else {
        return None;
    };
    if components.next().is_some() {
        return None;
    }
    let exe_dir = std::env::current_exe().ok()?.parent()?.to_path_buf();
    let direct = exe_dir.join(name);
    if direct.is_file() {
        return direct.canonicalize().ok();
    }
    let suffix = std::env::consts::EXE_SUFFIX;
    if !suffix.is_empty() {
        let mut with_suffix = name.to_os_string();
        with_suffix.push(suffix);
        let suffixed = exe_dir.join(with_suffix);
        if suffixed.is_file() {
            return suffixed.canonicalize().ok();
        }
    }
    None
}

fn command(plugin: &Plugin, origin: Origin) -> Result<Command> {
    let relative = crate::pkgmgr::build::executable_entry(&plugin.id, &plugin.manifest)?;
    let entry = match plugin.dir.join(relative).canonicalize() {
        Ok(entry) if entry.starts_with(&plugin.dir) && entry.is_file() => entry,
        Ok(_) => bail!("Plugin entry must be a file inside its directory"),
        Err(err) if origin == Origin::Bundled => resolve_builtin_sibling(plugin)
            .with_context(|| format!("Resolve entry for {}: {err}", plugin.id))?,
        Err(err) => bail!("Resolve entry for {}: {err}", plugin.id),
    };
    let mut command = match plugin.manifest.runtime {
        PluginRuntimeKind::Rust | PluginRuntimeKind::Go => Command::new(&entry),
        PluginRuntimeKind::Python => {
            let python = if cfg!(windows) {
                ".venv/Scripts/python.exe"
            } else {
                ".venv/bin/python"
            };
            let mut command = Command::new(plugin.dir.join(python));
            command.arg(&entry);
            command
        }
        PluginRuntimeKind::Luau => {
            let mut command = Command::new(std::env::current_exe()?);
            command
                .arg("--lua-worker")
                .arg("--plugin-dir")
                .arg(&plugin.dir)
                .arg("--entry")
                .arg(&plugin.manifest.entry)
                .arg("--data-dir")
                .arg(&plugin.data_dir)
                .arg("--plugin-id")
                .arg(plugin.id.to_string())
                .arg("--alias")
                .arg(plugin.alias.as_str());
            let network = &plugin.manifest.permissions.network;
            if !network.is_empty() {
                command.arg("--allow-network");
                for host in network {
                    command.arg("--allow-host").arg(host);
                }
            }
            command
        }
        PluginRuntimeKind::Wasm => {
            bail!("Wasm plugins run in the viewer sandbox and have no host worker process")
        }
        PluginRuntimeKind::Unknown => bail!("Unsupported plugin runtime"),
    };
    command.env_clear();
    for name in worker_environment(&plugin.id.to_string()) {
        if let Some(value) = std::env::var_os(name) {
            command.env(name, value);
        }
    }
    command
        .current_dir(&plugin.dir)
        .env("SPATIAL_PLUGIN_ID", plugin.id.to_string())
        .env("SPATIAL_PLUGIN_ALIAS", plugin.alias.as_str())
        .env("SPATIAL_PLUGIN_DIR", &plugin.dir)
        .env("SPATIAL_DATA_DIR", &plugin.data_dir)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    Ok(command)
}

pub type Emit = std::sync::Arc<dyn Fn(Event) -> bool + Send + Sync>;

pub fn spawn(plugin: &Plugin, origin: Origin, emit: Emit) -> Result<Process> {
    let mut command = command(plugin, origin)?;
    let mut process = start(&mut command, emit.clone())?;
    if let Some(stdout) = process.child.stdout.take() {
        logs(stdout, "stdout", emit.clone());
    }
    if let Some(stderr) = process.child.stderr.take() {
        logs(stderr, "stderr", emit);
    }
    Ok(process)
}

#[cfg(unix)]
fn start(command: &mut Command, emit: Emit) -> Result<Process> {
    use std::os::fd::AsRawFd;
    use std::os::unix::{net::UnixStream, process::CommandExt};
    let (host, worker) = UnixStream::pair()?;
    let read = host.try_clone()?;
    host.set_write_timeout(Some(Duration::from_secs(5)))?;
    let fd = worker.as_raw_fd();
    command.env("SPATIAL_HOST_FD", fd.to_string());
    #[cfg(target_os = "linux")]
    let parent = std::process::id() as libc::pid_t;
    // All calls in this hook are async-signal-safe and affect only the child.
    unsafe {
        command.pre_exec(move || {
            if libc::setpgid(0, 0) == -1 || libc::fcntl(fd, libc::F_SETFD, 0) == -1 {
                return Err(io::Error::last_os_error());
            }
            #[cfg(target_os = "linux")]
            {
                if libc::prctl(libc::PR_SET_PDEATHSIG, libc::SIGTERM) == -1 {
                    return Err(io::Error::last_os_error());
                }
                if libc::getppid() != parent {
                    return Err(io::Error::from(io::ErrorKind::Interrupted));
                }
            }
            Ok(())
        });
    }
    let child = command.spawn()?;
    drop(worker);
    run_io(read, host, emit);
    Ok(Process { child })
}

#[cfg(windows)]
fn start(command: &mut Command, emit: Emit) -> Result<Process> {
    use std::net::TcpListener;
    use std::time::Instant;
    let listener = TcpListener::bind("127.0.0.1:0")?;
    listener.set_nonblocking(true)?;
    let token = crate::token()?;
    command
        .env("SPATIAL_HOST_ADDR", listener.local_addr()?.to_string())
        .env("SPATIAL_HOST_TOKEN", &token);
    let job = windows::Job::new()?;
    let mut child = command.spawn()?;
    if let Err(error) = job.assign(&child) {
        let _ = child.kill();
        let _ = child.wait();
        return Err(error.into());
    }
    thread::spawn(move || {
        let deadline = Instant::now() + Duration::from_secs(5);
        let connect = || -> Result<_> {
            let socket = accept::accept_plugin(&listener, &token, deadline)?;
            Ok((socket.try_clone()?, socket))
        };
        match connect() {
            Ok((read, write)) => run_io(read, write, emit),
            Err(error) => {
                emit(Event::Closed(format!("{error:#}")));
            }
        }
    });
    Ok(Process { child, _job: job })
}

/// Accepting a Windows plugin's TCP connection, which unlike a Unix socket
/// pair arrives through a listener any local program can reach.
#[cfg(any(windows, test))]
mod accept {
    use std::io::{self, Read};
    use std::net::{TcpListener, TcpStream};
    use std::thread;
    use std::time::{Duration, Instant};

    use anyhow::{anyhow, Result};
    use spatial_plugin_protocol::{FrameKind, FRAME_HEADER_BYTES};

    /// The most connections taken off the listener between two rounds of
    /// reads, so that a stream of new ones cannot keep the plugin's unread.
    const ACCEPTS_PER_ROUND: usize = 64;

    /// The connection to `listener` that authenticates with `token` by
    /// `deadline`, as a blocking socket ready for the plugin's frames.
    ///
    /// Any local program can connect too, so every connection is heard at
    /// once instead of in turn. One that fails to authenticate, or never
    /// finishes, is dropped and cannot hold up or fail the plugin's.
    pub(super) fn accept_plugin(
        listener: &TcpListener,
        token: &str,
        deadline: Instant,
    ) -> Result<TcpStream> {
        accept_with(
            || listener.accept().map(|(socket, _)| socket),
            token,
            deadline,
        )
    }

    fn accept_with(
        mut next: impl FnMut() -> io::Result<TcpStream>,
        token: &str,
        deadline: Instant,
    ) -> Result<TcpStream> {
        let mut pending: Vec<Pending> = Vec::new();
        // Kept only to explain a timeout.
        let mut accept_error = None;
        let mut failed_logins = 0;
        while Instant::now() < deadline {
            let mut progressed = false;
            for _ in 0..ACCEPTS_PER_ROUND {
                match next() {
                    Ok(socket) => {
                        progressed = true;
                        // Windows gives an accepted socket the listener's
                        // non-blocking mode; Linux, where the tests run,
                        // does not.
                        if socket.set_nonblocking(true).is_ok() {
                            pending.push(Pending {
                                socket,
                                frame: Vec::new(),
                            });
                        }
                    }
                    Err(error) if error.kind() == io::ErrorKind::WouldBlock => break,
                    // A stranger resetting before accept already popped that
                    // entry from the listen queue; keep draining this round
                    // instead of sleeping 10 ms per reset.
                    Err(error)
                        if matches!(
                            error.kind(),
                            io::ErrorKind::ConnectionReset
                                | io::ErrorKind::ConnectionAborted
                                | io::ErrorKind::Interrupted
                        ) =>
                    {
                        accept_error = Some(error);
                        progressed = true;
                    }
                    // Resource exhaustion (such as running out of sockets) or
                    // another listener error: record it and yield before
                    // retrying instead of giving up on the plugin or spinning.
                    Err(error) => {
                        accept_error = Some(error);
                        break;
                    }
                }
            }
            let mut index = 0;
            while index < pending.len() {
                match pending[index].read() {
                    Heard::Nothing => index += 1,
                    Heard::Part => {
                        progressed = true;
                        index += 1;
                    }
                    Heard::Rejected => {
                        progressed = true;
                        pending.swap_remove(index);
                    }
                    Heard::Frame => {
                        progressed = true;
                        let Pending { socket, frame } = pending.swap_remove(index);
                        if super::tcp_authenticate(&mut frame.as_slice(), token).is_ok() {
                            socket.set_nonblocking(false)?;
                            socket.set_write_timeout(Some(Duration::from_secs(5)))?;
                            return Ok(socket);
                        }
                        failed_logins += 1;
                    }
                }
            }
            if !progressed {
                thread::sleep(Duration::from_millis(10));
            }
        }
        let timed_out = match failed_logins {
            0 => "Plugin connection timed out".to_owned(),
            count => format!("Plugin connection timed out (failed logins: {count})"),
        };
        Err(match accept_error {
            Some(error) => anyhow!(error).context(timed_out),
            None => anyhow!(timed_out),
        })
    }

    /// A connection still sending what should be its authentication frame.
    struct Pending {
        socket: TcpStream,
        frame: Vec<u8>,
    }

    /// What a `Pending::read` heard from its connection.
    #[derive(Debug, PartialEq)]
    enum Heard {
        Nothing,
        /// More of the frame, but not all of it.
        Part,
        /// The whole frame has been read, and nothing past it.
        Frame,
        /// The connection closed, failed, or announced a frame that cannot
        /// be an authentication.
        Rejected,
    }

    impl Pending {
        /// Reads what has arrived of the frame. Never past its end, so the
        /// plugin's next frames stay on the socket; never more than arrived
        /// into memory, so a connection that says nothing costs nothing.
        fn read(&mut self) -> Heard {
            let mut heard = Heard::Nothing;
            loop {
                let wanted = match self.frame.first_chunk::<FRAME_HEADER_BYTES>() {
                    None => FRAME_HEADER_BYTES,
                    Some(&[a, b, c, d, kind]) => {
                        let len = u32::from_be_bytes([a, b, c, d]) as usize;
                        if kind != FrameKind::JsonRpc as u8 || len > super::AUTH_FRAME_BYTES {
                            return Heard::Rejected;
                        }
                        FRAME_HEADER_BYTES + len
                    }
                };
                let missing = wanted - self.frame.len();
                if missing == 0 {
                    return Heard::Frame;
                }
                let mut bytes = [0; 1024];
                let take = missing.min(bytes.len());
                match (&self.socket).read(&mut bytes[..take]) {
                    Ok(0) => return Heard::Rejected,
                    Ok(count) => {
                        self.frame.extend_from_slice(&bytes[..count]);
                        heard = Heard::Part;
                    }
                    Err(error)
                        if matches!(
                            error.kind(),
                            io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                        ) =>
                    {
                        return heard
                    }
                    Err(_) => return Heard::Rejected,
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;
        use std::io::Write;

        /// What the host hears from a connection that sends `bytes`.
        fn heard(bytes: &[u8]) -> Heard {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let mut stranger = TcpStream::connect(listener.local_addr().unwrap()).unwrap();
            stranger.write_all(bytes).unwrap();
            let (socket, _) = listener.accept().unwrap();
            socket.set_nonblocking(true).unwrap();
            let mut pending = Pending {
                socket,
                frame: Vec::new(),
            };
            let deadline = Instant::now() + Duration::from_secs(5);
            // Until all of `bytes` has arrived or the read stops on its own.
            loop {
                match pending.read() {
                    Heard::Part | Heard::Nothing
                        if pending.frame.len() < bytes.len() && Instant::now() < deadline =>
                    {
                        thread::sleep(Duration::from_millis(1))
                    }
                    heard => return heard,
                }
            }
        }

        #[test]
        fn a_header_that_cannot_start_an_authentication_is_rejected_before_its_payload() {
            let over = (super::super::AUTH_FRAME_BYTES as u32 + 1).to_be_bytes();
            assert_eq!(
                heard(&[over[0], over[1], over[2], over[3], 0]),
                Heard::Rejected
            );
            let binary = FrameKind::BinaryAttachment as u8;
            assert_eq!(heard(&[0, 0, 0, 20, binary]), Heard::Rejected);
            // The largest authentication still waits for its payload.
            let most = (super::super::AUTH_FRAME_BYTES as u32).to_be_bytes();
            assert_eq!(heard(&[most[0], most[1], most[2], most[3], 0]), Heard::Part);
        }

        #[test]
        fn pre_accept_resets_do_not_throttle_accepting_the_plugin() {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            let address = listener.local_addr().unwrap();
            let auth = spatial_plugin_protocol::RpcNotification::new(
                "plugin.auth",
                serde_json::json!({ "token": "secret" }),
            );
            let mut frame = Vec::new();
            spatial_plugin_protocol::write_json_rpc(
                &mut frame,
                &spatial_plugin_protocol::RpcMessage::Notification(auth),
            )
            .unwrap();
            let mut plugin = TcpStream::connect(address).unwrap();
            plugin
                .write_all(&[frame.as_slice(), b"late"].concat())
                .unwrap();
            let (accepted_plugin, _) = listener.accept().unwrap();
            let mut plugin_socket = Some(accepted_plugin);

            // Two hundred pre-accept resets/aborts ahead of the plugin. If
            // each error caused a 10 ms yield, draining them would take at
            // least 2 s and miss the 500 ms deadline.
            let mut remaining_resets = 200usize;
            let deadline = Instant::now() + Duration::from_millis(500);
            let mut socket = accept_with(
                || {
                    if remaining_resets > 0 {
                        remaining_resets -= 1;
                        let kind = if remaining_resets % 2 == 0 {
                            io::ErrorKind::ConnectionReset
                        } else {
                            io::ErrorKind::ConnectionAborted
                        };
                        return Err(io::Error::from(kind));
                    }
                    match plugin_socket.take() {
                        Some(socket) => Ok(socket),
                        None => Err(io::Error::from(io::ErrorKind::WouldBlock)),
                    }
                },
                "secret",
                deadline,
            )
            .unwrap();
            let mut bytes = [0; 4];
            socket.read_exact(&mut bytes).unwrap();
            assert_eq!(&bytes, b"late");
            drop(plugin);
        }

        #[test]
        fn a_persistent_accept_error_yields_and_surfaces_on_timeout() {
            let mut attempts = 0usize;
            let deadline = Instant::now() + Duration::from_millis(100);
            let error = accept_with(
                || {
                    attempts += 1;
                    Err(io::Error::other("simulated fd exhaustion"))
                },
                "secret",
                deadline,
            )
            .unwrap_err();
            // Yields ~10 ms between retries instead of busy-spinning.
            assert!(attempts < 40, "expected yielding, got {attempts} attempts");
            let chain = format!("{error:#}");
            assert!(
                chain.contains("Plugin connection timed out")
                    && chain.contains("simulated fd exhaustion"),
                "{chain}"
            );
        }
    }
}

#[cfg(windows)]
mod windows {
    use std::io;
    use std::mem::{size_of, zeroed};
    use std::os::windows::io::AsRawHandle;
    use std::process::Child;
    use std::ptr::null;
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::System::JobObjects::{
        AssignProcessToJobObject, CreateJobObjectW, JobObjectExtendedLimitInformation,
        SetInformationJobObject, JOBOBJECT_EXTENDED_LIMIT_INFORMATION,
        JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE,
    };

    pub struct Job(HANDLE);
    // The kernel handle is owned and used exclusively by the supervisor.
    unsafe impl Send for Job {}

    impl Job {
        pub fn new() -> io::Result<Self> {
            unsafe {
                let handle = CreateJobObjectW(null(), null());
                if handle.is_null() {
                    return Err(io::Error::last_os_error());
                }
                let job = Self(handle);
                let mut limits: JOBOBJECT_EXTENDED_LIMIT_INFORMATION = zeroed();
                limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
                if SetInformationJobObject(
                    handle,
                    JobObjectExtendedLimitInformation,
                    (&limits as *const JOBOBJECT_EXTENDED_LIMIT_INFORMATION).cast(),
                    size_of::<JOBOBJECT_EXTENDED_LIMIT_INFORMATION>() as u32,
                ) == 0
                {
                    return Err(io::Error::last_os_error());
                }
                Ok(job)
            }
        }

        pub fn assign(&self, child: &Child) -> io::Result<()> {
            if unsafe { AssignProcessToJobObject(self.0, child.as_raw_handle()) } == 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(())
        }
    }

    impl Drop for Job {
        fn drop(&mut self) {
            unsafe {
                CloseHandle(self.0);
            }
        }
    }
}

/// The largest payload a plugin's authentication frame may have.
const AUTH_FRAME_BYTES: usize = 4096;

pub fn tcp_authenticate(reader: &mut impl Read, token: &str) -> Result<()> {
    let budget = MemoryBudget::new(AUTH_FRAME_BYTES);
    let frame =
        read_frame(reader, Some(&budget))?.context("Missing plugin authentication frame")?;
    if frame.kind == FrameKind::JsonRpc {
        if let RpcMessage::Notification(note) = frame.decode_json_rpc()? {
            if note.jsonrpc == "2.0"
                && note.method == "plugin.auth"
                && note
                    .params
                    .get("token")
                    .and_then(serde_json::Value::as_str)
                    .is_some_and(|actual| crate::tokens_match(token, actual))
            {
                return Ok(());
            }
        }
    }
    bail!("Plugin authentication failed")
}

fn run_io(
    mut reader: impl Read + Send + 'static,
    mut writer: impl Write + Send + 'static,
    emit: Emit,
) {
    let (tx, rx) = mpsc::sync_channel::<Packet>(32);
    let writer_emit = emit.clone();
    thread::spawn(move || {
        for packet in rx {
            let result = packet
                .attachments
                .iter()
                .try_for_each(|(attachment_id, bytes)| {
                    write_binary_attachment(&mut writer, packet.msg_id, *attachment_id, bytes)
                })
                .and_then(|()| write_json_rpc(&mut writer, &packet.message));
            if let Err(error) = result {
                writer_emit(Event::Closed(error.to_string()));
                break;
            }
        }
    });
    thread::spawn(move || {
        if !emit(Event::Connected(tx)) {
            return;
        }
        let budget = MemoryBudget::default_plugin();
        let reason = loop {
            match read_frame(&mut reader, Some(&budget)) {
                Ok(Some(frame)) => {
                    if !emit(Event::Frame(frame)) {
                        return;
                    }
                }
                Ok(None) => break "Plugin closed its connection".into(),
                Err(
                    error @ (FrameError::FrameTooLarge { .. }
                    | FrameError::BudgetExceeded { .. }
                    | FrameError::UnknownKind(_)),
                ) => {
                    if !emit(Event::Log(error.to_string())) {
                        return;
                    }
                }
                Err(error) => break error.to_string(),
            }
        };
        emit(Event::Closed(reason));
    });
}

fn logs(mut reader: impl Read + Send + 'static, level: &'static str, emit: Emit) {
    thread::spawn(move || {
        let mut bytes = [0; 4096];
        let mut line = Vec::new();
        let mut overflow = false;
        while let Ok(count @ 1..) = reader.read(&mut bytes) {
            for byte in &bytes[..count] {
                if *byte == b'\n' {
                    if !emit(Event::Log(format!(
                        "{level}: {}",
                        String::from_utf8_lossy(&line)
                    ))) {
                        return;
                    }
                    line.clear();
                    overflow = false;
                } else if !overflow {
                    line.push(*byte);
                    overflow = line.len() == 4096;
                }
            }
        }
        if !line.is_empty() {
            emit(Event::Log(format!(
                "{level}: {}",
                String::from_utf8_lossy(&line)
            )));
        }
    });
}

/// Opens the regular file at the absolute `path` for reading without
/// following a link at any component. Refuses `..` components, relative paths
/// and root-only paths with `InvalidInput` (matching [`Path::components`],
/// which drops non-leading `.` and trailing separators), and refuses a leaf
/// that is not a regular file (a directory, FIFO, socket or device;
/// `PermissionDenied` on Unix).
pub fn open_approved(path: &Path) -> io::Result<std::fs::File> {
    #[cfg(unix)]
    {
        use std::ffi::CString;
        use std::os::fd::{AsRawFd, FromRawFd};
        use std::os::unix::ffi::OsStrExt;
        use std::path::Component;

        let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
        let mut components = path.components();
        if components.next() != Some(Component::RootDir) {
            return Err(invalid("path must be absolute"));
        }
        let names = components
            .map(|component| match component {
                Component::Normal(name) => {
                    CString::new(name.as_bytes()).map_err(|_| invalid("NUL byte in path component"))
                }
                _ => Err(invalid("non-canonical path component")),
            })
            .collect::<io::Result<Vec<_>>>()?;
        let Some((leaf, parents)) = names.split_last() else {
            return Err(invalid("path names the root directory, not a file"));
        };
        let open_at = |directory: &std::fs::File, name: &CString, flags| {
            // SAFETY: `name` is NUL-terminated and `directory` is open.
            let fd = unsafe {
                libc::openat(
                    directory.as_raw_fd(),
                    name.as_ptr(),
                    flags | libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
                )
            };
            if fd < 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: the successful openat returned an fd nothing else owns.
            Ok(unsafe { std::fs::File::from_raw_fd(fd) })
        };
        let mut directory = std::fs::File::open("/")?;
        for name in parents {
            directory = open_at(&directory, name, libc::O_DIRECTORY)?;
        }
        let not_a_file = || {
            io::Error::new(
                io::ErrorKind::PermissionDenied,
                "path is not a regular file",
            )
        };
        // Look before opening: opening a device can itself have effects.
        let mut stat = std::mem::MaybeUninit::<libc::stat>::uninit();
        // SAFETY: `leaf` is NUL-terminated and `stat` is written on success.
        if unsafe {
            libc::fstatat(
                directory.as_raw_fd(),
                leaf.as_ptr(),
                stat.as_mut_ptr(),
                libc::AT_SYMLINK_NOFOLLOW,
            )
        } < 0
        {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: fstatat succeeded.
        match unsafe { stat.assume_init() }.st_mode & libc::S_IFMT {
            libc::S_IFREG => {}
            // The error the O_NOFOLLOW open of a link gives.
            libc::S_IFLNK => return Err(io::Error::from_raw_os_error(libc::ELOOP)),
            _ => return Err(not_a_file()),
        }
        // The leaf can be swapped after that look, so the open handle is
        // checked again. Non-blocking, so that a FIFO swapped in opens at
        // once to be refused; no controlling terminal from a tty.
        let file = open_at(&directory, leaf, libc::O_NONBLOCK | libc::O_NOCTTY)?;
        if !file.metadata()?.file_type().is_file() {
            return Err(not_a_file());
        }
        Ok(file)
    }
    #[cfg(windows)]
    {
        crate::nt_open::open_no_follow(path, crate::nt_open::Leaf::File)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "strict file opens are unavailable on this platform",
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn an_approved_open_refuses_links_streams_parents_devices_and_directories_on_windows() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().canonicalize().unwrap();
        let (real, outside) = (base.join("real"), base.join("outside"));
        std::fs::create_dir(&real).unwrap();
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(real.join("photo.png"), b"inside").unwrap();
        std::fs::write(outside.join("photo.png"), b"outside").unwrap();
        crate::nt_open::junction(&real.join("link"), &outside);

        for (path, refusal) in [
            (
                real.join("link").join("photo.png"),
                io::ErrorKind::PermissionDenied,
            ),
            (
                format!(r"{}\..\outside\photo.png", real.display()).into(),
                io::ErrorKind::InvalidInput,
            ),
            (
                tmp.path()
                    .join("real")
                    .join("..")
                    .join("outside")
                    .join("photo.png"),
                io::ErrorKind::InvalidInput,
            ),
            (real.join("photo.png:hidden"), io::ErrorKind::InvalidInput),
            (real.join("photo.png::$DATA"), io::ErrorKind::InvalidInput),
            (
                std::path::PathBuf::from(r"\\.\C:\Windows\win.ini"),
                io::ErrorKind::InvalidInput,
            ),
            // std reads these as a share on server `?` or `.`; Win32 as devices.
            (
                std::path::PathBuf::from("//?/C:/Windows/win.ini"),
                io::ErrorKind::InvalidInput,
            ),
            (
                std::path::PathBuf::from(r"\\?/C:\Windows\win.ini"),
                io::ErrorKind::InvalidInput,
            ),
            (
                std::path::PathBuf::from("//./C:/Windows/win.ini"),
                io::ErrorKind::InvalidInput,
            ),
            (
                std::path::PathBuf::from("//?/pipe/spatial-host-test"),
                io::ErrorKind::InvalidInput,
            ),
        ] {
            match open_approved(&path) {
                Ok(_) => panic!("{} was opened", path.display()),
                Err(error) => assert_eq!(error.kind(), refusal, "{}: {error}", path.display()),
            }
        }
        // A directory is not a file, even when it is a real one.
        assert_eq!(
            open_approved(&real).unwrap_err().kind(),
            io::ErrorKind::PermissionDenied
        );
    }

    #[cfg(windows)]
    #[test]
    fn an_approved_open_takes_plain_and_verbatim_windows_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let plain = tmp.path().join("photo.png");
        std::fs::write(&plain, b"inside").unwrap();
        for path in [plain.clone(), plain.canonicalize().unwrap()] {
            let mut text = String::new();
            open_approved(&path)
                .unwrap_or_else(|error| panic!("{}: {error}", path.display()))
                .read_to_string(&mut text)
                .unwrap();
            assert_eq!(text, "inside");
        }
    }

    #[cfg(windows)]
    #[test]
    fn an_approved_open_lets_other_programs_write_rename_and_delete_the_file() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().canonicalize().unwrap().join("photo.png");
        std::fs::write(&path, b"partial").unwrap();
        let _probe = open_approved(&path).unwrap();
        std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap()
            .write_all(b" rest")
            .unwrap();
        let renamed = path.with_file_name("renamed.png");
        std::fs::rename(&path, &renamed).unwrap();
        std::fs::remove_file(&renamed).unwrap();
    }

    /// #58: the Unix walk refuses what the Windows one has since c9aa67f,
    /// rather than stopping early and returning the directory it got to.
    #[cfg(unix)]
    #[test]
    fn an_approved_open_refuses_links_parents_relative_paths_and_non_files_on_unix() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().canonicalize().unwrap();
        let (real, outside) = (base.join("real"), base.join("outside"));
        std::fs::create_dir(&real).unwrap();
        std::fs::create_dir(&outside).unwrap();
        std::fs::write(real.join("photo.png"), b"inside").unwrap();
        std::fs::write(outside.join("photo.png"), b"outside").unwrap();
        std::os::unix::fs::symlink(&outside, real.join("link")).unwrap();
        std::os::unix::fs::symlink(outside.join("photo.png"), real.join("alias.png")).unwrap();
        let fifo =
            std::ffi::CString::new(real.join("pipe.png").as_os_str().as_encoded_bytes()).unwrap();
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);

        let relative = real.strip_prefix("/").unwrap().join("photo.png");
        for (path, refusal) in [
            (
                real.join("..").join("outside").join("photo.png"),
                io::ErrorKind::InvalidInput,
            ),
            (
                real.join("..").join("real").join("photo.png"),
                io::ErrorKind::InvalidInput,
            ),
            (real.join(".."), io::ErrorKind::InvalidInput),
            (relative, io::ErrorKind::InvalidInput),
            (std::path::PathBuf::from("/"), io::ErrorKind::InvalidInput),
            (std::path::PathBuf::new(), io::ErrorKind::InvalidInput),
            (real.join("photo\0.png"), io::ErrorKind::InvalidInput),
            (real.clone(), io::ErrorKind::PermissionDenied),
            (real.join("pipe.png"), io::ErrorKind::PermissionDenied),
        ] {
            match open_approved(&path) {
                Ok(_) => panic!("{} was opened", path.display()),
                Err(error) => assert_eq!(error.kind(), refusal, "{}: {error}", path.display()),
            }
        }
        // A link anywhere along the path, as before.
        for (path, errno) in [
            (real.join("link").join("photo.png"), libc::ENOTDIR),
            (real.join("alias.png"), libc::ELOOP),
        ] {
            match open_approved(&path) {
                Ok(_) => panic!("{} was opened", path.display()),
                Err(error) => assert_eq!(error.raw_os_error(), Some(errno), "{}", path.display()),
            }
        }
        let mut text = String::new();
        open_approved(&real.join("photo.png"))
            .unwrap()
            .read_to_string(&mut text)
            .unwrap();
        assert_eq!(text, "inside");
    }

    /// A listener set up as `start` sets up the host's, and the frame a
    /// plugin authenticates with.
    fn plugin_listener() -> (std::net::TcpListener, std::net::SocketAddr, Vec<u8>) {
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let address = listener.local_addr().unwrap();
        let auth = spatial_plugin_protocol::RpcNotification::new(
            "plugin.auth",
            serde_json::json!({ "token": "secret" }),
        );
        let mut frame = Vec::new();
        write_json_rpc(&mut frame, &RpcMessage::Notification(auth)).unwrap();
        (listener, address, frame)
    }

    /// Connects `strangers` to the listener, so that they queue ahead of the
    /// plugin, then the plugin, which `sends` its authentication frame and
    /// then `b"late"`. Asserts that `accept_plugin` hands over the plugin's
    /// connection with `b"late"` still unread.
    fn assert_plugin_connects(
        strangers: impl FnOnce(std::net::SocketAddr) -> Vec<std::net::TcpStream>,
        sends: impl FnOnce(&mut std::net::TcpStream, Vec<u8>) + Send + 'static,
    ) {
        let (listener, address, frame) = plugin_listener();
        // Kept open until the plugin is through.
        let _strangers = strangers(address);
        let plugin = thread::spawn(move || {
            let mut socket = std::net::TcpStream::connect(address).unwrap();
            sends(&mut socket, frame);
            socket
        });
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        let mut socket = accept::accept_plugin(&listener, "secret", deadline).unwrap();
        let mut bytes = [0; 4];
        socket.read_exact(&mut bytes).unwrap();
        assert_eq!(&bytes, b"late");
        drop(plugin.join().unwrap());
    }

    /// The authentication and what follows it in a single write.
    fn at_once(socket: &mut std::net::TcpStream, frame: Vec<u8>) {
        socket
            .write_all(&[frame.as_slice(), b"late"].concat())
            .unwrap();
    }

    #[test]
    fn an_accepted_plugin_connection_waits_for_a_slow_plugin() {
        // Unlike Linux, Windows passes the listener's non-blocking mode on to
        // the accepted socket, so there this fails unless `accept_plugin`
        // makes the socket blocking.
        assert_plugin_connects(
            |_| Vec::new(),
            |socket, frame| {
                // Nothing has arrived yet when the host first reads.
                thread::sleep(Duration::from_millis(200));
                socket.write_all(&frame).unwrap();
                thread::sleep(Duration::from_millis(200));
                socket.write_all(b"late").unwrap();
            },
        );
    }

    #[test]
    fn a_stranger_with_the_wrong_token_does_not_stop_the_plugin_connecting() {
        assert_plugin_connects(
            |address| {
                let auth = spatial_plugin_protocol::RpcNotification::new(
                    "plugin.auth",
                    serde_json::json!({ "token": "guess" }),
                );
                let mut frame = Vec::new();
                write_json_rpc(&mut frame, &RpcMessage::Notification(auth)).unwrap();
                let mut socket = std::net::TcpStream::connect(address).unwrap();
                socket.write_all(&frame).unwrap();
                vec![socket]
            },
            at_once,
        );
    }

    #[test]
    fn a_stranger_that_hangs_up_or_sends_junk_does_not_stop_the_plugin_connecting() {
        assert_plugin_connects(
            |address| {
                drop(std::net::TcpStream::connect(address).unwrap());
                let sending = |bytes: &[u8]| {
                    let mut socket = std::net::TcpStream::connect(address).unwrap();
                    socket.write_all(bytes).unwrap();
                    socket
                };
                // Hangs up partway through a frame.
                drop(sending(&[0, 0, 0, 9, 0, b'{']));
                vec![
                    sending(b"GET / HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n"),
                    // Frames that cannot be an authentication, each sent
                    // without its payload: too large, and a binary attachment.
                    sending(&[0x7f, 0xff, 0xff, 0xff, 0]),
                    sending(&[0, 0, 0, 20, 1]),
                    // An empty frame.
                    sending(&[0, 0, 0, 0, 0]),
                ]
            },
            at_once,
        );
    }

    #[test]
    fn strangers_that_connect_and_say_nothing_do_not_hold_up_the_plugin() {
        assert_plugin_connects(
            |address| {
                (0..50)
                    .map(|index| {
                        let mut socket = std::net::TcpStream::connect(address).unwrap();
                        // Some stop partway through a frame's header, others
                        // partway through its payload.
                        match index % 3 {
                            1 => socket.write_all(&[0, 0]).unwrap(),
                            2 => socket.write_all(&[0, 0, 0, 9, 0, b'{']).unwrap(),
                            _ => {}
                        }
                        socket
                    })
                    .collect()
            },
            at_once,
        );
    }

    #[test]
    fn a_plugin_sending_its_authentication_a_byte_at_a_time_connects() {
        assert_plugin_connects(
            |_| Vec::new(),
            |socket, frame| {
                socket.set_nodelay(true).unwrap();
                for byte in frame {
                    socket.write_all(&[byte]).unwrap();
                    thread::sleep(Duration::from_millis(1));
                }
                socket.write_all(b"late").unwrap();
            },
        );
    }

    #[test]
    fn the_plugin_frame_after_authentication_stays_on_the_socket() {
        assert_plugin_connects(|_| Vec::new(), at_once);
    }

    #[test]
    fn a_timeout_says_how_many_logins_failed() {
        let (listener, address, _) = plugin_listener();
        let auth = spatial_plugin_protocol::RpcNotification::new(
            "plugin.auth",
            serde_json::json!({ "token": "stale" }),
        );
        let mut frame = Vec::new();
        write_json_rpc(&mut frame, &RpcMessage::Notification(auth)).unwrap();
        let mut stale = std::net::TcpStream::connect(address).unwrap();
        stale.write_all(&frame).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_millis(300);
        let error = accept::accept_plugin(&listener, "secret", deadline).unwrap_err();
        assert_eq!(
            error.to_string(),
            "Plugin connection timed out (failed logins: 1)"
        );
    }

    #[test]
    fn a_plugin_trickling_its_authentication_is_cut_off_at_the_deadline() {
        let (listener, address, frame) = plugin_listener();
        // One byte at a time: the connection keeps making progress, but
        // the whole frame takes far longer than the deadline.
        let plugin = thread::spawn(move || {
            let mut socket = std::net::TcpStream::connect(address).unwrap();
            for byte in frame {
                if socket.write_all(&[byte]).is_err() {
                    break;
                }
                thread::sleep(Duration::from_millis(50));
            }
        });
        let started = std::time::Instant::now();
        let deadline = started + Duration::from_millis(500);
        let error = accept::accept_plugin(&listener, "secret", deadline).unwrap_err();
        let elapsed = started.elapsed();
        assert_eq!(error.to_string(), "Plugin connection timed out");
        assert!(
            (Duration::from_millis(400)..Duration::from_secs(2)).contains(&elapsed),
            "{elapsed:?}"
        );
        plugin.join().unwrap();
    }

    #[test]
    fn media_index_environment_is_only_forwarded_to_bundled_embeddings() {
        assert_eq!(
            worker_environment("vendor:example").collect::<Vec<_>>(),
            ENV_ALLOWLIST
        );
        for name in EMBEDDINGS_ENV_ALLOWLIST {
            assert!(worker_environment("builtin:embeddings").any(|key| key == *name));
        }
    }

    #[test]
    fn only_the_bundled_copy_may_run_an_executable_next_to_the_host() {
        let dir = tempfile::tempdir().unwrap();
        let host = std::env::current_exe().unwrap();
        let name = host.file_name().unwrap().to_str().unwrap();
        let entry = name
            .strip_suffix(std::env::consts::EXE_SUFFIX)
            .unwrap_or(name);
        let manifest = spatial_plugin_protocol::PluginManifest::parse_toml(&format!(
            "id = \"shapes\"\nversion = \"0.2.0\"\nruntime = \"rust\"\n\
             entry = \"{entry}\"\nhost_api = \"^1\"\n"
        ))
        .unwrap();
        let plugin = Plugin {
            id: spatial_plugin_protocol::CanonicalPluginId::builtin("shapes").unwrap(),
            alias: spatial_plugin_protocol::PluginAlias::new("shapes").unwrap(),
            dir: dir.path().canonicalize().unwrap(),
            data_dir: dir.path().to_path_buf(),
            manifest,
            enabled: true,
            settings: Default::default(),
            config_rev: 1,
            worker_gen: 0,
            status: spatial_api::PluginStatus::Starting,
            message: None,
            missed_health: None,
        };
        assert!(command(&plugin, Origin::Bundled).is_ok());
        let error = command(&plugin, Origin::Installed).unwrap_err();
        assert!(format!("{error:#}").contains("Resolve entry"), "{error:#}");
    }
}
