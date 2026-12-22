//! Subprocess decodes read off stdout: long-running playback streams and
//! bounded one-shot runs.
//!
//! Playback decodes a video's sound (and picture) as one ffmpeg process that
//! runs from a start time onward, restarted only when playback jumps. A
//! dedicated OS thread per stream — not the shared compute pool, which a
//! stream would occupy for its whole lifetime — reads fixed-size records off
//! the pipe into a bounded channel. The bound is the read-ahead: once it
//! fills, the thread blocks, ffmpeg blocks on the full pipe, and a paused
//! stream costs no CPU. Dropping the player interrupts even a blocked read.
//! Only the worker waits for the process to exit.
//!
//! One-shot decodes (such as video stills) run through
//! [`run_command_bounded`], which enforces a wall-clock deadline, drains
//! stdout and stderr concurrently within memory caps, and kills and reaps
//! timed-out or interrupted processes (and their Unix process group) so a
//! hung file cannot pin a worker thread indefinitely.

use std::{
    ffi::OsString,
    fmt,
    io::{self, ErrorKind, Read},
    process::{Child, ChildStderr, Command, ExitStatus, Stdio},
    sync::{Arc, Mutex, Weak},
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use anyhow::{bail, Context, Result};
use crossbeam_channel::{bounded, Receiver, RecvTimeoutError, Sender};

/// Bytes of stderr kept for error reports. Everything past it is still read,
/// so the child never blocks on a full stderr pipe.
const STDERR_KEPT_BYTES: usize = 16 * 1024;

/// Chunk size used when draining child stdout/stderr pipes.
const PIPE_READ_CHUNK_BYTES: usize = 64 * 1024;

/// Initial and maximum polling intervals while waiting for a child to exit
/// after its stdout closes, or while reaping after a kill.
const WAIT_POLL_INITIAL: Duration = Duration::from_millis(1);
const WAIT_POLL_MAX: Duration = Duration::from_millis(20);

/// Maximum time the caller spends waiting to reap a killed child before
/// handing the `Child` to a detached reaper thread.
const KILL_REAP_GRACE: Duration = Duration::from_millis(500);

/// Maximum time the caller waits for the stderr drain thread after the child
/// has already exited (protects against a detached grandchild holding stderr).
const STDERR_JOIN_GRACE: Duration = Duration::from_millis(250);

/// Returned by [`run_command_bounded`] when the command did not finish before
/// its deadline.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CommandTimedOut;

impl fmt::Display for CommandTimedOut {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str("command timed out")
    }
}

impl std::error::Error for CommandTimedOut {}

/// Output of a completed [`run_command_bounded`] invocation.
#[derive(Debug)]
pub struct BoundedOutput {
    pub status: ExitStatus,
    pub stdout: Vec<u8>,
    pub stderr: String,
}

/// Runs `command` with null stdin and piped stdout/stderr, bounded by
/// `deadline`.
///
/// Fails immediately with [`CommandTimedOut`] without spawning when `deadline`
/// has already passed. Stdout and stderr are drained concurrently on dedicated
/// threads, retaining at most `stdout_limit` bytes of stdout and
/// [`STDERR_KEPT_BYTES`] of stderr while discarding any remainder to EOF so
/// the child cannot deadlock on a full pipe. If `deadline` passes before
/// stdout closes and the child exits, the child (and its Unix process group)
/// is killed and reaped before returning [`CommandTimedOut`].
pub fn run_command_bounded(
    mut command: Command,
    stdout_limit: usize,
    deadline: Instant,
) -> Result<BoundedOutput> {
    if Instant::now() >= deadline {
        return Err(CommandTimedOut.into());
    }
    command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    configure_process_group(&mut command);

    let child = command.spawn()?;
    let mut guard = ChildGuard::new(child);

    let stdout = guard
        .child_mut()
        .stdout
        .take()
        .context("child stdout pipe unavailable")?;
    let stderr = guard
        .child_mut()
        .stderr
        .take()
        .context("child stderr pipe unavailable")?;

    let (stdout_tx, stdout_rx) = bounded(1);
    let (stderr_tx, stderr_rx) = bounded(1);

    thread::Builder::new()
        .name("bounded-stdout".to_owned())
        .spawn(move || {
            let _ = stdout_tx.send(read_bounded(stdout, stdout_limit));
        })
        .context("failed to start stdout reader thread")?;

    thread::Builder::new()
        .name("bounded-stderr".to_owned())
        .spawn(move || {
            let _ = stderr_tx.send(read_bounded_lossy(stderr, STDERR_KEPT_BYTES));
        })
        .context("failed to start stderr reader thread")?;

    let stdout_wait = deadline.saturating_duration_since(Instant::now());
    let stdout_bytes = match stdout_rx.recv_timeout(stdout_wait) {
        Ok(Ok(bytes)) => bytes,
        Ok(Err(error)) => {
            guard.kill_and_reap_now();
            return Err(error).context("failed reading command stdout");
        }
        Err(RecvTimeoutError::Timeout) => {
            guard.kill_and_reap_now();
            return Err(CommandTimedOut.into());
        }
        Err(RecvTimeoutError::Disconnected) => {
            guard.kill_and_reap_now();
            bail!("command stdout reader exited unexpectedly");
        }
    };

    // Wait for exit after stdout closes. Poll `try_wait` before checking the
    // deadline so a child that already exited right at `deadline` is not
    // misclassified as timed out.
    let mut backoff = WAIT_POLL_INITIAL;
    let status = loop {
        if let Some(status) = guard
            .try_wait()
            .context("failed waiting for command exit")?
        {
            break status;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        if remaining.is_zero() {
            guard.kill_and_reap_now();
            return Err(CommandTimedOut.into());
        }
        thread::sleep(backoff.min(remaining));
        backoff = (backoff * 2).min(WAIT_POLL_MAX);
    };

    let stderr = match stderr_rx.recv_timeout(STDERR_JOIN_GRACE) {
        Ok(bytes) => String::from_utf8_lossy(&bytes).into_owned(),
        Err(_) => String::new(),
    };

    Ok(BoundedOutput {
        status,
        stdout: stdout_bytes,
        stderr,
    })
}

#[cfg(unix)]
fn configure_process_group(command: &mut Command) {
    use std::os::unix::process::CommandExt;
    // Place the child in its own process group so timeout/error cleanup can
    // terminate descendants (such as wrapper shims) that could otherwise keep
    // stdout/stderr pipes open.
    command.process_group(0);
}

#[cfg(not(unix))]
fn configure_process_group(_command: &mut Command) {}

/// Ensures a spawned `Child` is always killed and reaped (or handed to a
/// detached reaper thread) on every early-return or unwind path unless
/// explicitly disarmed once `try_wait` observes exit.
struct ChildGuard {
    child: Option<Child>,
}

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self { child: Some(child) }
    }

    fn child_mut(&mut self) -> &mut Child {
        self.child.as_mut().expect("child guard still armed")
    }

    fn try_wait(&mut self) -> io::Result<Option<ExitStatus>> {
        let child = self.child_mut();
        loop {
            match child.try_wait() {
                Ok(Some(status)) => {
                    self.child = None;
                    return Ok(Some(status));
                }
                Ok(None) => return Ok(None),
                Err(error) if error.kind() == ErrorKind::Interrupted => continue,
                Err(error) => return Err(error),
            }
        }
    }

    fn kill_and_reap_now(&mut self) {
        if let Some(child) = self.child.take() {
            kill_and_reap_bounded(child);
        }
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        self.kill_and_reap_now();
    }
}

fn terminate_child(child: &mut Child) {
    #[cfg(unix)]
    {
        // Guard against invalid/special pid_t values (<= 1): kill(0, ..)
        // signals our own process group and kill(-1, ..) signals every process
        // the user owns.
        if let Ok(pgid) = libc::pid_t::try_from(child.id()) {
            if pgid > 1 {
                // SAFETY: `pgid > 1` is the child's own process group from
                // `CommandExt::process_group(0)` and the child has not yet
                // been reaped, so its PID/PGID cannot have been recycled.
                unsafe {
                    libc::kill(-pgid, libc::SIGKILL);
                }
            }
        }
    }
    // Also kill the direct child in case it changed its process group or we
    // are on a non-Unix platform.
    let _ = child.kill();
}

fn kill_and_reap_bounded(mut child: Child) {
    terminate_child(&mut child);
    let reap_deadline = Instant::now() + KILL_REAP_GRACE;
    let mut backoff = WAIT_POLL_INITIAL;
    loop {
        match child.try_wait() {
            Ok(Some(_)) => return,
            Ok(None) => {
                let remaining = reap_deadline.saturating_duration_since(Instant::now());
                if remaining.is_zero() {
                    break;
                }
                thread::sleep(backoff.min(remaining));
                backoff = (backoff * 2).min(WAIT_POLL_MAX);
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return,
        }
    }
    // Still not reaped (for example stuck in uninterruptible IO). Hand reaping
    // to a detached thread so the caller returns promptly without leaving a
    // permanent zombie once the process eventually exits.
    let _ = thread::Builder::new()
        .name("bounded-reaper".to_owned())
        .spawn(move || {
            let _ = child.wait();
        });
}

/// Reads `reader` to EOF, keeping at most the first `limit` bytes in memory
/// and discarding the remainder so the child never stalls on a full pipe.
fn read_bounded(mut reader: impl Read, limit: usize) -> io::Result<Vec<u8>> {
    let mut kept = Vec::new();
    let mut buffer = vec![0u8; PIPE_READ_CHUNK_BYTES];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => return Ok(kept),
            Ok(read) => {
                let room = limit.saturating_sub(kept.len());
                if room > 0 {
                    let take = read.min(room);
                    if kept.capacity() - kept.len() < take {
                        // Grow geometrically without exceeding `limit`, so
                        // instant failures allocate zero bytes and large
                        // frames never overshoot `limit` by 2x.
                        let next_cap = kept
                            .capacity()
                            .saturating_mul(2)
                            .max(kept.len() + take)
                            .min(limit);
                        kept.reserve_exact(next_cap - kept.len());
                    }
                    kept.extend_from_slice(&buffer[..take]);
                }
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(error) => return Err(error),
        }
    }
}

/// Drains a diagnostic stream (such as stderr) up to EOF, keeping at most the
/// first `limit` bytes and preserving already-collected bytes if reading ends
/// with an I/O error.
fn read_bounded_lossy(mut reader: impl Read, limit: usize) -> Vec<u8> {
    let mut kept = Vec::new();
    let mut buffer = [0u8; 4096];
    loop {
        match reader.read(&mut buffer) {
            Ok(0) => return kept,
            Ok(read) => {
                let room = limit.saturating_sub(kept.len());
                if room > 0 {
                    kept.extend_from_slice(&buffer[..read.min(room)]);
                }
            }
            Err(error) if error.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return kept,
        }
    }
}

/// Why a stream stopped delivering records. Always the last item it sends.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StreamEnd {
    /// ffmpeg reached the end of the input.
    Finished,
    /// The input has no stream of the kind the decode selects (a video
    /// without sound, for example).
    MissingStream,
    Failed(String),
}

#[derive(Debug)]
pub enum StreamItem<T> {
    Record(T),
    End(StreamEnd),
}

/// Keep the process handle with the player. In particular the sound
/// callback only needs the receiver and never has to stop a child.
#[derive(Debug)]
pub struct FfmpegStream<T> {
    pub records: Receiver<StreamItem<T>>,
    pub process: StreamProcess,
}

#[cfg(test)]
impl<T> FfmpegStream<T> {
    pub fn for_test(records: Receiver<StreamItem<T>>) -> Self {
        Self {
            records,
            process: StreamProcess::default(),
        }
    }
}

#[derive(Debug, Default)]
pub struct StreamProcess(Weak<Mutex<ChildGuard>>);

impl Drop for StreamProcess {
    fn drop(&mut self) {
        if let Some(owner) = self.0.upgrade() {
            let mut guard = owner.lock().unwrap_or_else(|err| err.into_inner());
            if let Some(child) = guard.child.as_mut() {
                terminate_child(child);
            }
        }
    }
}

/// Starts `ffmpeg <arguments>` and a thread that splits its stdout into
/// `record_bytes`-sized records, converts each with `into_record`, and sends
/// them through a channel holding at most `read_ahead_records`. A trailing
/// partial record is dropped. Fails only when ffmpeg cannot be started.
pub fn spawn_ffmpeg_stream<T, F>(
    thread_name: String,
    arguments: Vec<OsString>,
    record_bytes: usize,
    read_ahead_records: usize,
    into_record: F,
) -> Result<FfmpegStream<T>>
where
    T: Send + 'static,
    F: Fn(Vec<u8>) -> T + Send + 'static,
{
    spawn_ffmpeg_stream_with_stderr(
        thread_name,
        arguments,
        record_bytes,
        read_ahead_records,
        move |bytes| Some(into_record(bytes)),
        read_stderr,
    )
}

/// Also consume a second output stream (for example, frame timestamps).
/// Returning None aborts the stream when a record cannot be paired.
pub(crate) fn spawn_ffmpeg_stream_with_stderr<T, F>(
    thread_name: String,
    arguments: Vec<OsString>,
    record_bytes: usize,
    read_ahead_records: usize,
    into_record: F,
    stderr_reader: impl FnOnce(ChildStderr) -> String + Send + 'static,
) -> Result<FfmpegStream<T>>
where
    T: Send + 'static,
    F: Fn(Vec<u8>) -> Option<T> + Send + 'static,
{
    let mut command = Command::new("ffmpeg");
    command
        .args(["-hide_banner", "-loglevel", "error", "-nostdin"])
        .args(arguments);
    start_stream(
        command,
        thread_name,
        record_bytes,
        read_ahead_records,
        into_record,
        stderr_reader,
    )
}

fn start_stream<T: Send + 'static>(
    mut command: Command,
    thread_name: String,
    record_bytes: usize,
    read_ahead_records: usize,
    into_record: impl Fn(Vec<u8>) -> Option<T> + Send + 'static,
    stderr_reader: impl FnOnce(ChildStderr) -> String + Send + 'static,
) -> Result<FfmpegStream<T>> {
    configure_process_group(&mut command);
    let child = command
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .context("failed to start ffmpeg from PATH")?;
    let owner = Arc::new(Mutex::new(ChildGuard::new(child)));
    let process = StreamProcess(Arc::downgrade(&owner));
    let (sender, receiver) = bounded(read_ahead_records.max(1));
    thread::Builder::new()
        .name(thread_name)
        .spawn(move || pump_records(&owner, &sender, record_bytes, into_record, stderr_reader))
        .context("failed to start an ffmpeg reader thread")?;
    Ok(FfmpegStream {
        records: receiver,
        process,
    })
}

fn pump_records<T>(
    owner: &Mutex<ChildGuard>,
    sender: &Sender<StreamItem<T>>,
    record_bytes: usize,
    into_record: impl Fn(Vec<u8>) -> Option<T>,
    stderr_reader: impl FnOnce(ChildStderr) -> String + Send + 'static,
) {
    let (mut stdout, stderr) = {
        let mut guard = owner.lock().unwrap_or_else(|err| err.into_inner());
        let child = guard.child_mut();
        (
            child.stdout.take().expect("piped stdout"),
            child.stderr.take().expect("piped stderr"),
        )
    };
    let stderr_reader = thread::spawn(move || stderr_reader(stderr));
    loop {
        let mut record = vec![0u8; record_bytes];
        match stdout.read_exact(&mut record) {
            Ok(()) => {}
            Err(error) if error.kind() == ErrorKind::UnexpectedEof => break,
            Err(error) => {
                let _ = sender.send(StreamItem::End(StreamEnd::Failed(error.to_string())));
                return;
            }
        }
        let Some(record) = into_record(record) else {
            let _ = sender.send(StreamItem::End(StreamEnd::Failed(
                "Incomplete FFmpeg record".into(),
            )));
            return;
        };
        if sender.send(StreamItem::Record(record)).is_err() {
            // Nobody listens any more.
            return;
        }
    }
    let end = stream_end(owner, stderr_reader);
    let _ = sender.send(StreamItem::End(end));
}

/// Reads stderr to its end, keeping the start of it. Runs on its own thread:
/// Windows pipes buffer only a few KiB, so an ffmpeg logging while the
/// record loop waits on stdout would otherwise stall.
fn read_stderr(stderr: ChildStderr) -> String {
    let kept = read_bounded_lossy(stderr, STDERR_KEPT_BYTES);
    String::from_utf8_lossy(&kept).into_owned()
}

/// What ffmpeg says when a connection, or a disk, fails it for good. A file
/// that is itself cut short does not make it say so.
const INPUT_LOST: &str = "Error during demuxing: Input/output error";

/// Classifies how ffmpeg exited once its stdout closed.
fn stream_end(owner: &Mutex<ChildGuard>, stderr_reader: JoinHandle<String>) -> StreamEnd {
    // Never hold the cancellation lock across a pipe read or a wait.
    let status = loop {
        let exit = owner
            .lock()
            .unwrap_or_else(|err| err.into_inner())
            .try_wait();
        match exit {
            Ok(Some(status)) => break Ok(status),
            Ok(None) => thread::sleep(WAIT_POLL_MAX),
            Err(err) => break Err(err),
        }
    };
    let message = stderr_reader.join().unwrap_or_default();
    match status {
        // Losing the input midway is no failure to ffmpeg. Taken for the end,
        // it would cut the video short for good.
        Ok(status) if status.success() && message.contains(INPUT_LOST) => {
            StreamEnd::Failed(format!("the input broke off: {message}"))
        }
        Ok(status) if status.success() => StreamEnd::Finished,
        // ffmpeg reports this when the input has nothing to map into the
        // output, such as a sound decode of a silent video.
        _ if message.contains("does not contain any stream")
            || message.contains("matches no streams") =>
        {
            StreamEnd::MissingStream
        }
        Ok(status) => StreamEnd::Failed(format!("ffmpeg exited with {status}: {message}")),
        Err(error) => StreamEnd::Failed(error.to_string()),
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use std::{
        fs,
        io::ErrorKind,
        path::{Path, PathBuf},
        sync::atomic::{AtomicU64, Ordering},
        thread,
        time::{Duration, SystemTime, UNIX_EPOCH},
    };

    use crossbeam_channel::bounded;

    pub(crate) struct TempDirGuard(PathBuf);

    impl TempDirGuard {
        pub(crate) fn new(prefix: &str) -> Self {
            static NEXT_ID: AtomicU64 = AtomicU64::new(0);
            let pid = std::process::id();
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            for _ in 0..64 {
                let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
                match fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!("failed to create temp test dir: {error}"),
                }
            }
            panic!("failed to allocate temp test dir");
        }

        pub(crate) fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TempDirGuard {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    /// Runs `work` on a helper thread so a regression that hangs fails fast at
    /// `limit` instead of stalling the whole test runner.
    pub(crate) fn run_with_watchdog<T: Send + 'static>(
        limit: Duration,
        label: &str,
        work: impl FnOnce() -> T + Send + 'static,
    ) -> T {
        let (tx, rx) = bounded(1);
        thread::spawn(move || {
            let _ = tx.send(work());
        });
        rx.recv_timeout(limit)
            .unwrap_or_else(|_| panic!("watchdog: {label} hung past {limit:?}"))
    }

    #[cfg(unix)]
    use std::{io, time::Instant};

    /// Kills any PIDs recorded in `path` ONLY when the test is unwinding on
    /// panic, so a passing test never signals already-reaped PIDs (avoiding
    /// PID-recycling races) while a failed/watchdog-timed-out test leaves no
    /// stand-in process behind. Only the first recorded PID (the process-group
    /// leader) receives a group signal (`-pid`).
    #[cfg(unix)]
    pub(crate) struct PidFileCleanupGuard(pub(crate) PathBuf);

    #[cfg(unix)]
    impl Drop for PidFileCleanupGuard {
        fn drop(&mut self) {
            if !thread::panicking() {
                return;
            }
            for (index, pid) in read_recorded_pids(&self.0).into_iter().enumerate() {
                if pid > 1 {
                    unsafe {
                        if index == 0 {
                            libc::kill(-pid, libc::SIGKILL);
                        }
                        libc::kill(pid, libc::SIGKILL);
                    }
                }
            }
        }
    }

    #[cfg(unix)]
    pub(crate) use spatial_test_support::write_script;

    /// Writes a hanging stand-in script into `dir` that atomically records its
    /// own PID into `pid_file` and sleeps for 30 seconds. Returns the script
    /// path and a panic-only cleanup guard.
    #[cfg(unix)]
    pub(crate) fn write_hanging_stand_in(
        dir: &Path,
        pid_file: &Path,
    ) -> (PathBuf, PidFileCleanupGuard) {
        let cleanup = PidFileCleanupGuard(pid_file.to_path_buf());
        let script = dir.join("hang_ffmpeg.sh");
        write_script(
            &script,
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$$\" > \"{tmp}\" && mv \"{tmp}\" \"{dst}\"\nsleep 30\n",
                tmp = dir.join("pids.tmp").display(),
                dst = pid_file.display(),
            ),
        );
        (script, cleanup)
    }

    #[cfg(unix)]
    pub(crate) fn read_recorded_pids(path: &Path) -> Vec<libc::pid_t> {
        fs::read_to_string(path)
            .unwrap_or_default()
            .lines()
            .filter_map(|line| line.trim().parse::<libc::pid_t>().ok())
            .collect()
    }

    /// Returns true only when `pid` no longer exists at all (not running and
    /// not an unreaped zombie). On Unix, `kill(pid, 0)` succeeds on zombies
    /// and returns `ESRCH` only once the process is completely reaped.
    #[cfg(unix)]
    pub(crate) fn is_process_gone(pid: libc::pid_t) -> bool {
        if pid <= 1 {
            return true;
        }
        #[cfg(target_os = "linux")]
        if Path::new(&format!("/proc/{pid}/stat")).exists() {
            return false;
        }
        let rc = unsafe { libc::kill(pid, 0) };
        rc == -1 && io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH)
    }

    #[cfg(unix)]
    pub(crate) fn describe_process_state(pid: libc::pid_t) -> String {
        #[cfg(target_os = "linux")]
        if let Ok(stat) = fs::read_to_string(format!("/proc/{pid}/stat")) {
            if let Some((_, rest)) = stat.rsplit_once(')') {
                let state = rest.split_whitespace().next().unwrap_or("?");
                return format!("pid {pid} present in /proc with state '{state}'");
            }
            return format!("pid {pid} present in /proc");
        }
        format!("pid {pid} still alive or unreaped")
    }

    #[cfg(unix)]
    pub(crate) fn assert_single_pid_reaped(pid_file: &Path, label: &str) {
        let pids = read_recorded_pids(pid_file);
        assert_eq!(
            pids.len(),
            1,
            "{label}: expected 1 recorded stand-in PID in {}",
            pid_file.display()
        );
        assert!(
            is_process_gone(pids[0]),
            "{label}: hanging stand-in was not reaped: {}",
            describe_process_state(pids[0])
        );
    }

    #[cfg(unix)]
    pub(crate) fn wait_until_process_gone(pid: libc::pid_t, timeout: Duration) -> bool {
        let deadline = Instant::now() + timeout;
        loop {
            if is_process_gone(pid) {
                return true;
            }
            if Instant::now() >= deadline {
                return false;
            }
            thread::sleep(Duration::from_millis(10));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{run_with_watchdog, TempDirGuard};
    use super::*;

    #[cfg(unix)]
    #[test]
    fn dropping_a_player_interrupts_a_decoder_blocked_before_its_first_record() {
        let dir = TempDirGuard::new("interrupted-stream");
        let pids = dir.path().join("pid");
        let (script, _cleanup) = test_support::write_hanging_stand_in(dir.path(), &pids);
        let stream = start_stream(
            Command::new(script),
            "blocked-stream".into(),
            4,
            1,
            Some,
            read_stderr,
        )
        .unwrap();
        let deadline = Instant::now() + Duration::from_secs(5);
        while !pids.exists() {
            assert!(Instant::now() < deadline);
            thread::sleep(Duration::from_millis(10));
        }
        let pid = test_support::read_recorded_pids(&pids)[0];
        drop(stream);
        assert!(test_support::wait_until_process_gone(
            pid,
            Duration::from_secs(3)
        ));
    }

    #[test]
    fn run_command_bounded_rejects_expired_deadline_without_spawning() {
        let dir = TempDirGuard::new("spatial_viewer_bounded_expired");
        let marker = dir.path().join("should_not_exist");
        #[cfg(unix)]
        let command = {
            let script = dir.path().join("touch.sh");
            test_support::write_script(
                &script,
                &format!("#!/bin/sh\n: > \"{}\"\n", marker.display()),
            );
            Command::new(script)
        };
        #[cfg(windows)]
        let command = {
            let mut cmd = Command::new("powershell.exe");
            cmd.args([
                "-NoProfile",
                "-Command",
                &format!("Set-Content -Path '{}' -Value ok", marker.display()),
            ]);
            cmd
        };

        let expired = Instant::now()
            .checked_sub(Duration::from_secs(1))
            .unwrap_or_else(Instant::now);
        let error = run_command_bounded(command, 1024, expired)
            .expect_err("already-expired deadline must time out");
        assert!(
            error.downcast_ref::<CommandTimedOut>().is_some(),
            "expected CommandTimedOut, got: {error:#}"
        );
        assert!(
            !marker.exists(),
            "command must not be spawned when deadline has already passed"
        );
    }

    #[test]
    fn run_command_bounded_returns_non_timeout_error_for_missing_program() {
        let dir = TempDirGuard::new("spatial_viewer_bounded_missing");
        let missing = dir.path().join("definitely_no_such_binary");
        let error = run_command_bounded(
            Command::new(&missing),
            1024,
            Instant::now() + Duration::from_secs(5),
        )
        .expect_err("missing program must fail");
        assert!(
            error.downcast_ref::<CommandTimedOut>().is_none(),
            "missing program must not be classified as timeout: {error:#}"
        );
    }

    #[cfg(unix)]
    #[test]
    fn run_command_bounded_caps_stdout_and_drains_remainder() {
        let dir = TempDirGuard::new("spatial_viewer_bounded_stdout_cap");
        let script = dir.path().join("spam_stdout.sh");
        test_support::write_script(
            &script,
            "#!/bin/sh\nprintf 'HEADER1234'\ndd if=/dev/zero bs=65536 count=32 2>/dev/null\n",
        );

        let limit = 1024;
        let output = run_command_bounded(
            Command::new(&script),
            limit,
            Instant::now() + Duration::from_secs(10),
        )
        .expect("bounded stdout run must succeed");
        assert!(output.status.success());
        assert_eq!(output.stdout.len(), limit);
        assert!(
            output.stdout.capacity() <= limit,
            "stdout capacity {} must stay bounded at limit {limit}",
            output.stdout.capacity()
        );
        assert!(output.stdout.starts_with(b"HEADER1234"));
    }

    #[cfg(unix)]
    #[test]
    fn run_command_bounded_times_out_when_child_closes_stdout_and_hangs() {
        let dir = TempDirGuard::new("spatial_viewer_bounded_close_stdout");
        let pid_file = dir.path().join("pids.txt");
        let closed_marker = dir.path().join("stdout_closed");
        let _cleanup = test_support::PidFileCleanupGuard(pid_file.clone());
        let script = dir.path().join("close_stdout_hang.sh");
        test_support::write_script(
            &script,
            &format!(
                "#!/bin/sh\nprintf '%s\\n' \"$$\" > \"{tmp}\" && mv \"{tmp}\" \"{dst}\"\nprintf 'done'\nexec 1>&-\n: > \"{closed}\"\nsleep 30\n",
                tmp = dir.path().join("pids.tmp").display(),
                dst = pid_file.display(),
                closed = closed_marker.display(),
            ),
        );

        let timeout = Duration::from_millis(750);
        let started = Instant::now();
        let script_clone = script.clone();
        let error = run_with_watchdog(
            Duration::from_secs(10),
            "run_command_bounded close-stdout hang",
            move || run_command_bounded(Command::new(&script_clone), 64, Instant::now() + timeout),
        )
        .expect_err("child hanging after closing stdout must time out");
        let elapsed = started.elapsed();
        assert!(
            error.downcast_ref::<CommandTimedOut>().is_some(),
            "expected CommandTimedOut, got: {error:#}"
        );
        assert!(
            closed_marker.exists(),
            "stand-in must have closed stdout before timing out so the post-EOF wait loop ran"
        );
        assert!(
            elapsed < timeout + Duration::from_secs(2),
            "timed out too slowly: {elapsed:?}"
        );
        test_support::assert_single_pid_reaped(&pid_file, "run_command_bounded close-stdout");
    }

    #[cfg(windows)]
    #[test]
    fn run_command_bounded_kills_hanging_process_on_windows() {
        let dir = TempDirGuard::new("spatial_viewer_bounded_win_hang");
        let pid_file = dir.path().join("pid.txt");
        let tmp_file = dir.path().join("pid.tmp");
        let ps_cmd = format!(
            "Set-Content -Path '{}' -Value $PID; Move-Item -Force '{}' '{}'; Start-Sleep -Seconds 30",
            tmp_file.display(),
            tmp_file.display(),
            pid_file.display(),
        );
        let timeout = Duration::from_millis(1500);
        let started = Instant::now();
        let error = run_with_watchdog(
            Duration::from_secs(15),
            "run_command_bounded windows hang",
            move || {
                let mut command = Command::new("powershell.exe");
                command.args(["-NoProfile", "-Command", &ps_cmd]);
                run_command_bounded(command, 64, Instant::now() + timeout)
            },
        )
        .expect_err("hanging Windows process must time out");
        let elapsed = started.elapsed();
        assert!(
            error.downcast_ref::<CommandTimedOut>().is_some(),
            "expected CommandTimedOut, got: {error:#}"
        );
        assert!(
            elapsed < timeout + Duration::from_secs(5),
            "Windows timeout took too long: {elapsed:?}"
        );
        if let Ok(pid_text) = std::fs::read_to_string(&pid_file) {
            if let Ok(pid) = pid_text.trim().parse::<u32>() {
                let out = Command::new("tasklist")
                    .args(["/FI", &format!("PID eq {pid}"), "/FO", "CSV", "/NH"])
                    .output()
                    .expect("run tasklist");
                let listing = String::from_utf8_lossy(&out.stdout);
                assert!(
                    !listing.contains(&format!("\"{pid}\"")),
                    "Windows process {pid} was left running: {listing}"
                );
            }
        }
    }
}
