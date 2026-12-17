use std::fs;
use std::io::Write;
use std::net::{SocketAddr, ToSocketAddrs};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use spatial_host::resources::HostConfig;
use spatial_host::server::Host;
use spatial_host::supervisor::SupervisorOptions;

const HELP: &str = "Usage: spatial_host [--host HOST] [--port PORT] [--state-dir DIR]
                    [--plugins-dir DIR] [--path-plugin DIR]...
                    [--token TOKEN | --token-file FILE] [--write-token-file FILE]
                    [--gpu-vram-mib MIB] [--gpu-headroom-mib MIB]
                    [--ram-mib MIB] [--ram-headroom-mib MIB] [--cpu-limit N]
                    [--plugin-startup-timeout-ms MS]";

struct Options {
    host: String,
    port: u16,
    state_dir: PathBuf,
    plugins_dir: Option<PathBuf>,
    paths: Vec<PathBuf>,
    token: Option<String>,
    token_file: Option<PathBuf>,
    write_token_file: Option<PathBuf>,
    resources: HostConfig,
    supervision: SupervisorOptions,
}

impl Default for Options {
    fn default() -> Self {
        let state_dir = dirs::data_local_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("spatial-host");
        Self {
            host: "127.0.0.1".into(),
            port: 8765,
            state_dir,
            plugins_dir: None,
            paths: Vec::new(),
            token: None,
            token_file: None,
            write_token_file: None,
            resources: HostConfig::default(),
            supervision: SupervisorOptions::default(),
        }
    }
}

fn options(args: impl IntoIterator<Item = String>) -> Result<Option<Options>> {
    options_with_env(args, |key| std::env::var(key).ok())
}

fn options_with_env(
    args: impl IntoIterator<Item = String>,
    mut env_lookup: impl FnMut(&str) -> Option<String>,
) -> Result<Option<Options>> {
    let mut options = Options {
        resources: HostConfig::from_env_lookup(&mut env_lookup),
        ..Options::default()
    };
    if let Some(millis) = env_lookup("SPATIAL_PLUGIN_STARTUP_TIMEOUT_MS") {
        options.supervision.startup_timeout =
            startup_timeout(&millis).context("Invalid SPATIAL_PLUGIN_STARTUP_TIMEOUT_MS")?;
    }
    let mut args = args.into_iter();
    while let Some(flag) = args.next() {
        if matches!(flag.as_str(), "-h" | "--help") {
            return Ok(None);
        }
        let value = || format!("Missing value for {flag}");
        match flag.as_str() {
            "--host" => options.host = args.next().with_context(value)?,
            "--port" => {
                options.port = args
                    .next()
                    .with_context(value)?
                    .parse()
                    .context("Invalid port")?
            }
            "--state-dir" => options.state_dir = args.next().with_context(value)?.into(),
            "--plugins-dir" => options.plugins_dir = Some(args.next().with_context(value)?.into()),
            "--path-plugin" => options.paths.push(args.next().with_context(value)?.into()),
            "--token" => options.token = Some(args.next().with_context(value)?),
            "--token-file" => options.token_file = Some(args.next().with_context(value)?.into()),
            "--write-token-file" => {
                options.write_token_file = Some(args.next().with_context(value)?.into())
            }
            "--gpu-vram-mib" => {
                options.resources.gpu_vram_mib = Some(
                    args.next()
                        .with_context(value)?
                        .parse()
                        .context("Invalid --gpu-vram-mib")?,
                );
            }
            "--gpu-headroom-mib" => {
                options.resources.gpu_headroom_mib = Some(
                    args.next()
                        .with_context(value)?
                        .parse()
                        .context("Invalid --gpu-headroom-mib")?,
                );
            }
            "--ram-mib" => {
                options.resources.ram_mib = Some(
                    args.next()
                        .with_context(value)?
                        .parse()
                        .context("Invalid --ram-mib")?,
                );
            }
            "--ram-headroom-mib" => {
                options.resources.ram_headroom_mib = Some(
                    args.next()
                        .with_context(value)?
                        .parse()
                        .context("Invalid --ram-headroom-mib")?,
                );
            }
            "--cpu-limit" => {
                let limit: usize = args
                    .next()
                    .with_context(value)?
                    .parse()
                    .context("Invalid --cpu-limit")?;
                if limit == 0 {
                    bail!("--cpu-limit must be at least 1");
                }
                options.resources.cpu_limit = Some(limit);
            }
            "--plugin-startup-timeout-ms" => {
                options.supervision.startup_timeout =
                    startup_timeout(&args.next().with_context(value)?)
                        .context("Invalid --plugin-startup-timeout-ms")?;
            }
            _ => bail!("Unknown option {flag}"),
        }
    }
    if options.token.is_some() && options.token_file.is_some() {
        bail!("Use either --token or --token-file");
    }
    Ok(Some(options))
}

fn startup_timeout(millis: &str) -> Result<std::time::Duration> {
    let millis: u64 = millis.trim().parse()?;
    if millis == 0 {
        bail!("must be at least 1");
    }
    Ok(std::time::Duration::from_millis(millis))
}

fn write_token_file(path: &Path, token: &str) -> Result<()> {
    let parent = path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    let mut file = tempfile::NamedTempFile::new_in(parent)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        file.as_file()
            .set_permissions(fs::Permissions::from_mode(0o600))?;
    }
    writeln!(file, "{token}")?;
    file.as_file().sync_all()?;
    file.persist(path)?;
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args().skip(1).peekable();
    if args.peek().is_some_and(|arg| arg == "--lua-worker") {
        args.next();
        let worker_args: Vec<String> = args.collect();
        return spatial_luau_worker::run_lua_worker_from_args(&worker_args);
    }
    let Some(options) = options(args)? else {
        println!("{HELP}");
        return Ok(());
    };
    let token = if let Some(token) = options.token {
        token
    } else if let Some(file) = options.token_file {
        fs::read_to_string(file)?.trim().to_owned()
    } else {
        spatial_host::generate_token()?
    };
    if options.resources.has_overrides() {
        eprintln!(
            "Spatial host resource overrides: gpu_vram_mib={:?} gpu_headroom_mib={:?} ram_mib={:?} ram_headroom_mib={:?} cpu_limit={:?}",
            options.resources.gpu_vram_mib,
            options.resources.gpu_headroom_mib,
            options.resources.ram_mib,
            options.resources.ram_headroom_mib,
            options.resources.cpu_limit,
        );
    }
    let host = Arc::new(Host::with_resource_config(
        token.clone(),
        &options.state_dir,
        options.plugins_dir.as_deref(),
        &options.paths,
        options.resources,
        options.supervision,
    )?);
    let listen: SocketAddr = (options.host.as_str(), options.port)
        .to_socket_addrs()?
        .next()
        .context("Host did not resolve to a listen address")?;
    let server = Arc::new(tiny_http::Server::http(listen).map_err(|error| anyhow::anyhow!(error))?);
    let _shutdown_hook = install_shutdown_handler(Arc::clone(&server))?;
    let listen = server
        .server_addr()
        .to_ip()
        .context("Expected a TCP listener")?;
    if let Some(path) = options.write_token_file {
        write_token_file(&path, &token)?;
    } else if !std::env::args().any(|argument| argument == "--token" || argument == "--token-file")
    {
        write_token_file(&options.state_dir.join("host.token"), &token)?;
    }
    eprintln!("Spatial host listening on http://{listen}");
    Arc::clone(&host).serve(&server, listen);
    host.shutdown();
    Ok(())
}

#[cfg(unix)]
mod shutdown_signal {
    use std::io;
    use std::mem::MaybeUninit;
    use std::sync::atomic::{AtomicI32, Ordering};
    use std::sync::Arc;
    use std::thread::{self, JoinHandle};

    use anyhow::{Context, Result};

    static WAKE_WRITE_FD: AtomicI32 = AtomicI32::new(-1);

    extern "C" fn handle_signal(_signal: libc::c_int) {
        let saved_errno = errno::errno();
        let fd = WAKE_WRITE_FD.load(Ordering::Acquire);
        if fd >= 0 {
            let byte = [1u8];
            // POSIX async-signal-safe non-blocking write to unblock the watcher thread.
            let _ = unsafe { libc::write(fd, byte.as_ptr().cast(), byte.len()) };
        }
        errno::set_errno(saved_errno);
    }

    pub(super) struct ShutdownGuard {
        write_fd: libc::c_int,
        previous: [(libc::c_int, libc::sigaction); 2],
        watcher: Option<JoinHandle<()>>,
    }

    impl Drop for ShutdownGuard {
        fn drop(&mut self) {
            for (signal, action) in &self.previous {
                unsafe {
                    libc::sigaction(*signal, action, std::ptr::null_mut());
                }
            }
            WAKE_WRITE_FD.store(-1, Ordering::Release);
            let byte = [1u8];
            let _ = unsafe { libc::write(self.write_fd, byte.as_ptr().cast(), byte.len()) };
            if let Some(watcher) = self.watcher.take() {
                let _ = watcher.join();
            }
            // Keep both FD_CLOEXEC pipe ends open until process exit so an
            // in-flight signal handler cannot write to EPIPE or a reused fd.
        }
    }

    fn set_cloexec(fd: libc::c_int) -> Result<()> {
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFD) };
        if flags < 0 {
            return Err(io::Error::last_os_error()).context("Read pipe fd flags");
        }
        if unsafe { libc::fcntl(fd, libc::F_SETFD, flags | libc::FD_CLOEXEC) } < 0 {
            return Err(io::Error::last_os_error()).context("Set FD_CLOEXEC on signal pipe");
        }
        Ok(())
    }

    fn set_nonblock(fd: libc::c_int) -> Result<()> {
        let flags = unsafe { libc::fcntl(fd, libc::F_GETFL) };
        if flags < 0 {
            return Err(io::Error::last_os_error()).context("Read pipe status flags");
        }
        if unsafe { libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK) } < 0 {
            return Err(io::Error::last_os_error()).context("Set O_NONBLOCK on signal pipe");
        }
        Ok(())
    }

    fn register(signal: libc::c_int) -> Result<libc::sigaction> {
        let mut action: libc::sigaction = unsafe { MaybeUninit::zeroed().assume_init() };
        action.sa_sigaction = handle_signal as *const () as usize;
        action.sa_flags = libc::SA_RESTART;
        unsafe {
            libc::sigemptyset(&mut action.sa_mask);
        }
        let mut previous = MaybeUninit::<libc::sigaction>::uninit();
        if unsafe { libc::sigaction(signal, &action, previous.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error())
                .with_context(|| format!("Install handler for signal {signal}"));
        }
        Ok(unsafe { previous.assume_init() })
    }

    pub(super) fn install(server: Arc<tiny_http::Server>) -> Result<ShutdownGuard> {
        let mut fds = [-1; 2];
        if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
            return Err(io::Error::last_os_error()).context("Create shutdown signal pipe");
        }
        let (read_fd, write_fd) = (fds[0], fds[1]);
        if let Err(error) = set_cloexec(read_fd)
            .and_then(|()| set_cloexec(write_fd))
            .and_then(|()| set_nonblock(write_fd))
        {
            unsafe {
                libc::close(read_fd);
                libc::close(write_fd);
            }
            return Err(error);
        }
        if WAKE_WRITE_FD
            .compare_exchange(-1, write_fd, Ordering::AcqRel, Ordering::Acquire)
            .is_err()
        {
            unsafe {
                libc::close(read_fd);
                libc::close(write_fd);
            }
            anyhow::bail!("Shutdown signal handler already installed");
        }
        let prev_term = match register(libc::SIGTERM) {
            Ok(previous) => previous,
            Err(error) => {
                WAKE_WRITE_FD.store(-1, Ordering::Release);
                unsafe {
                    libc::close(read_fd);
                    libc::close(write_fd);
                }
                return Err(error);
            }
        };
        let prev_int = match register(libc::SIGINT) {
            Ok(previous) => previous,
            Err(error) => {
                unsafe {
                    libc::sigaction(libc::SIGTERM, &prev_term, std::ptr::null_mut());
                }
                WAKE_WRITE_FD.store(-1, Ordering::Release);
                return Err(error);
            }
        };
        let watcher = thread::Builder::new()
            .name("spatial-host-signal".into())
            .spawn(move || {
                let mut byte = [0u8];
                loop {
                    let read = unsafe { libc::read(read_fd, byte.as_mut_ptr().cast(), 1) };
                    if read < 0 && io::Error::last_os_error().raw_os_error() == Some(libc::EINTR) {
                        continue;
                    }
                    break;
                }
                // Intentionally leave `read_fd` open until process exit (see ShutdownGuard::drop).
                server.unblock();
            });
        let watcher = match watcher {
            Ok(watcher) => watcher,
            Err(error) => {
                unsafe {
                    libc::sigaction(libc::SIGINT, &prev_int, std::ptr::null_mut());
                    libc::sigaction(libc::SIGTERM, &prev_term, std::ptr::null_mut());
                }
                WAKE_WRITE_FD.store(-1, Ordering::Release);
                return Err(error).context("Spawn shutdown signal watcher");
            }
        };
        Ok(ShutdownGuard {
            write_fd,
            previous: [(libc::SIGTERM, prev_term), (libc::SIGINT, prev_int)],
            watcher: Some(watcher),
        })
    }
}

#[cfg(unix)]
fn install_shutdown_handler(
    server: Arc<tiny_http::Server>,
) -> Result<shutdown_signal::ShutdownGuard> {
    shutdown_signal::install(server)
}

#[cfg(not(unix))]
fn install_shutdown_handler(_server: Arc<tiny_http::Server>) -> Result<()> {
    Ok(())
}

#[cfg(test)]
mod resource_option_tests {
    use super::*;
    use std::collections::BTreeMap;

    #[test]
    fn parses_resource_cli_flags_and_env_precedence() {
        let env: BTreeMap<&str, &str> = BTreeMap::from([
            ("SPATIAL_GPU_VRAM_MIB", "16384"),
            ("SPATIAL_GPU_HEADROOM_MIB", "1024"),
            ("SPATIAL_RAM_MIB", "32768"),
            ("SPATIAL_RAM_HEADROOM_MIB", "2048"),
            ("SPATIAL_CPU_LIMIT", "6"),
        ]);
        let parsed = options_with_env(
            [
                "--gpu-vram-mib".to_owned(),
                "24576".to_owned(),
                "--cpu-limit".to_owned(),
                "12".to_owned(),
            ],
            |key| env.get(key).map(|v| (*v).to_owned()),
        )
        .unwrap()
        .unwrap();
        assert_eq!(parsed.resources.gpu_vram_mib, Some(24576));
        assert_eq!(parsed.resources.gpu_headroom_mib, Some(1024));
        assert_eq!(parsed.resources.ram_mib, Some(32768));
        assert_eq!(parsed.resources.ram_headroom_mib, Some(2048));
        assert_eq!(parsed.resources.cpu_limit, Some(12));
    }

    #[test]
    fn parses_all_resource_cli_flags_and_rejects_zero_cpu_limit() {
        let parsed = options_with_env(
            [
                "--gpu-vram-mib",
                "0",
                "--gpu-headroom-mib",
                "512",
                "--ram-mib",
                "16384",
                "--ram-headroom-mib",
                "1024",
                "--cpu-limit",
                "4",
            ]
            .into_iter()
            .map(str::to_owned),
            |_| None,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            parsed.resources,
            HostConfig {
                gpu_vram_mib: Some(0),
                gpu_headroom_mib: Some(512),
                ram_mib: Some(16384),
                ram_headroom_mib: Some(1024),
                cpu_limit: Some(4),
            }
        );

        let err = options_with_env(["--cpu-limit".to_owned(), "0".to_owned()], |_| None);
        assert!(err.is_err());
    }

    #[test]
    fn plugin_startup_timeout_comes_from_env_or_flag_and_rejects_zero() {
        let default = options_with_env([], |_| None).unwrap().unwrap();
        assert_eq!(default.supervision, SupervisorOptions::default());
        let env =
            |key: &str| (key == "SPATIAL_PLUGIN_STARTUP_TIMEOUT_MS").then(|| "30000".to_owned());
        let parsed = options_with_env([], env).unwrap().unwrap();
        assert_eq!(
            parsed.supervision.startup_timeout,
            std::time::Duration::from_secs(30)
        );
        let parsed = options_with_env(
            ["--plugin-startup-timeout-ms".to_owned(), "45000".to_owned()],
            env,
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            parsed.supervision.startup_timeout,
            std::time::Duration::from_secs(45)
        );
        let zero = ["--plugin-startup-timeout-ms".to_owned(), "0".to_owned()];
        assert!(options_with_env(zero, |_| None).is_err());
        assert!(options_with_env([], |_| Some("0".to_owned())).is_err());
    }
}

#[cfg(all(test, unix))]
mod tests {
    use super::*;
    use std::os::unix::fs::PermissionsExt;

    #[test]
    fn generated_token_file_is_private() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("token");
        let token = spatial_host::generate_token().unwrap();
        write_token_file(&file, &token).unwrap();
        assert_eq!(
            fs::metadata(&file).unwrap().permissions().mode() & 0o777,
            0o600
        );
        assert_eq!(fs::read_to_string(file).unwrap().trim(), token);
    }
}
