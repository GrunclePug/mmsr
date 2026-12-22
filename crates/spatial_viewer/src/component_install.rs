//! Runs one installer: a program with its arguments, never a shell, in a
//! folder and with an environment that cannot change what it installs. Its
//! output goes to a log, whose last line is shown as it runs.

use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::time::{Duration, Instant};

use crossbeam_channel::{unbounded, Receiver};

/// How often a running installer is looked at.
const POLL: Duration = Duration::from_millis(500);
/// How much of the end of the log is read for its last lines.
const TAIL_BYTES: u64 = 8 * 1024;
/// Fits one line of the Components screen, whose keys would otherwise move
/// with every line an installer writes.
const LINE_CHARS: usize = 80;
/// Lines of a failed install's output shown with it.
const FAILURE_LINES: usize = 3;

/// The variables an installer gets besides `PATH`. The rest stay behind, as a
/// project folder's own setup may have put them there: `UV_INDEX_URL` names
/// another server, `XDG_CONFIG_HOME` a folder whose git settings can.
#[cfg(not(windows))]
const PASSED_ON: &[&str] = &[
    // The user, whose own settings and folders the installers use. The viewer
    // looks for what was installed in this home folder too.
    "HOME",
    "USER",
    "LOGNAME",
    // Room for downloads where `/tmp` is small. New names are made in it.
    "TMPDIR",
    // The language of what they say.
    "LANG",
    "LC_ALL",
    "LC_MESSAGES",
    // The way out of a network that has only a proxy, and the certificates of
    // one that signs its own. The servers asked stay the same.
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "GIT_PROXY_SSL_CAINFO",
    "GIT_SSL_CAINFO",
    "GIT_SSL_CAPATH",
    "UV_NATIVE_TLS",
    "UV_SYSTEM_CERTS",
];
/// What Windows sets for every program, which winget and the system's own
/// libraries look their folders up in, and the proxy.
#[cfg(windows)]
const PASSED_ON: &[&str] = &[
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "USERNAME",
    "USERPROFILE",
    "APPDATA",
    "LOCALAPPDATA",
    "TEMP",
    "TMP",
    "PROGRAMDATA",
    "PROGRAMFILES",
    "PROGRAMFILES(X86)",
    "PROGRAMW6432",
    "PROCESSOR_ARCHITECTURE",
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "NO_PROXY",
];

#[derive(Debug, PartialEq)]
pub(crate) enum Failure {
    /// The user closed the password prompt.
    Dismissed,
    /// Anything else, and what was said about it.
    Failed(String),
}

enum Progress {
    Running(String, Duration),
    Ended(Result<(), Failure>),
}

/// An installer at work. It is left to finish if the viewer closes: stopping
/// a package manager halfway can leave the system half updated, and one that
/// runs as root is not the viewer's to stop.
pub(crate) struct Install {
    progress: Receiver<Progress>,
    /// The last line it wrote, and how long it has run.
    pub line: String,
    pub elapsed: Duration,
}

impl Install {
    pub(crate) fn start(command: Vec<String>, log: PathBuf) -> Self {
        let (send, progress) = unbounded();
        std::thread::spawn(move || {
            // Nobody listens any more once the viewer is closing.
            let result = run(&command, &log, |line, elapsed| {
                let _ = send.send(Progress::Running(line, elapsed));
            });
            let _ = send.send(Progress::Ended(result));
        });
        Self {
            progress,
            line: String::new(),
            elapsed: Duration::ZERO,
        }
    }

    /// Catches up with it, and says how it ended once it has.
    pub(crate) fn ended(&mut self) -> Option<Result<(), Failure>> {
        match self.progress.try_iter().last()? {
            Progress::Running(line, elapsed) => {
                (self.line, self.elapsed) = (line, elapsed);
                None
            }
            Progress::Ended(result) => Some(result),
        }
    }
}

/// Runs `command` to its end, reporting its last output line as it goes.
fn run(
    command: &[String],
    log: &Path,
    mut report: impl FnMut(String, Duration),
) -> Result<(), Failure> {
    let start = |error: io::Error| Failure::Failed(format!("It did not start: {error}"));
    let (program, args) = command.split_first().expect("an installer has a program");
    if let Some(folder) = log.parent() {
        fs::create_dir_all(folder).map_err(start)?;
    }
    // A file rather than a pipe: the installer outlives the viewer, and a
    // pipe nobody reads would stop it.
    let output = File::create(log).map_err(start)?;
    let mut process = Command::new(program);
    process
        .args(args)
        .env_clear()
        .envs(neutral_environment(std::env::vars_os()))
        .env("GIT_TERMINAL_PROMPT", "0")
        .env("NO_COLOR", "1")
        // The viewer may have been started in a folder of downloads.
        .current_dir(
            std::env::home_dir()
                .filter(|home| home.is_absolute() && home.is_dir())
                .unwrap_or_else(|| PathBuf::from("/")),
        )
        .stdin(Stdio::null())
        .stderr(output.try_clone().map_err(start)?)
        .stdout(output);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Ctrl+C in the viewer's terminal is not meant for it.
        process.process_group(0);
    }
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        process.creation_flags(CREATE_NO_WINDOW);
    }
    let started = Instant::now();
    let mut child = process.spawn().map_err(start)?;
    let status = loop {
        if let Some(status) = child.try_wait().map_err(start)? {
            break status;
        }
        report(last_lines(log, 1), started.elapsed());
        std::thread::sleep(POLL);
    };
    ended(program, status, log)
}

/// Those of `variables` an installer gets, with a `PATH` of absolute folders
/// only: the others would be looked up in whatever folder a program happens to
/// run in.
fn neutral_environment(
    variables: impl Iterator<Item = (OsString, OsString)>,
) -> impl Iterator<Item = (OsString, OsString)> {
    variables.filter_map(|(name, value)| {
        // Windows does not tell `Path` from `PATH`, and proxies go by both.
        let known = name.to_string_lossy().to_uppercase();
        if known == "PATH" {
            let folders = std::env::split_paths(&value).filter(|folder| folder.is_absolute());
            return Some((name, std::env::join_paths(folders).ok()?));
        }
        PASSED_ON.contains(&&*known).then_some((name, value))
    })
}

fn ended(program: &str, status: ExitStatus, log: &Path) -> Result<(), Failure> {
    if status.success() {
        return Ok(());
    }
    let is_pkexec = Path::new(program).file_name() == Some(OsStr::new("pkexec"));
    // How pkexec ends when its prompt was closed, and when it may not run.
    Err(match status.code().filter(|_| is_pkexec) {
        Some(126) => Failure::Dismissed,
        Some(127) => Failure::Failed(
            "Your system did not allow it, or has no way to ask for your password.".to_owned(),
        ),
        _ => {
            let said = last_lines(log, FAILURE_LINES);
            let said = format!("{said}\n({status}) Full output: {}", log.display());
            Failure::Failed(said.trim_start().to_owned())
        }
    })
}

fn last_lines(log: &Path, count: usize) -> String {
    let read = || -> io::Result<Vec<u8>> {
        let mut file = File::open(log)?;
        let start = file.metadata()?.len().saturating_sub(TAIL_BYTES);
        file.seek(SeekFrom::Start(start))?;
        let mut tail = Vec::new();
        file.take(TAIL_BYTES).read_to_end(&mut tail)?;
        Ok(tail)
    };
    let tail = read().unwrap_or_default();
    readable_tail(&String::from_utf8_lossy(&tail), count)
}

/// The last `count` lines of `output` that say something, as they read. A
/// progress bar redrawn in place counts as lines.
fn readable_tail(output: &str, count: usize) -> String {
    let plain = without_escapes(output);
    let mut lines: Vec<String> = plain
        .split(['\n', '\r'])
        .rev()
        .map(|line| readable(line).chars().take(LINE_CHARS).collect())
        .filter(|line: &String| line.chars().any(char::is_alphanumeric))
        .take(count)
        .collect();
    lines.reverse();
    lines.join("\n")
}

/// The start of `text` from elsewhere, as two lines of the screen can show it.
pub(crate) fn readable_start(text: &str) -> String {
    let plain = without_escapes(text);
    let mut words: Vec<_> = plain.split_whitespace().map(readable).collect();
    words.retain(|word| !word.is_empty());
    let line = words.join(" ");
    match line.char_indices().nth(2 * LINE_CHARS) {
        Some((end, _)) => format!("{}...", line[..end].trim_end()),
        None => line,
    }
}

/// `line` without what hides or reorders text.
fn readable(line: &str) -> String {
    let shown = line
        .chars()
        .filter(|&character| !character.is_control() && !is_invisible(character));
    shown.collect::<String>().trim().to_owned()
}

/// Zero-width characters, those that set the direction of text, and those that
/// are blank though they count as letters.
fn is_invisible(character: char) -> bool {
    matches!(
        character,
        '\u{ad}'
            | '\u{34f}'
            | '\u{61c}'
            | '\u{115f}'
            | '\u{1160}'
            | '\u{180e}'
            | '\u{200b}'..='\u{200f}'
            | '\u{2028}'..='\u{202e}'
            | '\u{2060}'..='\u{206f}'
            | '\u{3164}'
            | '\u{feff}'
            | '\u{ffa0}'
            | '\u{e0000}'..='\u{e0fff}'
    )
}

/// `output` without terminal codes: `ESC [ ... letter`, strings such as window
/// titles and links (`ESC ] ... BEL` or `ESC ] ... ESC \`), and short ones.
fn without_escapes(output: &str) -> String {
    let mut plain = String::with_capacity(output.len());
    let mut characters = output.chars().peekable();
    while let Some(character) = characters.next() {
        if character != '\u{1b}' {
            plain.push(character);
            continue;
        }
        match characters.next() {
            Some('[') => {
                characters.find(|code| ('\u{40}'..='\u{7e}').contains(code));
            }
            Some(']' | 'P' | 'X' | '^' | '_') => {
                while let Some(code) = characters.next() {
                    if code == '\u{7}' || code == '\u{1b}' && characters.next_if_eq(&'\\').is_some()
                    {
                        break;
                    }
                }
            }
            Some(' '..='/') => {
                characters.next();
            }
            _ => {}
        }
    }
    plain
}

/// `command` as it would be typed, each part quoted where it has to be.
pub(crate) fn command_line(command: &[String]) -> String {
    let quoted: Vec<_> = command.iter().map(|part| quoted(part)).collect();
    quoted.join(" ")
}

fn quoted(part: &str) -> String {
    let plain = |character: char| {
        character.is_alphanumeric()
            || "-_./:=+,@%".contains(character)
            || (cfg!(windows) && character == '\\')
    };
    if !part.is_empty() && part.chars().all(plain) {
        part.to_owned()
    } else if cfg!(windows) {
        format!("\"{part}\"")
    } else {
        format!("'{}'", part.replace('\'', r"'\''"))
    }
}

/// Adds what an installer put on the user's `PATH` to the viewer's own, which
/// Windows leaves as it was. Installers add whole paths; an entry with a
/// `%NAME%` in it was there before.
#[cfg(windows)]
pub(crate) fn adopt_new_path_folders() {
    let saved = windows_registry::CURRENT_USER
        .open("Environment")
        .and_then(|variables| variables.get_string("Path"))
        .unwrap_or_default();
    let current = std::env::var_os("PATH").unwrap_or_default();
    let mut folders: Vec<PathBuf> = std::env::split_paths(&current).collect();
    for folder in std::env::split_paths(&saved) {
        if folder.is_absolute() && !folders.contains(&folder) {
            folders.push(folder);
        }
    }
    if let Ok(path) = std::env::join_paths(folders) {
        std::env::set_var("PATH", path);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_is_shown_as_it_reads() {
        let output = "resolving\n\u{1b}[31merror:\u{1b}[0m no space\r\n ▏▏▏ \n\n";
        assert_eq!(readable_tail(output, 1), "error: no space");
        assert_eq!(readable_tail(output, 5), "resolving\nerror: no space");
        assert_eq!(readable_tail("10%\r55%\r", 1), "55%");
        assert_eq!(readable_tail("", 3), "");
        for (output, shown) in [
            // Text that hides or reorders itself.
            (
                "ok \u{202e}drowssap\u{200b}\u{2066}x\u{feff}",
                "ok drowssapx",
            ),
            // Window titles and links, closed either way or not at all.
            ("\u{1b}]0;title\u{7}done", "done"),
            ("\u{1b}]8;;http://x\u{1b}\\link\u{1b}]8;;\u{1b}\\", "link"),
            ("ok\u{1b}]0;never closed", "ok"),
            ("\u{1b}(Bplain\u{1b}=", "plain"),
            ("last\n\u{3164}\u{e0041}", "last"),
        ] {
            assert_eq!(readable_tail(output, 1), shown);
        }
    }

    #[test]
    fn text_from_elsewhere_is_shown_in_two_lines_at_most() {
        assert_eq!(readable_start("  my \ttool\n"), "my tool");
        let foreign = format!(
            "a\u{202e}b\u{1b}[31m\n\nPress Install. {}",
            "c".repeat(9000)
        );
        let shown = readable_start(&foreign);
        assert!(shown.starts_with("ab Press Install. ccc") && shown.ends_with("c..."));
        assert_eq!(shown.chars().count(), 2 * LINE_CHARS + 3);
    }

    #[cfg(unix)]
    #[test]
    fn shown_commands_quote_what_a_shell_would_split() {
        let command = ["/usr/bin/uv", "install", "a[gpu] @ git+https://x/y", "it's"];
        assert_eq!(
            command_line(&command.map(str::to_owned)),
            r"/usr/bin/uv install 'a[gpu] @ git+https://x/y' 'it'\''s'"
        );
    }

    #[cfg(unix)]
    #[test]
    fn nothing_around_the_viewer_changes_what_is_installed() {
        let around = [
            ("PATH", ":/usr/bin:bin:/bin"),
            ("UV_INDEX_URL", "http://elsewhere.invalid"),
            ("GIT_CONFIG_COUNT", "1"),
            // Folders with settings for git and uv, and with programs of uv's.
            ("XDG_CONFIG_HOME", "/project"),
            ("XDG_CONFIG_DIRS", "/project"),
            ("XDG_DATA_HOME", "/project"),
            ("XDG_CACHE_HOME", "/project"),
            ("LD_PRELOAD", "/project/library.so"),
            ("https_proxy", "http://proxy"),
            ("GIT_SSL_CAINFO", "/etc/proxy.pem"),
            ("HOME", "/home/me"),
        ];
        let kept: Vec<_> =
            neutral_environment(around.iter().map(|&(n, v)| (n.into(), v.into()))).collect();
        let expected = [
            ("PATH", "/usr/bin:/bin"),
            ("https_proxy", "http://proxy"),
            ("GIT_SSL_CAINFO", "/etc/proxy.pem"),
            ("HOME", "/home/me"),
        ];
        assert_eq!(kept, expected.map(|(n, v)| (n.into(), v.into())));
    }

    /// Runs a script standing in for the installer called `name`.
    #[cfg(unix)]
    fn run_script(name: &str, body: &str) -> (Result<(), Failure>, String) {
        use crate::ffmpeg_pipe::test_support::{write_script, TempDirGuard};

        let folder = TempDirGuard::new("component-install");
        let script = folder.path().join(name);
        write_script(&script, &format!("#!/bin/sh\n{body}\n"));
        let log = folder.path().join("state").join("install.log");
        let command = [script.to_str().unwrap(), "$HOME; exit 3"].map(str::to_owned);
        let result = run(&command, &log, |_, _| {});
        (result, fs::read_to_string(log).unwrap())
    }

    #[cfg(unix)]
    #[test]
    fn an_installer_gets_its_arguments_unread_and_runs_in_the_home_folder() {
        let (result, log) = run_script("installer", r#"echo "got $1"; pwd -P"#);
        assert_eq!(result, Ok(()));
        let home = std::env::home_dir().filter(|home| home.is_dir());
        let folder = fs::canonicalize(home.unwrap_or_else(|| "/".into())).unwrap();
        assert_eq!(log, format!("got $HOME; exit 3\n{}\n", folder.display()));
    }

    #[cfg(unix)]
    #[test]
    fn a_failure_says_why() {
        let failing = "echo working; echo 'error: target not found' >&2; exit 126";
        let (Err(Failure::Failed(said)), _) = run_script("installer", failing) else {
            panic!("it failed");
        };
        assert!(
            said.starts_with("working\nerror: target not found\n(exit status: 126)"),
            "{said}"
        );
        assert_eq!(run_script("pkexec", failing).0, Err(Failure::Dismissed));
        assert!(
            matches!(run_script("pkexec", "exit 127").0, Err(Failure::Failed(said)) if said.contains("password"))
        );

        let missing = ["/nowhere/installer".to_owned()];
        let folder = crate::ffmpeg_pipe::test_support::TempDirGuard::new("component-missing");
        let result = run(&missing, &folder.path().join("install.log"), |_, _| {});
        assert!(
            matches!(&result, Err(Failure::Failed(said)) if said.starts_with("It did not start")),
            "{result:?}"
        );
    }
}
