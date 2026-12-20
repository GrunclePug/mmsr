//! Running yt-dlp three ways: saving the videos a URL leads to, describing
//! them for streaming (their details and a thumbnail, no video), and
//! resolving where one streams from right now.

use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use reqwest::Url;
use serde_json::Value;
use spatial_api::{MediaInput, MediaStream};

use crate::cookies::BrowserCookies;
use crate::{DownloadProgress, StreamSource};

/// A playlist (a channel, a feed) contributes at most this many videos per
/// page, so one link cannot pull in a whole site.
const MAX_VIDEOS_PER_LINK: u32 = 100;
/// How often a running yt-dlp is checked for cancellation.
const PROCESS_POLL: Duration = Duration::from_millis(100);
/// Where in a video a stand-in thumbnail is taken when the site offers none.
const STILL_SECONDS: &str = "1";
/// The file names videos and thumbnails get in a catalog's cache folder.
pub(crate) const CACHE_OUTPUT_TEMPLATE: &str = "%(extractor_key)s-%(id).60B.%(ext)s";
/// The file names videos get when saved for the user.
pub(crate) const SAVED_OUTPUT_TEMPLATE: &str = "%(title).80B [%(id).40B].%(ext)s";

/// One yt-dlp run a page asks for.
pub(crate) struct VideoTarget {
    pub url: Url,
    pub extractors: Extractors,
    /// The page that links the URL, unless the URL is that page.
    pub referrer: Option<Url>,
}

/// Which of yt-dlp's extractors may handle a URL.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Extractors {
    /// Every extractor, including the generic one that reads any page or
    /// file: for a video file, a stream playlist or an embedded player.
    All,
    /// Only the site-specific extractors: for a page the crawl reads itself,
    /// where the generic extractor would only find what the crawl already
    /// found.
    SiteSpecific,
}

/// A file one run produced: a saved video, or the thumbnail of a video that
/// streams.
pub(crate) struct FoundMedia {
    pub path: PathBuf,
    /// Set for a video described rather than saved.
    pub stream: Option<StreamSource>,
}

/// What one yt-dlp run produced; nothing, for a cancelled run.
#[derive(Default)]
pub(crate) struct VideoOutcome {
    pub found: Vec<FoundMedia>,
    /// Why the run failed, unless it failed only because no extractor
    /// handles the URL, which for a page just means it has no video.
    pub error: Option<String>,
}

/// The format yt-dlp picks: the best video and audio at or below the height
/// cap, merged, or the best single file under it; failing both, the
/// smallest there is.
///
/// Streaming prefers plain files over HTTP (picture and sound apart, then
/// together), which a player seeks in with byte ranges, over stream
/// playlists: ffmpeg cannot seek in some HLS streams of fragmented MP4. It
/// never takes formats split into DASH fragments while others exist, since a
/// player cannot read them as one address.
pub(crate) fn format_selector(max_video_height: Option<u32>, for_streaming: bool) -> String {
    let cap = max_video_height.map_or_else(String::new, |height| format!("[height<={height}]"));
    if !for_streaming {
        return format!("bv*{cap}+ba/b{cap}/wv*+ba/w");
    }
    let file = "[protocol^=http][protocol!*=dash]";
    let whole = "[protocol!*=dash]";
    format!(
        "bv*{cap}{file}+ba{file}/b{cap}{file}/\
         bv*{cap}{whole}+ba{whole}/b{cap}{whole}/wv*{whole}+ba{whole}/w{whole}/b"
    )
}

/// How yt-dlp runs for one fetch.
pub(crate) struct YtDlp<'a> {
    pub executable: &'a Path,
    pub cookies: Option<&'a BrowserCookies>,
}

/// The files a save run printed, and why it failed if it did.
struct SavedFiles {
    files: Vec<PathBuf>,
    error: Option<String>,
}

/// What a finished run printed.
struct RunOutput {
    lines: Vec<String>,
    succeeded: bool,
    errors: Vec<String>,
}

const PROGRESS_PREFIX: &str = "spatial-download ";
// yt-dlp can skip archived items before any print hooks run. Record only
// completed paths, scoped to the input URL (which can be a playlist).
fn saved_files(lines: &[String], directory: &Path) -> Vec<PathBuf> {
    let Ok(root) = directory.canonicalize() else {
        return Vec::new();
    };
    let mut seen = std::collections::HashSet::new();
    lines
        .iter()
        .filter_map(|line| Path::new(line).canonicalize().ok())
        .filter(|path| path.starts_with(&root) && path.is_file() && seen.insert(path.clone()))
        .collect()
}

struct ProcessControl<'a> {
    cancelled: &'a dyn Fn() -> bool,
    progress: Option<DownloadProgress>,
}

fn read_progress(line: &str) -> Option<f32> {
    let mut fields = line.strip_prefix(PROGRESS_PREFIX)?.split_ascii_whitespace();
    let downloaded = fields.next()?.parse::<f64>().ok()?;
    let total = fields
        .filter_map(|field| field.parse::<f64>().ok())
        .find(|total| total.is_finite() && *total > 0.0)?;
    let fraction = downloaded / total;
    (fraction > 0.0 && fraction < 1.0).then_some(fraction as f32)
}

fn read_output(
    pipe: impl std::io::Read,
    progress: Option<DownloadProgress>,
    retain: impl Fn(&str) -> bool,
) -> Vec<String> {
    BufReader::new(pipe)
        .lines()
        .map_while(Result::ok)
        .filter(|line| {
            if line.starts_with(PROGRESS_PREFIX) {
                if let Some((notify, fraction)) = progress.as_ref().zip(read_progress(line)) {
                    notify(fraction);
                }
                false
            } else {
                retain(line)
            }
        })
        .collect()
}

impl YtDlp<'_> {
    fn command(&self) -> Command {
        let mut command = Command::new(self.executable);
        command.args([
            "--ignore-config",
            "--no-progress",
            "--newline",
            "--socket-timeout",
            "30",
            "--retries",
            "3",
        ]);
        if let Some(cookies) = self.cookies {
            command.arg("--cookies").arg(cookies.file());
        }
        command
    }

    /// Runs `command` on `url`, killing it once `cancelled` turns true;
    /// `None` when it was cancelled.
    fn run(
        &self,
        mut command: Command,
        url: &str,
        control: ProcessControl<'_>,
    ) -> Result<Option<RunOutput>, String> {
        // `--` keeps an address a page made up from reading as an option.
        command
            .arg("--")
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command
            .spawn()
            .map_err(|error| format!("Could not run yt-dlp: {error}"))?;
        let stdout = child.stdout.take().expect("stdout is piped");
        let stderr = child.stderr.take().expect("stderr is piped");
        let progress = control.progress.clone();
        let printed = thread::spawn(move || read_output(stdout, progress, |_| true));
        let errors = thread::spawn(move || {
            read_output(stderr, control.progress, |line| line.starts_with("ERROR:"))
        });
        let status = loop {
            if (control.cancelled)() {
                let _ = child.kill();
                let _ = child.wait();
                return Ok(None);
            }
            match child.try_wait() {
                Ok(Some(status)) => break Some(status),
                Ok(None) => thread::sleep(PROCESS_POLL),
                Err(_) => break None,
            }
        };
        Ok(Some(RunOutput {
            lines: printed.join().unwrap_or_default(),
            succeeded: status.is_some_and(|status| status.success()),
            errors: errors.join().unwrap_or_default(),
        }))
    }

    /// The error worth reporting from a failed run on `url`.
    fn failure(url: &str, output: &RunOutput) -> Option<String> {
        if output.succeeded {
            return None;
        }
        output
            .errors
            .iter()
            .find(|line| !line.contains("Unsupported URL"))
            .map(|line| format!("yt-dlp on {url}: {}", line.trim_start_matches("ERROR: ")))
    }

    fn add_target(command: &mut Command, target: &VideoTarget) {
        command
            .arg("--playlist-end")
            .arg(MAX_VIDEOS_PER_LINK.to_string());
        if let Some(referrer) = &target.referrer {
            command.arg("--referer").arg(referrer.as_str());
        }
        if target.extractors == Extractors::SiteSpecific {
            command.args(["--use-extractors", "all,-generic"]);
        }
    }

    /// Saves every video yt-dlp finds at `url` whole into `directory`.
    fn save_url(
        &self,
        url: &str,
        directory: &Path,
        output_template: &str,
        max_video_height: Option<u32>,
        configure: impl FnOnce(&mut Command),
        control: ProcessControl<'_>,
    ) -> Result<Option<SavedFiles>, String> {
        let mut command = self.command();
        command
            .args([
                "--no-simulate",
                "--restrict-filenames",
                "--no-overwrites",
                "--no-mtime",
                "--merge-output-format",
                "mp4/mkv",
                // Anything but MP4 and WebM (Ogg, FLV, ...) moves into
                // Matroska, so every video ends in a container players take.
                "--remux-video",
                "mp4>mp4/webm>webm/mkv",
            ])
            .arg("--paths")
            .arg(directory)
            .args(["--output", output_template])
            .args(["--print", "after_move:filepath"])
            .arg("--format")
            .arg(format_selector(max_video_height, false));
        configure(&mut command);
        if control.progress.is_some() {
            command.args([
                "--progress", "--progress-delta", "0.75", "--progress-template",
                "download:spatial-download %(progress.downloaded_bytes)s %(progress.total_bytes)s %(progress.total_bytes_estimate)s",
            ]);
        }
        let Some(output) = self.run(command, url, control)? else {
            return Ok(None);
        };
        let files = saved_files(&output.lines, directory);
        Ok(Some(SavedFiles {
            files,
            error: Self::failure(url, &output),
        }))
    }

    /// Saves every video yt-dlp finds at the target into `directory`.
    pub fn save(
        &self,
        target: &VideoTarget,
        directory: &Path,
        max_video_height: Option<u32>,
        cancelled: &dyn Fn() -> bool,
    ) -> VideoOutcome {
        let key = crate::download::url_file_stem(&target.url);
        let archive = directory.join(format!("{key}.archive"));
        let index = directory.join(format!("{key}.paths"));
        let read_paths = || {
            fs::read_to_string(&index)
                .unwrap_or_default()
                .lines()
                .map(str::to_owned)
                .collect::<Vec<_>>()
        };
        if archive.is_file() {
            let previous = read_paths();
            if previous.is_empty() || previous.iter().any(|path| !Path::new(path).is_file()) {
                // A deleted download must be eligible again. --no-overwrites
                // preserves other completed files when the index is rebuilt.
                let _ = fs::remove_file(&archive);
                let _ = fs::remove_file(&index);
            }
        }
        let run = self.save_url(
            target.url.as_str(),
            directory,
            CACHE_OUTPUT_TEMPLATE,
            max_video_height,
            |command| {
                Self::add_target(command, target);
                command
                    .arg("--download-archive")
                    .arg(&archive)
                    .args(["--print-to-file", "after_move:filepath"])
                    .arg(&index);
            },
            ProcessControl {
                cancelled,
                progress: None,
            },
        );
        match run {
            Ok(Some(SavedFiles { files, error })) => VideoOutcome {
                found: saved_files(&read_paths(), directory)
                    .into_iter()
                    .chain(files)
                    .filter({
                        let mut seen = std::collections::HashSet::new();
                        move |path| seen.insert(path.clone())
                    })
                    .map(|path| FoundMedia { path, stream: None })
                    .collect(),
                error,
            },
            Ok(None) => VideoOutcome::default(),
            Err(error) => VideoOutcome {
                found: Vec::new(),
                error: Some(error),
            },
        }
    }

    /// Saves the video `source` names whole into `directory`, under a name
    /// from its title.
    pub fn save_source(
        &self,
        source: &StreamSource,
        directory: &Path,
        cancelled: &dyn Fn() -> bool,
        progress: Option<DownloadProgress>,
    ) -> Result<PathBuf, String> {
        let run = self.save_url(
            &source.url,
            directory,
            SAVED_OUTPUT_TEMPLATE,
            source.max_video_height,
            |command| {
                command.arg("--no-playlist");
                if let Some(referrer) = &source.referrer {
                    command.arg("--referer").arg(referrer);
                }
            },
            ProcessControl {
                cancelled,
                progress,
            },
        )?;
        match run {
            None => Err("The download was cancelled.".to_owned()),
            Some(SavedFiles { files, error }) => files.into_iter().next().ok_or_else(|| {
                error.unwrap_or_else(|| format!("yt-dlp saved nothing from {}", source.url))
            }),
        }
    }

    /// Describes every video yt-dlp finds at the target, saving only each
    /// one's thumbnail into `directory`; a video whose site offers no
    /// thumbnail gets a frame of it instead.
    pub fn describe(
        &self,
        target: &VideoTarget,
        directory: &Path,
        max_video_height: Option<u32>,
        cancelled: &dyn Fn() -> bool,
    ) -> VideoOutcome {
        let mut command = self.command();
        command
            .args([
                "--no-simulate",
                "--skip-download",
                "--dump-json",
                "--restrict-filenames",
                "--write-thumbnail",
                "--convert-thumbnails",
                "jpg",
            ])
            .arg("--paths")
            .arg(directory)
            .args(["--output", CACHE_OUTPUT_TEMPLATE])
            .arg("--format")
            .arg(format_selector(max_video_height, true));
        Self::add_target(&mut command, target);
        let output = match self.run(
            command,
            target.url.as_str(),
            ProcessControl {
                cancelled,
                progress: None,
            },
        ) {
            Ok(Some(output)) => output,
            Ok(None) => return VideoOutcome::default(),
            Err(error) => {
                return VideoOutcome {
                    found: Vec::new(),
                    error: Some(error),
                }
            }
        };
        let mut outcome = VideoOutcome {
            found: Vec::new(),
            error: Self::failure(target.url.as_str(), &output),
        };
        for line in &output.lines {
            let Ok(info) = serde_json::from_str::<Value>(line) else {
                continue;
            };
            let source = StreamSource {
                url: info["webpage_url"]
                    .as_str()
                    .unwrap_or(target.url.as_str())
                    .to_owned(),
                referrer: target.referrer.as_ref().map(Url::to_string),
                max_video_height,
                duration_seconds: info["duration"].as_f64().map(|seconds| seconds as f32),
                width: info["width"]
                    .as_u64()
                    .and_then(|width| width.try_into().ok()),
                height: info["height"]
                    .as_u64()
                    .and_then(|height| height.try_into().ok()),
                title: info["title"]
                    .as_str()
                    .map(str::trim)
                    .filter(|title| !title.is_empty())
                    .map(str::to_owned),
            };
            let path = match self.thumbnail(&info, directory, &source) {
                Ok(path) => path,
                Err(error) => {
                    outcome.error.get_or_insert(error);
                    PathBuf::new()
                }
            };
            outcome.found.push(FoundMedia {
                path,
                stream: Some(source),
            });
        }
        outcome
    }

    /// The thumbnail yt-dlp wrote beside where the video would go, or else
    /// a frame taken from the stream.
    fn thumbnail(
        &self,
        info: &Value,
        directory: &Path,
        source: &StreamSource,
    ) -> Result<PathBuf, String> {
        let video_file = info["filename"]
            .as_str()
            .or_else(|| info["_filename"].as_str())
            .map(PathBuf::from)
            .ok_or_else(|| format!("yt-dlp named no file for {}", source.url))?;
        let written = video_file.with_extension("jpg");
        let thumbnail = if written.is_absolute() {
            written
        } else {
            directory.join(written.file_name().unwrap_or_default())
        };
        if thumbnail.is_file() {
            return Ok(thumbnail);
        }
        let stream = self.stream_of(info, source.referrer.as_deref())?;
        grab_still(&stream.video, &thumbnail)?;
        Ok(thumbnail)
    }

    /// Where the video `source` names streams from now.
    pub fn resolve(&self, source: &StreamSource) -> Result<MediaStream, String> {
        let mut command = self.command();
        command
            .args(["--dump-json", "--no-playlist"])
            .arg("--format")
            .arg(format_selector(source.max_video_height, true));
        if let Some(referrer) = &source.referrer {
            command.arg("--referer").arg(referrer);
        }
        let output = self
            .run(
                command,
                &source.url,
                ProcessControl {
                    cancelled: &|| false,
                    progress: None,
                },
            )?
            .expect("an uncancellable run finishes");
        let info = output
            .lines
            .iter()
            .find_map(|line| serde_json::from_str::<Value>(line).ok())
            .ok_or_else(|| {
                Self::failure(&source.url, &output)
                    .unwrap_or_else(|| format!("yt-dlp found no video at {}", source.url))
            })?;
        self.stream_of(&info, source.referrer.as_deref())
    }

    /// The addresses yt-dlp's `info` for one video plays from: its picture
    /// and sound apart when it picked them apart, else one address.
    fn stream_of(&self, info: &Value, referrer: Option<&str>) -> Result<MediaStream, String> {
        let input = |format: &Value| -> Option<MediaInput> {
            let url = format["url"].as_str()?;
            Some(self.media_input(url, &format["http_headers"], referrer))
        };
        if let Some([video, audio]) = info["requested_formats"].as_array().map(Vec::as_slice) {
            if let (Some(video), Some(audio)) = (input(video), input(audio)) {
                return Ok(MediaStream {
                    video,
                    audio: Some(audio),
                });
            }
        }
        input(info)
            .map(|video| MediaStream { video, audio: None })
            .ok_or_else(|| "yt-dlp gave no address to play".to_owned())
    }

    /// `url` with the headers yt-dlp says its server expects, the referrer,
    /// and the cookies a browser would send there.
    fn media_input(&self, url: &str, headers: &Value, referrer: Option<&str>) -> MediaInput {
        let mut http_headers: Vec<(String, String)> = headers
            .as_object()
            .into_iter()
            .flatten()
            .filter_map(|(name, value)| Some((name.clone(), value.as_str()?.to_owned())))
            .collect();
        let has = |headers: &[(String, String)], name: &str| {
            headers
                .iter()
                .any(|(existing, _)| existing.eq_ignore_ascii_case(name))
        };
        if let Some(referrer) = referrer.filter(|_| !has(&http_headers, "Referer")) {
            http_headers.push(("Referer".to_owned(), referrer.to_owned()));
        }
        let cookie = Url::parse(url)
            .ok()
            .and_then(|parsed| self.cookies?.header_for(&parsed));
        if let Some(cookie) = cookie.filter(|_| !has(&http_headers, "Cookie")) {
            http_headers.push(("Cookie".to_owned(), cookie));
        }
        MediaInput {
            url: url.to_owned(),
            http_headers,
        }
    }
}

/// Writes a frame from early in `input` to `output` as a JPEG.
fn grab_still(input: &MediaInput, output: &Path) -> Result<(), String> {
    let result = Command::new("ffmpeg")
        .args(["-v", "error", "-y"])
        .args(input.ffmpeg_options())
        .args(["-ss", STILL_SECONDS, "-i", &input.url, "-frames:v", "1"])
        .arg(output)
        .stdin(Stdio::null())
        .output()
        .map_err(|error| format!("Could not run ffmpeg for a thumbnail: {error}"))?;
    if result.status.success() && output.is_file() {
        Ok(())
    } else {
        Err(format!(
            "No thumbnail for {}: {}",
            input.url,
            String::from_utf8_lossy(&result.stderr).trim()
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streaming_formats_prefer_plain_files_and_fall_back_to_anything() {
        assert_eq!(
            format_selector(Some(720), false),
            "bv*[height<=720]+ba/b[height<=720]/wv*+ba/w"
        );
        assert_eq!(format_selector(None, false), "bv*+ba/b/wv*+ba/w");
        let streaming = format_selector(Some(1080), true);
        assert!(streaming.starts_with(
            "bv*[height<=1080][protocol^=http][protocol!*=dash]+ba[protocol^=http][protocol!*=dash]/"
        ));
        assert!(streaming.contains("/b[height<=1080][protocol!*=dash]/"));
        assert!(streaming.ends_with("/b"));
    }

    #[cfg(unix)]
    #[test]
    fn saving_videos_records_the_download_archive() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("fake-yt-dlp");
        let args_path = dir.path().join("args.txt");
        fs::write(
            &script,
            format!(
                "#!/bin/sh\nprintf '%s\\n' \"$@\" > '{}'\n",
                args_path.display()
            ),
        )
        .unwrap();
        let mut perms = fs::metadata(&script).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&script, perms).unwrap();
        let target = VideoTarget {
            url: Url::parse("https://example.test/video").unwrap(),
            extractors: Extractors::All,
            referrer: None,
        };
        let outcome = YtDlp {
            executable: &script,
            cookies: None,
        }
        .save(&target, dir.path(), Some(720), &|| false);
        assert!(outcome.error.is_none(), "{:?}", outcome.error);
        let recorded = fs::read_to_string(&args_path).unwrap();
        let lines: Vec<&str> = recorded.lines().collect();
        let flag = lines
            .iter()
            .position(|line| *line == "--download-archive")
            .and_then(|at| lines.get(at + 1).copied());
        let archive = dir.path().join(format!(
            "{}.archive",
            crate::download::url_file_stem(&target.url)
        ));
        assert_eq!(flag, archive.to_str());
    }

    #[cfg(unix)]
    #[test]
    fn archived_videos_survive_a_silent_repeat_import() {
        use std::os::unix::fs::PermissionsExt;
        let dir = tempfile::tempdir().unwrap();
        let script = dir.path().join("fake-yt-dlp");
        fs::write(
            &script,
            r#"#!/bin/sh
while [ $# -gt 0 ]; do
    case "$1" in
        --paths) out=$2; shift 2 ;;
        --download-archive) archive=$2; shift 2 ;;
        --print-to-file) index=$3; shift 3 ;;
        --) shift; break ;;
        *) shift ;;
    esac
done
[ -f "$archive" ] && exit 0
touch "$archive" "$out/Generic-clip.mp4" "$out/Generic-clip.mp4.part"
echo "$out/Generic-clip.mp4"
if [ -n "$index" ]; then echo "$out/Generic-clip.mp4" >> "$index"; fi
"#,
        )
        .unwrap();
        fs::set_permissions(&script, fs::Permissions::from_mode(0o755)).unwrap();
        let target = VideoTarget {
            url: Url::parse("https://example.test/video").unwrap(),
            extractors: Extractors::All,
            referrer: None,
        };
        let downloader = YtDlp {
            executable: &script,
            cookies: None,
        };
        let existing = dir.path().join("Generic-clip.mp4");
        for pass in 1..=3 {
            let outcome = downloader.save(&target, dir.path(), None, &|| false);
            assert_eq!(outcome.found.len(), 1, "import {pass}");
            assert_eq!(outcome.found[0].path, existing.canonicalize().unwrap());
            assert!(existing.is_file());
            if pass == 2 {
                fs::remove_file(&existing).unwrap();
            }
        }
    }
}

#[cfg(test)]
mod progress_tests {
    use super::*;

    #[test]
    fn progress_uses_byte_total_or_estimate_and_waits_for_completion() {
        assert_eq!(read_progress("spatial-download 32 64 100"), Some(0.5));
        assert_eq!(read_progress("spatial-download 32 NA 128"), Some(0.25));
        assert_eq!(read_progress("spatial-download 32 NA NA"), None);
        assert_eq!(read_progress("spatial-download 64 64 100"), None);
        assert_eq!(read_progress("/tmp/download.mp4"), None);
    }
}
