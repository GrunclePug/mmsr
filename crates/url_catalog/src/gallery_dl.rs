//! Running gallery-dl on a page a site extractor knows: saving the images
//! that page leads to, so a gallery the HTML crawl would only see as
//! thumbnails still arrives at original size.

use std::fs;
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::thread;
use std::time::Duration;

use reqwest::Url;

use crate::cookies::BrowserCookies;
use crate::download::is_image_file;

/// How often a running gallery-dl is checked for cancellation.
const PROCESS_POLL: Duration = Duration::from_millis(100);
/// Seconds between gallery-dl HTTP requests, so a supported site is not hit
/// as fast as the extractor can ask.
const SLEEP_REQUEST: &str = "0.5";
/// Images one page may contribute when the catalog does not set `max_items`.
pub(crate) const DEFAULT_IMAGE_LIMIT: u32 = 500;

/// What one gallery-dl run produced.
#[derive(Default)]
pub(crate) struct GalleryOutcome {
    pub found: Vec<FoundImage>,
    /// Why the run failed, unless it failed only because no site extractor
    /// handles the URL, which for a page just means gallery-dl has nothing
    /// the HTML crawl would not already find.
    pub error: Option<String>,
    /// gallery-dl itself could not be started.
    pub missing: bool,
}

/// One image gallery-dl saved.
pub(crate) struct FoundImage {
    pub path: PathBuf,
    pub media_url: Url,
}

/// One gallery-dl binary and the cookies it should send.
pub(crate) struct GalleryDl<'a> {
    pub executable: &'a Path,
    pub cookies: Option<&'a BrowserCookies>,
}

impl GalleryDl<'_> {
    fn command(&self) -> Command {
        let mut command = Command::new(self.executable);
        command.args([
            "--config-ignore",
            "--no-input",
            "--no-colors",
            "--no-mtime",
            "--restrict-filenames",
            "ascii",
            "--http-timeout",
            "30",
            "--retries",
            "3",
            "--sleep-request",
            SLEEP_REQUEST,
            // Site extractors only: the generic extractor would download
            // what the HTML crawl already finds.
            "-o",
            "extractor.generic=false",
            "-o",
            "output.mode=false",
            // Archive hits only know the extractor's extension. Keep the same
            // path when a CDN serves another format for the original request.
            "-o",
            "downloader.http.adjust-extensions=false",
        ]);
        if let Some(cookies) = self.cookies {
            command.arg("--cookies").arg(cookies.file());
        }
        command
    }

    /// Saves up to `limit` images gallery-dl finds at `url` into
    /// `directory`. Already archived files stay on disk and are reported
    /// again, so a later fetch of the same catalog still lists them.
    pub fn save(
        &self,
        url: &Url,
        directory: &Path,
        archive: &Path,
        limit: u32,
        cancelled: &dyn Fn() -> bool,
    ) -> GalleryOutcome {
        if limit == 0 {
            return GalleryOutcome::default();
        }
        if let Err(error) = fs::create_dir_all(directory) {
            return GalleryOutcome {
                error: Some(format!("Could not make a folder for gallery-dl: {error}")),
                ..GalleryOutcome::default()
            };
        }
        let run = |use_archive: bool| {
            let mut command = self.command();
            if use_archive {
                command.arg("--download-archive").arg(archive);
            }
            command
                .arg("--directory")
                .arg(directory)
                // Keep each extractor's filename: a single post may contain many files.
                .args([
                    "--filter",
                    "extension.lower() in ('jpg','jpeg','png','webp','gif','bmp')",
                ])
                .args(["--range", &format!("1-{limit}")])
                .args(["--Print", "after:{_path}\t{_url}"])
                .args(["--Print", "skip:{_path}\t{_url}"]);
            self.run(command, url.as_str(), cancelled)
        };
        let result = run(true).and_then(|output| {
            // An archive entry survives cache eviction. Retry once using
            // gallery-dl's on-disk checks, which still skip intact files.
            if output.as_ref().is_some_and(|out| {
                out.lines
                    .iter()
                    .filter_map(|line| line.split_once('\t'))
                    .any(|(path, _)| !Path::new(path).is_file())
            }) && !cancelled()
            {
                run(false)
            } else {
                Ok(output)
            }
        });
        match result {
            Ok(None) => GalleryOutcome::default(),
            Ok(Some(output)) => {
                let found = images_from_output(&output.lines, directory);
                GalleryOutcome {
                    error: Self::failure(url.as_str(), &output, found.is_empty()),
                    found,
                    missing: false,
                }
            }
            Err(error) => GalleryOutcome {
                missing: error.starts_with("Could not run gallery-dl:"),
                error: Some(error),
                found: Vec::new(),
            },
        }
    }

    fn run(
        &self,
        mut command: Command,
        url: &str,
        cancelled: &dyn Fn() -> bool,
    ) -> Result<Option<RunOutput>, String> {
        command
            .arg("--")
            .arg(url)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        let mut child = command
            .spawn()
            .map_err(|error| format!("Could not run gallery-dl: {error}"))?;
        let stdout = child.stdout.take().expect("stdout is piped");
        let stderr = child.stderr.take().expect("stderr is piped");
        let printed = thread::spawn(move || read_lines(stdout));
        let errors = thread::spawn(move || read_lines(stderr));
        let status = loop {
            if cancelled() {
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

    fn failure(url: &str, output: &RunOutput, found_nothing: bool) -> Option<String> {
        if output.succeeded || !found_nothing {
            return None;
        }
        output
            .errors
            .iter()
            .find(|line| !unsupported(line))
            .map(|line| format!("gallery-dl on {url}: {}", line.trim()))
    }
}

struct RunOutput {
    lines: Vec<String>,
    succeeded: bool,
    errors: Vec<String>,
}

fn read_lines(pipe: impl std::io::Read) -> Vec<String> {
    BufReader::new(pipe).lines().map_while(Result::ok).collect()
}

fn unsupported(line: &str) -> bool {
    let lower = line.to_ascii_lowercase();
    lower.contains("unsupported url")
        || lower.contains("no suitable extractor")
        || lower.contains("no extractor")
}

fn images_from_output(lines: &[String], directory: &Path) -> Vec<FoundImage> {
    let Ok(root) = directory.canonicalize() else {
        return Vec::new();
    };
    let mut seen = std::collections::HashSet::new();
    lines
        .iter()
        .filter_map(|line| {
            let (path, url) = line.split_once('\t')?;
            let path = Path::new(path).canonicalize().ok()?;
            let media_url = Url::parse(url).ok()?;
            (path.starts_with(&root)
                && path.is_file()
                && is_image_file(&path)
                && matches!(media_url.scheme(), "http" | "https")
                && seen.insert(path.clone()))
            .then_some(FoundImage { path, media_url })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn printed_paths_keep_only_existing_images() {
        let dir = tempfile::tempdir().unwrap();
        let other = tempfile::tempdir().unwrap();
        let outside = other.path().join("outside.jpg");
        fs::write(&outside, b"jpeg").unwrap();
        let image = dir.path().join("pixiv_1.jpg");
        let video = dir.path().join("pixiv_1.mp4");
        fs::write(&image, b"jpeg").unwrap();
        fs::write(&video, b"mp4").unwrap();
        let found = images_from_output(
            &[
                image.display().to_string(),
                format!(
                    "{}\thttps://cdn.example.test/outside.jpg",
                    outside.display()
                ),
                format!("{}\thttps://cdn.example.test/1.jpg", image.display()),
                format!("{}\thttps://cdn.example.test/1.mp4", video.display()),
                format!(
                    "{}\thttps://cdn.example.test/missing.jpg",
                    dir.path().join("gone.jpg").display()
                ),
            ],
            dir.path(),
        );
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].path, image.canonicalize().unwrap());
        assert_eq!(
            found[0].media_url.as_str(),
            "https://cdn.example.test/1.jpg"
        );
    }

    #[test]
    fn unsupported_failures_are_silent() {
        let output = RunOutput {
            lines: Vec::new(),
            succeeded: false,
            errors: vec!["[gallery-dl][error] Unsupported URL".into()],
        };
        assert!(GalleryDl::failure("https://example.test/", &output, true).is_none());
    }

    #[test]
    fn missing_gallery_dl_is_reported_as_missing() {
        let dir = tempfile::tempdir().unwrap();
        let out = dir.path().join("out");
        let archive = dir.path().join("archive.sqlite");
        let page = Url::parse("https://example.test/gallery").unwrap();
        let outcome = GalleryDl {
            executable: &dir.path().join("no-gallery-dl"),
            cookies: None,
        }
        .save(&page, &out, &archive, 5, &|| false);
        assert!(outcome.missing);
        assert!(outcome.found.is_empty());
        assert!(outcome
            .error
            .as_deref()
            .is_some_and(|error| error.contains("Could not run gallery-dl")));
    }

    #[cfg(unix)]
    #[test]
    fn gallery_dl_runs_with_cookies_archive_sleep_and_range() {
        use std::os::unix::fs::PermissionsExt;

        let dir = tempfile::tempdir().unwrap();
        let script_path = dir.path().join("fake-gallery-dl");
        let args_path = dir.path().join("args.txt");
        let output_dir = dir.path().join("out");
        let archive = dir.path().join("archive.sqlite");
        let script = format!(
            "#!/bin/sh\n\
             printf '%s\\n' \"$@\" > '{}'\n\
             directory=\n\
             while [ $# -gt 0 ]; do\n\
               case \"$1\" in\n\
                 --download-archive) archived=1; shift 2 ;;\n\
                 --directory) directory=$2; shift 2 ;;\n\
                 --) shift; break ;;\n\
                 *) shift ;;\n\
               esac\n\
             done\n\
             mkdir -p \"$directory\"\n\
             printf 'original' > \"$directory/site_1.jpg\"\n\
             printf '%s\\t%s\\n' \"$directory/site_1.jpg\" \"https://cdn.example.test/1.jpg\"\n\
             if [ ! -f '{}' ] || [ -z \"$archived\" ]; then printf 'second' > \"$directory/site_2.jpg\"; fi\n\
             printf '%s\\t%s\\n' \"$directory/site_2.jpg\" \"https://cdn.example.test/2.jpg\"\n",
            args_path.display(),
            archive.display()
        );
        fs::write(&script_path, script).unwrap();
        let mut perms = fs::metadata(&script_path).unwrap().permissions();
        perms.set_mode(0o755);
        fs::set_permissions(&script_path, perms).unwrap();
        let cookies = BrowserCookies {
            directory: tempfile::tempdir().unwrap(),
            cookies: Vec::new(),
        };
        let cookie_file = cookies.file();
        let page = Url::parse("https://example.test/gallery/1").unwrap();
        let outcome = GalleryDl {
            executable: &script_path,
            cookies: Some(&cookies),
        }
        .save(&page, &output_dir, &archive, 5, &|| false);

        assert!(!outcome.missing);
        assert!(outcome.error.is_none(), "{:?}", outcome.error);
        assert_eq!(outcome.found.len(), 2);
        assert_eq!(
            outcome.found[0].media_url.as_str(),
            "https://cdn.example.test/1.jpg"
        );
        let recorded = fs::read_to_string(&args_path).unwrap();
        let lines: Vec<&str> = recorded.lines().collect();
        let pair = |flag: &str| {
            lines
                .iter()
                .position(|line| *line == flag)
                .and_then(|at| lines.get(at + 1).copied())
        };
        assert!(lines.contains(&"--config-ignore"));
        assert!(lines.contains(&"--no-input"));
        assert!(lines.contains(&"--no-colors"));
        assert!(lines.contains(&"--no-mtime"));
        assert_eq!(pair("--restrict-filenames"), Some("ascii"));
        assert_eq!(pair("--http-timeout"), Some("30"));
        assert_eq!(pair("--retries"), Some("3"));
        assert_eq!(pair("--sleep-request"), Some("0.5"));
        assert_eq!(pair("-o"), Some("extractor.generic=false"));
        assert!(lines.contains(&"downloader.http.adjust-extensions=false"));
        assert_eq!(pair("--cookies"), Some(cookie_file.to_str().unwrap()));
        assert_eq!(pair("--download-archive"), archive.to_str());
        assert_eq!(pair("--range"), Some("1-5"));
        assert_eq!(pair("--directory"), output_dir.to_str());
        assert!(
            !lines.contains(&"--filename"),
            "keep extractor-specific multi-file names"
        );
        assert!(lines.contains(&"after:{_path}\t{_url}"));
        assert!(lines.contains(&"skip:{_path}\t{_url}"));
        assert_eq!(lines.last().copied(), Some(page.as_str()));

        fs::write(&archive, b"saved").unwrap();
        fs::remove_file(&outcome.found[1].path).unwrap();
        let refreshed = GalleryDl {
            executable: &script_path,
            cookies: Some(&cookies),
        }
        .save(&page, &output_dir, &archive, 5, &|| false);
        assert_eq!(refreshed.found.len(), 2);
    }
}
