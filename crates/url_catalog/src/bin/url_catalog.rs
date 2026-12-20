//! Fetches URL catalogs, and plays or saves what they fetched, reporting as
//! NDJSON on stdout, for catalog servers not written in Rust.
//!
//! ```text
//! url_catalog --catalog '{"url": "https://example.com/gallery/*", "search_depth": 1}' \
//!             --cache-dir ./url_catalogs
//! url_catalog stream --item '<item JSON>' --catalog-dir ./url_catalogs/example_com-...
//! url_catalog save --item '<item JSON>' --catalog-dir ./url_catalogs/example_com-... \
//!             --destination ~/Downloads/URL catalogs
//! ```
//!
//! Every line is one JSON object with a `kind`:
//!
//! * `progress` / `warning` — `message`, as a fetch goes
//! * `item` — a file that joined the catalog, as it does
//! * `done` — the whole catalog, `{"kind": "done", "catalog": {...}}` with
//!   the fetched catalog's `directory` and every `items` entry in crawl order
//! * `stream` — where an item plays from, `{"kind": "stream", "stream":
//!   {...}}` in the viewer API's `MediaStream` shape
//! * `saved` — the saved copy, `{"kind": "saved", "path": "..."}`
//! * `error` — `message`; the process then exits with status 1
//!
//! Closing stdin cancels a fetch or a save, so a parent that dies takes it
//! along.

use std::io::{BufRead, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde_json::json;
use url_catalog::{
    fetch_catalog, resolve_stream, save_media, FetchEvent, FetchOptions, FetchedItem, UrlCatalog,
};

const USAGE: &str = "\
url_catalog — fetch the media of a web page into a folder, and play or save it

USAGE:
    url_catalog --catalog <JSON> --cache-dir <DIR> [OPTIONS]
    url_catalog stream --item <JSON> --catalog-dir <DIR> [OPTIONS]
    url_catalog save --item <JSON> --catalog-dir <DIR> [--destination <DIR>] [OPTIONS]

    stream   Prints where a fetched item plays from
    save     Saves a copy of a fetched item: under <DIR>/<site>, or in the
             catalog's own folder without --destination

OPTIONS:
    --catalog <JSON>             The catalog, as the viewer API's UrlCatalog object
    --cache-dir <DIR>            Holds one folder of downloads per catalog
    --item <JSON>                One item of a `done` catalog's `items`
    --catalog-dir <DIR>          The `directory` of the catalog the item is from
    --destination <DIR>          Where `save` puts its copy
    --yt-dlp <PATH>              yt-dlp executable [default: yt-dlp]
    --gallery-dl <PATH>          gallery-dl executable [default: gallery-dl]
    --cookies-from-browser <B>   Browser whose cookies to use: `zen`, any value of
                                 yt-dlp's --cookies-from-browser, or `none` [default: zen]
    -h, --help                   Print help
";

fn emit(line: serde_json::Value) {
    let mut stdout = std::io::stdout().lock();
    // A closed stdout means the parent is gone; stdin closing cancels.
    let _ = writeln!(stdout, "{line}");
    let _ = stdout.flush();
}

fn fail(message: &str) -> ! {
    emit(json!({"kind": "error", "message": message}));
    std::process::exit(1);
}

enum Mode {
    Fetch,
    Stream,
    Save,
}

#[derive(Default)]
struct Arguments {
    catalog: Option<UrlCatalog>,
    cache_dir: Option<PathBuf>,
    item: Option<FetchedItem>,
    catalog_dir: Option<PathBuf>,
    destination: Option<PathBuf>,
    yt_dlp: Option<PathBuf>,
    gallery_dl: Option<PathBuf>,
    cookies_from_browser: Option<String>,
}

impl Arguments {
    fn options(&self, cache_dir: PathBuf) -> FetchOptions {
        let mut options = FetchOptions::new(cache_dir);
        if let Some(yt_dlp) = &self.yt_dlp {
            options.yt_dlp = yt_dlp.clone();
        }
        if let Some(gallery_dl) = &self.gallery_dl {
            options.gallery_dl = gallery_dl.clone();
        }
        options.cookies_from_browser = self.cookies_from_browser.clone();
        options
    }

    /// The item and its catalog folder, which `stream` and `save` need.
    fn item(&self) -> (&FetchedItem, &PathBuf) {
        match (&self.item, &self.catalog_dir) {
            (Some(item), Some(catalog_dir)) => (item, catalog_dir),
            _ => fail("Both --item and --catalog-dir are required; see --help."),
        }
    }
}

fn parse_arguments() -> (Mode, Arguments) {
    let mut args = std::env::args().skip(1).peekable();
    let mode = match args.peek().map(String::as_str) {
        Some("stream") => Mode::Stream,
        Some("save") => Mode::Save,
        _ => Mode::Fetch,
    };
    if !matches!(mode, Mode::Fetch) {
        args.next();
    }
    let mut parsed = Arguments {
        cookies_from_browser: Some(url_catalog::DEFAULT_COOKIE_BROWSER.to_owned()),
        ..Arguments::default()
    };
    while let Some(flag) = args.next() {
        if matches!(flag.as_str(), "-h" | "--help") {
            print!("{USAGE}");
            std::process::exit(0);
        }
        let Some(value) = args.next() else {
            fail(&format!("Missing value for {flag}"));
        };
        match flag.as_str() {
            "--catalog" => match serde_json::from_str::<UrlCatalog>(&value) {
                Ok(catalog) => parsed.catalog = Some(catalog),
                Err(error) => fail(&format!("Invalid --catalog: {error}")),
            },
            "--item" => match serde_json::from_str::<FetchedItem>(&value) {
                Ok(item) => parsed.item = Some(item),
                Err(error) => fail(&format!("Invalid --item: {error}")),
            },
            "--cache-dir" => parsed.cache_dir = Some(PathBuf::from(value)),
            "--catalog-dir" => parsed.catalog_dir = Some(PathBuf::from(value)),
            "--destination" => parsed.destination = Some(PathBuf::from(value)),
            "--yt-dlp" => parsed.yt_dlp = Some(PathBuf::from(value)),
            "--gallery-dl" => parsed.gallery_dl = Some(PathBuf::from(value)),
            "--cookies-from-browser" => {
                parsed.cookies_from_browser = (value != "none").then_some(value);
            }
            unknown => fail(&format!("Unknown argument: {unknown}")),
        }
    }
    (mode, parsed)
}

/// Set once the parent closes stdin or exits.
fn cancel_on_stdin_close() -> Arc<AtomicBool> {
    let cancel = Arc::new(AtomicBool::new(false));
    let stdin_cancel = cancel.clone();
    std::thread::spawn(move || {
        for _ in std::io::stdin().lock().lines() {}
        stdin_cancel.store(true, Ordering::Relaxed);
    });
    cancel
}

fn main() {
    let (mode, arguments) = parse_arguments();
    match mode {
        Mode::Fetch => {
            let (Some(catalog), Some(cache_dir)) = (&arguments.catalog, &arguments.cache_dir)
            else {
                fail("Both --catalog and --cache-dir are required; see --help.");
            };
            let options = arguments.options(cache_dir.clone());
            let cancel = cancel_on_stdin_close();
            let result = fetch_catalog(catalog, &options, &cancel, &mut |event| match event {
                FetchEvent::Progress(message) => {
                    emit(json!({"kind": "progress", "message": message}))
                }
                FetchEvent::Warning(message) => {
                    emit(json!({"kind": "warning", "message": message}))
                }
                FetchEvent::Item(item) => emit(json!({"kind": "item", "item": item})),
            });
            match result {
                Ok(fetched) => emit(json!({"kind": "done", "catalog": fetched})),
                Err(error) => fail(&error.to_string()),
            }
        }
        Mode::Stream => {
            let (item, catalog_dir) = arguments.item();
            let options = arguments.options(catalog_dir.clone());
            match resolve_stream(item, catalog_dir, &options) {
                Ok(stream) => emit(json!({"kind": "stream", "stream": stream})),
                Err(error) => fail(&error),
            }
        }
        Mode::Save => {
            let (item, catalog_dir) = arguments.item();
            let options = arguments.options(catalog_dir.clone());
            let cancel = cancel_on_stdin_close();
            let destination = arguments.destination.as_deref();
            match save_media(item, catalog_dir, destination, &options, &cancel) {
                Ok(path) => emit(json!({"kind": "saved", "path": path})),
                Err(error) => fail(&error),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gallery_dl_option_reaches_fetch_options() {
        let defaults = Arguments::default().options(PathBuf::from("cache"));
        assert_eq!(defaults.gallery_dl, PathBuf::from("gallery-dl"));
        let args = Arguments {
            gallery_dl: Some(PathBuf::from("/opt/gallery-dl")),
            ..Default::default()
        };
        assert_eq!(
            args.options(PathBuf::from("cache")).gallery_dl,
            PathBuf::from("/opt/gallery-dl")
        );
    }
}
