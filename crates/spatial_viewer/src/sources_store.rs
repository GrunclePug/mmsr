//! The user's ordered source list: what each entry refers to, how it is
//! remembered between runs, and how the two files older versions kept (one
//! of folders, one of URL catalogs) become that list the first time it is
//! read.

use std::fs;
use std::io;
use std::path::{Component, Path, PathBuf};

use spatial_api::{ControlValue, SourceEntry, UrlCatalog};

use crate::catalog_session::user_state_directory;
use crate::media_settings::read_state_file;

pub(crate) use spatial_viewer_ui::{local_folder_entry as local_root_entry, local_folder_path};
const LAST_SOURCES_FILE_NAME: &str = "last_sources.json";
const LEGACY_ROOTS_FILE_NAME: &str = "last_catalog_roots.txt";
const LEGACY_URL_CATALOGS_FILE_NAME: &str = "last_url_catalogs.json";

/// A place a source reads from: what the user is asked about before a
/// plugin adds one they did not.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub(crate) enum SourceReference {
    Local(String),
    Url(String),
    AnimalDemo,
}

impl SourceReference {
    /// How a prompt names it.
    pub(crate) fn describe(&self) -> String {
        match self {
            Self::Local(path) => format!("folder {path}"),
            Self::Url(url) => format!("address {url}"),
            Self::AnimalDemo => "DuckDuckGo animal demo (up to 1,000 images)".to_owned(),
        }
    }
}

/// Config keys that hold one folder.
const PATH_KEYS: [&str; 5] = ["path", "root", "local_root", "folder", "directory"];
/// Config keys that hold several folders as an OS path list.
const PATH_LIST_KEYS: [&str; 2] = ["roots", "local_roots"];
/// Config keys that hold several addresses.
const URL_LIST_KEYS: [&str; 1] = ["urls"];

/// Where `path` really points, so a link, a `..` or a trailing separator
/// cannot hide a folder the user never approved. A folder that does not
/// exist yet resolves through its deepest existing ancestor. Spaces are part
/// of a folder's name, and the host reads the path as written.
fn normalized_local(path: &str) -> String {
    let path = Path::new(path);
    let Some((existing, mut resolved)) = path
        .ancestors()
        .find_map(|ancestor| Some((ancestor, ancestor.canonicalize().ok()?)))
    else {
        return lexical_local(path).to_string_lossy().into_owned();
    };
    let rest = path.strip_prefix(existing).unwrap_or(path);
    for part in rest.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                resolved.pop();
            }
            other => resolved.push(other.as_os_str()),
        }
    }
    resolved.to_string_lossy().into_owned()
}

/// `path` with `.` and `..` folded away, for a path nothing of which exists.
fn lexical_local(path: &Path) -> PathBuf {
    let mut resolved = PathBuf::new();
    for part in path.components() {
        match part {
            Component::CurDir => {}
            Component::ParentDir => {
                if !resolved.pop() && !path.has_root() {
                    resolved.push("..");
                }
            }
            other => resolved.push(other.as_os_str()),
        }
    }
    resolved
}

fn normalized_url(url: &str) -> String {
    let trimmed = url.trim();
    if trimmed.contains("://") {
        trimmed.to_owned()
    } else {
        format!("https://{trimmed}")
    }
}

fn looks_like_web_address(text: &str) -> bool {
    let lowered = text.trim_start().to_ascii_lowercase();
    lowered.starts_with("http://") || lowered.starts_with("https://")
}

pub(crate) fn is_animal_demo(entry: &SourceEntry) -> bool {
    entry.plugin_id == UrlCatalog::SOURCE_PLUGIN_ID && UrlCatalog::is_animal_demo(&entry.config)
}

/// Every folder and address `entry` reads from, including implicit demo searches.
pub(crate) fn entry_references(entry: &SourceEntry) -> Vec<SourceReference> {
    if is_animal_demo(entry) {
        return vec![SourceReference::AnimalDemo];
    }
    let mut found = Vec::new();
    for (key, value) in &entry.config {
        let ControlValue::Text(text) = value else {
            continue;
        };
        if text.is_empty() {
            continue;
        }
        let key = key.as_str();
        if PATH_LIST_KEYS.contains(&key) {
            found.extend(
                std::env::split_paths(text)
                    .map(|root| root.to_string_lossy().into_owned())
                    .filter(|root| !root.is_empty())
                    .map(|root| SourceReference::Local(normalized_local(&root))),
            );
        } else if URL_LIST_KEYS.contains(&key) {
            found.extend(
                text.split(|c: char| c.is_whitespace() || c == ',')
                    .filter(|url| !url.is_empty())
                    .map(|url| SourceReference::Url(normalized_url(url))),
            );
        } else if (key == "url" && !text.trim().is_empty()) || looks_like_web_address(text) {
            found.push(SourceReference::Url(normalized_url(text)));
        } else if PATH_KEYS.contains(&key) {
            found.push(SourceReference::Local(normalized_local(text)));
        }
    }
    let mut references = Vec::new();
    for reference in found {
        if !references.contains(&reference) {
            references.push(reference);
        }
    }
    references
}

/// The local folders among `sources`, in order.
pub(crate) fn local_roots(sources: &[SourceEntry]) -> Vec<String> {
    sources
        .iter()
        .filter_map(local_folder_path)
        .map(str::to_owned)
        .collect()
}

pub(crate) fn url_catalog_entry(catalog: &UrlCatalog) -> SourceEntry {
    catalog.to_source_entry()
}

pub(crate) fn url_catalog_of(entry: &SourceEntry) -> Option<UrlCatalog> {
    UrlCatalog::from_source_entry(entry)
}

/// The URL catalogs among `sources`, in order.
pub(crate) fn legacy_url_catalogs(sources: &[SourceEntry]) -> Vec<UrlCatalog> {
    sources.iter().filter_map(url_catalog_of).collect()
}

/// Gives every entry an id of its own, keeping the ones it has when they are
/// unique.
pub(crate) fn assign_entry_ids(sources: &mut [SourceEntry]) {
    let mut taken: std::collections::HashSet<String> = std::collections::HashSet::new();
    for entry in sources.iter() {
        if !entry.entry_id.is_empty() {
            taken.insert(entry.entry_id.clone());
        }
    }
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();
    let mut counter = 0_u64;
    for entry in sources.iter_mut() {
        if entry.entry_id.is_empty() || !seen.insert(entry.entry_id.clone()) {
            loop {
                counter += 1;
                let candidate = format!("source-{counter}");
                if !taken.contains(&candidate) {
                    taken.insert(candidate.clone());
                    seen.insert(candidate.clone());
                    entry.entry_id = candidate;
                    break;
                }
            }
        }
    }
}

fn parse_roots(contents: &str) -> Vec<String> {
    let mut roots: Vec<String> = Vec::new();
    for line in contents.lines() {
        let root = line.trim();
        if root.is_empty() || roots.iter().any(|existing| existing == root) {
            continue;
        }
        roots.push(root.to_owned());
    }
    roots
}

/// The sources the two files of older versions held, folders first. Both
/// files are only read.
fn legacy_sources(directory: &Path) -> Vec<SourceEntry> {
    let roots = fs::read_to_string(directory.join(LEGACY_ROOTS_FILE_NAME))
        .map(|contents| parse_roots(&contents))
        .unwrap_or_default();
    let catalogs: Vec<UrlCatalog> =
        fs::read_to_string(directory.join(LEGACY_URL_CATALOGS_FILE_NAME))
            .ok()
            .and_then(|contents| serde_json::from_str(&contents).ok())
            .unwrap_or_default();
    let mut sources: Vec<SourceEntry> = roots.iter().map(local_root_entry).collect();
    sources.extend(catalogs.iter().map(url_catalog_entry));
    assign_entry_ids(&mut sources);
    sources
}

/// The sources remembered in `directory`. When none were saved in the
/// current format, the older files are read instead and what they held is
/// saved in the current one, leaving them where they are.
pub(crate) fn load_sources_from(directory: &Path) -> Vec<SourceEntry> {
    let file = directory.join(LAST_SOURCES_FILE_NAME);
    match read_state_file::<Vec<SourceEntry>>(&file, "last sources") {
        Ok(Some(mut sources)) => {
            assign_entry_ids(&mut sources);
            sources
        }
        Ok(None) => {
            let migrated = legacy_sources(directory);
            if !migrated.is_empty() {
                if let Err(error) = save_sources_to(directory, &migrated) {
                    eprintln!("Failed to save the migrated sources: {error}");
                }
            }
            migrated
        }
        Err(()) => Vec::new(),
    }
}

/// Remembers `sources` in `directory`.
pub(crate) fn save_sources_to(directory: &Path, sources: &[SourceEntry]) -> io::Result<()> {
    fs::create_dir_all(directory)?;
    let contents = serde_json::to_string_pretty(sources).map_err(io::Error::other)?;
    let file = directory.join(LAST_SOURCES_FILE_NAME);
    let scratch = directory.join(format!("{LAST_SOURCES_FILE_NAME}.part"));
    fs::write(&scratch, contents)?;
    fs::rename(scratch, file)
}

fn state_directory() -> io::Result<PathBuf> {
    user_state_directory().ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::NotFound,
            "no per-user config directory available",
        )
    })
}

/// The sources loaded in the previous session.
pub(crate) fn load_last_sources() -> Vec<SourceEntry> {
    match state_directory() {
        Ok(directory) => load_sources_from(&directory),
        Err(_) => Vec::new(),
    }
}

/// Remembers `sources` as the ones to restore on the next launch.
pub(crate) fn save_last_sources(sources: &[SourceEntry]) -> io::Result<()> {
    save_sources_to(&state_directory()?, sources)
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_api::ControlValues;
    use std::sync::atomic::{AtomicU32, Ordering};

    static COUNTER: AtomicU32 = AtomicU32::new(0);

    struct Scratch(PathBuf);

    impl Scratch {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "spatial-viewer-sources-{}-{}",
                std::process::id(),
                COUNTER.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).expect("scratch folder");
            Self(path)
        }
    }

    impl Drop for Scratch {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn both_legacy_files_become_one_ordered_list_and_stay_untouched() {
        let scratch = Scratch::new();
        let roots = "E:/one\nE:/two words\n\nE:/one\n";
        let catalogs = serde_json::to_string(&vec![
            UrlCatalog::new("https://site.example/a/*"),
            UrlCatalog {
                save_videos_to_disk: true,
                max_video_height: None,
                ..UrlCatalog::new("https://site.example/b")
            },
        ])
        .expect("catalogs encode");
        fs::write(scratch.0.join(LEGACY_ROOTS_FILE_NAME), roots).expect("roots");
        fs::write(scratch.0.join(LEGACY_URL_CATALOGS_FILE_NAME), &catalogs).expect("catalogs");

        let sources = load_sources_from(&scratch.0);

        assert_eq!(sources.len(), 4);
        assert_eq!(local_roots(&sources), ["E:/one", "E:/two words"]);
        let migrated = legacy_url_catalogs(&sources);
        assert_eq!(migrated[0], UrlCatalog::new("https://site.example/a/*"));
        assert!(migrated[1].save_videos_to_disk);
        assert_eq!(migrated[1].max_video_height, None);
        let ids: std::collections::HashSet<_> =
            sources.iter().map(|entry| entry.entry_id.clone()).collect();
        assert_eq!(ids.len(), 4, "every entry has an id of its own");
        assert!(ids.iter().all(|id| !id.is_empty()));

        assert_eq!(
            fs::read_to_string(scratch.0.join(LEGACY_ROOTS_FILE_NAME)).expect("roots kept"),
            roots
        );
        assert_eq!(
            fs::read_to_string(scratch.0.join(LEGACY_URL_CATALOGS_FILE_NAME))
                .expect("catalogs kept"),
            catalogs
        );
        assert!(scratch.0.join(LAST_SOURCES_FILE_NAME).exists());
    }

    #[test]
    fn the_new_file_wins_over_the_old_ones_once_it_exists() {
        let scratch = Scratch::new();
        fs::write(scratch.0.join(LEGACY_ROOTS_FILE_NAME), "E:/old\n").expect("roots");
        let first = load_sources_from(&scratch.0);
        assert_eq!(local_roots(&first), ["E:/old"]);

        let mut changed = vec![local_root_entry("E:/new")];
        assign_entry_ids(&mut changed);
        save_sources_to(&scratch.0, &changed).expect("saved");
        fs::write(scratch.0.join(LEGACY_ROOTS_FILE_NAME), "E:/older\n").expect("roots again");

        assert_eq!(load_sources_from(&scratch.0), changed);
    }

    #[test]
    fn migrating_from_only_one_legacy_file_works() {
        let scratch = Scratch::new();
        let catalogs =
            serde_json::to_string(&vec![UrlCatalog::new("https://only.example")]).expect("encode");
        fs::write(scratch.0.join(LEGACY_URL_CATALOGS_FILE_NAME), catalogs).expect("catalogs");
        let sources = load_sources_from(&scratch.0);
        assert_eq!(sources.len(), 1);
        assert!(local_roots(&sources).is_empty());
        assert_eq!(legacy_url_catalogs(&sources)[0].url, "https://only.example");
    }

    #[test]
    fn nothing_saved_means_no_sources_and_no_file() {
        let scratch = Scratch::new();
        assert!(load_sources_from(&scratch.0).is_empty());
        assert!(!scratch.0.join(LAST_SOURCES_FILE_NAME).exists());
    }

    #[test]
    fn an_unreadable_new_file_is_set_aside_and_the_legacy_files_are_not_used() {
        let scratch = Scratch::new();
        fs::write(scratch.0.join(LAST_SOURCES_FILE_NAME), "{not json").expect("broken");
        fs::write(scratch.0.join(LEGACY_ROOTS_FILE_NAME), "E:/old\n").expect("roots");
        // The broken file is moved aside, after which the older ones are
        // the only record left.
        let sources = load_sources_from(&scratch.0);
        assert_eq!(local_roots(&sources), ["E:/old"]);
        assert!(scratch.0.join("last_sources.json.unreadable").exists());
    }

    #[test]
    fn url_catalogs_round_trip_through_entries() {
        let catalog = UrlCatalog {
            url: "https://example.com/*".to_owned(),
            search_depth: 2,
            first_page: 3,
            page_limit: 50,
            save_videos_to_disk: true,
            max_video_height: Some(1080),
            scroll_for_more: true,
            as_folder: true,
            ..UrlCatalog::default()
        };
        assert_eq!(url_catalog_of(&url_catalog_entry(&catalog)), Some(catalog));
        let best = UrlCatalog {
            max_video_height: None,
            ..UrlCatalog::new("https://example.com")
        };
        assert_eq!(url_catalog_of(&url_catalog_entry(&best)), Some(best));
    }

    #[test]
    fn animal_demo_requires_selection_even_when_saved_with_other_sources() {
        let demo = SourceEntry {
            plugin_id: UrlCatalog::SOURCE_PLUGIN_ID.into(),
            entry_id: "demo".into(),
            config: ControlValues::from([(
                "catalog".into(),
                ControlValue::Text(UrlCatalog::ANIMAL_DEMO.into()),
            )]),
        };
        assert_eq!(entry_references(&demo), [SourceReference::AnimalDemo]);
        assert!(crate::startup_sources(None, || vec![demo.clone()])
            .unwrap()
            .is_empty());

        let folder = local_root_entry("/photos");
        let web = url_catalog_entry(&UrlCatalog::new("https://example.com/animals"));
        let saved = vec![folder.clone(), demo, web.clone()];
        let scratch = Scratch::new();
        save_sources_to(&scratch.0, &saved).unwrap();
        let restored = crate::startup_sources(None, || load_sources_from(&scratch.0)).unwrap();
        assert_eq!(restored.len(), 2);
        assert_eq!(restored[0].config, folder.config);
        assert_eq!(restored[1].config, web.config);
    }

    #[test]
    fn references_name_folders_and_addresses_only() {
        // A folder that does not exist yet resolves through its nearest
        // existing ancestor, a canonical scratch folder, which is absolute on
        // every platform as the folders a user picks are.
        let scratch = Scratch::new();
        let one = fs::canonicalize(&scratch.0)
            .expect("canonical scratch folder")
            .join("data")
            .join("one");
        let one = one.to_string_lossy().into_owned();
        let folder = local_root_entry(format!("{one}{}", std::path::MAIN_SEPARATOR));
        assert_eq!(entry_references(&folder), vec![SourceReference::Local(one)]);
        let page = url_catalog_entry(&UrlCatalog::new("example.com/gallery"));
        assert_eq!(
            entry_references(&page),
            vec![SourceReference::Url(
                "https://example.com/gallery".to_owned()
            )]
        );
        let neutral = SourceEntry {
            plugin_id: "x".to_owned(),
            entry_id: String::new(),
            config: ControlValues::from([
                ("depth".to_owned(), ControlValue::Number(2.0)),
                ("label".to_owned(), ControlValue::Text("hello".to_owned())),
            ]),
        };
        assert!(entry_references(&neutral).is_empty());
        let odd = SourceEntry {
            plugin_id: "x".to_owned(),
            entry_id: String::new(),
            config: ControlValues::from([(
                "feed".to_owned(),
                ControlValue::Text("HTTPS://feed.example/x".to_owned()),
            )]),
        };
        assert_eq!(entry_references(&odd).len(), 1);
    }

    #[test]
    fn entry_ids_keep_unique_ones_and_replace_blank_or_repeated_ones() {
        let mut entries = vec![
            SourceEntry {
                entry_id: "keep".to_owned(),
                ..local_root_entry("a")
            },
            local_root_entry("b"),
            SourceEntry {
                entry_id: "keep".to_owned(),
                ..local_root_entry("c")
            },
        ];
        assign_entry_ids(&mut entries);
        assert_eq!(entries[0].entry_id, "keep");
        let ids: std::collections::HashSet<_> =
            entries.iter().map(|entry| entry.entry_id.clone()).collect();
        assert_eq!(ids.len(), 3);
    }
}
