//! Deterministic content stamp for the viewer's UI pages/panels gallery.
//!
//! Shared between the viewer's `--ui-gallery` capture mode and the integration
//! test that refreshes `target/ui-gallery/` whenever UI sources change.

use std::fs;
use std::io;
use std::path::Path;

include!("gallery_stamp_hash.rs");

/// One rendered screen/panel recorded in `stamp.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GalleryPageEntry {
    pub id: String,
    pub title: String,
    pub group: String,
    pub file: String,
}

/// Persisted `stamp.json` manifest next to the rendered PNGs and `index.html`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GalleryStamp {
    pub hash: String,
    pub pages: Vec<GalleryPageEntry>,
}

impl GalleryStamp {
    pub fn to_json_pretty(&self) -> String {
        let pages: Vec<serde_json::Value> = self
            .pages
            .iter()
            .map(|p| {
                serde_json::json!({
                    "id": p.id,
                    "title": p.title,
                    "group": p.group,
                    "file": p.file,
                })
            })
            .collect();
        let value = serde_json::json!({
            "version": 1,
            "hash": self.hash,
            "pages": pages,
        });
        serde_json::to_string_pretty(&value).expect("serialize gallery stamp")
    }

    pub fn from_json_str(raw: &str) -> Option<Self> {
        let value: serde_json::Value = serde_json::from_str(raw).ok()?;
        let hash = value.get("hash")?.as_str()?.to_owned();
        let arr = value.get("pages")?.as_array()?;
        let mut pages = Vec::with_capacity(arr.len());
        for entry in arr {
            pages.push(GalleryPageEntry {
                id: entry.get("id")?.as_str()?.to_owned(),
                title: entry.get("title")?.as_str()?.to_owned(),
                group: entry.get("group")?.as_str()?.to_owned(),
                file: entry.get("file")?.as_str()?.to_owned(),
            });
        }
        Some(Self { hash, pages })
    }
}

/// Computes a deterministic 128-bit FNV-1a hex digest over every UI source,
/// theme, viewer source, shader, font, icon, and `Cargo.lock` under `viewer_root`.
pub fn compute_ui_stamp(viewer_root: &Path) -> io::Result<String> {
    compute_ui_stamp_with_visitor(viewer_root, |_| {})
}

/// Returns true when `gallery_dir` contains a valid `stamp.json` matching
/// `expected_hash` plus `index.html`, `sheet.png`, and every listed page PNG.
pub fn is_gallery_fresh(gallery_dir: &Path, expected_hash: &str) -> bool {
    let Ok(raw) = fs::read_to_string(gallery_dir.join("stamp.json")) else {
        return false;
    };
    let Some(stamp) = GalleryStamp::from_json_str(&raw) else {
        return false;
    };
    if stamp.hash != expected_hash || stamp.pages.is_empty() {
        return false;
    }
    if !non_empty_file(&gallery_dir.join("sheet.png"))
        || !non_empty_file(&gallery_dir.join("index.html"))
    {
        return false;
    }
    stamp
        .pages
        .iter()
        .all(|page| non_empty_file(&gallery_dir.join(&page.file)))
}

fn non_empty_file(path: &Path) -> bool {
    fs::metadata(path).is_ok_and(|meta| meta.is_file() && meta.len() > 0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stamp_roundtrips_json_and_checks_freshness() {
        let dir = tempfile::tempdir().expect("tempdir");
        let stamp = GalleryStamp {
            hash: "0123456789abcdef0123456789abcdef".into(),
            pages: vec![GalleryPageEntry {
                id: "settings".into(),
                title: "Settings".into(),
                group: "Pause".into(),
                file: "settings.png".into(),
            }],
        };
        let encoded = stamp.to_json_pretty();
        assert_eq!(GalleryStamp::from_json_str(&encoded), Some(stamp.clone()));
        assert!(!is_gallery_fresh(dir.path(), &stamp.hash));

        fs::write(dir.path().join("stamp.json"), &encoded).unwrap();
        fs::write(dir.path().join("sheet.png"), b"png").unwrap();
        fs::write(dir.path().join("index.html"), b"<html></html>").unwrap();
        assert!(!is_gallery_fresh(dir.path(), &stamp.hash));

        fs::write(dir.path().join("settings.png"), b"png").unwrap();
        assert!(is_gallery_fresh(dir.path(), &stamp.hash));
        assert!(!is_gallery_fresh(dir.path(), "differenthash"));
    }

    #[test]
    fn compute_ui_stamp_is_deterministic_on_viewer_root() {
        let viewer_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("viewer workspace root");
        let first = compute_ui_stamp(viewer_root).expect("first stamp");
        let second = compute_ui_stamp(viewer_root).expect("second stamp");
        assert_eq!(first, second);
        assert_eq!(first.len(), 32);
    }
}
