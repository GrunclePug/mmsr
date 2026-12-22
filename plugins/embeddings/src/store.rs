use std::collections::{BTreeMap, VecDeque};
use std::sync::{Mutex, MutexGuard, TryLockError};
use std::time::Duration;

use anyhow::Result;
use spatial_plugin_protocol::EnricherItemState;
use spatial_sdk::CancelToken;

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Space {
    pub id: String,
    pub dim: usize,
}

#[derive(Debug)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
pub(crate) struct Vector {
    pub space: Space,
    pub values: Vec<f32>,
    #[cfg(unix)]
    pub sha256: Option<String>,
}

impl Vector {
    pub fn normalized(space: Space, mut values: Vec<f32>, sha256: Option<String>) -> Result<Self> {
        anyhow::ensure!(
            !space.id.is_empty() && space.dim > 0 && space.dim == values.len(),
            "Invalid embedding space or dimension"
        );
        let squared = values
            .iter()
            .map(|&value| f64::from(value).powi(2))
            .sum::<f64>();
        anyhow::ensure!(squared.is_finite(), "Embedding has non-finite norm");
        if squared > 0.0 {
            let norm = squared.sqrt();
            for value in &mut values {
                *value = (f64::from(*value) / norm) as f32;
            }
        }
        #[cfg(not(unix))]
        let _ = sha256;
        Ok(Self {
            space,
            values,
            #[cfg(unix)]
            sha256,
        })
    }

    pub fn cosine(&self, other: &Self) -> Option<f32> {
        (self.space == other.space).then(|| dot(&self.values, &other.values))
    }

    pub fn cosine_slice(&self, other: &[f32]) -> Option<f32> {
        (self.values.len() == other.len()).then(|| dot(&self.values, other))
    }

    pub fn is_zero(&self) -> bool {
        self.values.iter().all(|&value| value == 0.0)
    }

    pub fn to_f64(&self) -> Vec<f64> {
        self.values.iter().map(|&value| f64::from(value)).collect()
    }
}

// Independent accumulators allow the compiler to vectorize the dot product.
pub(crate) fn dot(left: &[f32], right: &[f32]) -> f32 {
    let mut sums = [0.0; 8];
    let (left_chunks, left_rem) = left.as_chunks::<8>();
    let (right_chunks, right_rem) = right.as_chunks::<8>();
    for (left, right) in left_chunks.iter().zip(right_chunks.iter()) {
        for lane in 0..8 {
            sums[lane] += left[lane] * right[lane];
        }
    }
    let tail = left_rem
        .iter()
        .zip(right_rem)
        .map(|(a, b)| a * b)
        .sum::<f32>();
    (sums.into_iter().sum::<f32>() + tail).clamp(-1.0, 1.0)
}

pub(crate) fn similarity(cosine: f32) -> f32 {
    (cosine + 1.0) * 0.5
}

pub(crate) fn distinct_space(space: &Space) -> String {
    format!("distinct embedding space: {}", space.id)
}

#[derive(Default)]
pub(crate) struct Store {
    pub items: BTreeMap<u64, StoredItem>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[cfg_attr(unix, derive(serde::Serialize, serde::Deserialize))]
#[cfg_attr(
    not(any(unix, test)),
    expect(
        dead_code,
        reason = "only the Unix enricher classifies items; elsewhere every item stays an image"
    )
)]
pub(crate) enum MediaKind {
    Audio,
    Document,
    #[default]
    Image,
    Other,
    Pdf,
    Video,
}

impl MediaKind {
    #[cfg(any(unix, test))]
    pub fn from_repr(mime: &str, access: &spatial_plugin_protocol::RepresentationAccess) -> Self {
        let by_mime = Self::from_mime(mime);
        if by_mime != Self::Other {
            return by_mime;
        }
        if let spatial_plugin_protocol::RepresentationAccess::FilePath { path } = access {
            if let Some(kind) = Self::from_extension(path) {
                return kind;
            }
        }
        Self::Other
    }

    #[cfg(any(unix, test))]
    pub fn from_mime(mime: &str) -> Self {
        let lower = mime.trim().to_ascii_lowercase();
        if lower.starts_with("image/") {
            Self::Image
        } else if lower.starts_with("video/") {
            Self::Video
        } else if lower.starts_with("audio/") {
            Self::Audio
        } else if lower == "application/pdf" {
            Self::Pdf
        } else if lower.starts_with("text/")
            || matches!(
                lower.as_str(),
                "application/msword"
                    | "application/rtf"
                    | "application/epub+zip"
                    | "application/json"
                    | "application/xml"
                    | "application/yaml"
                    | "application/x-yaml"
                    | "application/toml"
                    | "application/vnd.ms-excel"
                    | "application/vnd.ms-powerpoint"
            )
            || lower.starts_with("application/vnd.openxmlformats-officedocument.")
            || lower.starts_with("application/vnd.oasis.opendocument.")
        {
            Self::Document
        } else {
            Self::Other
        }
    }

    #[cfg(any(unix, test))]
    fn from_extension(path: &str) -> Option<Self> {
        let ext = std::path::Path::new(path)
            .extension()?
            .to_str()?
            .to_ascii_lowercase();
        match ext.as_str() {
            "pdf" => Some(Self::Pdf),
            "md" | "markdown" | "txt" | "rst" | "org" | "html" | "htm" | "rtf" | "docx" | "odt"
            | "csv" | "tsv" => Some(Self::Document),
            _ => None,
        }
    }

    pub fn canonical_name(self) -> &'static str {
        match self {
            Self::Audio => "audio",
            Self::Document => "document",
            Self::Image => "image",
            Self::Other => "other",
            Self::Pdf => "pdf",
            Self::Video => "video",
        }
    }
}

#[derive(Clone)]
pub(crate) struct StoredItem {
    #[cfg(unix)]
    pub request_id: u64,
    #[cfg(unix)]
    pub gen: String,
    #[cfg(unix)]
    pub item_rev: u64,
    #[cfg(unix)]
    pub repr: spatial_plugin_protocol::Representation,
    #[cfg(unix)]
    pub search_path: Option<SearchPath>,
    pub kind: MediaKind,
    pub state: EnricherItemState,
    pub vector: Option<std::sync::Arc<Vector>>,
}

impl StoredItem {
    pub fn reason(&self) -> &str {
        match &self.state {
            EnricherItemState::Pending => "Waiting for an embedding",
            EnricherItemState::NotApplicable { reason } | EnricherItemState::Failed { reason } => {
                reason
            }
            EnricherItemState::Done => "No embedding available",
        }
    }
}

/// An answer, or the progress of the work that will give it. The layout
/// reads it on every platform, and the media-index client, which is Unix
/// only, gives it.
#[cfg_attr(not(unix), allow(dead_code))]
pub(crate) enum Waited<T> {
    Ready(T),
    /// An answer to an earlier request, while the current one is pending.
    Older(T, Progress),
    Pending(Progress),
}

#[derive(Clone, Debug, Default)]
pub(crate) struct Progress {
    /// How long the work has taken so far.
    pub elapsed: Duration,
    /// The error of its last attempt, which it is retrying.
    pub retrying: Option<String>,
    /// There is no daemon to do the work yet.
    pub is_absent: bool,
}

impl std::fmt::Display for Progress {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let seconds = self.elapsed.as_secs();
        match &self.retrying {
            // The error already says that it waits for media-index.
            Some(error) if self.is_absent => write!(f, "{error} ({seconds} s)"),
            Some(error) => write!(f, "Waiting for media-index ({seconds} s): {error}"),
            None => write!(f, "Waiting for media-index ({seconds} s)"),
        }
    }
}

#[cfg(unix)]
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SearchPath {
    pub path: String,
    pub root: Option<String>,
}

#[derive(Default)]
pub(crate) struct QuerySessions(VecDeque<(u64, LatestQuery)>);

impl QuerySessions {
    pub fn begin(&mut self, session: u64, request: u64, key: &[String]) -> CancelToken {
        let cached = self.0.iter().position(|(id, _)| *id == session);
        let mut latest = cached
            .and_then(|index| self.0.remove(index))
            .map(|(_, latest)| latest)
            .unwrap_or_default();
        let token = latest.begin(request, key);
        if self.0.len() >= 64 {
            self.0.pop_front();
        }
        self.0.push_back((session, latest));
        token
    }
}

#[derive(Default)]
struct LatestQuery {
    request: u64,
    key: Vec<String>,
    cancel: CancelToken,
}

impl LatestQuery {
    pub fn begin(&mut self, request: u64, key: &[String]) -> CancelToken {
        if request < self.request && self.key != key {
            let stale = CancelToken::default();
            stale.cancel();
            return stale;
        }
        if self.key != key {
            self.cancel.cancel();
            self.cancel = CancelToken::default();
            self.key = key.to_vec();
        }
        self.request = self.request.max(request);
        self.cancel.clone()
    }
}

pub(crate) fn lock_cancellable<'a, T>(
    lock: &'a Mutex<T>,
    check: impl Fn() -> Result<()>,
) -> Result<MutexGuard<'a, T>> {
    loop {
        check()?;
        match lock.try_lock() {
            Ok(guard) => return Ok(guard),
            Err(TryLockError::Poisoned(error)) => return Ok(error.into_inner()),
            Err(TryLockError::WouldBlock) => std::thread::sleep(Duration::from_millis(10)),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn finite_zero_norm_vectors_are_valid() {
        let space = Space {
            id: "visual".into(),
            dim: 2,
        };
        let zero = Vector::normalized(space.clone(), vec![0.0, 0.0], None).unwrap();
        assert_eq!(zero.values, [0.0, 0.0]);
        assert_eq!(zero.cosine(&zero), Some(0.0));
        assert!(Vector::normalized(space.clone(), vec![0.0, f32::NAN], None).is_err());

        let unit = Vector::normalized(space, vec![3.0, 4.0], None).unwrap();
        assert!((unit.cosine_slice(&[0.6, 0.8]).unwrap() - 1.0).abs() < 1e-6);
        assert_eq!(unit.cosine_slice(&[1.0]), None);
        assert_eq!(unit.to_f64().len(), 2);
    }

    #[test]
    fn media_kind_classifies_document_mimes_and_extensions() {
        use spatial_plugin_protocol::RepresentationAccess;
        let stream = RepresentationAccess::PluginStream { handle: "h".into() };
        assert_eq!(
            MediaKind::from_repr(
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
                &stream
            ),
            MediaKind::Document
        );
        assert_eq!(
            MediaKind::from_repr("application/vnd.oasis.opendocument.text", &stream),
            MediaKind::Document
        );
        assert_eq!(
            MediaKind::from_repr(
                "application/octet-stream",
                &RepresentationAccess::FilePath {
                    path: "/docs/notes.docx".into(),
                }
            ),
            MediaKind::Document
        );
        assert_eq!(
            MediaKind::from_repr(
                "application/octet-stream",
                &RepresentationAccess::FilePath {
                    path: "/docs/paper.PDF".into(),
                }
            ),
            MediaKind::Pdf
        );
    }
}
