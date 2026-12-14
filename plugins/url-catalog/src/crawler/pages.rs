//! Where an enumeration stands, and the pages it has read but not handed out.
use anyhow::{Context, Result};
use reqwest::Url;
use serde::{Deserialize, Serialize};
use std::{
    hash::{DefaultHasher, Hash, Hasher},
    sync::{Arc, Mutex},
};

/// The host carries this between calls as opaque text. It holds all that is
/// needed to read its page again, so losing a kept page costs only a download.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub(super) struct Cursor {
    /// Position among the pages the pool's address expands to.
    index: usize,
    /// The address of a page found by following links.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    followed: Option<String>,
    /// Identities of the pages followed before this one.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    visited: Vec<u64>,
    /// Images of this page already handed out.
    #[serde(default)]
    pub offset: usize,
    /// The kept page, when this continues one.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kept: Option<u64>,
}

impl Cursor {
    pub fn decode(raw: Option<&str>) -> Result<Self> {
        raw.map_or_else(
            || Ok(Self::default()),
            |raw| serde_json::from_str(raw).context("Invalid page cursor"),
        )
    }

    pub fn encode(&self) -> Result<String> {
        Ok(serde_json::to_string(self)?)
    }

    pub fn url(&self, expanded: &[String]) -> Result<Url> {
        let raw = match &self.followed {
            Some(url) => url,
            None => expanded.get(self.index).context("Invalid page cursor")?,
        };
        Ok(Url::parse(raw)?)
    }

    /// The rest of this page, kept under `token`, from `offset` on.
    pub fn continued(&self, offset: usize, token: u64) -> Self {
        Self {
            offset,
            kept: Some(token),
            ..self.clone()
        }
    }

    /// The page after this one in a numbered range.
    pub fn numbered_successor(&self, pages: usize) -> Option<Self> {
        (self.index + 1 < pages).then(|| Self {
            index: self.index + 1,
            ..Self::default()
        })
    }

    pub fn has_visited(&self, url: &Url) -> bool {
        self.visited.contains(&identity(url))
    }

    /// The page `next` found on this one, which was asked for at `requested`
    /// and answered from `answered`. None when that was already visited.
    pub fn followed_successor(
        &self,
        requested: &Url,
        answered: &Url,
        next: Option<Url>,
    ) -> Option<Self> {
        let next = next?;
        let mut visited = self.visited.clone();
        for page in [requested, answered].map(identity) {
            if !visited.contains(&page) {
                visited.push(page);
            }
        }
        (!visited.contains(&identity(&next))).then(|| Self {
            followed: Some(next.into()),
            visited,
            ..Self::default()
        })
    }
}

/// A short stand-in for a page's address, to keep cursors small.
fn identity(url: &Url) -> u64 {
    let mut url = url.clone();
    url.set_fragment(None);
    let mut hasher = DefaultHasher::new();
    url.as_str().hash(&mut hasher);
    hasher.finish()
}

#[derive(Debug, Default)]
pub(super) struct Page {
    pub originals: Vec<String>,
    /// The page to read once `originals` are handed out.
    pub next: Option<Cursor>,
}

/// Pages with images left to hand out, from least to most recently used.
pub(super) struct KeptPages {
    pages: Vec<Kept>,
    next_token: u64,
}
struct Kept {
    token: u64,
    url: Url,
    page: Arc<Page>,
    bytes: usize,
}
const MAX_KEPT_PAGES: usize = 256;
const MAX_KEPT_BYTES: usize = 64 << 20;
pub(super) static KEPT_PAGES: Mutex<KeptPages> = Mutex::new(KeptPages::new());

impl KeptPages {
    const fn new() -> Self {
        Self {
            pages: Vec::new(),
            next_token: 0,
        }
    }

    pub fn keep(&mut self, url: Url, page: Arc<Page>) -> u64 {
        let token = self.next_token;
        self.next_token += 1;
        self.pages.push(Kept {
            token,
            url,
            bytes: page.originals.iter().map(String::len).sum(),
            page,
        });
        let mut bytes: usize = self.pages.iter().map(|kept| kept.bytes).sum();
        let mut evicted = 0;
        while self.pages.len() - evicted > MAX_KEPT_PAGES || bytes > MAX_KEPT_BYTES {
            bytes -= self.pages[evicted].bytes;
            evicted += 1;
        }
        self.pages.drain(..evicted);
        token
    }

    /// The page kept under `token`, if it is still the one read from `url`: a
    /// restarted worker hands out the same tokens for other pages.
    pub fn get(&mut self, token: u64, url: &Url) -> Option<Arc<Page>> {
        let index = self
            .pages
            .iter()
            .position(|kept| kept.token == token && kept.url == *url)?;
        let kept = self.pages.remove(index);
        let page = Arc::clone(&kept.page);
        self.pages.push(kept);
        Some(page)
    }

    pub fn release(&mut self, token: u64) {
        self.pages.retain(|kept| kept.token != token);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn page(bytes: usize) -> Arc<Page> {
        Arc::new(Page {
            originals: vec!["x".repeat(bytes)],
            next: None,
        })
    }

    #[test]
    fn kept_pages_are_bounded_by_count_and_size_and_evict_the_least_recent() {
        let url = Url::parse("https://example.org/").unwrap();
        let mut kept = KeptPages::new();
        let first = kept.keep(url.clone(), page(1));
        let second = kept.keep(url.clone(), page(1));
        for _ in 2..MAX_KEPT_PAGES {
            kept.keep(url.clone(), page(1));
        }
        assert!(kept.get(first, &url).is_some());
        kept.keep(url.clone(), page(1));
        assert_eq!(kept.pages.len(), MAX_KEPT_PAGES);
        assert!(kept.get(first, &url).is_some());
        assert!(kept.get(second, &url).is_none());
        let other = Url::parse("https://example.org/other").unwrap();
        assert!(kept.get(first, &other).is_none());

        let large = kept.keep(url.clone(), page(MAX_KEPT_BYTES));
        assert_eq!(kept.pages.len(), 1);
        kept.release(large);
        assert!(kept.pages.is_empty());
    }
}
