//! What a provider says about a pool configuration, kept so rows stay
//! readable while the provider is offline.
use super::*;
const TIMEOUT: Duration = Duration::from_secs(3);
const RETRY: Duration = Duration::from_secs(5);
const WORKERS: usize = 8;

#[derive(Clone, Default, Debug, PartialEq, Eq)]
pub(super) struct Meta {
    pub summary: String,
    pub display_identity: String,
    pub uses_query: bool,
}
impl From<&CrawlerValidateResult> for Meta {
    fn from(result: &CrawlerValidateResult) -> Self {
        Self {
            summary: result.summary.clone(),
            display_identity: result.display_identity.clone(),
            uses_query: result.uses_query,
        }
    }
}
/// Plugin id and serialized configuration.
type Key = (String, String);
#[derive(Clone)]
struct Known {
    generation: (u64, u64),
    meta: Option<Meta>,
    /// Set when the provider failed to answer for this generation.
    retry: Option<Instant>,
}
pub(super) struct Metadata(Mutex<lru::Lru<Key, Known>>);
impl Default for Metadata {
    fn default() -> Self {
        Self(Mutex::new(lru::Lru::new(1024, usize::MAX)))
    }
}
fn key(plugin: &str, config: &ControlValues) -> Key {
    (
        plugin.to_owned(),
        serde_json::to_string(config).expect("serializable pool configuration"),
    )
}
impl Metadata {
    fn insert(&self, key: Key, known: Known) {
        self.0.lock().unwrap().insert(key, known, 0);
    }
    /// The last known description, whichever provider generation wrote it.
    pub fn cached(&self, plugin: &str, config: &ControlValues) -> Option<Meta> {
        self.0.lock().unwrap().get(&key(plugin, config))?.meta
    }
    /// Records a validation under the configuration as given and as the
    /// provider normalized it, since either may be saved.
    pub fn remember(
        &self,
        plugin: &str,
        generation: (u64, u64),
        config: &ControlValues,
        result: &CrawlerValidateResult,
    ) {
        for config in [config, &result.normalized] {
            self.insert(
                key(plugin, config),
                Known {
                    generation,
                    meta: Some(result.into()),
                    retry: None,
                },
            );
        }
    }
    fn needs(&self, key: &Key, generation: (u64, u64)) -> bool {
        self.0.lock().unwrap().get(key).is_none_or(|known| {
            known.generation != generation
                || known.retry.is_some_and(|retry| Instant::now() >= retry)
        })
    }
    fn failed(&self, key: Key, generation: (u64, u64)) {
        let mut cache = self.0.lock().unwrap();
        let meta = cache.get(&key).and_then(|known| known.meta);
        let known = Known {
            generation,
            meta,
            retry: Some(Instant::now() + RETRY),
        };
        cache.insert(key, known, 0);
    }
}
impl Discovery {
    /// Asks online providers about configurations the cache cannot answer.
    pub(super) fn describe(&self, entries: &[&SourceEntry], providers: &Providers) {
        let missing: BTreeMap<Key, (&SourceEntry, &Provider)> = entries
            .iter()
            .filter_map(|entry| {
                let provider = providers.get(&entry.plugin_id)?;
                let key = key(&entry.plugin_id, &entry.config);
                self.metadata
                    .needs(&key, provider.generation)
                    .then_some((key, (*entry, provider)))
            })
            .collect();
        let missing: Vec<_> = missing.into_iter().collect();
        let next = AtomicUsize::new(0);
        let deadline = Instant::now() + TIMEOUT;
        std::thread::scope(|scope| {
            for _ in 0..WORKERS.min(missing.len()) {
                scope.spawn(|| {
                    while let Some((key, (entry, provider))) =
                        missing.get(next.fetch_add(1, Ordering::Relaxed))
                    {
                        if Instant::now() >= deadline {
                            return;
                        }
                        let reply = self.rpc::<CrawlerValidateResult>(
                            &entry.plugin_id,
                            provider,
                            CRAWLER_VALIDATE,
                            &CrawlerValidateParams {
                                config: entry.config.clone(),
                            },
                            deadline,
                        );
                        match reply {
                            Ok(result) => self.metadata.remember(
                                &entry.plugin_id,
                                provider.generation,
                                &entry.config,
                                &result,
                            ),
                            Err(_) => self.metadata.failed(key.clone(), provider.generation),
                        }
                    }
                });
            }
        });
    }
}

/// A short name for an identity: the host and last fixed path segment of an
/// address, or the identity itself when it is not an address.
pub(super) fn label(identity: &str) -> Option<String> {
    let identity = identity.trim();
    if identity.is_empty() {
        return None;
    }
    let Some((host, url)) = url::Url::parse(identity)
        .ok()
        .and_then(|url| Some((url.host_str()?.to_owned(), url)))
    else {
        return Some(identity.to_owned());
    };
    let host = host.strip_prefix("www.").unwrap_or(&host);
    let segment = url
        .path_segments()
        .into_iter()
        .flatten()
        .map(|segment| percent_encoding::percent_decode_str(segment).decode_utf8_lossy())
        .rfind(|segment| !segment.is_empty() && !segment.contains(['{', '}', '*']));
    Some(match segment {
        Some(segment) => format!("{host} · {segment}"),
        None => host.to_owned(),
    })
}

#[test]
fn discovery_pool_labels_name_the_host_and_fixed_path() {
    for (identity, expected) in [
        (
            "https://www.gallery.example/search/{query}/*",
            Some("gallery.example · search"),
        ),
        (
            "https://gallery.example/?q={query}&page=*",
            Some("gallery.example"),
        ),
        (
            "http://127.0.0.1:81/a/night%20sky/",
            Some("127.0.0.1 · night sky"),
        ),
        ("#landscapes on the board", Some("#landscapes on the board")),
        ("", None),
    ] {
        assert_eq!(label(identity).as_deref(), expected, "{identity}");
    }
}

#[test]
fn discovery_metadata_refreshes_by_generation_and_survives_failures() {
    let cache = Metadata::default();
    let raw = ControlValues::from([("url".into(), ControlValue::Text(" a ".into()))]);
    let normalized = ControlValues::from([("url".into(), ControlValue::Text("a".into()))]);
    let result = CrawlerValidateResult {
        valid: true,
        normalized: normalized.clone(),
        summary: "pages 1–5".into(),
        display_identity: "a".into(),
        uses_query: true,
        error: None,
    };
    assert!(cache.needs(&key("p", &raw), (1, 0)));
    cache.remember("p", (1, 0), &raw, &result);
    for config in [&raw, &normalized] {
        assert!(!cache.needs(&key("p", config), (1, 0)));
        assert!(cache.needs(&key("p", config), (2, 0)));
        assert_eq!(cache.cached("p", config), Some(Meta::from(&result)));
        assert_eq!(cache.cached("other", config), None);
    }
    cache.failed(key("p", &raw), (2, 0));
    assert!(!cache.needs(&key("p", &raw), (2, 0)));
    assert_eq!(cache.cached("p", &raw), Some(Meta::from(&result)));
}
