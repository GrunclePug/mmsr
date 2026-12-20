use super::*;
#[derive(Default, Serialize, Deserialize)]
struct Saved {
    revision: u64,
    pools: Vec<CrawlPool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    filters: Option<DiscoveryFilters>,
}
impl Saved {
    fn resolved_filters(&self) -> DiscoveryFilters {
        self.resolved_filters_with(&[])
    }

    fn resolved_filters_with(&self, fallback: &[CrawlPool]) -> DiscoveryFilters {
        self.filters
            .map(DiscoveryFilters::sanitized)
            .unwrap_or_else(|| {
                if !self.pools.is_empty() {
                    DiscoveryFilters::from_legacy_pools(&self.pools)
                } else {
                    DiscoveryFilters::from_legacy_pools(fallback)
                }
            })
    }
}
/// Catalog sources that can be crawled, whether or not their provider runs.
fn derived(
    sources: Vec<SourceEntry>,
    crawlers: &BTreeSet<String>,
    providers: &Providers,
    metadata: &metadata::Metadata,
) -> Vec<SourceEntry> {
    sources
        .into_iter()
        .enumerate()
        .filter(|(_, entry)| {
            providers.contains_key(&entry.plugin_id)
                || crawlers.contains(&entry.plugin_id)
                || metadata.cached(&entry.plugin_id, &entry.config).is_some()
        })
        .map(|(i, mut entry)| {
            entry.entry_id = format!(
                "catalog:{i}:{}",
                digest(&serde_json::to_vec(&entry).unwrap())
            );
            entry
        })
        .collect()
}
fn row(
    pool: CrawlPool,
    from_catalog: bool,
    providers: &Providers,
    metadata: &metadata::Metadata,
) -> PoolRow {
    let provider = providers.get(&pool.entry.plugin_id);
    let meta = metadata
        .cached(&pool.entry.plugin_id, &pool.entry.config)
        .unwrap_or_default();
    let label = metadata::label(&meta.display_identity).unwrap_or_else(|| match provider {
        _ if from_catalog => "From this catalog".into(),
        Some(provider) => provider.label.clone(),
        None => format!("{} (unavailable)", pool.entry.plugin_id),
    });
    PoolRow {
        from_catalog,
        label,
        summary: meta.summary,
        display_identity: meta.display_identity,
        uses_query: meta.uses_query,
        provider_available: provider.is_some(),
        pool,
    }
}
impl Discovery {
    fn saved(&self) -> Result<Saved> {
        let path = self.root.join("pools.json");
        if !path.try_exists()? {
            return Ok(Saved::default());
        }
        load(&path)
    }
    pub(super) fn revision(&self) -> Result<u64> {
        Ok(self.saved()?.revision)
    }
    fn rows(
        &self,
        saved: Vec<CrawlPool>,
        sources: Vec<SourceEntry>,
        providers: &Providers,
    ) -> Result<Vec<PoolRow>> {
        let derived = derived(sources, &self.crawlers()?, providers, &self.metadata);
        let entries: Vec<_> = saved
            .iter()
            .map(|pool| &pool.entry)
            .chain(&derived)
            .collect();
        self.describe(&entries, providers);
        let saved = saved.into_iter().map(|pool| (pool, false));
        let derived = derived.into_iter().map(|entry| {
            let pool = CrawlPool {
                entry,
                enabled: false,
            };
            (pool, true)
        });
        Ok(saved
            .chain(derived)
            .map(|(pool, from_catalog)| row(pool, from_catalog, providers, &self.metadata))
            .collect())
    }
    pub fn state(&self, sessions: &Sessions, id: &str) -> Result<DiscoveryState> {
        let ctx = sessions.discovery_context(id)?;
        let saved = self.saved()?;
        let providers = self.providers()?;
        let destinations = ctx
            .roots
            .into_iter()
            .filter(|p| {
                fs_watch::open_approved_dir(p)
                    .and_then(|f| f.metadata())
                    .is_ok_and(|m| !m.permissions().readonly())
            })
            .map(|p| p.to_string_lossy().into_owned())
            .collect();
        let filters = saved.resolved_filters();
        Ok(DiscoveryState {
            revision: saved.revision,
            pools: self.rows(saved.pools, ctx.sources, &providers)?,
            filters,
            destinations,
            jobs: self.runs.lock().unwrap().jobs(id),
            held: self.held(),
        })
    }
    pub fn save_pools(&self, sessions: &Sessions, req: SavePools) -> Result<DiscoveryState> {
        sessions.discovery_context(&req.session_id)?;
        {
            let _lock = self.pools.lock().unwrap();
            let saved = self.saved()?;
            ensure!(
                req.revision == saved.revision,
                "Pools changed. Reload before saving."
            );
            let filters = match req.filters {
                Some(explicit) => explicit.validate().map_err(|msg| anyhow::anyhow!(msg))?,
                None => saved.resolved_filters_with(req.pools.as_deref().unwrap_or(&[])),
            };
            let pools = match req.pools {
                Some(mut pools) => {
                    let mut ids = BTreeSet::new();
                    ensure!(pools.len() <= 256, "Too many pools");
                    for pool in &pools {
                        let id = &pool.entry.entry_id;
                        ensure!(
                            !id.is_empty() && !id.starts_with("catalog:") && ids.insert(id.clone()),
                            "Invalid or duplicate pool id"
                        );
                    }
                    let providers = self.providers()?;
                    for old in saved.pools.into_iter().filter(|p| {
                        !providers.contains_key(&p.entry.plugin_id)
                            && req.remove_id.as_ref() != Some(&p.entry.entry_id)
                    }) {
                        if let Some(pool) = pools
                            .iter_mut()
                            .find(|p| p.entry.entry_id == old.entry.entry_id)
                        {
                            *pool = old
                        } else {
                            pools.push(old)
                        }
                    }
                    ensure!(
                        pools.len() <= 256,
                        "Too many pools after retaining unavailable providers"
                    );
                    pools
                }
                None => saved.pools,
            };
            let bytes = serde_json::to_vec(&Saved {
                revision: saved.revision + 1,
                pools,
                filters: Some(filters),
            })?;
            ensure!(bytes.len() <= 4 << 20, "Saved pools exceed 4 MiB");
            atomic(&self.root.join("pools.json"), &bytes)?;
        }
        self.state(sessions, &req.session_id)
    }
    pub fn preview(&self, sessions: &Sessions, mut run: DiscoveryRun) -> Result<DiscoveryPreview> {
        if let Some(target) = &run.target {
            self.lease(&run.session_id, target)?;
        }
        run.query = run.query.trim().to_owned();
        let state = self.state(sessions, &run.session_id)?;
        let mut run_filters = state.filters;
        if let Some(floors) = run.short_sides {
            run_filters.image_short_side = floors.image;
            run_filters.video_short_side = floors.video;
        }
        if let Some(min_mp) = run.min_megapixels {
            run_filters.min_megapixels = min_mp;
        }
        run_filters = run_filters.validate().map_err(|msg| anyhow::anyhow!(msg))?;
        let providers = self.providers()?;
        let deadline = Instant::now() + Duration::from_secs(12);
        let mut plans = vec![];
        let mut pools = vec![];
        let selected: BTreeSet<_> = run.pool_ids.iter().collect();
        for row in state
            .pools
            .into_iter()
            .filter(|r| selected.contains(&r.pool.entry.entry_id))
        {
            let mut entry = row.pool.entry;
            run_filters.apply_to_config(&mut entry.config);
            let mut preview = PoolPreview {
                pool_id: entry.entry_id.clone(),
                resolved_urls: vec![],
                disabled_reason: None,
            };
            let plan = (|| -> Result<_> {
                let provider = providers
                    .get(&entry.plugin_id)
                    .context("Crawler unavailable")?
                    .clone();
                let result: CrawlerValidateResult = self.rpc(
                    &entry.plugin_id,
                    &provider,
                    CRAWLER_VALIDATE,
                    &CrawlerValidateParams {
                        config: entry.config.clone(),
                    },
                    deadline,
                )?;
                self.metadata.remember(
                    &entry.plugin_id,
                    provider.generation,
                    &entry.config,
                    &result,
                );
                ensure!(
                    result.valid,
                    "{}",
                    result.error.unwrap_or_else(|| "Invalid pool".into())
                );
                ensure!(
                    !result.uses_query || !run.query.is_empty(),
                    "Enter search terms in Search for"
                );
                entry.config = result.normalized;
                let reply: CrawlerEnumerateResult = self.rpc(
                    &entry.plugin_id,
                    &provider,
                    CRAWLER_ENUMERATE,
                    &CrawlerEnumerateParams {
                        pool: entry.clone(),
                        query: run.query.clone(),
                        cursor: None,
                        limit: 500,
                        budget: Default::default(),
                        preview_only: true,
                    },
                    deadline,
                )?;
                ensure!(
                    reply.usage == CrawlUsage::default()
                        && reply.candidates.is_empty()
                        && !reply.resolved_urls.is_empty(),
                    "No URLs to preview"
                );
                preview.resolved_urls = reply.resolved_urls;
                let label = if row.from_catalog {
                    format!("{} (from catalog)", provider.label)
                } else {
                    row.label
                };
                Ok((label, entry, provider))
            })();
            match plan {
                Ok(p) => plans.push(p),
                Err(e) => preview.disabled_reason = Some(e.to_string()),
            }
            pools.push(preview);
        }
        ensure!(
            !pools.is_empty() && pools.len() == selected.len(),
            "Select available pools"
        );
        let preview_id = crate::generate_token()?;
        self.runs.lock().unwrap().remember(
            preview_id.clone(),
            jobs::Plan {
                run,
                filters: run_filters,
                revision: state.revision,
                pools: plans,
            },
        );
        Ok(DiscoveryPreview { preview_id, pools })
    }
}
#[test]
fn discovery_derived_rows_are_never_saved() {
    let source = SourceEntry {
        entry_id: "original".into(),
        plugin_id: "unknown".into(),
        config: ControlValues::new(),
    };
    let provider = Provider {
        label: "fixture".into(),
        data: PathBuf::new(),
        generation: (1, 0),
        crawler: true,
        semantic: false,
    };
    let saved = Saved {
        revision: 7,
        pools: vec![CrawlPool {
            enabled: true,
            entry: source.clone(),
        }],
        filters: None,
    };
    let bytes = serde_json::to_vec(&saved).unwrap();
    let metadata = metadata::Metadata::default();
    let online = Providers::from([("unknown".into(), provider)]);
    let known = |crawlers: &[&str], providers: &Providers| {
        let crawlers = crawlers.iter().map(|id| (*id).to_owned()).collect();
        derived(vec![source.clone()], &crawlers, providers, &metadata)
    };
    let derived = |providers: &Providers| known(&[], providers);
    assert!(derived(&Providers::new()).is_empty());
    let entry = derived(&online).remove(0);
    // A known crawler that has not run yet still gets its bare row.
    assert_eq!(
        known(&["unknown"], &Providers::new()),
        std::slice::from_ref(&entry)
    );
    let bare = row(
        CrawlPool {
            entry: entry.clone(),
            enabled: false,
        },
        true,
        &Providers::new(),
        &metadata,
    );
    assert_eq!(bare.label, "From this catalog");
    assert!(!bare.provider_available && !bare.uses_query);
    assert!(bare.summary.is_empty() && bare.display_identity.is_empty());
    assert!(entry.entry_id.starts_with("catalog:"));
    metadata.remember(
        "unknown",
        (1, 0),
        &source.config,
        &CrawlerValidateResult {
            valid: true,
            normalized: source.config.clone(),
            summary: "pages 1–5".into(),
            display_identity: "https://gallery.example/night".into(),
            uses_query: true,
            error: None,
        },
    );
    // The provider can go offline without the row losing its description.
    for (providers, available) in [(&online, true), (&Providers::new(), false)] {
        assert_eq!(derived(providers), std::slice::from_ref(&entry));
        for from_catalog in [false, true] {
            let pool = CrawlPool {
                entry: entry.clone(),
                enabled: false,
            };
            let row = row(pool, from_catalog, providers, &metadata);
            assert_eq!(row.label, "gallery.example · night");
            assert_eq!(row.summary, "pages 1–5");
            assert_eq!(row.display_identity, "https://gallery.example/night");
            assert!(row.uses_query && row.from_catalog == from_catalog);
            assert_eq!(row.provider_available, available);
        }
    }
    assert_eq!(
        serde_json::from_slice::<Saved>(&bytes).unwrap().pools.len(),
        1
    );
}
