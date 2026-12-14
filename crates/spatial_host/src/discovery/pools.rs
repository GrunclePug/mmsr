use super::*;
#[derive(Default, Serialize, Deserialize)]
struct Saved {
    revision: u64,
    pools: Vec<CrawlPool>,
}
impl Saved {
    fn rows(self, sources: Vec<SourceEntry>, providers: &Providers) -> Vec<PoolRow> {
        let mut rows: Vec<_> = self
            .pools
            .into_iter()
            .map(|pool| {
                let label = providers
                    .get(&pool.entry.plugin_id)
                    .map(|p| p.label.clone())
                    .unwrap_or_else(|| format!("{} (unavailable)", pool.entry.plugin_id));
                PoolRow {
                    pool,
                    label,
                    from_catalog: false,
                }
            })
            .collect();
        for (i, mut entry) in sources
            .into_iter()
            .enumerate()
            .filter(|(_, e)| providers.contains_key(&e.plugin_id))
        {
            entry.entry_id = format!(
                "catalog:{i}:{}",
                digest(&serde_json::to_vec(&entry).unwrap())
            );
            rows.push(PoolRow {
                pool: CrawlPool {
                    entry,
                    enabled: false,
                },
                label: "From this catalog".into(),
                from_catalog: true,
            });
        }
        rows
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
        Ok(DiscoveryState {
            revision: saved.revision,
            pools: saved.rows(ctx.sources, &providers),
            destinations,
            jobs: self.runs.lock().unwrap().jobs(id),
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
            let mut ids = BTreeSet::new();
            let mut pools = req.pools;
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
            let bytes = serde_json::to_vec(&Saved {
                revision: saved.revision + 1,
                pools,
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
                    None,
                )?;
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
                    None,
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
                } else if !result.summary.is_empty() {
                    result.summary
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
    };
    let bytes = serde_json::to_vec(&saved).unwrap();
    let rows = saved.rows(
        vec![source],
        &Providers::from([("unknown".into(), provider)]),
    );
    assert_eq!(rows.len(), 2);
    assert!(rows[1].from_catalog && !rows[1].pool.enabled);
    assert!(rows[1].pool.entry.entry_id.starts_with("catalog:"));
    assert_eq!(
        serde_json::from_slice::<Saved>(&bytes).unwrap().pools.len(),
        1
    );
}
