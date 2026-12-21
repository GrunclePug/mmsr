use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use anyhow::Result;
use sha2::{Digest, Sha256};
use spatial_api::{
    ActionDescriptor, ActionEntryKind, ActionJobState, ActionJobStatus, ActionTargetScope,
    CapPredicate, ControlValue, EffectKind, SourceEntry,
};
use spatial_plugin_protocol::ItemKey;

use crate::schema::{default_entry_config, require_http_url, PLUGIN_ID};

pub const CAP_ORIGIN: &str = "origin:url-catalog";
pub const CAP_HAS_SOURCE_URL: &str = "web:has_source_url";
pub const CAP_HAS_LINKED_PAGE: &str = "web:has_linked_page";
pub const CAP_STREAMABLE: &str = "web:streamable";
pub const CAP_DOWNLOADED: &str = "web:downloaded";

pub const ACTION_DOWNLOAD: &str = "download";
pub const ACTION_COPY_SOURCE_URL: &str = "copy_source_url";
pub const ACTION_OPEN_SOURCE_URL: &str = "open_source_url";
pub const ACTION_OPEN_LINKED_PAGE: &str = "open_linked_page";

pub const LABEL_DOWNLOAD: &str = "Download";
pub const LABEL_SAVING: &str = "Saving\u{2026}";
pub const LABEL_SHOW_IN_FILE_BROWSER: &str = "Show in file browser";
pub const LABEL_TRY_AGAIN: &str = "Try again";

/// Static action descriptors matching `spatial-plugin.toml`.
pub fn action_descriptors(plugin_id: &str) -> Vec<ActionDescriptor> {
    let plugin_id = if plugin_id.is_empty() {
        PLUGIN_ID.to_owned()
    } else {
        plugin_id.to_owned()
    };
    vec![
        download_descriptor(&plugin_id, LABEL_DOWNLOAD, None, false),
        ActionDescriptor {
            id: ACTION_COPY_SOURCE_URL.to_owned(),
            plugin_id: plugin_id.clone(),
            label: "Copy source address".to_owned(),
            section: "Web".to_owned(),
            kind: ActionEntryKind::Action,
            scope: ActionTargetScope::SingleBillboard,
            when: CapPredicate::Has {
                cap: CAP_HAS_SOURCE_URL.to_owned(),
            },
            effects: vec![EffectKind::CopyText, EffectKind::Toast],
            dynamic_state: false,
            value: None,
            disabled: false,
            hidden: false,
            state_authoritative: false,
            job_state: None,
        },
        ActionDescriptor {
            id: ACTION_OPEN_SOURCE_URL.to_owned(),
            plugin_id: plugin_id.clone(),
            label: "Open source page".to_owned(),
            section: "Web".to_owned(),
            kind: ActionEntryKind::Action,
            scope: ActionTargetScope::SingleBillboard,
            when: CapPredicate::Has {
                cap: CAP_HAS_SOURCE_URL.to_owned(),
            },
            effects: vec![EffectKind::OpenUrl],
            dynamic_state: false,
            value: None,
            disabled: false,
            hidden: false,
            state_authoritative: false,
            job_state: None,
        },
        ActionDescriptor {
            id: ACTION_OPEN_LINKED_PAGE.to_owned(),
            plugin_id,
            label: "Open linked page".to_owned(),
            section: "Web".to_owned(),
            kind: ActionEntryKind::Action,
            scope: ActionTargetScope::SingleBillboard,
            when: CapPredicate::Has {
                cap: CAP_HAS_LINKED_PAGE.to_owned(),
            },
            effects: vec![EffectKind::OpenSources, EffectKind::Toast],
            dynamic_state: false,
            value: None,
            disabled: false,
            hidden: false,
            state_authoritative: false,
            job_state: None,
        },
    ]
}

pub fn download_descriptor(
    plugin_id: &str,
    label: &str,
    value: Option<String>,
    disabled: bool,
) -> ActionDescriptor {
    ActionDescriptor {
        id: ACTION_DOWNLOAD.to_owned(),
        plugin_id: if plugin_id.is_empty() {
            PLUGIN_ID.to_owned()
        } else {
            plugin_id.to_owned()
        },
        label: label.to_owned(),
        section: "Web".to_owned(),
        kind: ActionEntryKind::Action,
        scope: ActionTargetScope::SingleBillboard,
        when: CapPredicate::All {
            predicates: vec![
                CapPredicate::Has {
                    cap: CAP_ORIGIN.to_owned(),
                },
                CapPredicate::Any {
                    predicates: vec![
                        CapPredicate::Has {
                            cap: CAP_STREAMABLE.to_owned(),
                        },
                        CapPredicate::Has {
                            cap: CAP_DOWNLOADED.to_owned(),
                        },
                    ],
                },
            ],
        },
        effects: vec![
            EffectKind::SetActionState,
            EffectKind::RevealPath,
            EffectKind::Toast,
        ],
        dynamic_state: true,
        value,
        disabled,
        hidden: false,
        state_authoritative: false,
        job_state: None,
    }
}

/// Computes the replacement `SourceEntry` list for `open_linked_page` with exact
/// parity to the viewer's linked-page navigation rules:
///
/// 1. Keep all existing local roots (`core.local_fs`) and other non-URL-catalog
///    entries intact.
/// 2. Inherit the last URL catalog entry's options for the new target entry
///    (overriding `url` and clearing `as_folder`).
/// 3. Fold all earlier URL catalog entries by setting `as_folder = true`.
/// 4. Deduplicate the target URL entry so repeated navigation moves it to the
///    end without accumulating duplicates.
pub fn compute_linked_page_entries(
    current_entries: &[SourceEntry],
    target_url: &str,
    plugin_id: &str,
) -> Result<Vec<SourceEntry>> {
    let target_url = require_http_url(target_url)?;
    let url_plugin_id = if plugin_id.is_empty() {
        PLUGIN_ID
    } else {
        plugin_id
    };
    let is_url_entry = |entry: &SourceEntry| {
        (entry.plugin_id == url_plugin_id || entry.plugin_id == PLUGIN_ID)
            && !spatial_api::UrlCatalog::is_animal_demo(&entry.config)
    };

    // Rule 2: inherit options from the last URL catalog entry BEFORE deduplication.
    let inherited_config = current_entries
        .iter()
        .rev()
        .find(|entry| is_url_entry(entry))
        .map(|entry| entry.config.clone())
        .unwrap_or_else(|| default_entry_config(&target_url));

    let effective_plugin_id = current_entries
        .iter()
        .rev()
        .find(|entry| is_url_entry(entry))
        .map(|entry| entry.plugin_id.clone())
        .unwrap_or_else(|| url_plugin_id.to_owned());

    let mut existing_target_entry_id: Option<String> = None;
    let mut entries = Vec::with_capacity(current_entries.len() + 1);

    for entry in current_entries {
        if !is_url_entry(entry) {
            // Rule 1: keep all local roots and other plugin entries untouched.
            entries.push(entry.clone());
            continue;
        }
        let entry_url = entry
            .config
            .get("url")
            .map(ControlValue::as_text)
            .unwrap_or_default();
        if entry_url.trim() == target_url {
            // Rule 4: deduplicate target URL so it moves to the end.
            if !entry.entry_id.is_empty() {
                existing_target_entry_id = Some(entry.entry_id.clone());
            }
            continue;
        }
        // Rule 3: fold earlier URL catalog entries into one folder.
        let mut folded = entry.clone();
        folded
            .config
            .insert("as_folder".to_owned(), ControlValue::Bool(true));
        entries.push(folded);
    }

    let mut target_config = inherited_config;
    target_config.insert("url".to_owned(), ControlValue::Text(target_url.clone()));
    target_config.insert("as_folder".to_owned(), ControlValue::Bool(false));

    let entry_id = existing_target_entry_id.unwrap_or_else(|| {
        let digest = Sha256::digest(target_url.as_bytes());
        format!("url-{}", hex::encode(&digest[..8]))
    });

    entries.push(SourceEntry {
        plugin_id: effective_plugin_id,
        entry_id,
        config: target_config,
    });

    Ok(entries)
}

#[derive(Debug, Clone)]
struct DownloadRecord {
    job_id: Option<String>,
    state: ActionJobState,
}

#[derive(Debug, Clone)]
struct ActiveJob {
    item_key: ItemKey,
    cancel: Arc<AtomicBool>,
}

/// Outcome of attempting to start a download action for an item.
pub enum BeginDownload {
    AlreadyCompleted {
        path: String,
        state: ActionJobState,
    },
    AlreadyRunning {
        job_id: String,
        state: ActionJobState,
    },
    Started {
        cancel: Arc<AtomicBool>,
        state: ActionJobState,
    },
}

/// Tracks per-item download jobs, cancellation flags, and verified `result_path`s.
#[derive(Default)]
pub struct DownloadTracker {
    state: Mutex<TrackerState>,
}

#[derive(Default)]
struct TrackerState {
    by_item: HashMap<ItemKey, DownloadRecord>,
    active_jobs: HashMap<String, ActiveJob>,
}

impl DownloadTracker {
    pub fn state_for(
        &self,
        item_key: &ItemKey,
        existing_saved: Option<PathBuf>,
    ) -> Option<ActionJobState> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(record) = guard.by_item.get(item_key) {
            if record.state.status == ActionJobStatus::Completed {
                let exists = record
                    .state
                    .result_path
                    .as_deref()
                    .is_some_and(|path| Path::new(path).is_file());
                if exists {
                    return Some(record.state.clone());
                }
                guard.by_item.remove(item_key);
            } else {
                return Some(record.state.clone());
            }
        }
        if let Some(saved) = existing_saved.filter(|path| path.is_file()) {
            let canonical = saved.canonicalize().unwrap_or(saved);
            let path = canonical.to_string_lossy().into_owned();
            let state = completed_state(path);
            guard.by_item.insert(
                item_key.clone(),
                DownloadRecord {
                    job_id: None,
                    state: state.clone(),
                },
            );
            return Some(state);
        }
        None
    }

    pub fn descriptor_for(
        &self,
        plugin_id: &str,
        item_key: &ItemKey,
        existing_saved: Option<PathBuf>,
    ) -> ActionDescriptor {
        let job_state = self.state_for(item_key, existing_saved);
        let mut descriptor = match &job_state {
            Some(state) => match state.status {
                ActionJobStatus::Completed => download_descriptor(
                    plugin_id,
                    state.label.as_deref().unwrap_or(LABEL_SHOW_IN_FILE_BROWSER),
                    state
                        .result_path
                        .clone()
                        .or_else(|| Some(LABEL_SHOW_IN_FILE_BROWSER.to_owned())),
                    false,
                ),
                ActionJobStatus::Running => {
                    let progress_text = state
                        .progress
                        .filter(|p| *p > 0.0 && *p < 1.0)
                        .map(|p| format!("{LABEL_SAVING} {:.0}%", p * 100.0))
                        .unwrap_or_else(|| LABEL_SAVING.to_owned());
                    download_descriptor(
                        plugin_id,
                        state.label.as_deref().unwrap_or(LABEL_SAVING),
                        Some(progress_text),
                        true,
                    )
                }
                ActionJobStatus::Failed => download_descriptor(
                    plugin_id,
                    state.label.as_deref().unwrap_or(LABEL_TRY_AGAIN),
                    state
                        .detail
                        .clone()
                        .or_else(|| Some(LABEL_TRY_AGAIN.to_owned())),
                    false,
                ),
                ActionJobStatus::Cancelled => download_descriptor(
                    plugin_id,
                    LABEL_DOWNLOAD,
                    Some("Cancelled".to_owned()),
                    false,
                ),
                ActionJobStatus::Unknown => {
                    download_descriptor(plugin_id, LABEL_DOWNLOAD, None, false)
                }
            },
            None => download_descriptor(plugin_id, LABEL_DOWNLOAD, None, false),
        };
        descriptor.state_authoritative = true;
        descriptor.job_state = job_state;
        descriptor
    }

    pub fn begin(
        &self,
        item_key: ItemKey,
        job_id: String,
        existing_saved: Option<PathBuf>,
    ) -> BeginDownload {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(record) = guard.by_item.get(&item_key) {
            match record.state.status {
                ActionJobStatus::Completed => {
                    if let Some(path) = record
                        .state
                        .result_path
                        .as_deref()
                        .filter(|path| Path::new(path).is_file())
                    {
                        return BeginDownload::AlreadyCompleted {
                            path: path.to_owned(),
                            state: record.state.clone(),
                        };
                    }
                }
                ActionJobStatus::Running => {
                    return BeginDownload::AlreadyRunning {
                        job_id: record.job_id.clone().unwrap_or(job_id),
                        state: record.state.clone(),
                    };
                }
                ActionJobStatus::Failed | ActionJobStatus::Cancelled | ActionJobStatus::Unknown => {
                }
            }
        } else if let Some(saved) = existing_saved.filter(|path| path.is_file()) {
            let canonical = saved.canonicalize().unwrap_or(saved);
            let path = canonical.to_string_lossy().into_owned();
            let state = completed_state(path.clone());
            guard.by_item.insert(
                item_key,
                DownloadRecord {
                    job_id: None,
                    state: state.clone(),
                },
            );
            return BeginDownload::AlreadyCompleted { path, state };
        }

        let cancel = Arc::new(AtomicBool::new(false));
        let state = running_state(None);
        guard.by_item.insert(
            item_key.clone(),
            DownloadRecord {
                job_id: Some(job_id.clone()),
                state: state.clone(),
            },
        );
        guard.active_jobs.insert(
            job_id,
            ActiveJob {
                item_key,
                cancel: Arc::clone(&cancel),
            },
        );
        BeginDownload::Started { cancel, state }
    }

    pub fn progress(
        &self,
        item_key: &ItemKey,
        job_id: &str,
        progress: f32,
    ) -> Option<ActionJobState> {
        if !(0.0..1.0).contains(&progress) {
            return None;
        }
        let mut guard = self.state.lock().unwrap_or_else(|error| error.into_inner());
        let record = guard.by_item.get_mut(item_key)?;
        if record.job_id.as_deref() != Some(job_id)
            || record.state.status != ActionJobStatus::Running
            || record
                .state
                .progress
                .is_some_and(|previous| progress < previous + 0.01)
        {
            return None;
        }
        record.state.progress = Some(progress);
        Some(record.state.clone())
    }

    pub fn finish(
        &self,
        item_key: &ItemKey,
        job_id: &str,
        outcome: std::result::Result<PathBuf, String>,
        cancelled: bool,
    ) -> Option<ActionJobState> {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.active_jobs.remove(job_id);
        let matches_current = guard.by_item.get(item_key).is_some_and(|record| {
            record.job_id.as_deref() == Some(job_id)
                && record.state.status == ActionJobStatus::Running
        });
        if !matches_current {
            return None;
        }
        let next_state = if cancelled {
            cancelled_state()
        } else {
            match outcome {
                Ok(saved) => {
                    let canonical = saved.canonicalize().unwrap_or(saved);
                    completed_state(canonical.to_string_lossy().into_owned())
                }
                Err(error) => failed_state(error),
            }
        };
        guard.by_item.insert(
            item_key.clone(),
            DownloadRecord {
                job_id: Some(job_id.to_owned()),
                state: next_state.clone(),
            },
        );
        Some(next_state)
    }

    pub fn record_completed(&self, item_key: ItemKey, saved_path: PathBuf) {
        let canonical = saved_path.canonicalize().unwrap_or(saved_path);
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard.by_item.insert(
            item_key,
            DownloadRecord {
                job_id: None,
                state: completed_state(canonical.to_string_lossy().into_owned()),
            },
        );
    }

    pub(crate) fn forget_scope(&self, prefix: &str) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        guard
            .by_item
            .retain(|key, _| !key.as_str().starts_with(prefix));
    }

    pub fn cancel(&self, job_id: &str) -> bool {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let Some(active) = guard.active_jobs.remove(job_id) else {
            return false;
        };
        active.cancel.store(true, Ordering::Release);
        if let Some(record) = guard.by_item.get_mut(&active.item_key) {
            if record.job_id.as_deref() == Some(job_id)
                && record.state.status == ActionJobStatus::Running
            {
                record.state = cancelled_state();
            }
        }
        true
    }

    pub fn cancel_all(&self) {
        let mut guard = self
            .state
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        let jobs: Vec<(String, ActiveJob)> = guard.active_jobs.drain().collect();
        for (job_id, active) in jobs {
            active.cancel.store(true, Ordering::Release);
            if let Some(record) = guard.by_item.get_mut(&active.item_key) {
                if record.job_id.as_deref() == Some(job_id.as_str())
                    && record.state.status == ActionJobStatus::Running
                {
                    record.state = cancelled_state();
                }
            }
        }
    }
}

pub fn running_state(progress: Option<f32>) -> ActionJobState {
    ActionJobState {
        status: ActionJobStatus::Running,
        label: Some(LABEL_SAVING.to_owned()),
        detail: None,
        result_path: None,
        progress,
    }
}

pub fn completed_state(path: String) -> ActionJobState {
    ActionJobState {
        status: ActionJobStatus::Completed,
        label: Some(LABEL_SHOW_IN_FILE_BROWSER.to_owned()),
        detail: None,
        result_path: Some(path),
        progress: Some(1.0),
    }
}

pub fn failed_state(detail: String) -> ActionJobState {
    ActionJobState {
        status: ActionJobStatus::Failed,
        label: Some(LABEL_TRY_AGAIN.to_owned()),
        detail: Some(detail),
        result_path: None,
        progress: None,
    }
}

pub fn cancelled_state() -> ActionJobState {
    ActionJobState {
        status: ActionJobStatus::Cancelled,
        label: Some(LABEL_DOWNLOAD.to_owned()),
        detail: Some("Download cancelled".to_owned()),
        result_path: None,
        progress: None,
    }
}
