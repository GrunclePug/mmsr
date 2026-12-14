//! Async modal actions. Closing the panel drops no host task.
use crate::{session_stream::SessionStreamTask, ExplorerScene};
use bevy::prelude::*;
use crossbeam_channel::{bounded, Receiver};
use spatial_api::*;
use spatial_viewer_ui::{
    discovery_panel::{Action, Panel},
    FormPurpose, PauseMenuState, SourcesForm,
};
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

#[derive(Default, Resource)]
pub(crate) struct Client {
    session: String,
    offer_revision: u64,
    next: Option<Instant>,
    pending: Option<Receiver<Result<Reply, String>>>,
}
struct Reply {
    offer_revision: u64,
    state: DiscoveryState,
    item: Option<ReviewItem>,
    target: Option<TargetRunRef>,
    preview: Option<(DiscoveryRun, DiscoveryPreview)>,
    status: Option<String>,
    skipped: Vec<String>,
}
fn request_id() -> String {
    static COUNTER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    format!(
        "{}-{}",
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap_or_default()
            .as_nanos(),
        COUNTER.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
    )
}
fn sync_offer(panel: &mut Panel, form: &mut SourcesForm, offer: &DiscoveryOffer) -> bool {
    let prev_crawlers = panel.offer.crawlers.clone();
    let changed = !prev_crawlers
        .iter()
        .map(|c| (&c.plugin_id, c.generation))
        .eq(offer.crawlers.iter().map(|c| (&c.plugin_id, c.generation)));
    if panel.offer != *offer {
        panel.offer = offer.clone();
    }
    if changed {
        panel.preview = None;
        panel.resync_saved_selection = true;
        if let Some(state) = &panel.state {
            panel.selected.retain(|id| {
                state.pools.iter().any(|row| {
                    row.pool.entry.entry_id == *id
                        && offer
                            .crawlers
                            .iter()
                            .any(|c| c.plugin_id == row.pool.entry.plugin_id)
                })
            });
            for row in state
                .pools
                .iter()
                .filter(|r| !r.from_catalog && r.pool.enabled)
            {
                let now_gen = offer
                    .crawlers
                    .iter()
                    .find(|c| c.plugin_id == row.pool.entry.plugin_id)
                    .map(|c| c.generation);
                let prev_gen = prev_crawlers
                    .iter()
                    .find(|c| c.plugin_id == row.pool.entry.plugin_id)
                    .map(|c| c.generation);
                if now_gen.is_some() && now_gen != prev_gen {
                    panel.selected.insert(row.pool.entry.entry_id.clone());
                }
            }
        }
        if form.purpose() == FormPurpose::Discovery {
            form.reset_schema();
        }
    }
    changed
}
fn apply(panel: &mut Panel, offer_revision: u64, result: Result<Reply, String>) {
    let reply = match result {
        Ok(reply) => reply,
        Err(error) => {
            panel.status = error;
            return;
        }
    };
    panel.refresh(reply.state);
    if let Some((run, preview)) = reply.preview {
        if reply.offer_revision == offer_revision
            && run.target == panel.target_ref()
            && run.query == panel.query
            && run.pool_ids.iter().eq(panel.selected.iter())
        {
            panel.preview = Some(preview)
        }
    }
    if let Some(status) = reply.status {
        panel.status = status
    }
    if reply.target == panel.target_ref() {
        panel.item = reply.item;
    }
    panel.skipped = reply.skipped;
}

fn save_request(
    panel: &Panel,
    action: Option<Action>,
    additions: Vec<SourceEntry>,
    session: &str,
) -> Option<SavePools> {
    let state = panel.state.as_ref()?;
    let remove_id = match action {
        Some(Action::Remove(i)) => Some(
            panel
                .pool(i)
                .filter(|r| !r.from_catalog)?
                .pool
                .entry
                .entry_id
                .clone(),
        ),
        Some(Action::Pool(_)) => None,
        _ if !additions.is_empty() => None,
        _ => return None,
    };
    let pools = state
        .pools
        .iter()
        .filter(|r| !r.from_catalog && Some(&r.pool.entry.entry_id) != remove_id.as_ref())
        .map(|row| CrawlPool {
            entry: row.pool.entry.clone(),
            enabled: panel.selected.contains(&row.pool.entry.entry_id),
        })
        .chain(additions.into_iter().map(|entry| CrawlPool {
            entry,
            enabled: true,
        }))
        .collect();
    Some(SavePools {
        session_id: session.into(),
        revision: state.revision,
        pools,
        remove_id,
    })
}

// Always start at the top of the current ranking. Skip history is local to the session,
// and a new arrival can sort on either side of the previous image.
fn next_review(
    skipped: &mut Vec<String>,
    mut page: impl FnMut(Option<&str>) -> Result<ReviewPage, String>,
) -> Result<Option<ReviewItem>, String> {
    let mut cursor = None;
    let mut cursors = std::collections::BTreeSet::new();
    let mut present = std::collections::BTreeSet::new();
    loop {
        let batch = page(cursor.as_deref())?;
        for item in batch.items {
            if !skipped.contains(&item.digest) {
                return Ok(Some(item));
            }
            present.insert(item.digest);
        }
        let Some(next) = batch.next_cursor else {
            skipped.retain(|id| present.contains(id));
            return Ok(None);
        };
        if !cursors.insert(next.clone()) {
            return Err("Invalid review cursor".into());
        }
        cursor = Some(next);
    }
}

pub(crate) fn drive(
    mut task: ResMut<Client>,
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    mut form: ResMut<SourcesForm>,
    scene: Res<ExplorerScene>,
    session: Option<Res<SessionStreamTask>>,
) {
    let Some(session) = session else {
        if !task.session.is_empty() {
            *task = default();
            *panel = default()
        }
        return;
    };
    if !session.connected() {
        panel.action = None;
        panel.busy = true;
        task.pending = None;
        task.next = None;
        return;
    }
    if task.pending.is_none() && panel.busy {
        panel.busy = false;
    }
    let Some(id) = session.session_id() else {
        return;
    };
    if task.session != id {
        *task = Client {
            session: id.to_owned(),
            ..default()
        };
        panel.reset_for_session();
    }
    let (offer_rev, offer, pending) = &session.discovery;
    // A new stream epoch resets session.discovery to rev 0 until the host pushes
    // the initial DiscoveryOffer. Don't treat that transient placeholder as
    // "no crawlers" during a reconnect on a discovery-capable host.
    let awaiting_reconnect_offer =
        *offer_rev == 0 && !panel.offer.crawlers.is_empty() && session.supports_discovery();
    if !awaiting_reconnect_offer && sync_offer(&mut panel, &mut form, offer) {
        task.offer_revision += 1;
        task.next = None;
    }
    if panel.pending != *pending {
        panel.pending = *pending;
        task.next = None;
    }
    // A poll must never change the review item or destination underneath a press.
    if panel.action.is_some() && !panel.busy {
        task.pending = None;
    }
    if let Some(rx) = &task.pending {
        match rx.try_recv() {
            Ok(result) => apply(&mut panel, task.offer_revision, result),
            Err(crossbeam_channel::TryRecvError::Empty) => return,
            Err(_) => panel.status = "Discovery request interrupted".into(),
        }
        task.pending = None;
        panel.busy = false;
        task.next = Some(Instant::now() + Duration::from_secs(1));
    }
    if !pause.discovering() {
        task.next = None;
        return;
    }
    let action = if panel.action.is_some() {
        panel.action.take()
    } else {
        None
    };
    let additions = if panel.state.is_some() {
        form.take_for(FormPurpose::Discovery)
    } else {
        vec![]
    };
    if action.is_none() && additions.is_empty() && task.next.is_some_and(|t| t > Instant::now()) {
        return;
    }
    let session_id = id.to_string();
    let client = scene.client.clone();
    let save = save_request(&panel, action, additions, &session_id);
    let run = DiscoveryRun {
        session_id: session_id.clone(),
        pool_ids: panel.selected.iter().cloned().collect(),
        query: panel.query.clone(),
        target: panel.target_ref(),
    };
    let target = run.target.clone();
    if matches!(action, Some(Action::Preview | Action::Start))
        && panel.target.is_some()
        && target.is_none()
    {
        panel.preview = None;
        return;
    }
    let preview_id = panel.preview.as_ref().map(|p| p.preview_id.clone());
    let task_id = panel.running().map(|j| j.task_id.clone());
    let destination = panel.destination().cloned();
    let digest = panel.item.as_ref().map(|i| i.digest.clone());
    let mut skipped = panel.skipped.clone();
    match action {
        Some(Action::Skip) => {
            if let Some(id) = &digest {
                skipped.push(id.clone())
            }
        }
        Some(Action::Undo) => {
            skipped.pop();
        }
        _ => {}
    }
    panel.busy = action.is_some() || save.is_some();
    let (tx, rx) = bounded(1);
    task.pending = Some(rx);
    let offer_revision = task.offer_revision;
    std::thread::spawn(move || {
        let result = (|| -> Result<Reply, String> {
            let mut preview = None;
            let mut status = None;
            if let Some(save) = save {
                client.discovery_pools(&save)?;
                status = Some("Pools saved.".into());
            }
            let request_id = request_id();
            match action {
                Some(Action::Preview) => {
                    let expanded = client.discovery_preview(&run)?;
                    preview = Some((run, expanded));
                    status = Some(String::new())
                }
                Some(Action::Start) => {
                    client.discovery_jobs(&StartDiscovery {
                        session_id: session_id.clone(),
                        preview_id: preview_id.ok_or("Preview first")?,
                        request_id,
                    })?;
                    status = Some("Discovery started.".into())
                }
                Some(Action::Cancel) => client.control_task(&TaskControlRequest {
                    session_id: session_id.clone(),
                    task_id: task_id.ok_or("No active job")?,
                    action: TaskControlAction::Cancel,
                })?,
                Some(Action::Approve) => {
                    client.discovery_approve(&ApproveRequest {
                        session_id: session_id.clone(),
                        digest: digest.ok_or("Select an image")?,
                        destination_id: destination.ok_or("Choose a folder")?,
                        request_id,
                    })?;
                    status = Some("Added, visible when you close.".into())
                }
                Some(Action::Reject) => {
                    client.discovery_reject(&RejectRequest {
                        session_id: session_id.clone(),
                        digest: digest.ok_or("Select an image")?,
                        request_id,
                    })?;
                    status = Some("Rejected.".into())
                }
                _ => {}
            }
            let state = client.discovery_state(&session_id)?;
            let item = next_review(&mut skipped, |cursor| {
                client.discovery_review_for(&session_id, cursor, 100, target.as_ref())
            })?;
            Ok(Reply {
                offer_revision,
                state,
                item,
                target,
                preview,
                status,
                skipped,
            })
        })();
        let _ = tx.send(result);
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    fn item(id: &str) -> ReviewItem {
        ReviewItem {
            digest: id.into(),
            source_url: String::new(),
            plugin_id: "p".into(),
            width: 10,
            height: 10,
            bytes: 100,
            format: "png".into(),
            score: None,
            dhash: None,
            perceptual_duplicate: false,
        }
    }
    fn reply(destinations: &[&str]) -> Reply {
        Reply {
            offer_revision: 1,
            state: DiscoveryState {
                revision: 1,
                pools: vec![],
                jobs: vec![],
                destinations: destinations.iter().map(|s| s.to_string()).collect(),
            },
            item: Some(item("image")),
            target: None,
            preview: None,
            status: None,
            skipped: vec![],
        }
    }
    #[test]
    fn discovery_failed_poll_and_removed_destination_never_redirect_approval() {
        let mut panel = Panel::default();
        let folders = ["/first", "/second"];
        apply(&mut panel, 1, Ok(reply(&folders)));
        panel.destination = Some("/second".into());
        panel.shown = Some("image".into());
        apply(&mut panel, 1, Err("offline".into()));
        assert_eq!(panel.status, "offline");
        assert_eq!(panel.destination().map(String::as_str), Some("/second"));
        apply(&mut panel, 1, Ok(reply(&folders)));
        assert_eq!(panel.destination().map(String::as_str), Some("/second"));
        assert!(panel.enabled(Action::Approve));
        for _ in 0..2 {
            apply(&mut panel, 1, Ok(reply(&folders[..1])));
        }
        assert_eq!(panel.destination, None);
        assert!(!panel.enabled(Action::Approve));
        assert!(panel.enabled(Action::Destination));
    }
    #[test]
    fn discovery_ranked_pages_allow_decreasing_digests_and_reject_loops() {
        let mut skipped = vec!["z".to_owned(), "a".to_owned()];
        let result = next_review(&mut skipped, |cursor| {
            let (id, next) = match cursor {
                None => ("z", Some("z")),
                Some("z") => ("a", Some("a")),
                _ => ("b", None),
            };
            Ok(ReviewPage {
                items: vec![item(id)],
                next_cursor: next.map(str::to_owned),
            })
        })
        .unwrap();
        assert_eq!(result.unwrap().digest, "b");
        assert!(next_review(&mut skipped, |_| Ok(ReviewPage {
            items: vec![],
            next_cursor: Some("z".into())
        }))
        .is_err());
    }
    #[test]
    fn discovery_skips_do_not_hide_new_earlier_items() {
        let mut skipped = vec!["z".into()];
        let page = |ids: &[&str]| {
            Ok(ReviewPage {
                items: ids.iter().map(|s| item(s)).collect(),
                next_cursor: None,
            })
        };
        assert!(next_review(&mut skipped, |_| page(&["z"]))
            .unwrap()
            .is_none());
        assert_eq!(
            next_review(&mut skipped, |_| page(&["a", "z"]))
                .unwrap()
                .unwrap()
                .digest,
            "a"
        );
        skipped.pop();
        assert_eq!(
            next_review(&mut skipped, |_| page(&["z"]))
                .unwrap()
                .unwrap()
                .digest,
            "z"
        );
    }
    #[test]
    fn discovery_offer_preserves_draft_until_provider_generation_changes() {
        let mut form = SourcesForm::default();
        form.switch(FormPurpose::Discovery);
        let mut panel = Panel::default();
        let mut offer = DiscoveryOffer {
            crawlers: vec![CrawlerOffer {
                plugin_id: "p".into(),
                generation: (1, 0),
                label: "P".into(),
            }],
            semantic_target: false,
        };
        assert!(sync_offer(&mut panel, &mut form, &offer));
        let generation = form.generation();
        panel.preview = Some(DiscoveryPreview {
            preview_id: "preview".into(),
            pools: vec![],
        });
        panel.pending = 2;
        offer.semantic_target = true;
        assert!(!sync_offer(&mut panel, &mut form, &offer));
        assert_eq!(generation, form.generation());
        assert!(panel.preview.is_some());
        offer.crawlers[0].generation.0 += 1;
        assert!(sync_offer(&mut panel, &mut form, &offer));
        assert_ne!(generation, form.generation());
        assert!(panel.preview.is_none());
    }
    #[test]
    fn discovery_remove_only_saved_pool_and_prune_deleted_derived_id() {
        let mut panel = Panel::default();
        panel.offer.crawlers.push(CrawlerOffer {
            plugin_id: "p".into(),
            generation: (1, 0),
            label: "P".into(),
        });
        let mut state = reply(&[]).state;
        for id in ["saved", "keep", "catalog:0"] {
            state.pools.push(PoolRow {
                pool: CrawlPool {
                    entry: SourceEntry {
                        entry_id: id.into(),
                        plugin_id: "p".into(),
                        config: Default::default(),
                    },
                    enabled: true,
                },
                from_catalog: id.starts_with("catalog:"),
                label: id.into(),
            });
        }
        panel.refresh(state.clone());
        panel.selected.insert("catalog:0".into());
        let save = save_request(&panel, Some(Action::Remove(0)), vec![], "s").unwrap();
        assert_eq!(save.pools.len(), 1);
        assert_eq!(save.pools[0].entry.entry_id, "keep");
        assert_eq!(save.remove_id.as_deref(), Some("saved"));
        assert!(!panel.enabled(Action::Remove(2)));
        assert!(save_request(&panel, Some(Action::Remove(2)), vec![], "s").is_none());
        state.pools.pop();
        panel.refresh(state);
        assert!(!panel.selected.contains("catalog:0"));
    }
    #[test]
    fn discovery_crawler_restart_restores_saved_pool_selection() {
        let mut form = SourcesForm::default();
        form.switch(FormPurpose::Discovery);
        let mut panel = Panel::default();
        let live = |gen_a| DiscoveryOffer {
            crawlers: vec![CrawlerOffer {
                plugin_id: "p".into(),
                generation: (gen_a, 0),
                label: "P".into(),
            }],
            semantic_target: false,
        };
        assert!(sync_offer(&mut panel, &mut form, &live(1)));
        let mut state = reply(&[]).state;
        for id in ["one", "two"] {
            state.pools.push(PoolRow {
                pool: CrawlPool {
                    entry: SourceEntry {
                        entry_id: id.into(),
                        plugin_id: "p".into(),
                        config: Default::default(),
                    },
                    enabled: true,
                },
                from_catalog: false,
                label: id.into(),
            });
        }
        panel.refresh(state.clone());
        assert!(panel.selected.contains("one") && panel.selected.contains("two"));

        // Crawler disappears, then returns at a new generation with the same pool revision.
        assert!(sync_offer(
            &mut panel,
            &mut form,
            &DiscoveryOffer::default()
        ));
        assert!(panel.selected.is_empty());
        assert!(sync_offer(&mut panel, &mut form, &live(2)));
        assert!(panel.selected.contains("one") && panel.selected.contains("two"));

        // Subsequent poll at the unchanged revision keeps both saved pools selected.
        panel.refresh(state);
        assert!(panel.selected.contains("one") && panel.selected.contains("two"));
        let save = save_request(&panel, Some(Action::Pool(0)), vec![], "s").unwrap();
        let saved: Vec<(&str, bool)> = save
            .pools
            .iter()
            .map(|p| (p.entry.entry_id.as_str(), p.enabled))
            .collect();
        assert_eq!(saved, vec![("one", true), ("two", true)]);
    }
    #[test]
    fn discovery_reopened_session_preserves_destination_and_never_falls_back_to_first() {
        let mut panel = Panel::default();
        let folders = ["/first", "/second"];
        apply(&mut panel, 1, Ok(reply(&folders)));
        panel.destination = Some("/second".into());
        panel.destination_chosen = true;
        panel.shown = Some("image".into());

        // Session expires/reopens: destination path survives across session reset.
        panel.reset_for_session();
        apply(&mut panel, 1, Ok(reply(&folders)));
        assert_eq!(panel.destination().map(String::as_str), Some("/second"));

        // If that chosen destination is absent in the reopened session, leave it unselected.
        panel.reset_for_session();
        apply(&mut panel, 1, Ok(reply(&folders[..1])));
        assert_eq!(panel.destination, None);
        assert!(!panel.enabled(Action::Approve));
    }
}

// One request in flight per editor. Slider events coalesce while the worker
// is busy, and every set carries the complete ordered direction list.
#[derive(Resource, Default)]
pub(crate) struct TargetClient {
    pending: Option<Receiver<Result<TargetReply, String>>>,
    owner: Option<(String, String)>,
    close: Option<TargetClose>,
    revision: u64,
}
enum TargetReply {
    Frame(Box<TargetSessionInfo>, Option<TargetAxes>),
    State(TargetStateSummary),
}

pub(crate) fn drive_target(
    mut task: ResMut<TargetClient>,
    mut panel: ResMut<Panel>,
    pause: Res<PauseMenuState>,
    scene: Res<ExplorerScene>,
    session: Option<Res<SessionStreamTask>>,
) {
    if !pause.discovering() && panel.target.is_some() {
        panel.target = None;
        panel.preview = None;
    }
    // The offer drops briefly during a worker restart. Hide all target controls
    // until the provider is back, retaining the host's replayable handle.
    if panel.target.is_some() && !panel.can_target(true) {
        if panel.preview.is_some() {
            panel.preview = None;
        }
        return;
    }
    let owner = panel.target.as_ref().and_then(|t| {
        Some((
            session.as_ref()?.session_id()?.to_string(),
            t.point_key.clone(),
        ))
    });
    if task.owner != owner {
        if let Some(close) = task.close.take() {
            let client = scene.client.clone();
            std::thread::spawn(move || {
                let _ = client.target_close(&close);
            });
        }
        if let Some(rx) = task.pending.take() {
            let client = scene.client.clone();
            let old = task.owner.take();
            std::thread::spawn(move || {
                if let (Some((session_id, _)), Ok(Ok(TargetReply::Frame(info, None)))) =
                    (old, rx.recv())
                {
                    if !info.target_id.is_empty() {
                        let _ = client.target_close(&TargetClose {
                            session_id,
                            target_id: info.target_id,
                        });
                    }
                }
            });
        }
        task.owner = owner;
        task.revision = 0;
    }
    let Some((session_id, point_key)) = task.owner.clone() else {
        return;
    };
    let t = panel.target.as_mut().unwrap();
    if let Some(rx) = &task.pending {
        match rx.try_recv() {
            Err(crossbeam_channel::TryRecvError::Empty) => return,
            Err(_) => t.error = Some("Target request interrupted".into()),
            Ok(Err(error)) => t.error = Some(error),
            Ok(Ok(TargetReply::Frame(info, submitted))) => {
                if !info.target_id.is_empty() {
                    task.close = Some(TargetClose {
                        session_id: session_id.clone(),
                        target_id: info.target_id.clone(),
                    });
                    if submitted.is_none_or(|a| a == t.axes) {
                        t.axes = info.axes.clone();
                    }
                    t.rows.last_mut().unwrap().frame_revision = info.frame_revision;
                }
                t.info = Some(*info);
            }
            Ok(Ok(TargetReply::State(summary))) => t.summary = Some(summary),
        }
        task.pending = None;
    }
    if t.error.is_some() || t.ready() {
        return;
    }
    let client = scene.client.clone();
    let (tx, rx) = bounded(1);
    if let Some(info) = &t.info {
        if info.switch_to_image_space.is_some() {
            return;
        }
        let target_id = info.target_id.clone();
        if t.axes != info.axes {
            if t.edited_at
                .is_some_and(|at| at.elapsed() < Duration::from_millis(450))
            {
                return;
            }
            let req = TargetUpdateAxes {
                session_id,
                target_id,
                frame_revision: info.frame_revision,
                axes: t.axes.clone(),
            };
            std::thread::spawn(move || {
                let _ = tx.send(
                    client
                        .target_update_axes(&req)
                        .map(|info| TargetReply::Frame(Box::new(info), Some(req.axes))),
                );
            });
        } else {
            task.revision += 1;
            let req = TargetSet {
                session_id,
                target_id,
                revision: task.revision,
                leased_revisions: vec![],
                force: t.force,
                directions: t.rows.clone(),
            };
            std::thread::spawn(move || {
                let _ = tx.send(client.target_set(&req).map(TargetReply::State));
            });
        }
    } else {
        let req = TargetOpen {
            session_id,
            point_key,
            space: t.space.clone(),
        };
        std::thread::spawn(move || {
            let _ = tx.send(
                client
                    .target_open(&req)
                    .map(|info| TargetReply::Frame(Box::new(info), None)),
            );
        });
    }
    task.pending = Some(rx);
}
