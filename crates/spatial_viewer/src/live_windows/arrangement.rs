//! Where every window is, as undo keeps it: which windows are in the world,
//! each pinned at a pose or docked in a slot of the screen, and where the
//! screen is. The record follows the world each frame; undo and redo hand
//! back an earlier record to restore, which brings back windows deleted
//! since. A window that has closed since cannot come back, and the user is
//! told so.
//!
//! The history (`crate::arrangement_history`) makes a step of every change
//! to the record except those it is to take as they are: what a restore
//! did, and windows closing on their own, which are the applications'
//! doing.

use std::collections::HashMap;

use bevy::prelude::*;
use desktop_windows::{list_windows, WindowId, WindowInfo};
use spatial_viewer_ui::ViewerNotices;

use super::input::LiveWindowPointer;
use super::keyboard::LiveWindowKeyboard;
use super::placement::{spawn_screen, start_window};
use super::{remove_window, spawn_live_window, LiveScreen, LiveWindow, LiveWindowAssets};
use crate::FlyCamera;

#[derive(Clone, Copy, Debug, PartialEq)]
enum WindowAnchor {
    Pinned(Transform),
    /// In this slot of the screen.
    Docked(usize),
}

#[derive(Clone, Debug)]
struct PlacedWindow {
    id: WindowId,
    /// Tells the window apart from a later one given the same id.
    process_id: u32,
    /// For telling the user about it.
    title: String,
    anchor: WindowAnchor,
}

/// Every window's place, in id order.
#[derive(Clone, Debug, Default)]
pub(crate) struct WindowArrangementSnapshot {
    windows: Vec<PlacedWindow>,
    /// The screen's pose, while it holds windows.
    screen: Option<Transform>,
}

/// The same windows in the same places. Titles are left out: applications
/// retitle their windows as they please, which moves nothing.
impl PartialEq for WindowArrangementSnapshot {
    fn eq(&self, other: &Self) -> bool {
        self.screen == other.screen
            && self.windows.len() == other.windows.len()
            && self
                .windows
                .iter()
                .zip(&other.windows)
                .all(|(own, theirs)| {
                    own.id == theirs.id
                        && own.process_id == theirs.process_id
                        && own.anchor == theirs.anchor
                })
    }
}

#[derive(Resource, Default)]
pub(crate) struct WindowArrangement {
    current: WindowArrangementSnapshot,
    /// Moves on with every change to `current`.
    revision: u64,
    /// The newest revision that is no step of the user's.
    adopted_revision: u64,
    /// What the world changes into before the next record is adopted.
    adopting: bool,
    restore: Option<WindowArrangementSnapshot>,
}

impl WindowArrangement {
    pub(crate) fn revision(&self) -> u64 {
        self.revision
    }

    pub(crate) fn snapshot(&self) -> &WindowArrangementSnapshot {
        &self.current
    }

    /// The current record is no step of the user's (a restore's result, or
    /// windows that closed), to be taken as it is.
    pub(crate) fn is_adopted(&self) -> bool {
        self.revision == self.adopted_revision
    }

    /// A restore is asked for and not carried out yet.
    pub(crate) fn restoring(&self) -> bool {
        self.restore.is_some()
    }

    /// Asks for the world to be put back as `snapshot` has it.
    pub(crate) fn request_restore(&mut self, snapshot: WindowArrangementSnapshot) {
        self.restore = Some(snapshot);
    }

    /// The changes made this frame are the applications' doing.
    pub(super) fn adopt_this_frame(&mut self) {
        self.adopting = true;
    }

    /// Takes `snapshot` as the current record.
    fn record(&mut self, snapshot: WindowArrangementSnapshot) {
        if snapshot != self.current {
            self.revision += 1;
            if self.adopting {
                self.adopted_revision = self.revision;
            }
        }
        // Kept even when equal, for fresh titles.
        self.current = snapshot;
        self.adopting = false;
    }
}

/// Records where the windows are now.
pub(super) fn track_window_arrangement(
    mut arrangement: ResMut<WindowArrangement>,
    windows: Query<(Entity, &LiveWindow, &Transform)>,
    screens: Query<(&LiveScreen, &Transform)>,
) {
    let screen = screens.iter().next();
    let members: &[Entity] = screen.map_or(&[], |(screen, _)| &screen.members);
    let mut placed: Vec<PlacedWindow> = windows
        .iter()
        .map(|(entity, window, pose)| PlacedWindow {
            id: window.id,
            process_id: window.process_id,
            title: window.title.clone(),
            anchor: match members.iter().position(|member| *member == entity) {
                Some(slot) => WindowAnchor::Docked(slot),
                None => WindowAnchor::Pinned(*pose),
            },
        })
        .collect();
    placed.sort_by_key(|window| window.id);
    arrangement.record(WindowArrangementSnapshot {
        windows: placed,
        screen: screen
            .filter(|(screen, _)| !screen.members.is_empty())
            .map(|(_, pose)| *pose),
    });
}

/// Each window's own pose, apart from the screens' and the camera's.
type WindowPoses<'w, 's> = Query<
    'w,
    's,
    (Entity, &'static LiveWindow, &'static mut Transform),
    (Without<LiveScreen>, Without<FlyCamera>),
>;

/// The screens' poses.
type ScreenPoses<'w, 's> = Query<
    'w,
    's,
    &'static mut Transform,
    (With<LiveScreen>, Without<LiveWindow>, Without<FlyCamera>),
>;

/// Puts the world back as an undo or redo asked: takes out windows the
/// record does not have, starts again the ones it has that are not in the
/// world, and anchors each where the record says. A window that cannot be
/// started again is left out, and the user told why.
pub(super) fn restore_window_arrangement(
    mut commands: Commands,
    mut arrangement: ResMut<WindowArrangement>,
    mut notices: ResMut<ViewerNotices>,
    assets: Res<LiveWindowAssets>,
    mut materials: ResMut<Assets<StandardMaterial>>,
    mut windows: WindowPoses,
    mut screens: Query<&mut LiveScreen>,
    mut screen_poses: ScreenPoses,
    mut keyboard: ResMut<LiveWindowKeyboard>,
    mut pointer: ResMut<LiveWindowPointer>,
) {
    let Some(target) = arrangement.restore.take() else {
        return;
    };
    arrangement.adopt_this_frame();
    let mut present: HashMap<WindowId, Entity> = windows
        .iter()
        .map(|(entity, window, _)| (window.id, entity))
        .collect();
    present.retain(|id, entity| {
        let kept = target.windows.iter().any(|placed| placed.id == *id);
        if !kept {
            remove_window(
                *entity,
                &mut commands,
                &mut screens,
                &mut keyboard,
                &mut pointer,
            );
        }
        kept
    });
    let missing: Vec<&PlacedWindow> = target
        .windows
        .iter()
        .filter(|placed| !present.contains_key(&placed.id))
        .collect();
    let listed = if missing.is_empty() {
        Vec::new()
    } else {
        list_windows().unwrap_or_else(|error| {
            warn!("cannot list windows to bring them back: {error}");
            Vec::new()
        })
    };
    for placed in missing {
        match bring_back(placed, &listed) {
            Ok(info) => match start_window(info) {
                Ok(started) => {
                    // A docked window moves into its slot when the screen is
                    // next laid out.
                    let pose = match placed.anchor {
                        WindowAnchor::Pinned(pose) => pose,
                        WindowAnchor::Docked(_) => Transform::IDENTITY,
                    };
                    let entity =
                        spawn_live_window(&mut commands, &assets, &mut materials, started, pose);
                    present.insert(placed.id, entity);
                }
                Err(error) => {
                    notices.post(format!("Could not bring back {}: {error}", placed.title));
                }
            },
            Err(reason) => notices.post(format!("Could not bring back {}: {reason}", placed.title)),
        }
    }

    let mut docked: Vec<(usize, Entity)> = Vec::new();
    for placed in &target.windows {
        let Some(&entity) = present.get(&placed.id) else {
            continue;
        };
        match placed.anchor {
            WindowAnchor::Pinned(pose) => {
                if let Ok((_, _, mut transform)) = windows.get_mut(entity) {
                    *transform = pose;
                }
            }
            WindowAnchor::Docked(slot) => docked.push((slot, entity)),
        }
    }
    docked.sort_by_key(|(slot, _)| *slot);
    let members: Vec<Entity> = docked.into_iter().map(|(_, entity)| entity).collect();
    match screens.iter_mut().next() {
        // Left empty, it goes when the screens are next laid out.
        Some(mut screen) => screen.members = members,
        None => {
            if let (Some(pose), false) = (target.screen, members.is_empty()) {
                spawn_screen(&mut commands, &assets, pose, members);
            }
        }
    }
    if let (Some(pose), Some(mut screen_pose)) = (target.screen, screen_poses.iter_mut().next()) {
        *screen_pose = pose;
    }
}

/// The window `placed` records, if it is still open: the same id in the same
/// program.
fn bring_back<'a>(
    placed: &PlacedWindow,
    listed: &'a [WindowInfo],
) -> Result<&'a WindowInfo, &'static str> {
    listed
        .iter()
        .find(|info| info.id == placed.id && info.process_id == placed.process_id)
        .ok_or("the window is closed")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot(titles: [&str; 2], first: WindowAnchor) -> WindowArrangementSnapshot {
        WindowArrangementSnapshot {
            windows: vec![
                PlacedWindow {
                    id: WindowId::for_tests(1),
                    process_id: 1,
                    title: titles[0].to_owned(),
                    anchor: first,
                },
                PlacedWindow {
                    id: WindowId::for_tests(2),
                    process_id: 1,
                    title: titles[1].to_owned(),
                    anchor: WindowAnchor::Docked(0),
                },
            ],
            screen: Some(Transform::IDENTITY),
        }
    }

    #[test]
    fn a_retitled_window_has_not_moved() {
        let pinned = WindowAnchor::Pinned(Transform::from_xyz(1.0, 2.0, 3.0));
        assert_eq!(
            snapshot(["a", "b"], pinned),
            snapshot(["a (2 new)", "b"], pinned)
        );
        assert_ne!(
            snapshot(["a", "b"], pinned),
            snapshot(["a", "b"], WindowAnchor::Docked(1))
        );
    }

    #[test]
    fn changes_made_while_adopting_are_not_the_users() {
        let mut arrangement = WindowArrangement::default();
        let pinned = WindowAnchor::Pinned(Transform::IDENTITY);
        arrangement.record(snapshot(["a", "b"], pinned));
        assert!(!arrangement.is_adopted(), "a change of the user's");

        arrangement.adopt_this_frame();
        arrangement.record(snapshot(["a", "b"], WindowAnchor::Docked(1)));
        assert!(arrangement.is_adopted());

        // Adopting lasts one record, changed or not.
        arrangement.adopt_this_frame();
        arrangement.record(snapshot(["a", "b"], WindowAnchor::Docked(1)));
        arrangement.record(snapshot(["a", "b"], pinned));
        assert!(!arrangement.is_adopted());

        let revision = arrangement.revision();
        arrangement.record(snapshot(["a, retitled", "b"], pinned));
        assert_eq!(arrangement.revision(), revision, "a new title is no change");
        assert_eq!(arrangement.snapshot().windows[0].title, "a, retitled");
    }

    #[test]
    fn undo_puts_windows_back_and_takes_what_came_back_as_it_is() {
        use crate::arrangement_history::ArrangementHistory;
        use crate::folders::ManualArrangement;

        let pinned_at = |x| WindowAnchor::Pinned(Transform::from_xyz(x, 0.0, 0.0));
        let mut catalog = ManualArrangement::default();
        let mut windows = WindowArrangement::default();
        let mut history = ArrangementHistory::default();
        windows.record(snapshot(["a", "b"], pinned_at(0.0)));
        history.record(&catalog, &windows);
        // The user moves a window.
        windows.record(snapshot(["a", "b"], pinned_at(5.0)));
        history.record(&catalog, &windows);

        assert!(history.undo(&mut catalog, &mut windows));
        assert_eq!(
            windows
                .restore
                .as_ref()
                .map(|target| target.windows[0].anchor),
            Some(pinned_at(0.0))
        );
        history.record(&catalog, &windows);
        assert!(history.can_redo(), "waiting for the restore is no step");

        // The restore runs; one window could not come back.
        let mut restored = windows.restore.take().expect("asked for");
        windows.adopt_this_frame();
        restored.windows.pop();
        windows.record(restored);
        history.record(&catalog, &windows);
        assert!(history.can_redo(), "what came back is no new step");

        assert!(history.redo(&mut catalog, &mut windows));
        assert_eq!(
            windows
                .restore
                .as_ref()
                .map(|target| target.windows[0].anchor),
            Some(pinned_at(5.0))
        );
    }
}
