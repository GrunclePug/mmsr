//! Undo and redo for what the user arranges by hand: the catalog's
//! [`ManualArrangement`] and where the live windows are
//! ([`WindowArrangement`]).
//!
//! Every change that settles while no drag is under way is one step: a
//! whole drag, a new or deleted folder, a rename, a window added, moved,
//! docked or deleted. Opening and closing folders arranges nothing, so it is
//! not undone; nor are windows closing on their own. Undoing a step that
//! deleted a window brings the window back, if it is still open. Starting
//! another view starts a fresh history.

use bevy::prelude::*;
use spatial_viewer_ui::{Action, ControlInput, EditControls, EditRequest, PauseMenuState};

use crate::catalog_load::CatalogLoadTask;
use crate::folders::{ArrangementSnapshot, FolderViewState, ManualArrangement};
use crate::live_windows::{WindowArrangement, WindowArrangementSnapshot};
use crate::manual_spacing::SelectionState;

/// Most steps kept to undo.
const MAX_UNDO_STEPS: usize = 100;

/// Everything arranged by hand, as one step left it.
#[derive(Clone)]
struct ArrangedState {
    arrangement: ArrangementSnapshot,
    windows: WindowArrangementSnapshot,
    windows_revision: u64,
}

impl ArrangedState {
    fn of(arrangement: &ManualArrangement, windows: &WindowArrangement) -> Self {
        Self {
            arrangement: arrangement.snapshot(),
            windows: windows.snapshot().clone(),
            windows_revision: windows.revision(),
        }
    }

    /// Arranges the same things the same way, whatever the revisions say.
    fn same_as(&self, other: &Self) -> bool {
        self.arrangement.contents == other.arrangement.contents && self.windows == other.windows
    }
}

#[derive(Resource, Default)]
pub(crate) struct ArrangementHistory {
    /// Everything as the last step left it.
    current: Option<ArrangedState>,
    /// The view `current` belongs to.
    view: u64,
    undo: Vec<ArrangedState>,
    redo: Vec<ArrangedState>,
}

impl ArrangementHistory {
    pub(crate) fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    pub(crate) fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Takes a settled change as a step.
    pub(crate) fn record(&mut self, arrangement: &ManualArrangement, windows: &WindowArrangement) {
        if self.view != arrangement.view() || self.current.is_none() {
            self.view = arrangement.view();
            self.current = Some(ArrangedState::of(arrangement, windows));
            self.undo.clear();
            self.redo.clear();
            return;
        }
        // The windows are still being put back; that is no step.
        if windows.restoring() {
            return;
        }
        let Some(current) = self.current.as_ref() else {
            return;
        };
        if current.arrangement.revision == arrangement.revision()
            && current.windows_revision == windows.revision()
        {
            return;
        }
        let next = ArrangedState::of(arrangement, windows);
        // What a restore or the applications did to the windows is taken as
        // it is, with the catalog as it was.
        if current.arrangement.revision == arrangement.revision() && windows.is_adopted() {
            self.current = Some(next);
            return;
        }
        let previous = self.current.replace(next).expect("checked above");
        // A change that only renumbers the same arrangement is no step.
        if previous.same_as(self.current.as_ref().expect("just set")) {
            return;
        }
        self.undo.push(previous);
        if self.undo.len() > MAX_UNDO_STEPS {
            self.undo.remove(0);
        }
        self.redo.clear();
    }

    /// Puts everything back as it was before the last step. Returns whether
    /// there was one.
    pub(crate) fn undo(
        &mut self,
        arrangement: &mut ManualArrangement,
        windows: &mut WindowArrangement,
    ) -> bool {
        self.step(arrangement, windows, true)
    }

    /// Makes the last undone step again. Returns whether there was one.
    pub(crate) fn redo(
        &mut self,
        arrangement: &mut ManualArrangement,
        windows: &mut WindowArrangement,
    ) -> bool {
        self.step(arrangement, windows, false)
    }

    fn step(
        &mut self,
        arrangement: &mut ManualArrangement,
        windows: &mut WindowArrangement,
        back: bool,
    ) -> bool {
        // An unrecorded change is the newest step, so it goes first.
        self.record(arrangement, windows);
        let (from, to) = if back {
            (&mut self.undo, &mut self.redo)
        } else {
            (&mut self.redo, &mut self.undo)
        };
        let Some(target) = from.pop() else {
            return false;
        };
        if let Some(current) = self.current.take() {
            to.push(current);
        }
        arrangement.restore(&target.arrangement);
        if *windows.snapshot() != target.windows {
            windows.request_restore(target.windows.clone());
        }
        // The windows' revision moves on once they are put back, and
        // `record` takes the result as it is.
        self.current = Some(ArrangedState {
            arrangement: arrangement.snapshot(),
            windows: target.windows,
            windows_revision: windows.revision(),
        });
        true
    }
}

/// Applies the edit pill's buttons and the undo and redo keys, and
/// publishes whether there is anything to undo or redo. The keys wait while
/// a menu is open or a drag is changing the arrangement.
pub(crate) fn apply_edit_requests(
    input: ControlInput,
    pause_menu: Res<PauseMenuState>,
    selection: Res<SelectionState>,
    task: Res<CatalogLoadTask>,
    mut history: ResMut<ArrangementHistory>,
    mut windows: ResMut<WindowArrangement>,
    mut controls: ResMut<EditControls>,
    mut folder_view: ResMut<FolderViewState>,
) {
    let key_request = || {
        if pause_menu.paused || selection.pressing() {
            None
        } else if input.just_pressed(Action::Redo) {
            Some(EditRequest::Redo)
        } else if input.just_pressed(Action::Undo) {
            Some(EditRequest::Undo)
        } else {
            None
        }
    };
    if let Some(request) = controls.take_request().or_else(key_request) {
        step_arrangement(
            &mut history,
            &mut task.arrangement(),
            &mut windows,
            &mut folder_view,
            request == EditRequest::Undo,
        );
    }
    let (can_undo, can_redo) = (history.can_undo(), history.can_redo());
    if controls.can_undo != can_undo || controls.can_redo != can_redo {
        controls.can_undo = can_undo;
        controls.can_redo = can_redo;
    }
}

/// Undoes or redoes a step, laying the scene out again for it.
pub(crate) fn step_arrangement(
    history: &mut ArrangementHistory,
    arrangement: &mut ManualArrangement,
    windows: &mut WindowArrangement,
    folder_view: &mut FolderViewState,
    back: bool,
) {
    let stepped = if back {
        history.undo(arrangement, windows)
    } else {
        history.redo(arrangement, windows)
    };
    if stepped {
        folder_view.relayout(None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::folders::ManualPlacement;

    #[test]
    fn undo_and_redo_walk_the_steps_and_a_new_step_drops_the_redos() {
        let mut arrangement = ManualArrangement::default();
        let mut windows = WindowArrangement::default();
        let mut history = ArrangementHistory::default();
        history.record(&arrangement, &windows);
        arrangement.place(1, ManualPlacement::Loose(Vec3::X));
        history.record(&arrangement, &windows);
        arrangement.place(1, ManualPlacement::Loose(Vec3::Y));
        // Not yet recorded: undo takes it as the newest step.
        assert!(history.undo(&mut arrangement, &mut windows));
        assert_eq!(
            arrangement.placement(1),
            Some(&ManualPlacement::Loose(Vec3::X))
        );
        assert!(history.undo(&mut arrangement, &mut windows));
        assert_eq!(arrangement.placement(1), None);
        assert!(!history.undo(&mut arrangement, &mut windows));

        assert!(history.redo(&mut arrangement, &mut windows));
        assert_eq!(
            arrangement.placement(1),
            Some(&ManualPlacement::Loose(Vec3::X))
        );
        arrangement.place(2, ManualPlacement::Loose(Vec3::Z));
        history.record(&arrangement, &windows);
        assert!(!history.can_redo());
        assert!(history.can_undo());
        assert!(
            !windows.restoring(),
            "steps that moved no window restore none"
        );
    }

    #[test]
    fn a_new_view_starts_a_fresh_history() {
        let mut arrangement = ManualArrangement::default();
        let mut windows = WindowArrangement::default();
        let mut history = ArrangementHistory::default();
        history.record(&arrangement, &windows);
        arrangement.place(1, ManualPlacement::Loose(Vec3::X));
        history.record(&arrangement, &windows);
        assert!(history.can_undo());
        arrangement.start_view(Default::default(), 0);
        history.record(&arrangement, &windows);
        assert!(!history.can_undo());
        assert!(!history.undo(&mut arrangement, &mut windows));
    }
}
