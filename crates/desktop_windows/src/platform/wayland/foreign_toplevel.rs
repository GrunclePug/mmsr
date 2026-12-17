use std::collections::HashMap;

use wayland_client::backend::ObjectId;
use wayland_client::globals::{registry_queue_init, GlobalListContents};
use wayland_client::protocol::wl_registry;
use wayland_client::{delegate_dispatch, Connection, Dispatch, Proxy, QueueHandle};
use wayland_protocols::ext::foreign_toplevel_list::v1::client::{
    ext_foreign_toplevel_handle_v1 as handle, ext_foreign_toplevel_list_v1 as list,
};

use super::{peer_pid, platform_error, ForeignWindow, RawWindowId};
use crate::{Error, WindowId, WindowInfo};

pub(super) fn list_windows(connection: Connection) -> Result<Vec<WindowInfo>, Error> {
    let compositor = peer_pid(connection.backend().poll_fd())?;
    let (globals, mut queue) = registry_queue_init::<Toplevels>(&connection)
        .map_err(|error| platform_error("discovering Wayland globals", error))?;
    let _list: list::ExtForeignToplevelListV1 = globals
        .bind(&queue.handle(), 1..=1, ())
        .map_err(|_| Error::UnsupportedPlatform)?;
    let mut state = Toplevels::default();
    queue
        .roundtrip(&mut state)
        .map_err(|error| platform_error("listing Wayland toplevels", error))?;
    if state.finished {
        return Err(Error::UnsupportedPlatform);
    }
    let mut windows: Vec<_> = state
        .windows
        .into_values()
        .filter_map(|window| window.into_info(compositor))
        .collect();
    windows.sort_by_key(|window| window.id);
    Ok(windows)
}

struct Toplevel {
    handle: handle::ExtForeignToplevelHandleV1,
    identifier: Option<[u8; 32]>,
    title: String,
    app_id: String,
    done: bool,
}

impl Toplevel {
    fn into_info(self, compositor: u32) -> Option<WindowInfo> {
        if !self.done {
            return None;
        }
        let title = if self.title.is_empty() {
            self.app_id
        } else {
            self.title
        };
        if title.is_empty() {
            return None;
        }
        Some(WindowInfo {
            id: WindowId(RawWindowId::ForeignToplevel(ForeignWindow {
                compositor,
                identifier: self.identifier?,
            })),
            title,
            executable_name: None,
            process_id: 0,
            width: 0,
            height: 0,
        })
    }
}

#[derive(Default)]
pub(super) struct Toplevels {
    windows: HashMap<ObjectId, Toplevel>,
    finished: bool,
}

impl Toplevels {
    pub(super) fn finished(&self) -> bool {
        self.finished
    }

    pub(super) fn find(&self, identifier: [u8; 32]) -> Option<handle::ExtForeignToplevelHandleV1> {
        self.windows
            .values()
            .find(|window| window.done && window.identifier == Some(identifier))
            .map(|window| window.handle.clone())
    }

    pub(super) fn contains(&self, handle: &handle::ExtForeignToplevelHandleV1) -> bool {
        self.windows.contains_key(&handle.id())
    }
}

impl AsMut<Toplevels> for Toplevels {
    fn as_mut(&mut self) -> &mut Toplevels {
        self
    }
}

pub(super) struct ToplevelEvents;

delegate_dispatch!(Toplevels: [list::ExtForeignToplevelListV1: ()] => ToplevelEvents);
delegate_dispatch!(Toplevels: [handle::ExtForeignToplevelHandleV1: ()] => ToplevelEvents);

impl Dispatch<wl_registry::WlRegistry, GlobalListContents> for Toplevels {
    fn event(
        _: &mut Self,
        _: &wl_registry::WlRegistry,
        _: wl_registry::Event,
        _: &GlobalListContents,
        _: &Connection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl<State> Dispatch<list::ExtForeignToplevelListV1, (), State> for ToplevelEvents
where
    State: AsMut<Toplevels>
        + Dispatch<list::ExtForeignToplevelListV1, ()>
        + Dispatch<handle::ExtForeignToplevelHandleV1, ()>
        + 'static,
{
    fn event(
        state: &mut State,
        _: &list::ExtForeignToplevelListV1,
        event: list::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<State>,
    ) {
        let state = state.as_mut();
        match event {
            list::Event::Toplevel { toplevel } => {
                state.windows.insert(
                    toplevel.id(),
                    Toplevel {
                        handle: toplevel,
                        identifier: None,
                        title: String::new(),
                        app_id: String::new(),
                        done: false,
                    },
                );
            }
            list::Event::Finished => state.finished = true,
            _ => {}
        }
    }

    wayland_client::event_created_child!(State, list::ExtForeignToplevelListV1, [
        list::EVT_TOPLEVEL_OPCODE => (handle::ExtForeignToplevelHandleV1, ())
    ]);
}

impl<State> Dispatch<handle::ExtForeignToplevelHandleV1, (), State> for ToplevelEvents
where
    State: AsMut<Toplevels> + Dispatch<handle::ExtForeignToplevelHandleV1, ()> + 'static,
{
    fn event(
        state: &mut State,
        handle: &handle::ExtForeignToplevelHandleV1,
        event: handle::Event,
        _: &(),
        _: &Connection,
        _: &QueueHandle<State>,
    ) {
        let state = state.as_mut();
        let id = handle.id();
        let Some(window) = state.windows.get_mut(&id) else {
            return;
        };
        match event {
            handle::Event::Identifier { identifier } => {
                let bytes = identifier.as_bytes();
                if (1..=32).contains(&bytes.len()) && bytes.iter().all(|b| (32..=126).contains(b)) {
                    let mut exact = [0; 32];
                    exact[..bytes.len()].copy_from_slice(bytes);
                    window.identifier = Some(exact);
                }
            }
            handle::Event::Title { title } => window.title = title,
            handle::Event::AppId { app_id } => window.app_id = app_id,
            handle::Event::Done => window.done = true,
            handle::Event::Closed => {
                state.windows.remove(&id);
                handle.destroy();
            }
            _ => {}
        }
    }
}
