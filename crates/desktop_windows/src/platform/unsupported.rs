//! Fallbacks for unsupported capture or input capabilities.

use std::sync::Arc;

use crate::{capture::FrameMailbox, CaptureOptions, EmbeddedSessionInfo, Error, WindowInfo};

pub(crate) type RawWindowId = u64;

pub(crate) fn list_windows() -> Result<Vec<WindowInfo>, Error> {
    Err(Error::UnsupportedPlatform)
}

pub(crate) fn start_embedded_session() -> Result<EmbeddedSessionInfo, Error> {
    Err(Error::UnsupportedPlatform)
}

pub(crate) fn embedded_session_info() -> Option<EmbeddedSessionInfo> {
    None
}

pub(crate) fn launch_in_embedded_session(_command: &str) -> Result<u32, Error> {
    Err(Error::UnsupportedPlatform)
}

pub(crate) fn maybe_run_input_helper_from_args() {}

pub(crate) struct CaptureSession;

impl CaptureSession {
    pub(crate) fn start(
        _window: RawWindowId,
        _options: &CaptureOptions,
        _mailbox: Arc<FrameMailbox>,
    ) -> Result<Self, Error> {
        Err(Error::UnsupportedPlatform)
    }

    pub(crate) fn request_fresh_frame(&self) {}
}

pub(crate) struct PassthroughSession;

impl PassthroughSession {
    pub(crate) fn start(_host: raw_window_handle::RawWindowHandle) -> Result<Self, Error> {
        Err(Error::UnsupportedPlatform)
    }

    pub(crate) fn set_guest_windows(&self, _guests: std::collections::HashSet<RawWindowId>) {}

    pub(crate) fn set_reserved_buttons(&self, _buttons: Vec<crate::PointerButton>) {}

    pub(crate) fn set_host_holds_input(&self, _holds: bool) {}

    pub(crate) fn aim(&self, _aim: Option<crate::PassthroughAim>) {}

    pub(crate) fn pointer_on_host(&self) -> Option<[f64; 2]> {
        None
    }

    pub(crate) fn window_holds_pointer(&self) -> bool {
        false
    }

    pub(crate) fn holding_back(&self) -> bool {
        false
    }

    pub(crate) fn in_front(&self) -> bool {
        false
    }

    pub(crate) fn foreground(&self) -> crate::Foreground {
        crate::Foreground::None
    }

    pub(crate) fn set_release_keys(&self, _keys: Vec<crate::ScanCode>) {}

    pub(crate) fn take_events(&self) -> Vec<crate::PassthroughEvent> {
        Vec::new()
    }

    pub(crate) fn take_foreground(&self) {}

    pub(crate) fn click(&self, _button: crate::PointerButton) {}

    pub(crate) fn wants_host_click_through(&self) -> bool {
        false
    }

    pub(crate) fn notify_host_pointer(
        &self,
        _physical_pos: Option<[f64; 2]>,
        _physical_size: [u32; 2],
        _scale_factor: f64,
    ) {
    }

    pub(crate) fn forward_host_button(
        &self,
        _button: crate::PointerButton,
        _pressed: bool,
    ) -> bool {
        false
    }

    pub(crate) fn forward_host_wheel(&self, _dx: f64, _dy: f64, _discrete: bool) -> bool {
        false
    }

    pub(crate) fn forward_host_key(&self, _key: crate::ScanCode, _pressed: bool) -> bool {
        false
    }

    pub(crate) fn set_host_hit_test(&self, _hit_test: bool) {}

    pub(crate) fn release_host_input(&self) {}

    pub(crate) fn take_outer_input_notice(&self) -> Option<String> {
        None
    }
}
