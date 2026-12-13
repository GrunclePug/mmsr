use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use super::embedded::{self, EmbeddedCapture};
use super::niri::Niri;
use super::pipewire::VideoStream;
use super::screen_cast::ScreenCast;
use super::{platform_error, RawWindowId};
use crate::capture::{CaptureEnd, FrameMailbox};
use crate::{CaptureIndicator, CaptureOptions, Error};

const FRAME_TIMEOUT: Duration = Duration::from_secs(3);
const WINDOW_CHECK_INTERVAL: Duration = Duration::from_millis(500);

#[derive(Default)]
struct CaptureState {
    stop: AtomicBool,
    refresh: AtomicBool,
    focused: AtomicBool,
}

impl CaptureState {
    fn update_focus(&self, niri: &Niri, id: u64) -> Result<(), Error> {
        let focused = niri.window_focus(id)?.ok_or(Error::WindowClosed)?;
        self.focused.store(focused, Ordering::Release);
        Ok(())
    }
}

pub(crate) struct CaptureSession(CaptureBackend);

enum CaptureBackend {
    Niri {
        state: Arc<CaptureState>,
        worker: Option<JoinHandle<()>>,
    },
    Embedded(EmbeddedCapture),
}

impl CaptureSession {
    pub(crate) fn start(
        window: RawWindowId,
        options: &CaptureOptions,
        mailbox: Arc<FrameMailbox>,
    ) -> Result<Self, Error> {
        if let RawWindowId::Embedded(id) = window {
            return embedded::attach_capture(id, mailbox)
                .map(CaptureBackend::Embedded)
                .map(Self);
        }
        let (niri, id) = Niri::for_window(window)?;
        if options.indicator == CaptureIndicator::Hidden {
            return Err(Error::UnsupportedFeature(
                "hiding niri's capture indication",
            ));
        }
        let (ready, startup) = mpsc::sync_channel(1);
        let state = Arc::new(CaptureState::default());
        let worker_state = Arc::clone(&state);
        let include_pointer = options.include_pointer;
        let worker = thread::Builder::new()
            .name("live window capture".into())
            .spawn(move || {
                let mut ready = Some(ready);
                let result = capture(
                    &niri,
                    id,
                    include_pointer,
                    &mailbox,
                    &worker_state,
                    &mut ready,
                );
                if let Some(ready) = ready {
                    let _ = ready.send(result);
                } else if let Err(error) = result {
                    log::debug!("niri capture for window {id} ended: {error}");
                    mailbox.end(match error {
                        Error::WindowClosed => CaptureEnd::WindowClosed,
                        error => CaptureEnd::Failed(error.to_string()),
                    });
                }
            })
            .map_err(|error| platform_error("starting the Wayland capture thread", error))?;
        let session = Self(CaptureBackend::Niri {
            state,
            worker: Some(worker),
        });
        startup.recv().map_err(|error| {
            platform_error("Wayland capture thread exited during startup", error)
        })??;
        Ok(session)
    }

    pub(crate) fn request_fresh_frame(&self) {
        match &self.0 {
            CaptureBackend::Niri { state, .. } => state.refresh.store(true, Ordering::Release),
            CaptureBackend::Embedded(capture) => capture.request_fresh_frame(),
        }
    }

    pub(crate) fn is_focused(&self) -> bool {
        match &self.0 {
            CaptureBackend::Niri { state, .. } => state.focused.load(Ordering::Acquire),
            CaptureBackend::Embedded(capture) => capture.is_focused(),
        }
    }
}

impl Drop for CaptureSession {
    fn drop(&mut self) {
        if let CaptureBackend::Niri { state, worker } = &mut self.0 {
            state.stop.store(true, Ordering::Release);
            if let Some(worker) = worker.take() {
                let _ = worker.join();
            }
        }
    }
}

fn capture(
    niri: &Niri,
    id: u64,
    include_pointer: bool,
    mailbox: &Arc<FrameMailbox>,
    state: &CaptureState,
    ready: &mut Option<mpsc::SyncSender<Result<(), Error>>>,
) -> Result<(), Error> {
    while !state.stop.load(Ordering::Acquire) {
        if ready.is_some() {
            state.update_focus(niri, id)?;
        } else {
            poll_focus(niri, id, state)?;
        }
        let (_cast, node) = ScreenCast::open(niri.pid, id, include_pointer)
            .map_err(|error| stream_error(niri, id, error))?;
        let stream = VideoStream::connect(node, Arc::clone(mailbox))?;
        let result = receive(niri, id, &stream, mailbox, state, ready);
        if let Err(error) = result {
            return Err(stream_error(niri, id, error));
        }
        // niri sends video only on damage. Starting a new cast guarantees
        // an initial frame after we skipped a changed frame.
    }
    Ok(())
}

fn poll_focus(niri: &Niri, id: u64, state: &CaptureState) -> Result<(), Error> {
    match state.update_focus(niri, id) {
        Ok(()) => Ok(()),
        Err(Error::WindowClosed) => Err(Error::WindowClosed),
        Err(error) => {
            log::debug!("niri focus poll failed for window {id}; keeping capture alive: {error}");
            Ok(())
        }
    }
}

fn receive(
    niri: &Niri,
    id: u64,
    stream: &VideoStream,
    mailbox: &FrameMailbox,
    state: &CaptureState,
    ready: &mut Option<mpsc::SyncSender<Result<(), Error>>>,
) -> Result<(), Error> {
    let mut next_window_check = Instant::now() + WINDOW_CHECK_INTERVAL;
    let deadline = Instant::now() + FRAME_TIMEOUT;
    let mut received_video = false;
    while !state.stop.load(Ordering::Acquire) && !state.refresh.swap(false, Ordering::AcqRel) {
        received_video |= stream.iterate()?;
        if received_video {
            if let Some(ready) = ready.take() {
                let _ = ready.send(Ok(()));
            }
            if mailbox.take_throttled_refresh_due() {
                break;
            }
        } else if Instant::now() >= deadline {
            return Err(Error::Platform(
                "timed out waiting for a PipeWire video frame".into(),
            ));
        }
        if Instant::now() >= next_window_check {
            poll_focus(niri, id, state)?;
            next_window_check = Instant::now() + WINDOW_CHECK_INTERVAL;
        }
    }
    Ok(())
}

fn stream_error(niri: &Niri, id: u64, error: Error) -> Error {
    if matches!(niri.contains(id), Ok(false)) {
        Error::WindowClosed
    } else {
        error
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn portable_toplevel_ids_cannot_be_used_as_niri_ids() {
        assert!(matches!(
            Niri::for_window(RawWindowId::ForeignToplevel(11)),
            Err(Error::UnsupportedFeature(_))
        ));
    }
}
