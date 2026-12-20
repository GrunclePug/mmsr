use std::sync::{Arc, Mutex};

use windows::Win32::Foundation::HWND;
use windows::Win32::Graphics::Gdi::{RedrawWindow, RDW_ALLCHILDREN, RDW_FRAME, RDW_INVALIDATE};
use windows::Win32::System::Com::CoIncrementMTAUsage;
use windows::Win32::UI::WindowsAndMessaging::IsWindow;
use windows_capture::capture::{
    CaptureControl, Context, GraphicsCaptureApiError, GraphicsCaptureApiHandler,
};
use windows_capture::frame::Frame;
use windows_capture::graphics_capture_api::{self, InternalCaptureControl};
use windows_capture::settings::{
    ColorFormat, CursorCaptureSettings, DirtyRegionSettings, DrawBorderSettings,
    MinimumUpdateIntervalSettings, SecondaryWindowSettings, Settings,
};
use windows_capture::window::Window;

use super::{hwnd, platform_error, RawWindowId};
use crate::capture::{CaptureEnd, FrameMailbox};
use crate::{CaptureIndicator, CaptureOptions, Error};

/// A Windows.Graphics.Capture session on its own thread, which
/// `windows-capture` runs with the dispatcher queue the API needs.
pub(crate) struct CaptureSession {
    window: HWND,
    control: Option<CaptureControl<MailboxForwarder, windows_capture::frame::Error>>,
}

// `HWND` is a handle value, not a pointer this crate dereferences; the
// window calls made with it are valid from any thread.
unsafe impl Send for CaptureSession {}
unsafe impl Sync for CaptureSession {}

impl CaptureSession {
    pub(crate) fn start(
        window: RawWindowId,
        options: &CaptureOptions,
        mailbox: Arc<FrameMailbox>,
    ) -> Result<Self, Error> {
        let window = hwnd(window);
        if !unsafe { IsWindow(Some(window)) }.as_bool() {
            return Err(Error::WindowClosed);
        }
        ensure_mta_alive()?;
        let settings = Settings::new(
            Window::from_raw_hwnd(window.0),
            if options.include_pointer {
                CursorCaptureSettings::WithCursor
            } else {
                CursorCaptureSettings::WithoutCursor
            },
            match options.indicator {
                CaptureIndicator::SystemDefault => DrawBorderSettings::Default,
                CaptureIndicator::Hidden => DrawBorderSettings::WithoutBorder,
            },
            SecondaryWindowSettings::Default,
            // Pacing is applied to arriving frames instead (`FramePacer`):
            // it works on every Windows version and changes without
            // restarting the session.
            MinimumUpdateIntervalSettings::Default,
            DirtyRegionSettings::Default,
            // The layout `CapturedFrame` promises, so frames need no swizzle.
            ColorFormat::Rgba8,
            mailbox,
        );
        let control = MailboxForwarder::start_free_threaded(settings).map_err(start_error)?;
        Ok(Self {
            window,
            control: Some(control),
        })
    }

    /// The system only sends a frame when the window changes, so a window
    /// that changed during a pause would stay stale until it changes again.
    /// Asking it to repaint sends a frame of what it shows now.
    pub(crate) fn request_fresh_frame(&self) {
        // Fails only for a closed window, which the capture reports itself.
        let _ = unsafe {
            RedrawWindow(
                Some(self.window),
                None,
                None,
                RDW_INVALIDATE | RDW_ALLCHILDREN | RDW_FRAME,
            )
        };
    }
}

impl Drop for CaptureSession {
    fn drop(&mut self) {
        if let Some(control) = self.control.take() {
            // Stopping only fails if the capture thread already died, which
            // leaves nothing to stop.
            let _ = control.stop();
        }
    }
}

/// Keeps the process's COM multi-threaded apartment alive once a capture has
/// started.
///
/// `windows-capture` 2.0.1 wraps `CoIncrementMTAUsage` in a per-thread guard
/// that calls `CoDecrementMTAUsage` when the capture thread exits. When no
/// other thread holds an MTA reference, stopping the last capture drops the
/// process MTA count to zero while asynchronous Windows.Graphics.Capture and
/// CoreMessaging teardown is still in flight, crashing the process with
/// `STATUS_ACCESS_VIOLATION` (`0xc0000005`). Holding one process-lifetime
/// reference keeps the MTA alive without putting the caller's thread into it.
fn ensure_mta_alive() -> Result<(), Error> {
    static MTA_ALIVE: Mutex<bool> = Mutex::new(false);
    let mut alive = MTA_ALIVE
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if !*alive {
        // Intentionally kept for the lifetime of the process without calling
        // `CoDecrementMTAUsage`; `CO_MTA_USAGE_COOKIE` has no `Drop` impl.
        let _cookie = unsafe { CoIncrementMTAUsage() }
            .map_err(|error| platform_error("initializing the COM MTA", error))?;
        *alive = true;
    }
    Ok(())
}

fn start_error(error: GraphicsCaptureApiError<windows_capture::frame::Error>) -> Error {
    use graphics_capture_api::Error as Api;
    match error {
        GraphicsCaptureApiError::GraphicsCaptureApiError(Api::BorderConfigUnsupported) => {
            Error::UnsupportedFeature("hiding the capture border (needs Windows 11)")
        }
        GraphicsCaptureApiError::GraphicsCaptureApiError(Api::CursorConfigUnsupported) => {
            Error::UnsupportedFeature("choosing whether the pointer is captured")
        }

        GraphicsCaptureApiError::ItemConvertFailed => Error::WindowClosed,
        other => platform_error("starting the capture", other),
    }
}

/// Copies each frame to the CPU and leaves it in the mailbox.
struct MailboxForwarder {
    mailbox: Arc<FrameMailbox>,
}

impl GraphicsCaptureApiHandler for MailboxForwarder {
    type Flags = Arc<FrameMailbox>;
    type Error = windows_capture::frame::Error;

    fn new(context: Context<Self::Flags>) -> Result<Self, Self::Error> {
        Ok(Self {
            mailbox: context.flags,
        })
    }

    fn on_frame_arrived(
        &mut self,
        frame: &mut Frame,
        _capture_control: InternalCaptureControl,
    ) -> Result<(), Self::Error> {
        if !self.mailbox.admit_frame() {
            return Ok(());
        }
        match tightly_packed_pixels(frame) {
            Ok((width, height, pixels)) => {
                self.mailbox.deliver(width, height, pixels);
                Ok(())
            }
            Err(error) => {
                // Returning the error ends the capture; the mailbox is how the
                // consumer learns why.
                self.mailbox.end(CaptureEnd::Failed(error.to_string()));
                Err(error)
            }
        }
    }

    fn on_closed(&mut self) -> Result<(), Self::Error> {
        self.mailbox.end(CaptureEnd::WindowClosed);
        Ok(())
    }
}

fn tightly_packed_pixels(
    frame: &mut Frame,
) -> Result<(u32, u32, Vec<u8>), windows_capture::frame::Error> {
    let mut buffer = frame.buffer()?;
    let (width, height) = (buffer.width(), buffer.height());
    let packed_length = width as usize * height as usize * 4;
    let pixels = if buffer.has_padding() {
        // Fills the vector itself, dropping each row's padding; the slice it
        // returns is that vector.
        let mut pixels = Vec::with_capacity(packed_length);
        let _ = buffer.as_nopadding_buffer(&mut pixels);
        pixels
    } else {
        buffer.as_raw_buffer()[..packed_length].to_vec()
    };
    Ok((width, height, pixels))
}
