# Live windows

Other applications' windows can be brought into the world as live surfaces:
captured continuously, shown at their own pixel size, and used directly with
the mouse and keyboard. They are built into the viewer rather than described
by the server: listing, capturing and driving windows all happen on the
machine the viewer runs on, and windows are not catalog files.

## Platform support

| Platform | Listing | Capture | Input |
|---|---|---|---|
| Windows | Yes | Windows.Graphics.Capture | Pointer and keyboard passthrough |
| Linux (Wayland — built-in session) | Yes (apps launched inside the viewer session) | Direct GLES/dmabuf + SHM capture (including popups) | Direct unprivileged pointer and keyboard passthrough |
| Linux with niri (outer desktop windows) | Yes | Per-window PipeWire stream | Lazy-elevated evdev + uinput + niri virtual-output passthrough |
| Other Wayland compositors (outer windows) | With `ext-foreign-toplevel-list-v1` | Per-toplevel image-copy capture where exposed | View-only |
| macOS and X11 | Unavailable | Unavailable | Unavailable |

On Linux (Wayland), the **Windows** pause screen offers two complementary modes:

- **Built-in viewer session (unprivileged, compositor-agnostic):** The viewer hosts
  an embedded Wayland compositor (with optional `xwayland-satellite` support for
  X11 apps). Launching an app from the Windows screen—or setting `WAYLAND_DISPLAY`
  to the session socket—brings its windows directly into the world with full
  hover, 3D-projected drags, scroll, popups, right-drag look, and keyboard focus
  requiring no elevated permissions and no password prompt.
- **Outer desktop windows (niri):** Already-open desktop windows are captured via
  niri's ScreenCast D-Bus service and PipeWire. Input passthrough for outer
  windows is activated lazily only once an outer desktop window is added: it uses
  `/dev/input/event*` + `/dev/uinput` (directly if permitted, otherwise via a
  one-time `pkexec` fd-passing prompt) together with a niri virtual staging output
  (`CreateVirtualOutput` on niri DRM sessions) and `zwlr_virtual_pointer_v1`.

On compositors such as Sway 1.12, select an outer window in the **Windows**
picker. The viewer captures that exact window when the compositor exposes
the foreign-toplevel image source and `ext-image-copy-capture-v1` with
shared-memory buffers. A compositor that exposes only
`ext-foreign-toplevel-list-v1` provides window titles, but cannot supply
frames through this route. The list supplies neither process IDs nor window
sizes.

Portable outer windows are view-only. RemoteDesktop can grant access to
pointer and keyboard devices, but does not scope clicks or keys to a single
toplevel. For interaction on these compositors, open the app in the built-in
viewer session.

## Interaction

Pointer and keyboard interaction work the same way on Windows and Wayland
(both built-in session windows and niri outer windows):

- **Pointer, no mode.** Over a window's content, the pointer is the
  application's: hover, clicks, drags and the wheel reach it as real input
  (see Passthrough below). A press that starts there stays with it until
  release, wherever the pointer goes. The right button stays the viewer's:
  dragged, it looks around, over windows too, without taking the keyboard
  from the application; a plain right-click is passed on to the
  application. While looking around, a click on the window under the
  crosshair reaches it, and the look goes on. Everywhere else the viewer's
  controls work as usual: look, box-select, picking.
- **The bar.** A slim bar under each window is the window's handle, and
  the window is an item of the world like a picture: a click on the bar
  selects it (Shift adds, a click on a selected one deselects), a drag
  moves the selection, the wheel pushes and pulls it while dragging, the
  gizmo moves it along an axis, and box select, select all, fit and delete
  take it like any other item. A selected window has a yellow rim. A
  right-click on the bar opens its menu: fit 1:1, pin here or dock to the
  screen, delete. Deleting takes the window out of the world; the
  application keeps running.
- **Keyboard focus.** Clicking into a window gives it the keyboard, the
  way clicking any window on the desktop does: the application becomes the
  foreground window and gets every key from the system (typing, input
  methods, shortcuts), Escape included. A tap of Right Ctrl (rebindable,
  "Release the keyboard from a window"; it counts alone, whatever else is
  held) or a click on the viewer outside the window gives the keyboard back.
  An outline marks the focused window and a hint line names it. While
  looking around, the keys are the viewer's (to fly), and the application
  has them again when the look ends.
- **Fit 1:1.** Flies the camera to where one window pixel is one screen
  pixel, so text is as crisp as on the desktop.

This rule (content belongs to the media, chrome to the viewer) is meant for
every interactive media type to come, so none of them needs its own mode.

## Placement

Windows are added from the pause menu's **Windows** page, which lists the
windows that can be captured. Each row offers:

- **Pin ahead**: the window is placed in front of the camera, facing it,
  at the distance where it shows 1:1 (or smaller, to fit the view).
- **Add to screen**: the window is docked on the screen.

Every window has an **anchor**:

- **Docked**: in a slot on a screen, a flat panel that lays out its windows
  in a row. The first window docked creates the screen in front of the
  camera.
- **Pinned**: free at a spot in the world.
- *Later*: following the view, as a heads-up panel.

Moving a docked window takes it off the screen and pins it where it ends
up; dropping a dragged window on the screen docks it, in the slot under
the pointer.

Undo and redo cover windows along with everything else arranged by hand:
adding, moving, docking and deleting a window are steps. Undoing a delete
brings the window back if it is still open; if it has closed, a notice says
so. A window closing on its own is not a step.

In code, any entity with the `Placeable` component is such an item (the
selection moves it by its transform); a window's root entity sits at the
center of its bar and carries it, with the content hanging above.

The screen is the first **place**: a persistent region of the room with its
own transform. The catalog is meant to become another place later (and can
then be scaled down into, say, a box beside the bed), so windows and places
never depend on the catalog's layout, and a catalog reload never moves them.

## Frame rate

| Window state | Frames kept |
|---|---|
| Has keyboard focus | every frame (native rate) |
| In view | 30 per second |
| Out of view | none (paused) |

On Windows, skipped frames are dropped before GPU readback. On niri, skipped
buffers are returned to PipeWire before the viewer copies their pixels.
Portable Wayland capture alternates shared-memory buffers so the viewer can
retain the latest skipped frame without copying its pixels. If a window
changes while paused, capture resumes with its latest contents. Portable
toplevels use visible-window pacing because their protocol does not report focus.

## Passthrough on Windows

Input is the user's own, not imitated. While the pointer is over a window's
content, the viewer lets the pointer through (its window stops taking it),
and the application's real window sits behind the viewer, lined up so the
spot of the window under the pointer is the spot drawn there. Every pointer
move lines it up again, at any scale and angle, so the application gets
real input: hover, the wheel, drags, raw input. Sending imitated input
instead (window messages) could not keep hover, scroll Chromium-based
applications, or stop applications such as Steam taking the foreground on
a click.

- While the viewer or one of its windows has the keyboard, the viewer is
  kept in front of every other window, and the window last used right
  behind it. Both sit in the always-on-top band, which no ordinary window
  can enter, and the order is asked for again every few milliseconds
  without looking at what other windows did. A window that has the
  keyboard sits at the top of the ordinary windows instead (its own place
  as the active window). So does one about to be activated by a click:
  activation brings a window to the top of its band, which, in the
  always-on-top band, would be in front of the viewer. A click waits the
  few milliseconds the move takes.
- Once the keyboard goes to another application, the viewer and its window
  go back behind it.
- A press that lands off the window (the pointer crossed its edge between
  two frames) is held back and replayed to the viewer once it takes the
  pointer again. Nothing reaches what lies behind the viewer.
- Right presses over the window are kept from it and handed to the
  viewer's own input, so the keyboard stays where it is.
- While looking around, the viewer holds the input wherever the keyboard
  is: the pointer stays still, its motion still reaches the viewer (raw
  mouse input is let through to it in the background), keys are kept from
  the application and handed to the viewer, and a click on the window
  under the crosshair is held for that window and sent once the viewer
  lets the pointer through and has given up the mouse capture it took with
  the right press (which would otherwise send the click to the viewer).
  The right release then reaches the viewer through the hooks.
- Chromium-based applications (Steam, Discord, browsers) stop drawing a
  window they find covered by an opaque rectangular one. While it shows
  windows, the viewer's window is cut to its rectangle less one corner
  pixel, which Chromium does not count as covering.
- Low-level hooks (`desktop_windows`) watch the pointer and keyboard for
  this; they never wait on an application. Windows are moved and stacked
  from a thread of their own, which may wait on a busy application.
- An application's window is moved while it is used, and put back where it
  was when it leaves the world or the viewer closes.

Limits:

- With the viewer in a window, the moved application window can show
  around the viewer's edges, or on another monitor. Fullscreen hides it.
- Moving onto a monitor with another display scale makes the application
  rescale; the window follows.
- Menus, dropdowns and dialogs an application opens are windows of their
  own, which the viewer does not show yet; they open behind it.
- If the viewer stops without closing (a crash), moved windows stay where
  they were moved.
- Windows of programs running with higher rights than the viewer cannot be
  moved, so passthrough cannot line them up.
- Another program's always-on-top window (Task Manager set on top) can sit
  between the viewer and a window that has the keyboard, which is outside
  the always-on-top band. Clicks where it lies go to it.
- An application window that was always-on-top before the viewer used it
  is no longer once the viewer lets it go.
- Menus an application opens as always-on-top windows of their own show in
  front of the viewer, until the viewer next puts a window in the band
  (the user moves to another window, or comes back from another
  application).

## Passthrough on Wayland

Wayland intentionally isolates clients from one another—there is no global
cursor query (`GetCursorPos`) or global input hook (`WH_MOUSE_LL` /
`WH_KEYBOARD_LL`) for unprivileged clients—so Wayland passthrough uses two
complementary paths under the same `Passthrough` API:

- **Built-in Wayland session (unprivileged):** The viewer runs an embedded
  Wayland compositor (Smithay) on its own `WAYLAND_DISPLAY` socket (plus
  `xwayland-satellite` when installed). Because the viewer is the compositor for
  those clients, it composites their windows and popups offscreen via headless
  GLES/dmabuf (or `wl_shm` fallback) and forwards 3D-projected pointer motion,
  buttons, drags, wheel, and XKB keyboard events directly from the viewer
  window with zero privilege, zero cursor warping, and full support for
  right-drag look, click-while-looking, and release-key interception.
- **Outer desktop windows (niri):** When an outer desktop window from niri is
  brought into the world, passthrough lazily opens supported keyboard and
  relative-pointer `/dev/input/event*` devices and creates a `/dev/uinput`
  mirror (directly if the user has permissions on both, or once per session via
  a short-lived `pkexec` fd-passing helper that validates `PKEXEC_UID` and
  `SO_PEERCRED`, passes the descriptors over `SCM_RIGHTS`, and exits
  immediately). Touchpads and absolute-coordinate devices (`EV_ABS`) are skipped
  so they keep working natively without interception. Only once input setup
  succeeds are outer guests parked on an off-screen niri virtual staging output
  (`CreateVirtualOutput`), and they are restored to their original output,
  workspace, and tiling/floating state when removed, on exit, or on startup
  recovery after an unclean exit. Input devices are grabbed only while the
  viewer or one of its guests is in front; switching to another application or a
  lock screen ungrabs immediately. While the pointer is over an outer window's
  content, hardware deltas are integrated in host coordinates, projected through
  `FrameProjection`, and delivered via `zwlr_virtual_pointer_v1` to the staging
  output (with the cursor embedded in the captured stream while hovered),
  returning cleanly to the host monitor on leave. Reserved buttons (right-click),
  release keys (`Right Ctrl`), and look-around keys and motion are intercepted
  before reaching the guest.

Limits on Wayland:

- Built-in session windows follow the `XKB_DEFAULT_LAYOUT` / `XKB_DEFAULT_*`
  environment variables (or the system default XKB layout); they do not mirror a
  live runtime layout switch from the host compositor.
- Outer-window non-overlapping staging requires a niri DRM session supporting
  `CreateVirtualOutput`; nested/winit sessions or other Wayland compositors
  should use built-in session windows.
- Outer-window input requires either `/dev/input` + `/dev/uinput` access or
  approving the one-time `pkexec` prompt when adding an outer window. Built-in
  session windows require no privilege.
- Outer-window evdev interception covers keyboards and relative mice; touchpads
  and absolute pointers (`EV_ABS`) are left ungrabbed for native desktop use.
- While hovering an outer window, raw `evdev` deltas use linear scaling rather
  than libinput's adaptive pointer acceleration curve.

## Not yet

- Showing an application's menus and dialogs for outer Windows/niri captures
  (built-in Wayland session windows already composite their own popups).
- Remembering windows across restarts. Window ids do not survive a
  restart, so slots will be keyed by executable and title and reattach when
  the application is running again.
- Several screens, and moving or resizing the screen itself.
- macOS and X11 backends.
