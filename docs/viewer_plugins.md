# Viewer Plugins (`spatial:viewer/plugin@1.0.0`)

Viewer plugins extend the spatial viewer's live HUD, 3D scene overlays, and
custom 2D visualizations using sandboxed WebAssembly Components. A plugin can
ship as a **pure-Wasm viewer plugin** (`runtime = "wasm"`, zero host process)
or as a **hybrid plugin** (a Rust, Python, Go, or Luau backend plugin paired
with one or more `[[viewer_modules]]` Wasm artifacts).

---

## Architecture Overview

```text
  spatial-plugin.toml + viewer/*.wasm
                 │
                 ▼
       ┌───────────────────┐
       │   spatial_host    │  Validates manifest, SHA-256 digest, WIT world,
       │  /viewer-plugins  │  limits, and HTTP/action allowlists
       └─────────┬─────────┘
                 │  GET /viewer-plugins (ETag)
                 │  GET /viewer-plugins/artifacts/<sha256> (content-addressed)
                 ▼
       ┌───────────────────┐
       │  spatial_viewer   │  Verifies SHA-256 + 16 MiB cap, caches verified
       │  PluginsClient    │  bytes (64 MiB LRU), dispatches to sandbox
       └─────────┬─────────┘
                 │
                 ▼
       ┌───────────────────┐
       │ spatial_viewer_   │  Wasmtime 36 LTS Component Model (zero WASI)
       │    sandbox        │  wasmparser pre-gate · fuel · epoch watchdog
       │  SandboxWorker    │  4 ms round-robin slice · coalescing mailboxes
       └─────────┬─────────┘
                 │  Validated ModuleFrameOutput (non-blocking)
                 ▼
  ┌──────────────┼──────────────┬──────────────────────┐
  ▼              ▼              ▼                      ▼
Surface A UI   Surface A 3D   Surface B Pixels    Scoped Backend Bridge
PluginUi       PluginScene3d  PluginSurface       /viewer-plugins/proxy/*
Surfaces       (batched mesh  Textures (64 MiB    dispatch-action (click-
(14 widgets)   + LRU labels)  VRAM, 4 MiB/frame)  gated) · camera focus
```

### Runtime Separation
- **Off-main-thread compilation and execution**: `SandboxWorker` compiles and
  runs `init()` on a serialized background loader thread and executes frame
  slices on a dedicated worker thread. The Bevy render loop never blocks on
  Wasm compilation or execution.
- **Content-addressed artifact delivery**: `spatial_host` advertises enabled
  modules via `GET /viewer-plugins` (with revision ETags) and serves verified
  `.wasm` bytes at `GET /viewer-plugins/artifacts/<sha256>` with immutable cache
  headers and `X-Spatial-Sha256`. The viewer independently enforces the 16 MiB
  size cap and recomputes SHA-256 before passing bytes into the sandbox.
- **Deterministic headless execution**: `SandboxWorker::new_sync` drives the
  identical state machine in lockstep for headless integration tests without
  spawning OS threads or requiring a GPU.

---

## Threat Model & Defense-in-Depth Limits

WebAssembly viewer modules are **untrusted** and **never OS-trusted**, even
when paired with an OS-trusted backend plugin.

### Zero WASI & Compile-Time Pre-Gate
- **Zero WASI imports**: Modules may import only the five instance interfaces in
  `spatial:viewer/plugin@1.0.0` (`types`, `ui`, `scene`, `surface`, `host`),
  the optional [morph](#morphing-the-catalog-spatialviewermorph)
  and [scenery](#changing-the-scenery-spatialviewerscenery) interfaces,
  plus the two zero-authority `TypeBounds::Eq` type imports (`init-info`,
  `viewer-event`) emitted by `wit-component`. All other imports (including any
  WASI interface, `Func`, `Module`, `Component`, `Value`, or `SubResource` type
  import) are rejected before compilation. There is no filesystem, network
  socket, environment variable, clock, or random-number WASI import.
- **Streaming `wasmparser` pre-gate**: Before Cranelift touches any bytes,
  `validate_component_bytes` enforces the exact shared `sandbox_wasm_features()`
  `WasmFeatures` bitmask (`WASM2 | SIMD | BULK_MEMORY | COMPONENT_MODEL`, with
  `GC_TYPES` removed — enabling standard WebAssembly SIMD while disabling
  relaxed SIMD, threads, memory64, exceptions, tail calls, GC, function
  references, extended const, and component async) and caps structural
  complexity (max 16 MiB bytes, nesting depth, types, functions, locals per
  function, data/element segments, and globals) to prevent compile-time
  zip-bombs and O(N²) compilation DoS.

### Execution & Memory Isolation
- **Proportional fuel metering**: Each `init()` and frame receives a bounded
  fuel budget (`max_init_fuel`, `max_fuel_per_frame`, clamped by host hard
  ceilings). Every host import deducts additional proportional fuel based on
  payload size (e.g., dirty-rect pixel bytes, string/tree sizes).
- **Epoch watchdog**: A `Condvar`-parked watchdog increments the
  Wasmtime epoch only while modules are actively executing (`INIT_EPOCH_MS`
  for `init()`, `FRAME_EPOCH_MS` per frame slice), interrupting any
  host-call-heavy stall. On Windows the watchdog thread runs at time-critical
  priority so a busy machine does not leave epoch ticks waiting for another
  thread's quantum to end. On Linux, macOS, and x86/x86-64 Windows with an
  invariant TSC, only time the module spent running counts, so a busy machine
  does not get a well-behaved module quarantined; elsewhere all time counts,
  and a warning is logged once.
- **Fair global frame slicing**: Active modules share a `4 ms` round-robin
  execution slice per worker frame (`MAX_ACTIVE_MODULES = 16`). Each batch
  reserves the full slice, so one ready module runs per worker frame. Deferred
  modules keep their queued events and accumulate elapsed time up to the
  existing tick clamp.
- **Cumulative memory limiters**: `AggregateResourceLimiter` bounds linear
  memory, tables, instances, and per-module memory (`max_memory_mib`, clamped
  to host ceilings) as well as global Wasm memory and global Surface B pixel
  VRAM (`64 MiB`).

### Privacy, UI & Input Boundaries
- **Opaque point tokens**: Raw local filesystem paths and OS metadata never
  cross into Wasm guests. Every point reference in `scene-context`,
  `sample-point-positions`, and `dispatch-action` uses an opaque per-session
  token (`"pt:<u64>"`). Labels are stripped to sanitized basenames or display
  labels with control characters and Unicode BiDi overrides removed.
- **Non-spoofable HUD chrome**: Every Surface A panel is rendered inside a
  dedicated HUD layer (`PLUGIN_HUD_Z_INDEX = 0`, strictly below viewer modals
  and context menus), capped at `420 × 600` logical pixels (`340 px` wide in
  `RightColumn`), and wrapped in a non-removable host-drawn
  `"Plugin · <alias>"` header with a host-owned collapse button.
- **WCAG contrast guard**: Semantic tones (`UiTone`) resolve against the active
  viewer theme and are verified against their enclosing surface backdrop.
- **Pausing** keeps plugin panels visible behind the menu, including panels
  enabled there. The menu blocks plugin input and hides plugin 3D primitives.
  Hiding the HUD, opening a context menu, or pointing at a live window hides
  both panels and primitives and blocks plugin input.
- **Click-gesture gating**: `host.dispatch-action` and
  `host.request-camera-focus` require an active user click gesture (`ui-click`,
  `scene-prim-click`, or a paired `surface-pointer-down` → `surface-pointer-up`
  on the same surface) and permit at most one invocation per click. So does
  every command of the `morph` interface.

---

## Surfaces

### Surface A: Retained HUD UI (`spatial:viewer/ui`)

Modules declare a single collapsible panel with `ui::set_panel` and populate a
retained widget tree with `ui::upsert_node` / `ui::remove_node` / `ui::clear`.

- **Anchors (`PanelAnchor`)**:
  - `RightColumn`: Docked in the top-right HUD column above the axis gizmo
    (width clamped to `340 px`).
  - `LeftStack`: Docked along the left edge between the top pills and bottom
    dock drawers.
  - `Floating`: Positioned within the HUD safe frame, clamped clear of the
    dock and axis gizmo.
- **14 Themed Widgets (`UiWidget`)**:
  - Containers: `Column`, `Row`, `Card` (styles: `Transparent`, `Chassis`,
    `Tray`, `Sunken`, `Raised`).
  - Display: `Text` (`Body`, `Control`, `Label`, `Title`, `Display`, `Mono`),
    `Badge`, `Stat`, `Meter`, `Divider`.
  - Interactive: `Button`, `Toggle`, `Slider`, `Select`, `TextInput`.
  - Raster viewport: `PixelCanvas` (embeds a Surface B `surface-id` with
    optional interactive pointer/scroll events; scrolling over an interactive
    docked canvas suppresses `HudRightColumn` scrolling).
- **Hard limits**: Maximum tree depth `12`, up to `512` nodes per panel
  (further constrained by `limits.max_ui_nodes`).

### Surface A: 3D Scene Primitives (`spatial:viewer/scene`)

Modules with `viewer_scene_3d` can place validated 3D overlays into the main
viewer world via `scene::upsert_prim`, `scene::remove_prim`, and
`scene::clear_prims`:

| Primitive | Description | Rendering Path |
|---|---|---|
| `Quad` | Textured or solid rectangle, optional Surface B texture binding, optional `interactive` / `draggable` | Shared unit quad mesh; automatic Surface B handle rotation on resize |
| `Polyline` | Open or closed 3D ribbon/line strip with bounded thickness | Merged into per-module batched vertex-colored mesh |
| `BoxFrame` | Wireframe bounding box with optional translucent fill | Merged into per-module batched vertex-colored mesh |
| `Marker` | `Sphere`, `Diamond`, or `Ring` landmark indicator | Merged into per-module batched vertex-colored mesh |
| `Label` | Text + optional badge with semantic `UiTone` and `BillboardMode` (`Fixed`, `FaceCamera`, `FaceCameraY`) | Rasterized on demand via bounded LRU glyph cache (128 entries) with WCAG contrast guard |

Each primitive specifies `CoordSpace::Cube` (automatically resynced when
folder origins or `billboard_world_size` change) or `CoordSpace::World`.
Interactive primitives participate in `PreUpdate` ray picking alongside
billboards and deliver `ScenePrimHover`, `ScenePrimClick`, and `ScenePrimDrag`.

### Surface B: Offscreen RGBA8 Pixel Buffer (`spatial:viewer/surface`)

Modules with `viewer_pixel_buffer` can allocate offscreen sRGB RGBA8 pixel
buffers (`1..=1024` pixels per side) and present them inside a Surface A
`PixelCanvas` widget or on a Surface A 3D `Quad`:

- `create-surface(id, width, height, filter)` (`Linear` or `Nearest`)
- `resize-surface(id, width, height)` (rotates to a fresh reserved GPU image
  handle and drops stale dirty rects targeting the previous size)
- `update-surface(id, rect, rgba)` (tightly packed row-major RGBA8 sRGB,
  `rgba.len() == rect.width * rect.height * 4`)
- `destroy-surface(id)`

**Budgets & Pacing**:
- Global VRAM ceiling across all active modules: **64 MiB**.
- Per-frame GPU upload pacing: **4 MiB/frame** fair round-robin dirty-rect
  streaming.
- Every Surface B texture is backed by a CPU shadow buffer so headless tests
  can inspect rendered pixels without a GPU render device.

### Morphing the catalog (`spatial:viewer/morph`)

Modules with `viewer_morph` can arrange the catalog so that together its images
look like another image or a local video. The viewer handles the arrangement,
animation and drawing (see [design.md](design.md#morphing)). Modules can choose
a target and control the morph without seeing catalog paths or pixels.

- `choose-target` opens the viewer's own file dialog, and `use-selection` takes
  the one item the user has selected, when `get-status` says there is one.
- `start(framing)` morphs for the view the camera has right then: the `whole`
  target as large as the screen allows, or cropped to `fill` the screen. It
  starts over if a morph is already running. `stop` halts everything where it
  is and `restore` brings the layout back. Video fits follow the camera during
  playback. The viewer owns the video strip and audio. It applies the file's
  playback settings and holds the final arrangement when looping is off.
- `get-status` reports the target's file name and size, what the viewer is
  doing, how alike the result is, and why the last command did nothing.
  `draw-preview(surface-id)` has the viewer draw the target onto one of the
  module's own surfaces, of at least 96 by 96 pixels.

The commands need a click, as above. The interface is not part of
`world plugin`: only modules that import it need a viewer that has it. Enable
the SDK's `morph` feature and call it through `spatial_viewer_sdk::morph`.

While a module holding `viewer_morph` runs, the right-click menu of an image
also offers **Use as morph target**. When the last such module stops, the
layout comes back by itself.

### Changing the scenery (`spatial:viewer/scenery`)

The optional `scenery-access` world exposes two calls. Declare
`viewer_scenery = true` in the manifest and enable the `scenery` feature
of `spatial_viewer_sdk` to call them through `spatial_viewer_sdk::scenery`.

- `get-status()` reports the matching preset, if any, and whether the
  scene, tools, water, physics and camera return are available. Guests
  receive no filenames, pixels, selected IDs or coordinates.
- `request(command)` asks the viewer to open its settings, apply a preset,
  change the camera view, use a tool, restore the layout or disable scenery.
  A click authorizes one command across the scenery and morph interfaces.
  The viewer checks the current mode when handling the request and chooses
  the targets. A guest cannot supply a path, start a file dialog or change
  arbitrary settings through this interface.

The viewer owns [the scene and its settings](scenery.md). Closing a quick
panel leaves the current scene in place. Use **Off** to restore the plain view.

---

## Authoring with `spatial_viewer_sdk`

Add `spatial_viewer_sdk` to your guest crate (`crate-type = ["cdylib"]`):

```toml
[lib]
crate-type = ["cdylib", "rlib"]

[dependencies]
spatial_viewer_sdk = { path = "../../../crates/spatial_viewer_sdk" }
# Optional: serde + serde_json helpers, and the `morph` interface
# spatial_viewer_sdk = { path = "...", features = ["json", "morph"] }
```

Implement `ViewerPlugin` and export it with `export_viewer_plugin!`:

```rust
use std::collections::BTreeSet;
use spatial_viewer_sdk::{
    export_viewer_plugin, host, layout_box, rgba, surface, ui,
    types::{InitInfo, LogLevel, NodeId, PanelAnchor, SurfaceFilter, UiTone, ViewerEvent},
    PanelSpecBuilder, RgbaCanvas, UiBuilder, ViewerPlugin,
};

struct DemoPlugin {
    active_nodes: BTreeSet<NodeId>,
    canvas: RgbaCanvas,
}

impl Default for DemoPlugin {
    fn default() -> Self {
        Self {
            active_nodes: BTreeSet::new(),
            canvas: RgbaCanvas::new(128, 64),
        }
    }
}

impl ViewerPlugin for DemoPlugin {
    fn init(&mut self, _info: InitInfo) -> Result<(), String> {
        self.canvas.clear(rgba(16, 20, 28, 255));
        surface::create_surface(1, 128, 64, SurfaceFilter::Nearest)?;
        self.canvas.flush_to_surface(1)?;

        let spec = PanelSpecBuilder::new("Demo", PanelAnchor::RightColumn)
            .width_px(260.0)
            .build();
        ui::set_panel(&spec)?;

        let mut tree = UiBuilder::new();
        tree.column(1, None, layout_box(6.0, 4.0, false))
            .badge(2, Some(1), "READY", UiTone::StatusOk)
            .pixel_canvas(3, Some(1), 1, 240.0, 120.0, true);
        tree.sync_to_host(&mut self.active_nodes)?;
        Ok(())
    }

    fn on_event(&mut self, event: ViewerEvent) {
        if let ViewerEvent::SceneChanged(ctx) = event {
            host::log(
                LogLevel::Debug,
                &format!("visible points: {}", ctx.visible_points),
            );
        }
    }
}

export_viewer_plugin!(DemoPlugin);
```

### SDK Helpers
- `UiBuilder`: Retained tree builder with automatic node diffing
  (`sync_to_host(&mut active_nodes)` removes stale nodes and upserts current
  ones).
- `SceneBuilder`: Retained 3D primitive builder with diffed `sync_to_host`.
- `RgbaCanvas`: Pure-Rust 2D software rasterizer with automatic dirty-rect
  tracking (`clear`, `fill_rect`, `stroke_rect`, `draw_line`, `fill_circle`,
  `stroke_circle`, `draw_bitmap_text` via embedded bitmap font, and
  `flush_to_surface`).
- Keep your plugin state struct in a separate module (`rlib`) so you can run
  fast native `cargo test` unit tests on your layout, rendering, and state
  logic alongside full Wasm integration tests.

---

## Manifest Declaration & Permissions

Declare each viewer module in `spatial-plugin.toml`:

```toml
schema_version = 1
id = "my-viewer-plugin"
name = "My Viewer Plugin"
version = "0.1.0"
host_api = "^1"
runtime = "wasm"          # Pure viewer plugin (no host process)
default_enabled = false

[[viewer_modules]]
id = "overlay"
label = "Overlay"
description = "Interactive HUD panel and 3D markers."
path = "viewer/my-overlay.wasm"
sha256 = "<64-char-lowercase-hex>"
wit_world = "spatial:viewer/plugin@1.0.0"
surfaces = ["ui", "scene_3d", "pixel_buffer"]
default_visible = true

[viewer_modules.limits]
max_memory_mib = 16
max_fuel_per_frame = 2000000
max_init_fuel = 50000000
max_ui_nodes = 128
max_scene_primitives = 256
max_pixel_buffers = 1
max_pixel_width = 256
max_pixel_height = 256
max_pixel_bytes_total = 1048576
max_tick_hz = 30

[permissions]
viewer_ui = true
viewer_scene_3d = true
viewer_pixel_buffer = true
viewer_scene_read = true
viewer_input = true
```

`viewer_morph = true` additionally allows the `morph` interface.
`viewer_scenery = true` permits the `scenery` interface.

### Hybrid Backend Permissions
Hybrid plugins (`runtime = "rust" | "python" | "go" | "luau"` plus
`[[viewer_modules]]`) can additionally opt into scoped communication with
their **own** backend plugin only:

```toml
[permissions]
viewer_plugin_http = [
    { prefix = "/catalog/summary", methods = ["GET"] },
]
viewer_dispatch_actions = ["inspect_item"]
```

- **`viewer_plugin_http`**: Must be an explicit subset of the owning plugin's
  declared `http_routes`. The viewer routes `host.request-plugin-http` through
  `GET`/`POST /viewer-plugins/proxy/<plugin_alias><path>`, enforcing a 256 KiB
  request body cap, 1 MiB response body cap, and 2 concurrent requests per
  module.
- **`viewer_dispatch_actions`**: Explicit local action IDs only (wildcards
  `"*"` and cross-plugin namespaces are rejected). Click-gesture-gated in the
  sandbox, opaque `"pt:<u64>"` tokens are resolved back to real point keys by
  the viewer bridge, executed via `POST /items/action` with the
  `X-Spatial-Viewer-Module` provenance header, and every returned
  `TypedEffect` is filtered through `EffectEngine::handle_from_viewer_module`
  with viewer-module provenance (so `open_url` and `open_sources` always prompt
  the user explicitly).

---

## Deterministic Packaging with `spatial_viewer_pack`

Rust `1.89` with the `wasm32-unknown-unknown` target is pinned in
`rust-toolchain.toml`. Use `spatial_viewer_pack` to produce reproducible,
component-wrapped, pre-validated `.wasm` artifacts with zero host path leakage:

```sh
# Build, wrap into a WIT Component, validate against sandbox rules,
# check for forbidden strings, and update sha256 in spatial-plugin.toml:
cargo run --locked -p spatial_viewer_pack -- pack \
  --manifest-path plugins/spatial-minimap/viewer-guest/Cargo.toml \
  --out plugins/spatial-minimap/viewer/spatial-minimap.wasm \
  --update-manifest plugins/spatial-minimap/spatial-plugin.toml \
  --module-id minimap

# Verify an existing artifact's digest and sandbox validity:
cargo run --locked -p spatial_viewer_pack -- verify \
  plugins/spatial-minimap/viewer/spatial-minimap.wasm \
  --sha256 <expected-sha256>

# CI check: verify all bundled viewer modules match reproducible rebuilds:
cargo run --locked -p spatial_viewer_pack -- check-bundled --viewer-root . --rebuild
```

`spatial_viewer_pack` automatically sets `--remap-path-prefix`, strips debug
symbols, wraps the core Wasm module into a Component Model binary, runs the
exact `spatial_viewer_sandbox::validate_component_bytes` pre-gate, and checks
for forbidden strings before writing the output and printing its SHA-256.

---

## Quarantine & Manual Reload UX

If a module fails validation, runs out of fuel, hits the epoch timeout,
exceeds its memory/surface limits, or traps at runtime:

1. Its Wasmtime `Store` is dropped immediately off the render thread.
2. The viewer bridge tears down all Surface A UI panels, despawns all Surface A
   3D entities/labels, destroys all Surface B textures (refunding VRAM), clears
   keyboard/text focus, and cancels any queued or in-flight backend HTTP or
   action calls so stale responses cannot arrive later.
3. A HUD notice alerts the user that the module was quarantined.
4. **Pause → Plugins** displays live per-module badges (`Loaded`, `Compiling`,
   `Quarantined`, `Disabled`), surface tags (`UI`, `3D`, `2D Canvas`), fault
   diagnostics, recent bounded sandbox log lines, and a **Reload module**
   button. Quarantined modules never auto-restart in a crash loop; clicking
   **Reload module** explicitly re-instantiates a clean sandbox instance.

---

## Bundled Reference Walkthroughs

### 1. `builtin:spatial-minimap` (Pure Wasm)
- **Files**: `plugins/spatial-minimap/spatial-plugin.toml`,
  `plugins/spatial-minimap/viewer-guest/src/{lib.rs, minimap.rs}`,
  `plugins/spatial-minimap/viewer/spatial-minimap.wasm`.
- **Runtime**: `runtime = "wasm"` (zero host process, zero OS trust).
- **Surfaces**: All three (`ui`, `scene_3d`, `pixel_buffer`).
- **How it works**:
  - `init()` allocates a `256 × 256` `Nearest`-filtered Surface B radar buffer
    and registers a collapsible `RightColumn` panel with projection plane
    selector (`XZ`, `XY`, `YZ`), zoom slider, toggles for 3D overlays and
    panel anchor, pin buttons, and an interactive `PixelCanvas`.
  - On `SceneChanged`, it samples up to 4,096 catalog points via
    `host::sample_point_positions`, rasterizes a density heatmap + camera pose
    frustum into `RgbaCanvas`, flushes dirty rects to Surface B, and emits
    Surface A 3D bounds `BoxFrame`, camera breadcrumb `Polyline`, optional
    world-space radar `Quad`, and clickable landmark `Marker` + `Label` pins.
  - Scrolling the radar canvas adjusts zoom; a paired click on the radar or on
    a 3D pin calls click-gated `host::request_camera_focus` to smoothly fly the
    camera there.

### 2. `builtin:image-morph` (Pure Wasm)
- **Files**: `plugins/image-morph/spatial-plugin.toml`,
  `plugins/image-morph/viewer-guest/src/{lib.rs, panel.rs}`,
  `plugins/image-morph/viewer/image-morph.wasm`.
- **Runtime**: `runtime = "wasm"`, with `viewer_morph`.
- **Surfaces**: `ui` + `pixel_buffer`.
- **How it works**:
  - `panel.rs` turns the morph's status into a widget tree and nothing else:
    the target's preview and name, how to frame it, **Morph**, **Stop** and
    **Restore layout** as they apply, plus a likeness meter for stills.
    The viewer displays video progress on the playback strip.
  - Every event reads `morph::get_status()`. The panel
    only rebuilds when its contents change. The status reports whether the
    selected item can be the target, so the plugin needs no `viewer_scene_read` permission.
  - Clicks call the matching `morph` command. Errors the viewer meets later,
    such as an unreadable file, come back as the status's notice.

### 3. `builtin:scenery` (Pure Wasm)

The [Scenery guest](../plugins/scenery/viewer-guest/src/lib.rs) builds
a compact side panel from the five availability flags. It requests only
`viewer_ui`, `viewer_input` and `viewer_scenery`. The packaged component
and its SHA-256 digest live in [plugins/scenery](../plugins/scenery).
It starts disabled. The viewer's **Pause → Scenery** screen works independently.

### 4. `builtin:catalog-inspector` / `catalog-lens` (Hybrid)
- **Files**: `plugins/catalog-inspector/spatial-plugin.toml`,
  `plugins/catalog-inspector/viewer-guest/src/{lib.rs, lens.rs}`,
  `plugins/catalog-inspector/viewer/catalog-lens.wasm`.
- **Runtime**: Hybrid `runtime = "rust"` backend + `[[viewer_modules]]`
  (`id = "catalog-lens"`).
- **Surfaces**: `ui` + `pixel_buffer`.
- **How it works**:
  - Declares `viewer_plugin_http = [{ prefix = "/catalog/summary", methods = ["GET"] }]`
    as a strict subset of `catalog-inspector`'s `http_routes`.
  - On `init()`, `SceneChanged`, or clicking **Refresh**, the guest issues
    `host::request_plugin_http(Get, "/catalog/summary", None)`.
  - The viewer bridge proxies the request through
    `GET /viewer-plugins/proxy/catalog-inspector/catalog/summary` and delivers
    the JSON payload back via `BackendHttpResult`.
  - The guest parses total counts, media-type distributions, and facet
    cardinalities using `spatial_viewer_sdk::json`, updates its `Stat` and
    `Badge` widgets, and renders a live `240 × 96` bar chart into Surface B.
