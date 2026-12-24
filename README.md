# Mixed Media Spatial Renderer

Fly through a collection of images and videos in 3D. Open local folders or
web pages, arrange the media by metadata or visual similarity, and play
videos in place. The [Bevy](https://bevyengine.org/) viewer draws each item
as a flat surface called a *billboard*.

The included **Spatial Host** builds the catalog and supplies layouts, axis
labels and controls over a local HTTP API. Switch layouts in the viewer,
then drag items into your own groups. The viewer remembers your changes
for each catalog and view.

[Quick start](#quick-start) · [Controls](#controls) · [Discover](#discover) ·
[Plugins](#plugins) · [Command-line options](#command-line-options) ·
[Viewer API](docs/api.md)

![Three photographs floating on a lake at sunset, with reflections, mountains and forest around them](docs/screenshots/hero.webp)

![93 landscape photographs grouped by visual similarity in a 3D grid, with clusters of night skies, coastlines, cities and mountain lakes](docs/screenshots/embeddings.webp)

The second scene uses t-SNE on SigLIP 2 embeddings with **Even grid** and
**Tight neighbors**. The [screenshots workflow](.github/workflows/screenshots.yml)
recreates both scenes from [these settings](docs/screenshots/screenshots.toml)
and [Pexels photographs](https://www.pexels.com/license/) on pushes to `main`.

## Features

- **Large catalogs.** Items appear as the host scans. The viewer streams
  small tiles for distant images and loads more detail as you approach.
  You set the texture memory budget and the size of the disk cache.
- **Media playback.** Play videos with sound, seek, change speed and choose
  audio and subtitle tracks. The viewer remembers settings per file.
- **Layouts and search.** Start with a grid, arrange files into shapes or
  along metadata axes, or use [embeddings](#embedding-layouts) to group
  similar items and search by meaning.
- **Web media.** [URL catalogs](#url-catalogs) load pages into the scene.
  [Discover](#discover) lets you review search results before saving them
  to a local folder.
- **[Live windows](docs/live_windows.md).** Place applications alongside
  your media on Windows and supported Linux Wayland desktops.
- **[Scenery](docs/scenery.md).** Hang a photo behind the scene, surround
  it with a panorama, or float the pictures on a lake with moving reflections,
  shadows, collisions and interactive tools.
- **[Viewer plugins](docs/viewer_plugins.md).** Add a minimap, inspect the
  catalog, or turn the collection into a still or moving mosaic with
  [Image Morph](#image-morph).
- **[Benchmarking](docs/benchmarking.md).** Measure frame times, media
  decoding and GPU passes for the catalog you have open.

## Requirements

- Git and Rust 1.89. `rustup` reads [rust-toolchain.toml](rust-toolchain.toml)
  automatically. The launcher also needs **Python 3.12 or newer**.
- A GPU and driver supported by Bevy. The viewer allows Vulkan, Metal and
  OpenGL by default. See [rendering notes](docs/design.md) for the DX12
  caveat.
- On Windows, use an x64 MSVC developer shell with LLVM/Clang available
  for the default build.
- On macOS, install the Xcode Command Line Tools and use the
  [build without Solari and DLSS](#build-without-solari-and-dlss).
- On Linux, install the development packages used by [CI](.github/workflows/ci.yml).
  On Ubuntu you can install them with APT.

  ```sh
  sudo apt-get install build-essential pkg-config libclang-dev libpipewire-0.3-dev \
    libasound2-dev libgbm-dev libudev-dev libwayland-dev libxkbcommon-dev
  ```

For video, put [FFmpeg](https://ffmpeg.org/) (`ffmpeg` and `ffprobe`) on
`PATH`, or let the viewer [install it](#optional-components). For web sources,
[yt-dlp](https://github.com/yt-dlp/yt-dlp) handles video and browser cookies,
[gallery-dl](https://github.com/mikf/gallery-dl)
handles supported image galleries, and Chrome or Edge handles pages that
load more as you scroll. Local images work without these tools.

## Quick start

Install the [requirements](#requirements), then choose one of the builds
below. Run its commands from the repository root in one terminal. Replace
`python3` with the name of your Python 3.12+ interpreter if needed, such
as `python` on Windows or `python3.12` on macOS.

### Default build on x86-64 Linux and Windows

```sh
python3 scripts/setup_sdks.py --no-models
python3 scripts/launch_viewer.py host
```

The first command installs the build-time DLSS SDK and Vulkan headers in
`.sdks/`. Run it once. Omit `--no-models` to also install the optional
[DLSS 5 runtime and models](DLSS.md).

The [launcher](scripts/launch_viewer.py) builds the host, viewer and native
plugins in release mode, stages the bundled plugins, and connects the viewer
to the host with a temporary token file. It tries `127.0.0.1:8765`, picks a
free port if needed, and stops the host when you quit. On subsequent runs,
add `--no-build` to reuse the binaries.

With [GNU Make](https://www.gnu.org/software/make/), `make setup` and
`make run` do the same, and `make build` only builds. On macOS, use the
build below instead. The [Makefile](Makefile) lists the other targets. To
always load a plugin of yours, put `PLUGINS = path/to/plugin` in `local.mk`,
which Git ignores.

### Build without Solari and DLSS

Use this build on macOS or if you want to skip the NVIDIA and Vulkan SDKs.
Keep `--no-build` on subsequent launches so the launcher uses these binaries.
Repeat the Cargo command after source changes.

```sh
cargo build --locked --release --no-default-features -p spatial_viewer -p spatial_host -p "spatial-plugin-*"
python3 scripts/launch_viewer.py host --no-build
```

### Open a catalog

1. On first launch the sources screen opens automatically. To return to it,
   expand **Catalog** and choose **Sources**.
2. Choose **Add folder** for local media. For a quick offline test, select
   [`docs/screenshots`](docs/screenshots) to load the two images above.
   For a plugin source, pick a **Source type**, fill in its fields and
   choose **Add source**.
3. Choose **Load selected sources**. You can **Stop loading** while a scan
   runs or **Use current catalog** to return to the open scene.
4. Under **Catalog → View → Layout**, try **Grid**, **Shapes** or
   **Dimensions**. Right-drag to look around, move with `W A S D`, and
   press `F` to fit the whole scene.

The viewer reopens saved folders and web pages on startup. The
[Animal demo](#url-catalogs) requires an explicit load. Press `Esc` and
choose **Plugins** to enable plugins and change their settings. In multiline
plugin fields, `Shift+Enter` inserts a line break and `Enter` commits the edit.

### Optional components

FFmpeg and [media-index](#embedding-layouts) are optional. When a video or the
Embeddings layout first needs one that is missing, the viewer asks whether to
install it and shows the exact command. Nothing runs until you press
**Install**. **Not now** is remembered. **Menu → Settings → Components** lists
both at any time and looks for them again. Once media-index is installed, a
button there lets the Embeddings plugin start it.

| Component | Windows | macOS | Linux |
|---|---|---|---|
| FFmpeg | winget | Homebrew | `pacman`, `apt-get`, `dnf` or `zypper`, after your system's password prompt |
| media-index | Not available | No supported install | [uv](https://docs.astral.sh/uv/), without a password |

Elsewhere, or when the installer itself is missing, the screen shows the command
to copy or the page to get it from.

## Catalogs and layouts

Spatial Host scans local folders recursively and watches for changes while
the catalog is open. Enabled plugins can bring in other file types, including
audio and documents. Files without a visual preview appear as labeled tiles.

Start with the built-in **Grid**. The **Shapes** plugin offers a sphere,
cube, ring and spiral, plus a **Folders** layout that groups files by source.
**Dimensions** lets you choose an attribute for each axis, such as creation
time, media length or hierarchy.

### Embedding layouts

On Linux, the viewer can [install media-index](#optional-components) and set up
the plugin. To do it yourself on Unix, install
[media-index](https://github.com/poipoi300/media-index) and open
**Pause → Plugins → Embeddings → Settings**. Enter `media-index`
in **Daemon command** to let the plugin start it. For an existing daemon,
set **Socket path** or pass `--media-index-socket PATH` to the launcher.
**Automatic indexing** defaults to **When idle**.

With no explicit socket path, the plugin uses `MEDIA_INDEX_SOCKET`, then
`$XDG_RUNTIME_DIR/media-index.sock`, then `media-index/media-index.sock`
under `$XDG_CACHE_HOME` or `~/.cache`, depending on which variables are set.

Choose **Embeddings** under **Catalog → View → Layout**. Set **Dimensions**
to **1D**, **2D** or **3D** and choose a **Sampler**. Blank axes follow
the sampler. You can give individual axes a different source.

- **t-SNE**, **UMAP** and **PaCMAP** keep similar items together. When the
  daemon supports these fits, t-SNE is the default. The viewer shows PCA
  until the first fit is ready. New items appear beside similar ones until
  the catalog grows enough for another fit or you press **Refit**.
- **PCA** uses the first principal components by default. Pick a specific
  component such as **PC2** in an axis's source menu to change it.
- **Text** lets you describe either or both ends of an axis. When available,
  **Instruction** tells the daemon how to compare media with the prompts.
  A single prompt uses the daemon's own scores, such as MaxSim. For
  non-cosine scores, an unscored file stays in the middle of the axis and
  counts toward **No axis score**.
- **Examples** runs an axis from negative to positive examples without a
  text encoder. Enter comma-separated paths, file names or IDs, or use
  an item's right-click menu to assign it to a pole.

**Even grid** snaps the projection to a grid. Choose **Projection** or
**Tight neighbors** to control the order. In **Semantic Search**, enter a
**Query** and press **Apply** to highlight, filter or place results across
compatible layouts.

When the index holds multiple embedding spaces, choose one under **Embedding
Space** or use a **Weighted mix**. A mix uses the weighted mean of each
space's similarity scores. Include the daemon's text space to use prompts
and search. Older daemons default to PCA and may lack support for mixes.

### URL catalogs

For a sample catalog, choose **Catalog → Sources → Web URL → Animal demo**,
then **Add source** and **Load selected sources**. Only an explicit load
starts or resumes the download. The demo searches DuckDuckGo Images for
35 different animals, with up to 35 results each and a target of 1,000
distinct photos. It keeps small images unchanged and resizes larger ones
to 512 pixels on the long edge, saving them as lossless PNGs. Later loads
reuse the cached images. If DuckDuckGo asks for verification, complete
it in the temporary Chrome or Edge window. The demo uses a fresh profile.

To import a web page, choose **Catalog → Sources → Web URL → Web page**.
If **Web URL** is missing, enable **URL Catalog** in **Pause → Plugins**.
Enter a page address in **URL**, press `Enter` or choose **Add source**,
then **Load selected sources**. Each source keeps its own options.

**Browser cookies** starts at **Plugin default**, which uses
[Zen](https://zen-browser.app/) until you change it. Choose **Signed out
(no cookies)** to fetch a page anonymously, or select a browser to use
its signed-in session. Set the default browser and the paths to yt-dlp
and gallery-dl under **Pause → Plugins → URL Catalog → Settings**.

- **Search depth** sets how many levels of same-site links to follow.
  Set it to 0 to read just the page itself.
- A `*` in the URL stands for a page number, as in
  `https://example.com/gallery/page/*`. The server tries **First page**,
  advances by **Page step**, and stops at **Last page** or when a page fails
  or adds no new media. **Max items** caps the number of results.
- Videos stream on playback by default. **Save videos to disk** downloads
  them during the crawl. **Video quality** caps the height for both at
  720p by default. Choose a cap from 360p to 2160p or **Best available**.
  If every format exceeds the cap, yt-dlp picks the smallest.
- **Pages load more when scrolled** opens a headless browser and scrolls
  until the page stops growing.

Images download as the crawl runs. The plugin uses gallery-dl for originals
on supported sites and can also read images directly from the page. The
cache and download archives let later loads reuse files already on disk.

Choose **Shapes → Folders** or the **Hierarchy** axis in **Dimensions** to
group results by page. A page's link previews appear under **· linked pages**.
Each preview uses the hover clip when available, otherwise the thumbnail.
Media with a short side under 360 pixels goes under **· low resolution**.

Right-click a web item to **Copy source address**, **Open source page** or
**Download** a copy. **Pause → Settings → Downloads** lets you choose your
Downloads folder, the catalog cache or a custom folder. Downloading a
streamed video saves the full video at the catalog's quality and subsequent
playback uses the copy.

On a link preview, **Open linked page** loads the next page into the scene
and folds earlier pages into folders. Right-click empty space and choose
**Back to previous sources** to go back.

### Discover

Choose **Catalog → Discover images…** or right-click empty space and choose
**Discover images…**. If the command is missing, open a catalog with a
crawler enabled, such as **URL Catalog** in **Pause → Plugins**.
Use the drag bar to move the default **3D in-world** gallery. To pause
the scene while you review, switch to **2D overlay** in
**Pause → Settings → Behavior**.

1. In **Pools & Search**, enter a public URL in the **Add pool** form.
   Use `{query}` for search terms and `*` for page numbers, as in
   `https://example.org/search?q={query}&page=*`. You can also enable
   an existing source under **From this catalog**.
2. Choose a **Crawler** and click **Add pool**. **All** tries gallery-dl,
   yt-dlp and then **Direct HTML**. Pick one explicitly or choose **Custom**
   to run the command configured in **URL Catalog → Settings**. Discover's
   built-in crawlers run without browser cookies.
3. For pools with `{query}`, enter terms in **Search for**. The minimums
   default to 1,024 px for **Image short side**, 1.5 MP for **Image
   megapixels** and 480p for **Video resolution**. They apply to all
   enabled pools and the **Review** grid. Adjust the sliders or drag to
   **Off** before choosing **Start search**.
4. In **Review**, adjust **Tile size**, click tiles to keep them, or
   `Shift`-click to select a range. Double-click to bring a card in front
   of the camera in 3D or preview it in the 2D overlay. **Return to Discover**
   sends a card back to the gallery. Video cards show a poster frame.
   Choose **Open in default app** to play the original.
5. Choose a writable local folder under **Save to**. Add a folder in
   **Sources** if the list is empty. Press `Ctrl+Enter` to save your
   selection. **Saving discards all unselected items in the review batch,
   including hidden ones.** Spatial Host offers **Undo discard** for 60
   seconds or until you save or discard another batch.

With a compatible embedding provider, right-click an eligible image and
choose **Find similar images…** to open **Target**. Aim the search relative
to that image, then use **Rank by target** to sort the results. You can
search and review without a target.

## Controls

Press `F1` or open **Pause → Controls** to search the bindings, see conflicts
and rebind actions. Each rebindable action has two slots that accept keys,
mouse buttons, modifier combinations and double-taps. Held actions can also
work as toggles. Changes are saved immediately.

**Right-drag looks around anywhere the 3D scene is live**, including over
panels, video controls, live windows and the Discover gallery, even while
holding the left button. A crosshair replaces the pointer while you look.
Release the right button without dragging to open a menu or trigger the
surface's secondary action. Fullscreen menus and the 2D Discover overlay
pause camera look.

| Default input | Action |
|---|---|
| `W` `A` `S` `D` | Fly forward, strafe left, fly backward, strafe right |
| `Space` / `C` | Move up / down relative to the view |
| `Shift` | Triple movement speed |
| Mouse wheel | Change base speed, or push and pull a selection while dragging |
| Arrow keys | Jump to the nearest image along the axis closest to screen-right or screen-up |
| Right `Shift` + up / down | Jump forward / backward through the scene |
| `[` / `]` | Fly to the previous / next scored match |
| Left click | Select an item, click it again to deselect, or click empty space to clear |
| Left drag | Box-select from empty space or move the selection from a selected item |
| `Shift` + click or box | Add to the selection |
| `Ctrl+A` | Select all visible images, closed folders and live windows |
| `F` | Fit the selection to the screen, or everything with nothing selected. Double-tap always fits everything |
| `Ctrl+Z` / `Ctrl+Shift+Z` or `Ctrl+Y` | Undo / redo an arrangement change |
| `Delete` | Remove selected folders and live windows from the scene |
| `K` / `J` / `L` | Play or pause / seek back 5 seconds / seek forward 5 seconds on the hovered video or selected videos |
| Right `Ctrl` | Take keyboard focus back from a live window |
| `Esc` | Leave a text field, clear the selection, open the pause menu or step back through menus |
| `H` | Hide or show panels, the axis gizmo and video controls |

Right-click a billboard to see its dimensions, format and size, open the
file, copy its path or add it to a new folder. A file that can't be opened has
a **FAILED** card with the reason. Its menu has the full error, **Copy error**
and **Try again**. The video menu also offers looping, speed, tracks, delays and
**Save frame as PNG**. Right-click empty space to create a folder there,
undo or redo.

### Panels

- **Catalog** contains **Sources**, **Discover images…** when available,
  layout controls and stats. Use the depth slider to hide nearby items and
  see inside dense clusters.
- **Billboards** shows texture counts and controls **Texture VRAM**, **Disk
  cache**, **Facing axis**, grid snapping, hover growth and coordinates.
  **Texture sharpness** starts at 50%. Raise it for distant detail or lower
  it if edges shimmer. At 0% the viewer uses unbiased mip sampling. In scored
  views, **Match highlighting** controls outlines and dimming. At 0% the
  ranking stays in effect with the highlighting off.
- **Folders** shows folder counts and offers **Open all** and **Close all**.
  You can hide tags, minimize icons and backgrounds independently. Hidden
  cubes still take clicks and appear when selected or dragged over.
- **Search** finds files and folders by name as you type. A scene folder is
  one match, fitted and selected without opening it. A folder on disk matches
  the images in it. **Select shown** selects visible matches. **Next** or
  `Enter` flies to the next match and **Previous** to the one before, opening
  the folders they are in.
- **Navigation** sets the base speed with a slider, which follows the mouse
  wheel. Use **Focus nearest image** or **Jump to next cluster** to get your
  bearings.
- **Developer** includes the [catalog benchmark](docs/benchmarking.md).

Click a face of the axis gizmo to snap the camera to that axis. Click the
same face again to look from the opposite direction.

### Folders and saved views

A closed folder is a cube with previews, a name and an item count. Click a
preview to select that item, the tag to select the folder, or the rest of
the cube to open it. An open folder lets clicks through to its contents.
Use the icon at the upper right to close it.

Drag an item or folder into a cube to nest it, or drag it out again. Nested
folders move with their parent. Right-click a folder to rename, move or
delete it, or override its tag visibility. Deleting a folder moves its
contents up one level and leaves the files on disk.

The viewer saves arrangements and the camera's position, direction and base
speed per view. **Catalog → Sources → Reset layout (as first opened)**
restores the initial arrangement and camera with all folders closed.
**Undo** brings back your arrangement. To stop restoring the camera, turn off
**Remember camera position per catalog** in **Pause → Settings → Session**.

### Live windows

Open **Pause → Windows** and choose **Pin ahead** to place a window in the
scene or **Add to screen** to dock it. Drag the bar below a window to move it.
Where input is supported, click inside to give the app the keyboard and tap
right `Ctrl` to take it back. Removing a window leaves the application running.

On Windows you can capture and interact with desktop windows. On Linux,
the built-in Wayland session can launch apps directly. Capture and input
for existing windows depend on the compositor. Live windows are unavailable
on macOS and X11. See [platform support and setup](docs/live_windows.md#platform-support).

## Appearance and playback

Hover over a video to reveal its controls. Drag the timeline to seek, click
the speaker to mute, or hover over it to adjust the volume. The viewer
remembers playback positions by default. To start videos from the beginning,
turn off **Remember playback position** under **Pause → Settings → Session**.

**Pause → Animations** lets you disable transitions together or individually
and adjust their duration. Values above 1× slow them down. The switches cover
hover growth, rearranging, folders opening and closing, camera flights and
the video control strip following the visible part of a video.

### Graphics

The [three image tiers](docs/design.md#billboard-texture-tiers-and-sharpness)
share the **Texture VRAM** budget. **Base** uses 128×128 tiles, **Mid** uses
512×512 tiles and **Hero** uses the source resolution up to the texture
limit. The viewer uses BC1 for Base and BC7 for Mid and Hero on supported
GPUs, with an RGBA8 fallback. Only Base tiles use the disk tile cache.

**Pause → Settings → Graphics** shows the active GPU and lighting mode.
Adjust **Render scale**, **Raster shadow maps** and **Solari ray-traced
lighting** here. Solari lights terrain in billboard mode and works with
shadow maps off. Integrated GPUs use raster lighting.

The default build includes Solari and [NVIDIA DLSS](DLSS.md). Both start
off. On a supported RTX GPU with Vulkan, configure DLSS in
**Pause → Experimental**. Enable **Whole-view HDR** to use DLSS with
billboards or to use Ray Reconstruction.

The experimental **Gaussian splats** renderer requires GPU support for
64-bit atomic min/max operations. Run
`cargo run --locked --release -p spatial_splat_encode -- --catalog PATH`
to write a `.splat` file beside each local image. The encoder skips files
that are already current. To try one image first, replace `--catalog PATH`
with `--image FILE`. Switch renderers in **Pause → Experimental** or pass
`--renderer splats`.

### Scenery

In **Pause → Scenery**, pick **Sunset** and try **Horizon** for a low view
across the water. Right-click a picture to toss it, set it alight, douse it
or send out a ripple. **Restore** puts pictures back in their original
layout and clears the flames. **Return** takes the camera back.

Enable **Scenery** in **Plugins** for a quick-access panel while flying.
The [scenery guide](docs/scenery.md) covers custom backgrounds, lighting,
gravity, Solari and Ray Reconstruction.

### Image Morph

Enable **Image Morph** in **Pause → Plugins**. Choose an image or local video with
**Choose file…**, **Use selected**, or **Use as morph target** in an item's
right-click menu. Pick **Whole image** or **Fill screen**, then press **Morph**.

For a still, the images fly into place and keep improving the picture from
the starting viewpoint. You can fly around the result. **Morph from here**
fits it again from your new viewpoint.

For a video, the catalog forms each frame in turn and follows the camera as
you move. Move the pointer to reveal the video strip. Click the speaker to
mute, hover over it to adjust volume, or drag the timeline to seek. `K`
plays or pauses the morph. `J` and `L` seek back and forward five seconds.
Right-click the strip for looping, speed, audio track and audio delay.

Sound waits for the first fit and slows with the picture if a fit runs late.
A clip loops by default. With **Loop** off, it pauses on the last frame.
Press `K` to replay or drag the timeline to another frame.
**Morph from here** restarts the clip. **Stop** silences it and freezes the
arrangement. **Restore layout** brings everything back. The saved layout
never changes.

Choosing a target reads the catalog's colors, which can take minutes on a slow
disk. A still starts matching as colors arrive. Video waits for the colors
before the first frame. The viewer caches them for next time.

## Command-line options

Put launcher options before `--` and viewer options after it. This example
reuses a release build with a smaller texture budget and the Sunset scene.

```sh
python3 scripts/launch_viewer.py host --no-build -- --texture-budget-mib 2048 --scenery sunset
```

`python3 scripts/launch_viewer.py --help` lists launcher options. Use
`--port` to require a specific free port, `--path-plugin DIR` to add a local
plugin, or `--state-dir DIR` to change where the **host** stores its state.
The viewer keeps its own settings, last sources and arrangements separately
in the per-user `spatial_viewer` configuration directory.

### Viewer options

Run `target/release/spatial_viewer --help` after building for the full list.
If you set `CARGO_TARGET_DIR`, use its `release` directory for the binaries
in these examples.

The launcher supplies `--api` and `--api-token-file` automatically.
To start in a spiral with **Shapes** enabled, pass
`--control __layout=shapes::shapes --control shapes::shape=spiral`.

| Option | Effect |
|---|---|
| `--api URL` | Set the server address (default `http://127.0.0.1:8765`) |
| `--api-token-file PATH` | Read the launch token from a private file |
| `--control ID=VALUE` | Set an initial server control. Repeat for multiple controls |
| `--limit COUNT` | Limit projected points per page (default 10,000). Spatial Host pages larger catalogs around the camera |
| `--texture-budget-mib MIB` | Set the billboard texture budget (default 6,144 MiB) |
| `--session-vram-budget-mib MIB` | Set an additional texture ceiling for streaming sessions |
| `--tile-cache MODE` | Cache base tiles on disk (`on`, the default) or stream them in memory (`off`) |
| `--tile-cache-mib MIB` | Set the disk cache size from 16 to 1,024 MiB (default 128 MiB, 0 disables it) |
| `--image-concurrency COUNT` | Set the number of local decode workers (default 12) |
| `--max-texture-side PX` | Cap texture dimensions (default 0 keeps source resolution up to the GPU limit) |
| `--max-video-fps FPS` | Limit playback frame rate (default 60) |
| `--scenery SCENE` | Choose `off`, `sky`, `lagoon`, `sunset`, `alpine`, `midnight` or `blood-moon` |
| `--background-image PATH` / `--panorama PATH` | Use a stationary picture or a 360° equirectangular background |
| `--gravity VALUE` | Enable physics with gravity from −20 to 40 world units/s² |
| `--solari` | Request ray-traced terrain lighting |
| `--renderer KIND` | Choose `billboards` (default) or experimental `splats` |
| `--camera X,Y,Z,YAW,PITCH` | Set the camera pose for each loaded view, with angles in degrees |
| `--scenery-time SECONDS` | Freeze the scenery clock for repeatable captures |
| `--screenshot PATH` | Capture the loaded scene and exit |
| `--ui-gallery DIR` | Capture UI pages offline, without an API server |
| `--benchmark SECONDS` | Benchmark the loaded catalog, write a JSON report and exit |

### Run the host separately

After either release build above, start the host from the repository root
in one terminal. The host can find bundled plugin binaries beside its own
executable.

```sh
target/release/spatial_host --plugins-dir plugins --write-token-file target/host.token
```

When the host reports that it is listening, start the viewer in a second
terminal from the same directory.

```sh
target/release/spatial_viewer --api http://127.0.0.1:8765 --api-token-file target/host.token
```

Keep the token file private. The viewer also accepts `SPATIAL_API_TOKEN`
or `SPATIAL_API_TOKEN_FILE` when `--api-token-file` is absent. To use a
different server, run the viewer directly with that server's `--api` URL
and authentication settings.

## Plugins

Manage plugins under **Pause → Plugins**. For the [bundled plugins](plugins),
the launcher builds native binaries and uses the WebAssembly modules checked
into the repository.

| Bundled plugin | Default | What it adds |
|---|---|---|
| [Shapes](plugins/shapes) | On | Geometric layouts and folder grouping |
| [Dimensions](plugins/dimensions) | On | Layout axes based on metadata |
| [Embeddings](plugins/embeddings) | On | Similarity layouts, semantic search and Discover targets |
| [URL Catalog](plugins/url-catalog) | On | Web sources, download actions and Discover crawlers |
| [Catalog Inspector](plugins/catalog-inspector) | Off | [Inspection API](docs/api.md#optional-catalog-inspection) and the Catalog Lens panel |
| [Spatial Minimap](plugins/spatial-minimap) | Off | A top-down map, camera trail and landmark pins |
| [Scenery](plugins/scenery) | Off | A quick-access scenery panel while flying |
| [Image Morph](plugins/image-morph) | Off | Still and video mosaics made from catalog images |

**Check updates** looks for releases of plugins with an `update_source`.
Review permissions before installing. **Rollback** restores the previous
plugin versions. See [plugin updates and releases](docs/plugin_updates.md).

## Writing a server

The [viewer API](docs/api.md) starts with `GET /health`, `POST /catalog/stream`
and `POST /projection`. A simple server can return a single catalog snapshot
and describe its controls in the response. The viewer builds the panel from
those controls and sends changes back to the server. Spatial Host negotiates
[session streams](docs/api.md#session-streams) for incremental changes,
dynamic sources, item actions and plugin management.

To extend the included host, use the [Rust](crates/spatial_sdk),
[Python](sdk/python) or [Go](sdk/go) plugin SDKs. [Viewer plugins](docs/viewer_plugins.md)
can add panels, drawings and 3D overlays with sandboxed WebAssembly modules,
alone or paired with a host plugin.

## Workspace layout

| Directory under [`crates/`](crates) | Purpose |
|---|---|
| `spatial_viewer`, `spatial_viewer_ui`, `spatial_theme` | Bevy renderer, media playback, input, panels and styling |
| `desktop_windows` | Platform window capture and input |
| `spatial_host` | HTTP server, catalogs, layout composition and plugin management |
| `spatial_api` | Viewer HTTP client and shared wire types |
| `spatial_plugin_protocol`, `spatial_sdk`, `spatial_luau_worker` | Host plugin protocol, Rust SDK and Luau runtime |
| `spatial_viewer_sdk`, `spatial_viewer_pack`, `spatial_viewer_sandbox`, `spatial_thread_time` | Build, package and run WebAssembly viewer modules with CPU budgets |
| `spatial_geometry`, `spatial_morph`, `spatial_pca` | Geometry, mosaic fitting and [principal component analysis](docs/pca.md) |
| `spatial_splat`, `spatial_splat_encode` | Gaussian splat file format and encoder |
| `url_catalog` | Web media fetching and caching |
| `spatial_test_support` | Scripts and programs that tests create and run |

For implementation details see the [rendering and loading design](docs/design.md).
The [performance harness](tests/performance) compares synthetic catalogs
against a baseline. The [SDK conformance suite](sdk/conformance) exercises
the plugin protocol across languages.

For live Rust development, see [the Recast workflow](AGENTS.md#live-rust-development).
Only the viewer binary reloads live. Linked crates, the host and plugins
need separate rebuilds.

## License

[MIT](LICENSE)
