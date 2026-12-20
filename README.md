# Mixed Media Spatial Renderer

A 3D viewer for large collections of images and videos, built with
[Bevy](https://bevyengine.org/). Every file becomes a billboard placed in space,
and you fly through the collection like a level in a game.

The viewer doesn't decide where anything goes. A small HTTP server tells it
where each file sits, what the axes are called, and which controls to show.
Swap the server and you get a different layout of the same files. Everything
the viewer needs from a server is described in [docs/api.md](docs/api.md).

![Three photographs floating on a lake at sunset, with reflections, mountains and forest around them](docs/screenshots/hero.webp)

![93 landscape photographs arranged by the embeddings plugin: a 3D t-SNE of SigLIP 2 image embeddings snapped to a grid, so night skies, coastlines, cities and mountain lakes each gather together](docs/screenshots/embeddings.webp)

The screenshots come from
[`docs/screenshots/screenshots.toml`](docs/screenshots/screenshots.toml), using
photographs from [Pexels](https://www.pexels.com/license/). The `screenshots`
workflow captures them again after every merge to main and commits the ones
that changed.

## Features

- **Scales to large catalogs.** Tens of thousands of points. Files are decoded
  near the camera first, BC7-compressed before upload, and evicted under a
  VRAM budget you control, not an image count.
- **Images and video.** Videos play in place with sound, seeking, speed
  control, audio and subtitle track selection, and per-file remembered
  settings.
- **Server-described UI.** The server sends a panel of widgets (dropdowns,
  sliders, buttons, text fields, toggles, groups), and the viewer renders it.
  The server decides whether changes apply immediately or as a form submission.
- **Streaming loads.** The server can send the catalog as a series of
  snapshots, so the first files appear while the rest are still being scanned.
- **[Scenery](docs/scenery.md).** Hang a photo behind the scene, surround
  it with a panorama, or float the pictures on a lake with moving reflections,
  shadows, collisions and interactive tools.
- **URL catalogs.** Besides folders, a catalog can take web pages: the server
  groups media by page, fetches original images with gallery-dl on
  supported sites, and uses yt-dlp for videos and streams.
- **Built-in benchmarking.** Records frame times, decode pipeline counters and
  GPU pass timings for the catalog you have open, on your hardware.

## Requirements

- Rust 1.89. `rust-toolchain.toml` selects it automatically under `rustup`.
- A GPU with Vulkan support. The viewer uses Vulkan by default; see
  [docs/design.md](docs/design.md) for why not DX12.
- [FFmpeg](https://ffmpeg.org/) (`ffmpeg` and `ffprobe` on `PATH`), for video
  only. Images work without it.
- For URL catalogs, put [yt-dlp](https://github.com/yt-dlp/yt-dlp) on
  `PATH` for video and browser cookies. Optionally install
  [gallery-dl](https://github.com/mikf/gallery-dl) for image galleries.
  Pages that load more as they scroll need Chrome or Edge.
- Linux builds need `pkg-config`, libclang, and the PipeWire development
  headers. [Live window capture](docs/live_windows.md#platform-support)
  also needs a running PipeWire session and a compatible compositor.

## Quick start

`spatial_host` is the unified plugin host included in this workspace. Build the
host and bundled official plugins (`shapes`, `dimensions`, `url-catalog`, and
`embeddings`), start `spatial_host` writing a private launch token file, and
connect the viewer with `--api-token-file`:

```sh
./scripts/setup_sdks.sh   # idempotent: installs DLSS + Vulkan SDKs & DLSS 5 runtime into .sdks/
cargo build --release -p spatial_host -p spatial-plugin-shapes -p spatial-plugin-dimensions -p spatial-plugin-url-catalog -p spatial-plugin-embeddings
cargo run --release -p spatial_host -- --port 8766 --plugins-dir plugins --write-token-file /tmp/spatial.token
cargo run --release -p spatial_viewer -- --api http://127.0.0.1:8766 --api-token-file /tmp/spatial.token
```

Default `spatial_viewer` builds enable Solari ray tracing and NVIDIA DLSS
(see [DLSS.md](DLSS.md)); pass `--no-default-features` to build without
the NVIDIA SDK.

Open the **Catalog** dropdown and choose **Sources**. Choose
**Add folder** for local media, or pick a plugin source type and choose
**Add source**. Choose **Load selected sources** to open the catalog.
**Stop loading** cancels an active load. **Use current catalog** returns to
the open catalog.

Open **Plugins** in the pause menu to manage the bundled and installed
plugins. Local folders can also open in the built-in grid layout. Use
`Shift+Enter` to add a line break in a multiline plugin field and `Enter`
to commit the edit.
Bundled plugins can be updated from their GitHub releases without updating
the viewer; [docs/plugin_updates.md](docs/plugin_updates.md) describes how
updates, rollback and releases work.

### Embedding layouts

With a `media-index` daemon (protocol v2 binary streaming or v1 fallback)
available on Unix, enable the bundled `builtin:embeddings` plugin in the
**Plugins** panel and configure its socket path or daemon command there. The
socket defaults to `MEDIA_INDEX_SOCKET` or `$XDG_RUNTIME_DIR/media-index.sock`.
Use the control panel to choose a layout, and to highlight, filter, or place
semantic search results across compatible layouts.

- **t-SNE 3D**, **UMAP 3D**, and **PaCMAP 3D** keep similar items together.
  t-SNE is the default when the daemon can fit layouts. PCA shows until the first
  fit is ready. Items that arrive later are placed next to their nearest
  neighbors until the catalog has grown enough to be fitted again, or until you
  press **Refit**.
- **PCA 3D** shows linear principal components, with selectable X, Y, and Z
  components (defaulting to PC1, PC2, and PC3).
- **Text Axes** gives each axis its own source: prompts, a component, or
  **Examples**. Examples are items listed by path, file name, or ID, separated
  by commas. The axis runs from the negative examples to the positive ones, and
  needs no text encoder. **Instruction** tells the daemon how to compare media
  with the prompts. An axis with a single prompt uses the daemon's own scores,
  such as MaxSim with a multi-vector model. When those are not cosines, a file
  the daemon did not score stays in the middle of the axis and is counted under
  **No axis score**.

When the index holds more than one embedding space, **Embedding Space** selects
one of them or a **Weighted mix**. The similarity of two items in a mix is the
weighted mean of their similarities in each space. Prompts and search work only
when the selection includes the space that the daemon embeds text in.

t-SNE, UMAP, PaCMAP, and mixes need a daemon that supports them. With an older
one, PCA stays the default and example axes use the difference between the two
group means.

### URL catalogs

Enable **URL Catalog** in **Plugins**. Open **Catalog** → **Sources**, select
**Web URL**, enter a page address in **URL**, and press `Enter` or
**Add source**. Choose **Load selected sources** to start the crawl. Each
source keeps its own options.

- **Search depth** follows links to other pages of the same site, that many
  levels deep. 0 reads only the page itself.
- A `*` in the URL stands for a page number, as in
  `https://example.com/gallery/page/*`. The server tries **First page**,
  advances by **Page step**, and stops at **Last page** or when a page fails
  or adds no new media. **Max items** caps the number of results.
- **Save videos to disk** downloads each video whole while fetching. Off,
  videos stream: the fetch keeps only each one's thumbnail, length and size,
  and a video plays straight from the web once you start it. Images always
  download.
- **Video quality** caps the resolution yt-dlp picks for streaming and for
  saving, from 360p to 2160p or the best available; 720p by default. A video
  offered only above the cap comes in its smallest format.
- On supported sites, gallery-dl fetches original images. If the tool
  is missing, the server warns once and uses images from the page.
  Both gallery-dl and yt-dlp keep download archives so later fetches skip
  files already on disk. Set their executable paths in the
  `builtin:url-catalog` settings.
- **Pages load more when scrolled** opens each page in a headless browser and
  scrolls it until it stops growing, for infinite feeds.

Web URL imports use your browser's cookies, so sites you are signed in
to show what they show you. The default is the
[Zen browser](https://zen-browser.app/), a Firefox fork; configure the browser
name in `builtin:url-catalog` settings for Firefox or any browser yt-dlp's
`--cookies-from-browser` accepts. Cookies stay isolated inside `url-catalog`
and only go to the site they belong to, and the crawl skips links that look like
they sign you out or delete something. URL catalogs emit `std.hierarchy` facets
so `builtin:shapes` **Folders** and `builtin:dimensions` group items by catalog,
page, and linked page.

Pages often show the pages they link to as tiles: a thumbnail, often with a
clip that plays on hover, as on video sites and galleries. Each tile becomes
one item, its clip when it has one, else its thumbnail, and a page's tiles
form a folder of their own, "· linked pages", beside the page's own media.
The page's own media below 360p (logos, small thumbnails, low-quality
copies) form a third folder, "· low resolution", so the page's folder keeps
what it is about.
Downloads stay in a cache folder, so
loading a catalog again only downloads what is new. Fetching takes a while;
the files appear as they arrive.

Right-click anything a URL catalog fetched for **Download**, which saves a
copy (a streamed video downloads whole at the catalog's quality), and **Copy
source address**. **Settings > Downloads save to** picks where copies go:
your Downloads folder (the default), the catalog cache, or a folder you
choose, each with a folder per site. A saved video plays from the copy from
then on.

A link's tile also offers **Open linked page**, which browses on: the page
the link opens becomes the newest URL catalog, and every page before it
folds into a single folder, so the trail stays at hand without crowding the
new page. Opening a folded page again unfolds it.

Always use `--release`. Debug builds are unoptimized and run far slower.

### Discover

Open **Discover** to review media on a billboard in the scene. In **Pools &
Search**, choose **Add pool**, enter a public URL, and pick a **Crawler**
source (**All**, **gallery-dl**, **yt-dlp**, **Direct HTML**, or **Custom**,
using the local command configured in **Plugins → URL Catalog → Settings**).
Discover runs anonymously without browser cookies.

**Image short side**, **Image megapixels**, and **Video resolution** (`144p`
up to `16K`) are shared draggable sliders in **Pools & Search** that apply to
all pools in a search and filter the Review grid. Drag a slider to **Off** to
disable that minimum. Image megapixels applies only to images.

In **Review**, drag **Tile size** to resize the grid. Hover over a tile for
file details, expand it into the scene, or double-click to bring it in front of
the camera. Minimize returns the card to the gallery. Video cards show a
poster frame. Use **Open in default app** to play the original.

## Controls

`F1` (or **Controls** in the pause menu) lists every control. The list is
built from the same table the viewer reads its input through, so it always
matches what the keys do. It is also where controls are rebound: each has two
slots, which take a key, a mouse button, a combination with `Ctrl`, `Shift`
or `Alt`, or a double-tap, and a held control can be set to toggle instead.
A search box narrows the list, and bindings that get in each other's way are
flagged. Changes are saved as they are made. The defaults:

| Input | Action |
|---|---|
| Right mouse drag | Look around; a crosshair stands in for the pointer at the center of the view |
| `W` `A` `S` `D` | Move and strafe |
| `Space` / `C` | Up / down relative to the view |
| `Shift` | Move 1.5x faster |
| Mouse wheel | Change base speed |
| Arrow keys | Jump to the nearest image along the axis closest to screen-right / screen-up |
| Right `Shift` + up / down | Jump to the nearest image forward / backward |
| Left click | Select a billboard, a closed folder's previews included (click again to deselect, click empty space to clear); open a closed folder elsewhere on its cube |
| Left drag on empty space | Box-select the pictures and closed folders inside the box |
| `Shift` + left click or box | Add to the selection |
| Left drag on a selection | Move the selected billboards and folders |
| `F` | Fit the selection to the screen; double-tap to fit everything |
| `Ctrl+A` | Select every picture and closed folder shown |
| `Ctrl+Z` / `Ctrl+Shift+Z` (or `Ctrl+Y`) | Undo / redo the last arrangement change |
| `Delete` | Delete the selected folders |
| Right click a billboard | Add it to a new folder; for a video also loop, speed, tracks, delays, save frame; open, copy path |
| Right click a folder | Rename, move or delete the folder; show or hide its tag |
| Right click empty space | Create a folder there; undo or redo |
| `K` / `J` / `L` | Play-pause / seek back 5 s / seek forward 5 s, for the video under the pointer, else the selected videos |
| `Escape` | Stop typing, then clear the selection, then the pause menu |
| `H` | Hide or show the interface: panels, axis gizmo and video controls (menus you open still show) |

The panels along the edge of the window:

- **View.** The server's controls and stats, plus a cutaway slider that hides
  everything closer than a given depth so you can see inside dense clusters.
- **Billboards.** Check texture counts, set the **Texture VRAM** budget, and
  adjust **Texture sharpness** while looking at distant images. The slider
  starts at 50% and remembers your choice. Move it right for finer detail or
  left if edges shimmer as you fly. At 0% the viewer uses unbiased mip
  sampling. When the scene includes scores, **Match highlighting** controls
  the color of match outlines and how much unscored images dim. Set it to
  0% to hide the highlighting while keeping the same ranking. You can also
  toggle growth under the pointer and show coordinates in each axis's color.
- **Folders.** How many folders the scene has and how many are open, with
  **Open all** and **Close all**, and which parts of a folder show: its tag
  (a folder's right-click menu can override this for that folder), the
  minimize icon of an open folder, and the cube's background. With all three
  off a folder shows only while it is selected or something is dragged over
  it, and still takes clicks where its cube stands. All three are kept
  between sessions.
- **Search.** Finds images by file name as you type. **Select shown** selects
  the matches the scene shows; **Next** (or `Enter`) flies to the next match,
  opening the folders it is in.
- **Undo** and **Redo** for everything you arrange by hand: moves, new,
  renamed and deleted folders.
- **Navigation.** Movement stats and base speed.
- **Developer > Debug tools.** Catalog benchmark; see [docs/benchmarking.md](docs/benchmarking.md).

Images a server groups together (for example, every image sharing a
coordinate) show as a **folder**: a grey cube holding small previews of a few
of them. A tag hangs from its lower left corner, as you see the cube: a badge
counting its images, and its name, which is the coordinate everything in it
shares along each axis, in that axis's color (a name you give it is white).
A closed folder grows a little under the pointer, as images do, except while
the pointer is on one of its previews: that preview is what a click selects.
Click the cube anywhere else to open it: it grows to hold all its images, turns see-through,
and pushes its neighbours aside. An open folder takes no clicks, so everything
inside and behind it stays reachable; the close icon at its upper right corner
closes it. Clicking a folder's tag selects the folder without opening or
closing it, ready to drag; `Shift` + click adds it to the selection.

Folders are yours to rearrange. Drop an image or a folder into a folder's cube
and it joins that folder; drag it out and it stays where you left it. Make new
folders from the right-click menu, inside other folders too: a folder inside
another moves with it and shrinks into it when it closes. Deleting a folder
moves what it held up a level, into the folder around it or out of every
folder; a server's folder deleted in place leaves its images where the layout
had them. The viewer remembers what you arranged for each catalog and view,
and brings it back when you load that view again. **Reset layout** in Catalog
options forgets it and lays the view out as it first opened, with every
folder closed and the camera back at its starting view; **Undo** brings the
arrangement back. It also remembers where you left the camera in each view
(position, direction and base speed) and puts it back there when the view
loads; **Remember camera position per catalog** in **Settings** turns that
off.

The axis gizmo at the bottom shows orientation and the server's axis names.
Click a face to snap the camera to that axis.

**Animations** in the pause menu turns the viewer's animations off, all at
once or one by one, and scales how long they take (above 1x is slower):
hover growth (of images and closed folders), images sliding to new places,
images sliding in and out of folders, folder cubes opening and closing, camera flights to what `F` or search fits, and a video's control
strip following the part of the video on screen. An animation turned off
jumps straight to where it ends; a strip that does not follow the view stays
put along its video's bottom edge. Moving the view, and billboards turning to
face it, are not animations. The settings are kept between sessions.

### Graphics

**Pause → Settings → Graphics** shows the active GPU and lighting mode.
Adjust **Render scale**, **Raster shadow maps** and **Solari ray-traced
lighting** here. Solari lights terrain in billboard mode and works with
shadow maps off. Integrated GPUs use raster lighting. DLSS options remain
in **Pause → Experimental**.

### Scenery

In **Pause → Scenery**, pick **Sunset** and try **Horizon** for a low view
across the water. Right-click a picture to toss it, set it alight, douse it
or send out a ripple. **Restore** puts pictures back in their original
layout and clears the flames. **Return** takes the camera back.

Enable **Scenery** in **Plugins** for a quick-access panel while flying.
The [scenery guide](docs/scenery.md) covers custom backgrounds, lighting,
gravity, Solari and Ray Reconstruction.

### Image Morph

Enable **Image Morph** in **Plugins**. Choose an image or local video with
**Choose file…**, **Use selected**, or **Use as morph target** in an item's
right-click menu. Pick **Whole image** or **Fill screen**, then press **Morph**.

For a still, the images fly into place and keep improving the picture from
the starting viewpoint. You can fly around the result. **Morph from here**
fits it again from your new viewpoint.

For a video, the catalog forms each frame in turn and follows the camera as
you move. Move the pointer to reveal the video strip. Click the speaker to
mute, hover over it to adjust volume, or drag the timeline to seek. **K**
plays or pauses the morph. **J** and **L** seek back and forward five seconds.
Right-click the strip for looping, speed, audio track and audio delay.

Sound waits for the first fit and slows with the picture if a fit runs late.
A clip loops by default. With **Loop** off, it pauses on the last frame.
Press **K** to replay or drag the timeline to another frame.
**Morph from here** restarts the clip. **Stop** silences it and freezes the
arrangement. **Restore layout** brings everything back. The saved layout
never changes.

Choosing a target reads the catalog's colors, which can take minutes on a slow
disk. A still starts matching as colors arrive. Video waits for the colors
before the first frame. The viewer caches them for next time.

## Command-line options

```text
--api <URL>                  Server base URL [default: http://127.0.0.1:8765]
--control <ID=VALUE>         Initial value for a server control, repeatable
--limit <COUNT>              Maximum points to load [default: 10000]
--texture-budget-mib <MIB>   VRAM for resident textures [default: 6144]
--image-concurrency <COUNT>  Concurrent decode workers [default: 12]
--max-texture-side <PX>      Cap on decoded texture size; 0 = source [default: 0]
--max-video-fps <FPS>        Cap on video playback rate [default: 60]
--scenery <SCENE>            off, sky, lagoon, sunset, alpine, midnight or blood-moon
--background-image <PATH>    Stationary picture covering the view
--panorama <PATH>            Equirectangular 360° background
--gravity <VALUE>            Enable physics, from -20 to 40 world units/s²
--solari                     Request ray-traced landscape lighting
--benchmark <SECONDS>        Benchmark the catalog once loaded, write a report, exit
```

`cargo run --release -p spatial_viewer -- --help` prints the full
descriptions.

## Writing a server

A backend serves `GET /health`, `POST /catalog/stream`, `POST /projection`, and
optional plugin/source/action endpoints. [docs/api.md](docs/api.md) describes
the contract, and [`crates/spatial_host`](crates/spatial_host) implements the
unified plugin host. The wire types live in [`crates/spatial_api`](crates/spatial_api)
and [`crates/spatial_plugin_protocol`](crates/spatial_plugin_protocol).

## Workspace layout

| Crate / Directory | Purpose |
|---|---|
| `spatial_viewer` | The viewer binary: rendering, decoding, video, input |
| `spatial_viewer_ui` | Panels, menus, dynamic sources, Plugins UI, Schema v2 controls |
| `spatial_api` | HTTP client and wire schema shared by viewer and host |
| `spatial_plugin_protocol` | Framed JSON-RPC + binary IPC, manifests, lockfiles, panel AST |
| `spatial_host` | Unified Rust plugin host, catalog, composer, package manager |
| `spatial_sdk` | Rust plugin SDK |
| `spatial_luau_worker` | Sandboxed Luau plugin runtime (`spatial_host --lua-worker`) |
| `spatial_geometry` | Engine-free geometry helpers |
| `spatial_morph` | Works out how a catalog's images make up another image |
| `plugins/{shapes,dimensions,url-catalog,embeddings}` | Bundled, individually disableable official plugins |
| `sdk/{python,go,conformance}` | Zero-dependency Python/Go SDKs and shared conformance suite |

`tests/performance` holds a harness that runs several viewer processes
against synthetic catalogs and compares frame-time statistics to a baseline.

## Further reading

- [docs/api.md](docs/api.md): the server contract
- [docs/design.md](docs/design.md): how decoding, scheduling, compression and
  drawing work, with the measurements behind each choice
- [docs/benchmarking.md](docs/benchmarking.md): the in-app benchmark

## License

[MIT](LICENSE)
