# Experimental Gaussian Splats & DLSS

Both the stochastic Gaussian splat renderer and NVIDIA DLSS (Super Resolution
and Ray Reconstruction) are opt-in experimental features. By default,
`spatial_viewer` runs the standard BC7 billboard renderer with no splat GPU
buffers or DLSS passes allocated.

You can toggle either feature at runtime from **Pause → Experimental** or pass
the matching CLI flags (`--renderer splats`, `--dlss <mode>`,
`--dlss-feature sr|rr`, `--dlss5`, `--dlss5-passes <1..=8>`,
`--dlss5-style off|natural|cinematic`, `--dlss5-intensity <0..=1>`,
`--dlss5-temporal on|off`, `--hdr`, `--tonemapping <name>`). Default builds
enable `solari` and `dlss` using the SDKs installed by `./scripts/setup_sdks.sh`
(or `.\scripts\setup_sdks.ps1`). Builds with `--no-default-features` compile
and run normally without the NVIDIA SDK and display exact availability status
inside the Experimental menu.

## Why DLSS needs anything from us

DLSS is not a post-process filter. It reconstructs a high-resolution image from
a *sequence* of low-resolution ones, and to combine those frames it has to know
two things the renderer alone can answer:

- **Where each pixel's surface was last frame** (motion vectors), so it
  accumulates the history of the *same surface point* rather than of the same
  screen position.
- **Where inside each pixel this frame sampled** (jitter), so successive frames
  carry genuinely different sub-pixel information for it to resolve.

Without motion vectors it smears under camera motion; without jitter it has
nothing to reconstruct and degrades to a blur. Both are now produced.

Bevy 0.18's own `Dlss` component cannot be used here: it is
`#[require(DepthPrepass, MotionVectorPrepass)]` and its node reads depth and
motion from `ViewPrepassTextures`, which is filled by *rasterizing meshes*. The
splat renderer draws no meshes — it composites a fullscreen triangle from
compute output — so those prepass textures would be empty. `dlss_wgpu` is
driven directly instead.

## Done (committed, tested)

**Bevy 0.15.3 → 0.18.1.** Needed because `dlss_wgpu`'s oldest release requires
wgpu 26 and 0.15.3 is on wgpu 23. 0.18.1 is the newest version reachable
without also moving the Rust toolchain — Bevy 0.19 needs rustc 1.95 against the
pinned 1.89. Every splat file compiled unchanged across wgpu 23 → 27; the churn
was all in the UI crate.

**Motion vectors.** A `Rg32Float` texture, `SplatTextures::motion`, written by
the resolve pass at all three of its exits. Units are output pixels, pointing
backwards in time (this frame's position → last frame's), which is the
convention DLSS and FSR both expect. Pixels with no valid history — a
disocclusion, or a point behind the previous camera — write zero, which DLSS
reads as "no reprojection available" and handles by falling back to spatial
reconstruction.

The derivation is shared with the temporal accumulator through one `reproject`
function, deliberately: a motion vector disagreeing with the reprojection the
accumulator used would have the two corrections fighting each other.

**Sub-pixel jitter.** An 8-frame Halton (2, 3) sequence, applied as a shear of
the projection matrix rather than a movement of the camera, so it introduces no
parallax. On by default; `--splat-jitter off` for a true A/B baseline.

Motion vectors are computed in **unjittered** space while the history blend
uses the **jittered** matrices. This is not an inconsistency: the history
texture was itself rendered with last frame's jitter, so that is where its
samples are, whereas DLSS is told the jitter separately through
`InJitterOffsetX/Y` and would apply it twice if it were also folded into the
motion. Both matrices are kept in the uniform for this reason.

**A latent 2 GiB crash, found by the smoke test.** The device reports
`max_storage_buffer_binding_size` as 2147483647, an *odd* number; the gaussian
capacity divided into that fits at 2147483646 bytes, but the buffer size is
word-aligned *upwards* afterwards, yielding 2147483648 — one byte over, and
`create_bind_group` rejects it. The budget is now rounded down to a whole word
before dividing, so the later alignment cannot reintroduce it.

Verified: 262 tests pass, the real WGSL compiles against naga
(`cargo run --release --bin shader_compile` in `experiments/atomic_probe`), and
the viewer runs the catalog at **64 fps, p95 33.8 ms** with jitter on versus
64 fps / 34.1 ms with it off — the jitter costs nothing measurable.

Two tests earned their place by catching real defects:
`jitter_shifts_the_projected_image_by_exactly_that_many_pixels` measures the
actual pixel shift rather than inspecting the matrix, and caught a sign error
that would otherwise have shipped — the jitter was mirrored on both axes, which
renders a perfectly plausible picture that samples the wrong sub-pixel positions
and disagrees with the motion vectors. `the_gaussian_buffer_never_exceeds_a_single_binding`
reproduces the 2 GiB crash above from the reported limit alone.

## Prerequisites — done, on this machine

All three are installed and verified. Recorded here because they are not in the
repository and a fresh checkout on another machine needs them again.

| | |
|---|---|
| DLSS SDK | `C:\SDK\DLSS`, git tag **v310.4.0** |
| Vulkan SDK | `C:\VulkanSDK\1.4.357.0` |
| clang | 22.1.8, `C:\Program Files\LLVM` (via `choco install llvm`) |

`DLSS_SDK` is set for the current user; `VULKAN_SDK` was set machine-wide by
the Vulkan installer.

Notes for anyone repeating this:

- **`winget install LLVM.LLVM` fails on this machine** with `0x80072ee7` while
  updating its source. Chocolatey worked. Either gets you the same LLVM build.
- The SDK tag matters. `dlss_wgpu` v2 — the release built against wgpu 27,
  which is what Bevy 0.18.1 uses — expects DLSS SDK v310.4.0, and bindgen is
  version-sensitive.
- **The build must run inside the MSVC developer environment.** `dlss_wgpu`'s
  `build.rs` runs bindgen over NGX's C headers, and clang needs `INCLUDE` set
  to find `wchar.h` and the rest of the UCRT. Without it the build fails with
  `fatal error: 'wchar.h' file not found`, which reads as a missing SDK rather
  than a missing environment. This is not mentioned in NVIDIA's or Bevy's
  instructions.

## Building

Run the idempotent SDK setup script once (works on Linux and Windows;
re-runs skip everything already installed):

```bash
./scripts/setup_sdks.sh         # Linux / macOS
# or on Windows PowerShell:
.\scripts\setup_sdks.ps1
```

This installs NVIDIA DLSS SDK v310.4.0, Khronos Vulkan Headers + `volk`,
and the RTX 40+/50+ DLSS 5 Neural Rendering runtime & weights into `.sdks/`
(referenced automatically by `.cargo/config.toml`). Pass `--ci` to install
only build headers (`DLSS_SDK` + `VULKAN_SDK`) without downloading DLSS 5
model weights.

Then build normally (Solari + DLSS are enabled by default):

```bash
cargo build --release -p spatial_viewer
# Without the NVIDIA SDK:
cargo build --release -p spatial_viewer --no-default-features
```

On Windows (auto-detects `.sdks/`, clang, and MSVC developer environment):

```powershell
.\build.ps1                 # with Solari + DLSS by default
.\build.ps1 -NoDlss         # without DLSS/Solari, for A/B
.\build.ps1 -Run -- --renderer splats --dlss quality
```

### Multi-application DLSS 5 Neural Rendering

DLSS 5 Neural Rendering runs as an optional post-pass controlled from
**Pause → Experimental** or the CLI (`--dlss5 --dlss5-passes 1..=8
--dlss5-style natural|cinematic --dlss5-intensity 0..=1`). Multiple passes
chain sequentially in linear HDR space with per-pass double-buffered
temporal history surfaces and distinct noise seeds, and stack cleanly with
DLSS Super Resolution or Ray Reconstruction. The runtime library is loaded
dynamically only when enabled, using zero idle VRAM while off. Because the
external OpenDLSS-NR engine runs on its own Vulkan device, enabling DLSS 5
performs a synchronous GPU-to-host-to-GPU frame transfer each frame (expect
significantly lower frame rates while active; use it as an opt-in quality /
stylization pass). If you install SDKs to a non-default directory with
`--sdk-dir`, export `DLSS_SDK`, `VULKAN_SDK`, and `SPATIAL_DLSS5_DIR` to
point Cargo and the viewer at that path.

The script finds the DLSS SDK, the Vulkan SDK, clang and vcvars itself, and
builds without DLSS (saying which piece was missing) when any is absent. No
environment setup and no vcvars prefix.

Under the hood it must run cargo inside the MSVC developer environment:
`dlss_wgpu`'s bindgen step needs `INCLUDE` set to find `wchar.h`, and without
it the build fails with an error that reads like a missing SDK.

`DLSS_SDK` is *also* needed at RUNTIME -- NGX loads `nvngx_dlss.dll` from
`$DLSS_SDK/lib/Windows_x86_64/rel`, and without it reports
`FeatureNotSupported`, which is indistinguishable from an unsupported GPU. The
build-time value is baked into the binary and restored at launch if the
variable is unset, so a built viewer needs no environment at all.

## Running

```
--dlss off | dlaa | auto | quality | balanced | performance | ultra-performance
```

Measured on the 270-image catalog at 1600x1000, 8 gaussians/pixel:

| mode | renders at | fps | p95 | gaussians/frame |
|---|---|---|---|---|
| off | 1600x1000 | 44 | 50.3 ms | 11.2M |
| dlaa | 1600x1000 | 55 | 45.3 ms | 10.3M |
| **quality** | **800x500** | **117** | **14.2 ms** | **5.7M** |
| ultra-performance | 533x333 | 178 | 7.3 ms | 3.5M |

**2.7x at quality.** The gain is real because the splat passes ARE the frame
cost: a quarter of the pixels is a quarter of the gaussians (11.2M -> 5.7M).
The whole-view path measures the same absolute frame rates; see "The measured
cost" below.

These numbers are from runs whose output was CONFIRMED on screen, via
`--screenshot`. An earlier table here reported 58 / 127 fps for the same two
modes; those runs were dispatching the full splat workload but DLSS was
upscaling an uninitialised region, so the frame was black. The cost was real
and the speedup held, but nothing was visible -- see the subrect bug below.

`dlaa` renders at full resolution and only denoises, so it costs what native
costs -- it is the honest baseline for judging image quality, since nothing is
being reconstructed from fewer pixels.

Note that DLSS itself picks the same 800x500 for quality, balanced AND
performance at this output size; it only separates them on larger outputs.
Verified directly against the SDK, so it is DLSS's behaviour, not a bug here.

## Temporal accumulation: ours or DLSS's

Under `--dlss`, the resolve pass's own temporal accumulator stands down
(`history_blend` 0 instead of 0.9) and DLSS does the accumulating.
`--splat-history-blend` overrides that either way, which is what makes the two
A/B-able.

The reasoning is that two temporal filters over one jitter sequence disagree by
construction. `accumulate_history` reprojects through the JITTERED
`previous_view_projection`, so a blended pixel is an average of ~10 different
sub-pixel offsets -- mean roughly zero -- while DLSS is told this frame's
specific `InJitterOffset`. The frame DLSS receives no longer honours the offset
it was handed.

**Measured, the tradeoff is not one-sided.** Still frames at 1600x1000,
`--dlss quality`, high-frequency energy in flat regions (lower = less noise) and
the 10-90% width of the billboard silhouette edge (lower = sharper):

| blend | skin noise | hair noise | silhouette width | RMSE vs native |
|---|---|---|---|---|
| **0.0 (default under DLSS)** | 1.19 | 2.80 | **2.32** | 3.71 |
| 0.5 | 0.92 | 2.23 | 2.32 | **3.57** |
| 0.9 (the old behaviour) | **0.61** | **1.48** | 3.27 | 4.01 |
| native, blend 0.9 | 0.91 | 1.76 | 2.03 | -- |

So standing our accumulator down costs about **2x the static noise** and buys a
sharper silhouette. Frame rate is unaffected (120 vs 118 fps; the blend is a
few texture fetches against 5.5M gaussians).

What these stills CANNOT settle is the reported artifact, which is edge wobble
in MOTION -- a still frame has no frame-to-frame signal in it. They do establish
that the change is not free, and that 0.5 is a defensible middle if the noise
reads worse than the wobble.

## HDR is required, tonemapping is not

Routing the WHOLE view through DLSS (rather than just the splat layer) needs an
HDR view target, and this is a hard wgpu constraint rather than a preference.
DLSS writes its output as a STORAGE image. In `wgpu`'s format table
`Rgba8UnormSrgb` -- what a non-HDR `ViewTarget` uses -- allows only
`attachment`, while `Rgba16Float` allows `all_flags`, which includes
`STORAGE_BINDING`. Bevy's own `Dlss` component says the same thing by requiring
`Hdr` and OR-ing `STORAGE_BINDING` into `CameraMainTextureUsages`.

(Our CURRENT splat-layer DLSS path sidesteps this by owning an `Rgba8Unorm`
texture -- no `Srgb` suffix -- which does allow storage. That option disappears
once the destination is the view target, whose format Bevy chooses.)

**HDR alone does not change the look; the tonemapping it engages does.**
Measured at 1600x1000, no DLSS, against the non-HDR render:

| configuration | mean channel RGB | mean abs diff |
|---|---|---|
| non-HDR (today) | 124.5 / 109.2 / 117.4 | -- |
| `--hdr` (default Tony curve) | 112.6 / 98.6 / 105.6 | 14.8 |
| `--hdr --tonemapping none` | 124.6 / 109.2 / 117.4 | 3.9 |

The default curve darkens every channel by ~10%. With `--tonemapping none` the
channel means are unchanged, and the residual 3.9 is *below* the 5.9 measured
between two runs of the IDENTICAL configuration -- it is stochastic splat noise,
not a grade. So HDR can be adopted without re-grading the app.

`--hdr` and `--tonemapping` are flags rather than a silent consequence
precisely so this could be judged live rather than argued about: a screenshot
goes through its own sRGB conversion and is the wrong instrument for a
colour-space question.

## Whole-view upscaling and frame ordering

Stage 2 routes the WHOLE view through DLSS so the meshes stop lagging, and it
works: `--renderer splats --dlss quality --hdr --tonemapping none` renders
images and cubes together, scene mean 127.0 against 126.3 native and 127.2
layer-only. Three defects had to be fixed, none of which reported an error.

### The upscale ran once per CAMERA, swapping the target each time

`DlssUpscaleNode` is a plain `Node` in the `Core3d` sub-graph, and `Core3d` is
run once per 3D camera -- this app has three (the scene camera and two gizmo
overlays). The node's view lookup ignored which view the graph was running
for, so it matched the scene view on every one of those passes.

That matters because each run calls `ViewTarget::post_process_write()`, which
SWAPS the target's two halves. Measured: 184 upscales against 90 composites in
the same run, alternating `src=46,dst=47` and `src=47,dst=46`. An even number
of swaps leaves the frame on the half nothing drew into.

The fix is to key off `graph.view_entity()` and act only for that view --
exactly the restriction `SplatCompositeCamera` already documents for the
composite, which the DLSS node never applied. The layer-only path got the same
guard: a repeat there is wasted work rather than corruption, but it is still
meant to be one encode per frame.

**This is what fixed the mesh artifacts.** Judged live: cubes no longer appear
doubled, faint, or drifting in brightness under motion.

### NGX clears its output, and the view target lacked `COPY_DST`

NGX internally calls `vkCmdClearColorImage` on the DLSS output image. Vulkan
requires `VK_IMAGE_USAGE_TRANSFER_DST_BIT` on any image passed to that call,
and Bevy's `ViewTarget` halves are not created with it, so the clear was
rejected outright:

```
VUID-vkCmdClearColorImage-image-00002
image ... was created with usage TRANSFER_SRC|SAMPLED|STORAGE|COLOR_ATTACHMENT
(missing VK_IMAGE_USAGE_TRANSFER_DST_BIT)
```

### Keeping DLSS inputs and jitter on the same frame

A stationary skyline jumped by about two output pixels between frames in
Quality Ray Reconstruction at 1600×1000. The displacement followed the
difference between consecutive Halton offsets. Disabling jitter hid it.

In wgpu 27, finishing the encoder records the ordinary render passes, compute
passes and copies. The Vulkan integration in `dlss_wgpu` 2 records NGX
immediately through `as_hal_mut`. Sharing an encoder put NGX **before** the
work that produced its inputs. Direct reads saw an empty target. Copying the
inputs to persistent textures appeared to help because NGX could read the
previous frame there, paired with the current frame's jitter.

Both paths now give NGX its own command buffer. Bevy's
`RenderContext::add_command_buffer` orders the scene, guide pass, NGX and
post-processing in one queue submission. Whole-view DLSS reads the current
colour, depth and motion attachments directly. A tracked clear initializes
the destination before the raw Vulkan write so wgpu's first-use clear
cannot erase the result. The layer-only target already starts initialized.
Vulkan memory barriers around NGX evaluation order its transfer clear between
wgpu's shader-scoped image transitions.

The camera keeps its normal jitter. Flat backgrounds and planar reflections
project the sampled ray or surface point into the unjittered source image.
This keeps screen-space detail aligned with the 3D scene.

On an NVIDIA Vulkan device with `DLSS_SDK` and the Khronos validation layer,
this debug test checks for synchronization hazards and reads back solid red
and blue frames before and after resizing. It runs Super Resolution and also
checks Ray Reconstruction when the device supports it.

```sh
cargo test --locked -p spatial_viewer --features dlss --bin spatial_viewer dlss_reads_the_current_frame -- --ignored
```

### Historical timings before the command buffer fix

Re-measured on the 270-image catalog at 1600x1000 with the whole view
upscaled, `VIEWER_SETTLE_FRAMES=200`:

| mode | renders at | fps | p95 |
|---|---|---|---|
| off | 1600x1000 | 58 | 43.7 ms |
| dlaa | 1600x1000 | 54 | 44.5 ms |
| **quality** | **800x500** | **116** | **14.5 ms** |
| ultra-performance | 533x333 | 177 | 7.4 ms |

**2.0x at quality**, and the same absolute frame rates as the layer-only path
(117 / 178 fps) -- the same pixels are rendered, just into a different target.

### Earlier tests of the blank view target

An earlier version of this table recorded most of these as eliminated, but
every one of those tests ran while the swap bug was blanking the whole frame --
so they compared one black screen against another and proved nothing. Re-run
against working plumbing:

| hypothesis | test | result |
|---|---|---|
| splat pixel values (NaN, negative, large) | synthetic red / noise / grid composite | identical output -- **not the values** |
| auto-exposure | same test: exposure cannot map noise and flat red alike | **not exposure** |
| motion vectors | `SPLAT_MOTION_MODE` 0, 1 (zero) and 2 (x-flip) | identical -- **not motion** |
| splat `frag_depth` writes | composite forced to write the far plane | identical -- **not depth** |
| DLSS feature flags | 4 combinations, incl. the layer-only set | identical -- **not flags** |
| depth and motion textures | swapped for the layer path's `R32Float` / `Rg32Float` | identical -- **not those inputs** |
| the texture VIEW | a fresh view over the view target's own texture | identical -- **not the view** |
| image layout / barriers | `transition_resources` on source, destination, both | the transitions were recorded after NGX in the shared encoder |
| the Vulkan validation errors | the WORKING layer-only path reports the same ones | **pre-existing `dlss_wgpu` noise, not the bug** |
| `Hdr` + `DepthPrepass` | `examples/hdr_prepass_repro`, 8 combinations | all identical -- **no such bug** |

That last row is worth keeping in mind: running the validation layer against a
configuration KNOWN to work is what stopped an hour of chasing a
`SYNC-HAZARD-WRITE-AFTER-WRITE` and a `vkCmdDraw-None-09600` that the working
path triggers just as loudly.

A measurement note: still captures cannot see this class of failure develop.
Every settle count from 5 to 200 frames gave a byte-identical capture, because
the frame has already converged by the time anything is written. Two of the
three bugs were found by WATCHING the live path -- the meshes flashing and then
vanishing, and their artifacts disappearing after the swap fix -- and neither
was visible in any still. The third was found by making the composite paint
synthetic content, which is the cheapest way to ask whether a stage is reading
its input at all -- worth reaching for before any hypothesis about the values
in that input.

Also fixed along the way: the DLSS view query was unfiltered, and with three 3D
cameras sharing the render target it could have upscaled a gizmo's view; and
`depth_scale` was computed from `window_size` unconditionally, halving every
depth lookup on the new path.

### Diagnostics left in place

* `VIEWER_SETTLE_FRAMES` -- overrides the `--screenshot` settle count. The
  default settles on the LOADER going quiet, which says nothing about whether
  render pipelines have finished COMPILING, and a capture taken too early shows
  a frame missing whatever was still compiling.
* `cargo run --release --example hdr_prepass_repro -- [hdr] [prepass] [tonemap] [window]`
* The Vulkan validation layer, which is what found the missing `COPY_DST`:
  `VK_INSTANCE_LAYERS=VK_LAYER_KHRONOS_validation`. Two pre-existing VUIDs are
  expected and unrelated (the swapchain's image format, and our splat shader's
  SPIR-V memory semantics).

A `.splat` sidecar is required per image, so the catalog matters: the encoded
one is `<encoded-catalog-root>`. The
root is remembered per-USER, in
`%LOCALAPPDATA%\spatial_viewer\last_catalog_roots.txt`, NOT per-worktree, so
another checkout can change it under you -- and on a catalog with no sidecars
`--screenshot` HANGS rather than failing, because `resident_images > 0` gates
both the settle condition and the give-up timeout.

For a measurement run, point `LOCALAPPDATA` at a scratch directory holding its
own `spatial_viewer\last_catalog_roots.txt`. The run then reads and writes
only that copy, and cannot change the catalog anyone else's viewer restores.

### The background had no motion

With whole-view upscaling working, two artifacts remained, and both appeared
ONLY in motion: cubes trailed the camera, and billboard edges went soft. Colour,
depth, mesh motion and jitter had each been verified correct in isolation (cube
motion +0.0106 against the splats' +0.0111 UV per frame at a 120 deg/s yaw), so
none of those inputs explained it.

The pixels that were wrong were the ones between objects. The composite
DISCARDED every pixel no splat covered, which left the prepass motion texture's
cleared value there: zero. So the background was reported as fixed to the
screen while the camera turned. NVIDIA's troubleshooting list names this case
directly -- "make sure all objects visible on screen have motion vectors
calculated correctly. Common places to miss out motion vectors include ... the
sky" -- and its dilation notes describe the consequence: DLSS associates "the
previously drawn image of that object with the motion vector of the background".
Behind a moving object it fetches the history of the pixel the object just
left, and keeps drawing the object where it used to be. A small cube is almost
all edge, so on cubes that reads as lag; on a billboard it softens the edges.

The fix gives uncovered pixels the motion of a point at infinity, which is the
camera's rotation alone -- translation cannot move a point at infinity:

* `reproject` in `splat.wgsl` carries the unprojected point HOMOGENEOUSLY
  instead of dividing by `w`. Bevy's perspective is infinite reverse-Z, so the
  background's device depth 0 unprojects to `w == 0`, a direction, where the
  old code bailed out. For every finite point the two forms are identical.
* The resolve pass writes that motion for empty pixels
  (`store_background_motion`) instead of zero.
* Under view upscaling the composite writes it instead of discarding, at depth
  0. Depth 0 is the cleared value of the reverse-Z buffer, so under the
  composite's `GreaterEqual` test the write lands only where nothing was drawn
  and never over a mesh's own motion. Its colour is transparent black, which
  premultiplied blending leaves untouched.

Measured on the motion field during a 120 deg/s yaw: **30.4%** of the frame
reported zero motion before, **0.0%** after. Scene captures on all three paths
(native, layer-only, whole-view) still agree, and whole-view quality holds at
115 fps against 116 before.

That was a real defect, but it was not the lag -- see the next section.

### The splats were composited a frame late

Judged live, the cubes still trailed. The cause was ordering, not DLSS:
`SplatPassLabel` was added to the root render graph with NO edges, so nothing
required the splat passes to run before the cameras. The composite, inside
each camera's graph, reads what those passes wrote -- and when a camera ran
first, it composited the PREVIOUS frame's splats over this frame's meshes.

Measured at an identical pose after 60 frames of a 0.5 deg/frame yaw, where one
frame of motion is 10-11 px:

| path | splats vs corrected native | cube |
|---|---|---|
| native, before | -11 px (one frame late) | 0 px |
| DLAA, before | -21 px (two frames late) | 0 px |
| quality, before | -22 px (two frames late) | 0 px |
| all three, after | within 2 px | 0 px |

So even native was a frame late -- which went unseen because natively nothing
else composited against the splats at a different latency. The fix is one edge,
`SplatPassLabel -> CameraDriverLabel`. It costs nothing measurable: native 58
fps and quality 115 fps, as before.

### Blur in motion is DLSS, not a defect

What remains is that DLSS quality is softer while the camera moves than when it
stops. Edge energy on a billboard interior at the pose above:

| | still (held 90 frames) | moving |
|---|---|---|
| native | 7.44 | 10.55 |
| DLAA | 7.45 | 8.44 |
| quality | 14.16 | 6.33 |

This metric counts speckle as sharpness, which is why native reads HIGHER in
motion: our accumulator stops averaging when the camera moves. Read against
native's converged 7.44, quality in motion keeps about 85%. It only looks like
a steep drop because quality standing still scores far above native -- and
that score is NOT detail. Zoomed 2x, the still quality frame carries a regular
diagonal crosshatch over the whole billboard: a reconstruction moire, which the
metric counts as edges. In motion each frame supplies only a quarter of the
output's pixels afresh, and the moire gives way to smear. DLAA, with no
upscaling, loses nothing.

Each input was ruled out by measurement, not argument:

* **Motion vectors** match measured displacement: billboards +0.00659 UV per
  frame against ~+0.0069 observed, cube +0.00788 against +0.0078, identical in
  quality and DLAA -- so not mis-scaled for the render resolution.
* **Splat noise:** doubling the sample passes (16 -> 32) left the motion ratio
  unchanged (45% -> 42%).
* **Input sizes:** staging colour and motion at full size, so all three NGX
  inputs share the shape Bevy's own node uses, changed nothing (42% -> 44%, at
  equal passes).
* **Model:** SDK 310.4 has removed the CNN presets, and the default for
  Quality and DLAA is already preset K, the transformer model the SDK header
  calls "best image quality". The only alternative, J, trades ghosting for
  flicker.

If motion clarity matters more than the frame rate, DLAA keeps it. Ray
Reconstruction is the other lever -- a denoiser trained for noisy input, which
this renderer's stochastic samples are.

Instruments, all environment variables that cost nothing when unset:

* `SPLAT_SHOW_MOTION=1` draws the merged motion field as colour: red is +x,
  green +y, flat grey is zero, scaled by `SPLAT_MOTION_GAIN` (default 20). The
  screenshot is sRGB-encoded, so zero lands at 188, not 128.
* `VIEWER_SWEEP_SCREENSHOT=yaw:<degrees>` or `strafe:<units>` moves the camera
  that much PER FRAME once the scene settles, for `VIEWER_SWEEP_FRAMES` frames
  (default 60), then captures. Per frame and after settling, so the pose at
  capture is identical across runs: a DLSS capture can be compared with a native
  one, which the earlier time-based spin made impossible (two native runs now
  differ by 2.1 mean, where the spin's gave an RMSE of about 117).
* `VIEWER_SWEEP_HOLD_FRAMES` holds still that many frames after the sweep, for
  the converged capture of the same pose.

`--splat-quality` PERSISTS its choice into the state directory, so a single
`ultra` run halves the frame rate of every later run until reset. Check the
`Splat renderer:` line before trusting a benchmark.

## Status

Super Resolution is implemented and measured. The pipeline is:

1. The splat passes render at DLSS's requested resolution, and the LOD budget
   counts THOSE pixels -- the budget is gaussians per rendered pixel, so using
   the window size there left the full-resolution gaussian count squeezed into
   a quarter of the pixels, and the first DLSS run upscaled correctly while
   costing exactly what native did.
2. The resolve pass writes colour, depth and motion at render resolution.
3. A render-graph node runs DLSS into a window-sized texture.
4. The composite samples that, scaling its depth lookup by the resolution
   ratio, since DLSS upscales colour only.

`partial_texture_size` must be set to the resolution actually rendered.
`dlss_wgpu` defaults it to the feature's MAXIMUM render resolution, while
`render_resolution()` reports its MINIMUM -- and the splat passes render at the
latter. Leaving the default told DLSS to read a region twice the size of the one
that was drawn, so it upscaled uninitialised texels and produced an entirely
black frame. Nothing failed: `render()` returned Ok (its `validate()` is a
`// TODO` stub that always succeeds), the resolutions all read back correctly,
and the benchmark still showed the full speedup. Only the picture was missing.
`the_dlss_subrect_is_the_resolution_the_splats_rendered_at` pins the two
together.

That bug is why `--screenshot <PATH>` exists: it captures the window once the
catalog settles and exits, so a rendering defect can be judged from the pixels
instead of from counters that only describe what was dispatched.

Three flags tell DLSS how our inputs are laid out, and each is a statement of
fact rather than a preference: `LowResolutionMotionVectors` (ours are at render
resolution), `InvertedDepth` (Bevy is reverse-Z), `AlphaUpscaling` (our colour
carries meaningful alpha, which is what lets the composite blend).

The jitter phase count follows NVIDIA's `8 * ratio^2` rule rather than staying
at 8: an output pixel reconstructed from a larger input area needs
proportionally more sub-pixel positions.

## Ray Reconstruction

`--dlss quality --dlss-feature rr` selects a network that denoises and
upscales together. Billboards automatically enable the HDR target when
launched with DLSS. For splats, add `--hdr` to reconstruct the whole view.
The `dlss` build also includes [Solari landscape lighting](docs/scenery.md).
Try `--scenery sunset --solari --dlss quality --dlss-feature rr`.

### The guide buffers

RR requires diffuse albedo, specular albedo, normals, roughness and a specular
guide. With Solari active, the guide pass reads Bevy's current deferred
texture for the terrain and trees. It unpacks the 24-bit octahedral normal
and perceptual roughness, linearizes the base color and uses metallic and
reflectance to split diffuse and specular terms. The specular estimate
includes a grazing-angle correction. The forward-rendered water uses a
planar reflection already composited into its color. It has depth and wave
motion, but no separate specular hit-distance guide.

Sky and forward pixels, including billboards and splats, use these guides.

| guide | value | why it is true |
|---|---|---|
| normals | reconstructed from the merged depth | exact on cube faces, and on billboards in the default all-axes facing mode (see below) |
| roughness | 1, packed in the normals' alpha | forward surfaces have no material buffer |
| diffuse albedo | white | preserve the full picture as radiance |
| specular albedo | black | forward reflections are already composited |
| specular motion | the surface motion | approximation for moving reflections |
| background | albedo 0.5, normal facing back along the ray | the RR guide's recommendation for sky |

One compute pass (`dlss_guides.rs`) builds them from the same depth NGX
already reads and the optional deferred texture. Reverse-Z device
depth is affine in screen space across a plane, so the side whose two
neighbours extrapolate to the centre's depth is on the same surface. Where a
pixel has a surface on only one side it takes that side untested, so a
one-pixel sliver between the background and another object inherits that
object's slope.

The splat depth is each gaussian's CENTRE depth, not the plane's depth at the
pixel. In the default all-axes facing mode billboards are parallel to the
viewport, every gaussian of one shares a depth, and the reconstructed normal is
exactly the billboard's. An axis-locked (X/Y/Z) billboard is tilted towards the
camera instead, its depth steps from gaussian to gaussian, and the normal there
is an approximation that changes as the winning gaussians are re-drawn each
frame. Writing each SAMPLE's own depth on the plane would make it exact
everywhere, but it changes the visibility resolve, which currently relies on
coplanar gaussians packing identical depths.

Two settings follow the RR guide rather than SR's: no `AutoExposure` flag (RR
supports no exposure input), and at least 32 jitter phases at every ratio.

### Measured

Same deterministic 0.5 deg/frame sweep as above, error against native at the
identical pose (mean absolute, 8-bit), and frame rate from `--benchmark 12`:

| | renders at | error moving | error still | fps | p95 |
|---|---|---|---|---|---|
| SR quality | 800x500 | 5.63 | 4.95 | 113 | 14.6 ms |
| **RR performance** | **800x500** | **5.38** | **4.03** | **109** | **15.1 ms** |
| RR balanced | 928x580 | | | 91 | 19.7 ms |
| RR quality | 1067x667 | 5.18 | 3.40 | 77 | 25.2 ms |
| SR DLAA | 1600x1000 | 5.33 | 3.29 | 53 | 46.2 ms |
| RR DLAA | 1600x1000 | 5.37 | 3.03 | 46 | 48.2 ms |

The mode names do NOT mean the same resolution. RR's optimal settings put
quality at 1.5x (1067x667) where SR's put it at 2x (800x500), so "RR quality"
carries 1.8x the splat work of "SR quality" and is the wrong comparison. The
like-for-like one is RR performance, which renders exactly SR quality's
800x500: 109 fps against 113, so the network itself costs about 0.3 ms.

The "still" reference is native converged over 90 held frames; the "moving"
one is native's own single-frame estimate, noisy, so no path gets close to it.
By eye, at 2x zoom, RR is the clear difference: the same clean image moving and
still, with neither SR's smear in motion nor its crosshatch at rest, and the
native speckle gone. What it gives up is some faint brush-stroke texture that
native keeps inside its noise. That holds at equal input too: RR performance
against SR quality, both from 800x500, is the same comparison with RR slightly
softer than its own quality mode and still free of SR's smear and moire.

The edge-energy metric from the blur section is useless for this comparison:
it scores speckle as sharpness, and removing speckle is RR's job, so RR reads
lowest (4.9 moving, 4.7 still at quality) while looking sharpest.
