# Benchmarking a catalog

The Debug Tools pill benchmarks the catalog you actually have open, on your
hardware — as opposed to `tests/performance`, which measures synthetic fixtures
from outside the process. Each run records, per frame: main-thread time
attributed to each update stage (the same probe stamps the performance harness
uses), decode/upload pipeline counters, and CPU, memory and per-render-pass GPU
timings read from Bevy's diagnostics. GPU pass times are real timestamp queries
on Vulkan and DX12, and CPU-side pass time elsewhere.

The full record — every stage (including `post_update` and `outside_update_ms`),
tail frame times (`p95`, `p99`, `p99.9` 0.1% worst, `max`, and counts over
16.7 / 33.3 / 50 ms), time-in-view-to-loaded latencies (`time_to_base_ms`,
`time_to_hero_ms`), mean perceptual quality, the slowest frames with their
individual breakdowns, and the hardware counters — is written to
`%LOCALAPPDATA%\spatial_viewer\benchmarks\benchmark-<unix-seconds>.json`
(`$XDG_CONFIG_HOME/spatial_viewer/benchmarks/` elsewhere); the panel shows a
summary and the path.

To script a run, use `--benchmark <seconds>`. The viewer loads the catalog,
waits for the loader to go quiet (or starts immediately when
`VIEWER_BENCH_IMMEDIATE=1` is set to measure cold-start streaming), then sweeps
the camera across the catalog (or flies straight into the interior with
`VIEWER_BENCH_TRAJECTORY=cube_center`) for that many seconds so loading, quality
refresh and eviction all stay active, writes the report, prints its path and
exits:

```powershell
cargo run --release -p spatial_viewer -- --limit 3000 --benchmark 20
```

Compare two reports only if their `build` and `display` match:

- `build` has the commit, whether the viewer's own files differed from it
  (`dirty`), and the profile (`release` or `debug`). They are read when the
  viewer is compiled. A commit that changes none of its files does not compile
  it again, so the report then names the older commit. A build made just before
  you commit stays dirty: commit first, then build. If you built first, run
  `touch crates/spatial_viewer/build.rs` and build again.
- `display` has the window's size in physical and logical pixels and its scale,
  and the refresh rate and scale of the monitor it is on, as they were at the end
  of the run. On Wayland a monitor gives its scale as a whole number; the
  window's is the one in use.

A value is `null` when it is not known, such as the commit of a build made
without Git.

`bottleneck` names the first limit the run hit, in the order the pipeline hits
them: GPU upload budget, scheduler stall, decode-worker saturation, cache limit,
a dominant update stage, or none of those (frame time is render-bound). Read it
as a pointer into the numbers below it, not as a verdict on its own — in
particular `starved_fraction` counts frames where schedulable work existed and
no decode was running, which is a scheduling admission limit rather than an I/O
limit. `decode_busy_fraction` counts frames with any load running, which can be
one load in many free slots. Saturation is `decode_limited_fraction`: frames in
which all `decode_slots` were taken and more loads were waiting. Where the
viewer could not tell, the frame counts in `decode_limit_unknown_fraction`.

Note that Bevy's system CPU diagnostic reports 0 on some platforms (observed on
Windows 11 with sysinfo 0.32); the report carries `cpu_usage_available` so a
flat zero is not mistaken for an idle CPU.

Always benchmark release builds (`cargo run --release`).
Debug builds are unoptimized and report substantially lower FPS.

## In-memory image-loading & cache-churn benchmark

To measure how billboard scheduling and eviction feel across point densities
(500 to 65,000 points), spatial layouts (uniform 3D grids, clustered clouds with
distant outliers, flat 2D sheets), texture size distributions (uniform, realistic
mixed, bimodal extreme, unprobed dimensions, `max_texture_side` caps), scored
search, and camera trajectories (parked inside, parked outside looking in, 180°
turn, slow cruise, stop-and-go flight) without disk I/O or a GPU:

```bash
cargo test --release -p spatial_viewer --bin spatial_viewer image_loading_bench::full_benchmark_suite -- --ignored --nocapture
```

The harness drives the production scheduler (`schedule_image_loads_with_dispatcher`),
`DecodeBudget`, and receiver (`receive_image_loads`) at a fixed 60 Hz timestep and
reports user-feel metrics:

- **Flash & churn**: `fl1s` / `fl3s` (images evicted within 1s / 3s of loading),
  `farFl` (flashes beyond 8 reference distances), `stEv/s` (steady-state
  evictions/second), `dwP10` (10th-percentile dwell time before eviction),
  `reld` (reloads of previously evicted images), `disc` (discarded decodes),
  `waste%` (fraction of worker decode time spent on cancelled, discarded
  [charged a nominal 50 ms each], or sub-second-flashed images).
- **Perceived coverage & priority**: `near%` (final coverage of the nearest
  in-front billboards), `tt80s` (time to 80% near coverage), `h16` (mean missing
  billboards among the 16 closest in front), `util%` (achieved utility vs.
  optimal greedy-by-utility cache fill for the same budget), `farInv` (frames
  where a far image loaded while at least one of the 16 closest in-front
  billboards was still missing).
- **Budget & cost**: `vram%` (peak resident VRAM / budget), `ovBg` (over-budget
  evictions), and `us/fr` (mean scheduling CPU time per frame).
