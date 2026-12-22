//! Command-line configuration for the viewer binary.
//!
//! Parsing is hand-rolled rather than derived: the surface is a dozen flags
//! with no subcommands, so staying dependency-free keeps `--help` and
//! argument errors identical whether or not a render backend or the API is
//! reachable.

use anyhow::{bail, Context, Result};
use spatial_api::ControlValues;
use spatial_viewer_ui::scenery::{Background, Preset, ScenerySettings};
use spatial_viewer_ui::{
    control_values_from_assignments, Dlss5Style, DlssFeature, DlssQuality, ExperimentalTonemapping,
    SplatQualityMode, DEFAULT_DLSS5_INTENSITY, DEFAULT_DLSS5_PASSES, DEFAULT_SPLAT_BUDGET_MIB,
    MAX_DLSS5_PASSES, MAX_SPLAT_FILL_RADIUS, MAX_TILE_CACHE_MIB, MIN_DLSS5_PASSES,
    MIN_TILE_CACHE_MIB, TONEMAPPING_NAMES,
};

use crate::catalog_load::CameraPin;
use crate::media_decode::DEFAULT_MAX_VIDEO_FPS;
use crate::MAX_CAMERA_PITCH;

#[derive(Debug, Clone)]
enum SceneChoice {
    Off,
    Sky,
    Landscape(Preset),
    Picture(Background, std::path::PathBuf),
}

/// Which renderer draws the catalog images.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum RendererKind {
    /// BC7-textured camera-facing quads (default).
    #[default]
    Billboards,
    /// Experimental stochastic Gaussian point splatting from precomputed
    /// `.splat` sidecars.
    Splats,
}

impl std::str::FromStr for RendererKind {
    type Err = anyhow::Error;

    fn from_str(value: &str) -> Result<Self> {
        match value.trim().to_ascii_lowercase().as_str() {
            "billboards" | "billboard" => Ok(Self::Billboards),
            "splats" | "splat" => Ok(Self::Splats),
            other => bail!("Unknown renderer '{other}'; expected 'billboards' or 'splats'"),
        }
    }
}

#[derive(Debug, Clone)]
pub struct ViewerArgs {
    scenery: Option<SceneChoice>,
    gravity: Option<f32>,
    pub solari: bool,
    /// Holds the scenery's animation (clouds, water, fire, petals) at this
    /// many seconds, from `--scenery-time`, so captures repeat.
    pub scenery_time: Option<f32>,
    /// Where every view places the camera, from `--camera`.
    pub camera: Option<CameraPin>,
    pub api: String,
    /// File holding the API's per-launch token, from `--api-token-file`.
    pub api_token_file: Option<std::path::PathBuf>,
    /// The token every API request carries, once resolved from the flag and
    /// the environment by [`ViewerArgs::parse`]. `None` for an API that asks
    /// for none.
    pub api_token: Option<String>,
    /// Initial values for server-described controls, from `--control
    /// id=value`. Applied over the first panel a server sends, so a scripted
    /// run starts where it asked to; ids the server never defines are
    /// reported once the panel arrives.
    pub controls: ControlValues,
    pub limit: usize,
    /// VRAM ceiling in MiB for resident billboard textures. Replaces a count
    /// cap: catalog images differ ~100x in size, so a count cannot bound the
    /// memory that actually runs out.
    pub texture_budget_mib: u32,
    /// Optional extra VRAM ceiling in MiB for session streams. When unset,
    /// session mode follows `texture_budget_mib` and the Billboards slider
    /// until the server requests a temporary shared-GPU yield.
    pub session_vram_budget_mib: Option<u32>,
    pub image_concurrency: usize,
    pub max_texture_side: u32,
    /// Optional override for the Tier-0 single-file BC1+zstd tile disk cache
    /// (`Some(true)` = disk-backed pack cache, `Some(false)` = RAM-only,
    /// `None` = remembered `media_settings.json` choice, default on).
    pub tile_cache_enabled: Option<bool>,
    /// Optional override for the Tier-0 tile disk cache cap in MiB (`None` =
    /// remembered setting, default 128 MiB).
    pub tile_cache_budget_mib: Option<u32>,
    /// Ceiling on video playback rate; a slower source plays at its native
    /// rate. Decoded frames are uncompressed, so memory and upload cost grow
    /// linearly with it.
    pub max_video_fps: f32,
    pub debug_probe_billboard: bool,
    /// Run a catalog benchmark for this many seconds as soon as the catalog
    /// finishes loading, then exit. `None` leaves benchmarking to the Debug
    /// pill button.
    pub benchmark_seconds: Option<u64>,
    /// Capture the window to this path once the catalog has settled, then exit.
    pub screenshot: Option<std::path::PathBuf>,
    /// Capture every UI page/panel offline into this directory (`<id>.png`,
    /// `sheet.png`, `index.html`, `stamp.json`), then exit.
    pub ui_gallery: Option<std::path::PathBuf>,
    /// Initial image renderer (billboards by default; toggleable live from
    /// Pause → Experimental).
    pub renderer: RendererKind,
    /// VRAM ceiling in MiB for the resident gaussian buffer when Gaussian
    /// splats are enabled.
    pub splat_budget_mib: u32,
    /// Splat sample-pass preset (`performance`, `quality`, or `ultra`).
    /// `None` uses the remembered setting from `media_settings.json`.
    pub splat_quality: Option<SplatQualityMode>,
    /// Gaussians budgeted per covered screen pixel (`None` keeps the default).
    pub splat_lod: Option<f32>,
    /// Interior hole-fill search radius in output pixels (`None` keeps the
    /// default; `0` disables the fill).
    pub splat_fill_radius: Option<u32>,
    /// Sub-pixel Halton camera jitter (`None` keeps the default: enabled).
    pub splat_jitter: Option<bool>,
    /// Explicit temporal history blend override in `[0, 1)`.
    pub splat_history_blend: Option<f32>,
    /// Requested DLSS quality preset (`Off` by default).
    pub dlss: DlssQuality,
    /// Requested DLSS model (`SuperResolution` or `RayReconstruction`).
    pub dlss_feature: DlssFeature,
    /// Enable DLSS 5 Neural Rendering post-pass.
    pub dlss5: bool,
    /// Number of sequential DLSS 5 Neural Rendering passes per frame (`1..=8`).
    pub dlss5_passes: u32,
    /// DLSS 5 Neural Rendering style preset.
    pub dlss5_style: Dlss5Style,
    /// DLSS 5 Neural Rendering blend strength in `[0.0, 1.0]`.
    pub dlss5_intensity: f32,
    /// Enable motion-reprojected temporal history for DLSS 5.
    pub dlss5_temporal: bool,
    /// Render the scene camera through an HDR (`Rgba16Float`) intermediate
    /// target. Required for whole-view DLSS and Ray Reconstruction.
    pub hdr: bool,
    /// Tonemapping curve under `--hdr` (`None` leaves it ungraded / `none`).
    pub tonemapping: Option<ExperimentalTonemapping>,
}

impl ViewerArgs {
    pub fn scenery(&self, saved: &ScenerySettings) -> ScenerySettings {
        let mut scene = saved.clone();
        match &self.scenery {
            Some(SceneChoice::Off) => scene.background = Background::Off,
            Some(SceneChoice::Landscape(preset)) => scene.apply_preset(*preset),
            Some(SceneChoice::Sky | SceneChoice::Picture(..)) => {
                scene.background = Background::Sky;
                scene.water = false;
                scene.terrain = false;
                scene.physics = false;
                if let Some(SceneChoice::Picture(kind, path)) = &self.scenery {
                    scene.background = *kind;
                    scene.image = Some(path.clone());
                }
            }
            None if !scene.enabled() && (self.solari || self.gravity.is_some()) => {
                scene.apply_preset(Preset::Lagoon);
            }
            None => {}
        }
        if let Some(gravity) = self.gravity {
            scene.gravity = gravity;
            scene.physics = true;
        }
        scene
    }

    pub fn parse() -> Result<Self> {
        let mut parsed = Self::parse_args(std::env::args().skip(1))?;
        parsed.api_token = resolve_api_token(
            parsed.api_token_file.as_deref(),
            std::env::var_os(API_TOKEN_ENV),
            std::env::var_os(API_TOKEN_FILE_ENV).map(std::path::PathBuf::from),
        )?;
        Ok(parsed)
    }

    pub(crate) fn parse_args(mut args: impl Iterator<Item = String>) -> Result<Self> {
        let mut control_assignments: Vec<String> = Vec::new();
        let mut parsed = Self {
            scenery: None,
            gravity: None,
            solari: false,
            scenery_time: None,
            camera: None,
            api: "http://127.0.0.1:8765".to_owned(),
            api_token_file: None,
            api_token: None,
            controls: ControlValues::new(),
            limit: 10_000,
            texture_budget_mib: spatial_viewer_ui::DEFAULT_TEXTURE_BUDGET_MIB,
            session_vram_budget_mib: None,
            image_concurrency: 12,
            // Source resolution. Sizing every image down cost a visible
            // quality drop on 78% of on-screen billboards while saving only
            // 12% of decode time, because reading and parsing the file
            // dominates a decode regardless of the target size.
            max_texture_side: 0,
            tile_cache_enabled: None,
            tile_cache_budget_mib: None,
            max_video_fps: DEFAULT_MAX_VIDEO_FPS,
            debug_probe_billboard: false,
            benchmark_seconds: None,
            screenshot: None,
            ui_gallery: None,
            renderer: RendererKind::Billboards,
            splat_budget_mib: DEFAULT_SPLAT_BUDGET_MIB,
            splat_quality: None,
            splat_lod: None,
            splat_fill_radius: None,
            splat_jitter: None,
            splat_history_blend: None,
            dlss: DlssQuality::Off,
            dlss_feature: DlssFeature::SuperResolution,
            dlss5: false,
            dlss5_passes: DEFAULT_DLSS5_PASSES,
            dlss5_style: Dlss5Style::Natural,
            dlss5_intensity: DEFAULT_DLSS5_INTENSITY,
            dlss5_temporal: true,
            hdr: false,
            tonemapping: None,
        };

        while let Some(flag) = args.next() {
            match flag.as_str() {
                "--api" => parsed.api = required_value(&flag, args.next())?,
                "--api-token-file" => {
                    parsed.api_token_file = Some(std::path::PathBuf::from(required_value(
                        &flag,
                        args.next(),
                    )?));
                }
                "--control" => control_assignments.push(required_value(&flag, args.next())?),
                "--limit" => parsed.limit = parse_value(&flag, args.next())?,
                "--texture-budget-mib" => {
                    parsed.texture_budget_mib = parse_value(&flag, args.next())?
                }
                "--session-vram-budget-mib" => {
                    parsed.session_vram_budget_mib = Some(parse_value(&flag, args.next())?)
                }
                "--image-concurrency" => {
                    parsed.image_concurrency = parse_value(&flag, args.next())?
                }
                "--max-texture-side" => parsed.max_texture_side = parse_value(&flag, args.next())?,
                "--tile-cache" => {
                    let raw = required_value(&flag, args.next())?;
                    parsed.tile_cache_enabled =
                        Some(match raw.trim().to_ascii_lowercase().as_str() {
                            "on" | "true" | "1" => true,
                            "off" | "false" | "0" => false,
                            _ => {
                                bail!("Invalid value '{raw}' for --tile-cache; expected on or off")
                            }
                        });
                }
                "--tile-cache-mib" => {
                    let value: u32 = parse_value(&flag, args.next())?;
                    if value == 0 {
                        parsed.tile_cache_enabled = Some(false);
                    } else if !(MIN_TILE_CACHE_MIB..=MAX_TILE_CACHE_MIB).contains(&value) {
                        bail!(
                            "--tile-cache-mib must be 0 (off) or in {MIN_TILE_CACHE_MIB}..={MAX_TILE_CACHE_MIB}, got {value}"
                        );
                    } else {
                        parsed.tile_cache_budget_mib = Some(value);
                    }
                }
                "--max-video-fps" => parsed.max_video_fps = parse_value(&flag, args.next())?,
                "--debug-probe-billboard" => parsed.debug_probe_billboard = true,
                "--benchmark" => parsed.benchmark_seconds = Some(parse_value(&flag, args.next())?),
                "--screenshot" => {
                    parsed.screenshot = Some(std::path::PathBuf::from(required_value(
                        &flag,
                        args.next(),
                    )?));
                }
                "--ui-gallery" => {
                    parsed.ui_gallery = Some(std::path::PathBuf::from(required_value(
                        &flag,
                        args.next(),
                    )?));
                }
                "--scenery" => {
                    parsed.scenery = Some(match required_value(&flag, args.next())?.as_str() {
                        "off" => SceneChoice::Off,
                        "sky" => SceneChoice::Sky,
                        "lagoon" => SceneChoice::Landscape(Preset::Lagoon),
                        "sunset" => SceneChoice::Landscape(Preset::Sunset),
                        "alpine" => SceneChoice::Landscape(Preset::Alpine),
                        "midnight" => SceneChoice::Landscape(Preset::Midnight),
                        "blood-moon" | "blood_moon" | "bloodmoon" => {
                            SceneChoice::Landscape(Preset::BloodMoon)
                        }
                        value => bail!("Unknown scenery '{value}'. Choose off, sky, lagoon, sunset, alpine, midnight or blood-moon."),
                    });
                }
                "--panorama" | "--background-image" => {
                    let kind = if flag == "--panorama" {
                        Background::Panorama
                    } else {
                        Background::Image
                    };
                    parsed.scenery = Some(SceneChoice::Picture(
                        kind,
                        required_value(&flag, args.next())?.into(),
                    ));
                }
                "--gravity" => {
                    let gravity = parse_value(&flag, args.next())?;
                    if !(-20.0..=40.0).contains(&gravity) {
                        bail!("--gravity must be in -20..=40");
                    }
                    parsed.gravity = Some(gravity);
                }
                "--solari" => parsed.solari = true,
                "--scenery-time" => {
                    let seconds: f32 = parse_value(&flag, args.next())?;
                    // The shader clock wraps every hour, so later moments repeat.
                    if !(0.0..3600.0).contains(&seconds) {
                        bail!("--scenery-time must be at least 0 and under 3600 seconds");
                    }
                    parsed.scenery_time = Some(seconds);
                }
                "--camera" => {
                    parsed.camera = Some(parse_camera(&required_value(&flag, args.next())?)?)
                }
                "--renderer" => parsed.renderer = parse_value(&flag, args.next())?,
                "--splat-budget-mib" => {
                    let value: u32 = parse_value(&flag, args.next())?;
                    if value == 0 {
                        bail!("--splat-budget-mib must be at least 1 MiB");
                    }
                    parsed.splat_budget_mib = value;
                }
                "--splat-quality" => {
                    let raw = required_value(&flag, args.next())?;
                    parsed.splat_quality = Some(SplatQualityMode::parse(&raw).with_context(|| {
                        format!(
                            "Invalid value '{raw}' for --splat-quality; expected performance, quality, or ultra"
                        )
                    })?);
                }
                "--splat-lod" => {
                    let value: f32 = parse_value(&flag, args.next())?;
                    if !(value.is_finite() && value > 0.0) {
                        bail!("--splat-lod must be a positive number");
                    }
                    parsed.splat_lod = Some(value);
                }
                "--splat-fill-radius" => {
                    let value: u32 = parse_value(&flag, args.next())?;
                    if value > MAX_SPLAT_FILL_RADIUS {
                        bail!(
                            "--splat-fill-radius must be in 0..={MAX_SPLAT_FILL_RADIUS}, got {value}"
                        );
                    }
                    parsed.splat_fill_radius = Some(value);
                }
                "--splat-jitter" => {
                    let raw = required_value(&flag, args.next())?;
                    parsed.splat_jitter = Some(match raw.trim().to_ascii_lowercase().as_str() {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => bail!("Invalid value '{raw}' for --splat-jitter; expected on or off"),
                    });
                }
                "--splat-history-blend" => {
                    let value: f32 = parse_value(&flag, args.next())?;
                    if !(value.is_finite() && (0.0..1.0).contains(&value)) {
                        bail!("--splat-history-blend must be in [0, 1)");
                    }
                    parsed.splat_history_blend = Some(value);
                }
                "--dlss" => {
                    let raw = required_value(&flag, args.next())?;
                    parsed.dlss = DlssQuality::parse(&raw).with_context(|| {
                        format!(
                            "Invalid value '{raw}' for --dlss; expected off, dlaa, auto, quality, balanced, performance, or ultra-performance"
                        )
                    })?;
                }
                "--dlss-feature" => {
                    let raw = required_value(&flag, args.next())?;
                    parsed.dlss_feature = DlssFeature::parse(&raw).with_context(|| {
                        format!("Invalid value '{raw}' for --dlss-feature; expected sr or rr")
                    })?;
                }
                "--dlss5" => parsed.dlss5 = true,
                "--dlss5-passes" => {
                    let value: u32 = parse_value(&flag, args.next())?;
                    if !(MIN_DLSS5_PASSES..=MAX_DLSS5_PASSES).contains(&value) {
                        bail!(
                            "--dlss5-passes must be in {MIN_DLSS5_PASSES}..={MAX_DLSS5_PASSES}, got {value}"
                        );
                    }
                    parsed.dlss5 = true;
                    parsed.dlss5_passes = value;
                }
                "--dlss5-style" => {
                    let raw = required_value(&flag, args.next())?;
                    parsed.dlss5_style = Dlss5Style::parse(&raw).with_context(|| {
                        format!(
                            "Invalid value '{raw}' for --dlss5-style; expected off, natural, or cinematic"
                        )
                    })?;
                    if parsed.dlss5_style != Dlss5Style::Off {
                        parsed.dlss5 = true;
                    }
                }
                "--dlss5-intensity" => {
                    let value: f32 = parse_value(&flag, args.next())?;
                    if !(value.is_finite() && (0.0..=1.0).contains(&value)) {
                        bail!("--dlss5-intensity must be in 0.0..=1.0");
                    }
                    parsed.dlss5_intensity = value;
                }
                "--dlss5-temporal" => {
                    let raw = required_value(&flag, args.next())?;
                    parsed.dlss5_temporal = match raw.trim().to_ascii_lowercase().as_str() {
                        "on" | "true" | "1" => true,
                        "off" | "false" | "0" => false,
                        _ => {
                            bail!("Invalid value '{raw}' for --dlss5-temporal; expected on or off")
                        }
                    };
                }
                "--hdr" => parsed.hdr = true,
                "--tonemapping" => {
                    let raw = required_value(&flag, args.next())?;
                    parsed.tonemapping =
                        Some(ExperimentalTonemapping::parse(&raw).with_context(|| {
                            format!(
                                "Invalid value '{raw}' for --tonemapping; expected one of: {}",
                                TONEMAPPING_NAMES.join(", ")
                            )
                        })?);
                }
                "--help" | "-h" => {
                    print_help();
                    std::process::exit(0);
                }
                unknown => bail!("Unknown argument: {unknown}"),
            }
        }
        if !(parsed.max_video_fps.is_finite() && parsed.max_video_fps > 0.0) {
            bail!("--max-video-fps must be a positive number");
        }
        parsed.controls =
            control_values_from_assignments(control_assignments.iter().map(String::as_str))
                .map_err(|error| anyhow::anyhow!("Invalid value for --control: {error}"))?;
        Ok(parsed)
    }
}

/// Environment variable holding the API token itself.
pub const API_TOKEN_ENV: &str = "SPATIAL_API_TOKEN";
/// Environment variable naming a file that holds the API token.
pub const API_TOKEN_FILE_ENV: &str = "SPATIAL_API_TOKEN_FILE";

/// The token the API asks for, from the first source that names one:
/// `--api-token-file`, then `SPATIAL_API_TOKEN`, then
/// `SPATIAL_API_TOKEN_FILE`. A source that is named but cannot be read, or
/// holds nothing, is an error rather than a fall through to the next one.
fn resolve_api_token(
    flag_file: Option<&std::path::Path>,
    env_token: Option<std::ffi::OsString>,
    env_file: Option<std::path::PathBuf>,
) -> Result<Option<String>> {
    if let Some(file) = flag_file {
        return read_token_file(file, "--api-token-file").map(Some);
    }
    if let Some(token) = env_token {
        let token = token
            .into_string()
            .map_err(|_| anyhow::anyhow!("{API_TOKEN_ENV} is not valid text"))?;
        let token = token.trim();
        if token.is_empty() {
            bail!("{API_TOKEN_ENV} is set but empty");
        }
        return Ok(Some(token.to_owned()));
    }
    if let Some(file) = env_file {
        return read_token_file(&file, API_TOKEN_FILE_ENV).map(Some);
    }
    Ok(None)
}

fn read_token_file(path: &std::path::Path, source: &str) -> Result<String> {
    let contents = std::fs::read_to_string(path).with_context(|| {
        format!(
            "Cannot read the API token file {} ({source})",
            path.display()
        )
    })?;
    let token = contents.trim();
    if token.is_empty() {
        bail!("The API token file {} ({source}) is empty", path.display());
    }
    Ok(token.to_owned())
}

/// A pose as `--camera` takes it: the position relative to the layout
/// origin, then yaw and pitch in degrees.
pub(crate) fn camera_argument(position: [f32; 3], yaw: f32, pitch: f32) -> String {
    let [x, y, z] = position;
    format!("{x},{y},{z},{},{}", yaw.to_degrees(), pitch.to_degrees())
}

/// `X,Y,Z,YAW,PITCH`: a position relative to the layout origin and look
/// angles in degrees.
fn parse_camera(raw: &str) -> Result<CameraPin> {
    let usage = "--camera takes X,Y,Z,YAW,PITCH: a position and two angles in degrees";
    let values = raw
        .split(',')
        .map(|part| part.trim().parse::<f32>())
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| anyhow::anyhow!("{usage}: {error} in '{raw}'"))?;
    let [x, y, z, yaw, pitch] = values[..] else {
        bail!("{usage}; got {} values in '{raw}'", values.len());
    };
    if !values.iter().all(|value| value.is_finite()) {
        bail!("{usage}; '{raw}' is not finite");
    }
    // Clamped like a look-drag, so a logged pose at the limit replays even
    // when its degrees round past it.
    let pitch = pitch
        .to_radians()
        .clamp(-MAX_CAMERA_PITCH, MAX_CAMERA_PITCH);
    Ok(CameraPin {
        position: [x, y, z],
        yaw: yaw.to_radians(),
        pitch,
    })
}

fn required_value(flag: &str, value: Option<String>) -> Result<String> {
    value.with_context(|| format!("Missing value for {flag}"))
}

fn parse_value<T>(flag: &str, value: Option<String>) -> Result<T>
where
    T: std::str::FromStr,
    T::Err: std::fmt::Display,
{
    let raw = required_value(flag, value)?;
    raw.parse::<T>()
        .map_err(|error| anyhow::anyhow!("Invalid value for {flag}: {error}"))
}

fn print_help() {
    println!(
        "\
Mixed Media Spatial Renderer

USAGE:
    spatial_viewer [OPTIONS]

OPTIONS:
    --api <URL>           Viewer API base URL [default: http://127.0.0.1:8765]
    --api-token-file <PATH>
                          File holding the API's per-launch token, sent as
                          X-Spatial-Token on every request but the health check.
                          Without it, SPATIAL_API_TOKEN (the token) and then
                          SPATIAL_API_TOKEN_FILE (a file holding it) are read
    --control <ID=VALUE>  Initial value for a server-described control, repeatable
                          (e.g. --control x=0 --control shape=sphere). Which controls
                          exist is up to the API; open the View pill to see them
    --limit <COUNT>       Maximum projected points to load [default: 10000]
    --texture-budget-mib <MIB>
                          VRAM ceiling for resident billboard textures [default: 6144].
                          Adjustable at runtime from the Billboards panel
    --tile-cache <on|off> Enable or disable the bounded single-file BC1+zstd base tile
                          disk cache [default: on; off uses RAM-only streaming]
    --tile-cache-mib <MIB>
                          Size cap for the single-file base tile disk cache in MiB
                          [default: 128; 0 disables disk caching, range 16..=1024]
    --session-vram-budget-mib <MIB>
                          Optional extra texture VRAM ceiling for session streams;
                          unset follows --texture-budget-mib and the Billboards slider
    --image-concurrency <COUNT>
                          Concurrent local media decode workers [default: 12]. Decode
                          threads contend with rendering: higher values raise decode
                          throughput but lengthen worst-case frames. Block compression
                          made decoding CPU-bound, so more workers now help where
                          they used to hurt
    --max-texture-side <PX>
                          Cap on the decoded texture side; 0 keeps source resolution
                          [default: 0]
    --max-video-fps <FPS> Cap on video playback rate; slower videos play at their native
                          rate [default: 60]. Each playing video buffers uncompressed
                          frames, so memory grows with this (~240 MiB per second of
                          buffered 60 fps video)
    --benchmark <SECONDS> Benchmark the catalog for SECONDS once it loads, write the
                          JSON report, print its path, and exit
    --screenshot <PATH>   Capture the window to PATH once the catalog has loaded,
                          then exit
    --ui-gallery <DIR>    Capture every UI page/panel offline into DIR (no API
                          required) and write sheet.png, index.html, and stamp.json

SCENERY OPTIONS (also available in Pause -> Scenery):
    --scenery <SCENE>     off, sky, lagoon, sunset, alpine, midnight, or blood-moon
    --background-image <PATH>  Fill the background with a stationary image
    --panorama <PATH>     Wrap an equirectangular image around the camera
    --gravity <VALUE>     Enable physics, -20 to 40 world units/s² (positive falls)

GRAPHICS OPTIONS (also available in Pause -> Settings -> Graphics):
    --solari              Request ray-traced terrain (integrated GPUs use raster)

CAPTURE OPTIONS (for repeatable screenshots):
    --camera <X,Y,Z,YAW,PITCH>
                          Place the camera here whenever a view finishes loading,
                          instead of where it was left; flying during the load
                          cancels it for that view. X,Y,Z are relative to the layout
                          origin; YAW and PITCH are degrees, PITCH clamped to the fly
                          camera's ±84.8. With Remember camera on, the log
                          shows where the camera comes to rest in this form
    --scenery-time <SECONDS>
                          Hold clouds, water, fire and petals at this moment (at
                          least 0, under 3600) instead of animating them

EXPERIMENTAL OPTIONS (also toggleable live from Pause -> Experimental):
    --renderer <KIND>     billboards (default) or splats. `splats` renders from
                          precomputed .splat sidecars with stochastic gaussian point
                          splatting; run splat_encode over the catalog first
    --splat-budget-mib <MIB>
                          VRAM ceiling for the resident gaussian buffer [default: 6144]
    --splat-quality <MODE>
                          performance, quality, or ultra. Sets how many sample passes
                          each frame spends [default: remembered quality or quality]
    --splat-lod <PER_PIXEL>
                          Gaussians budgeted per covered screen pixel [default: 8]
    --splat-fill-radius <N>
                          Interior hole-fill search radius in output pixels; 0 disables
                          hole filling [default: 8]
    --splat-jitter <on|off>
                          Sub-pixel Halton camera jitter [default: on]
    --splat-history-blend <F>
                          Temporal accumulation weight in [0, 1) [default: 0.9 natively,
                          0 under DLSS]
    --dlss <MODE>         NVIDIA DLSS mode: off, dlaa, auto, quality, balanced,
                          performance, or ultra-performance. Requires a build with
                          --features dlss on a supported RTX GPU [default: off]
    --dlss-feature <sr|rr>
                          DLSS model: sr (Super Resolution) or rr (Ray Reconstruction;
                          requires whole-view HDR) [default: sr]
    --dlss5               Enable DLSS 5 Neural Rendering (requires scripts/setup_sdks.sh)
    --dlss5-passes <N>    Sequential DLSS 5 passes per frame (1..=8; implies --dlss5) [default: 1]
    --dlss5-style <NAME>  DLSS 5 style preset: off, natural, or cinematic [default: natural]
    --dlss5-intensity <F> DLSS 5 neural strength in 0.0..=1.0 [default: 1.0]
    --dlss5-temporal <on|off>
                          DLSS 5 motion-reprojected temporal history [default: on]
    --hdr                 Render the scene through an HDR (Rgba16Float) target. Required
                          for whole-view DLSS and Ray Reconstruction [defaults to
                          --tonemapping none unless --tonemapping is explicitly passed]
    --tonemapping <NAME>  Tonemapping curve under --hdr: none (default), reinhard,
                          reinhard-luminance, aces, agx, somewhat-boring, tony, blender
    -h, --help            Print help
"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<ViewerArgs> {
        ViewerArgs::parse_args(args.iter().map(|arg| (*arg).to_owned()))
    }

    #[test]
    fn scenery_overrides_are_session_local_and_order_independent() {
        let saved = ScenerySettings::default();
        let parse_scene = |args: &[&str]| parse(args).unwrap().scenery(&saved);
        assert_eq!(parse_scene(&[]), saved);
        let a = parse_scene(&["--gravity", "-2", "--scenery", "sunset", "--solari"]);
        let b = parse_scene(&["--solari", "--scenery", "sunset", "--gravity", "-2"]);
        assert_eq!(a, b);
        assert!(a.physics && a.water && a.terrain);
        let rays = parse(&["--solari"]).unwrap();
        assert!(rays.solari);
        assert_eq!(rays.scenery(&saved).current_preset(), Some(Preset::Lagoon));
        assert!(!parse_scene(&["--scenery", "off", "--solari"]).enabled());
        assert_eq!(a.gravity, -2.0);
        assert!(!saved.enabled());
        let photo = parse_scene(&["--panorama", "lake.jpg"]);
        assert_eq!(photo.background, Background::Panorama);
        assert!(!photo.water && !photo.terrain && !photo.physics);
        assert_eq!(photo.image, Some("lake.jpg".into()));
        for args in [
            ["--gravity", "nan"],
            ["--gravity", "100"],
            ["--scenery", "invalid"],
        ] {
            assert!(parse(&args).is_err());
        }
    }

    #[test]
    fn camera_takes_a_position_and_two_angles_in_degrees() {
        let args = parse(&["--camera", "1, -2, 3.5,90,-30"]).unwrap();
        let pin = args.camera.unwrap();
        assert_eq!(pin.position, [1.0, -2.0, 3.5]);
        assert!((pin.yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-6);
        assert!((pin.pitch + std::f32::consts::FRAC_PI_6).abs() < 1e-6);
        assert_eq!(parse(&[]).unwrap().camera, None);
        for bad in [
            "1,2,3,4",
            "1,2,3,4,5,6",
            "1,2,x,4,5",
            "1,2,inf,4,5",
            "1,2,3,nan,5",
            "",
        ] {
            assert!(parse(&["--camera", bad]).is_err(), "{bad}");
        }
        assert!(parse(&["--camera"]).is_err());
        for (degrees, radians) in [(90.0, MAX_CAMERA_PITCH), (-84.8, -MAX_CAMERA_PITCH)] {
            let pin = parse_camera(&format!("0,0,0,0,{degrees}")).unwrap();
            assert_eq!(pin.pitch, radians);
        }
    }

    #[test]
    fn a_logged_pose_is_a_camera_argument_for_the_same_pose() {
        for (position, yaw, pitch) in [
            ([21.184984, -9.533243, 0.1], 1.2, -0.4),
            ([0.0, 1.0, 2.0], -3.0, MAX_CAMERA_PITCH),
        ] {
            let pin = parse_camera(&camera_argument(position, yaw, pitch)).unwrap();
            assert_eq!(pin.position, position);
            assert!((pin.yaw - yaw).abs() < 1e-6);
            assert!((pin.pitch - pitch).abs() < 1e-6);
        }
    }

    #[test]
    fn scenery_time_is_a_number_of_seconds() {
        assert_eq!(parse(&[]).unwrap().scenery_time, None);
        assert_eq!(
            parse(&["--scenery-time", "12.5"]).unwrap().scenery_time,
            Some(12.5)
        );
        assert_eq!(
            parse(&["--scenery-time", "0"]).unwrap().scenery_time,
            Some(0.0)
        );
        for bad in ["-1", "nan", "inf", "3600", "1e38", "soon"] {
            assert!(parse(&["--scenery-time", bad]).is_err(), "{bad}");
        }
    }

    #[test]
    fn session_ceiling_is_independent_of_the_slider() {
        let defaults = parse(&[]).unwrap();
        assert_eq!(defaults.session_vram_budget_mib, None);
        assert_eq!(defaults.texture_budget_mib, 6144);
        assert_eq!(defaults.renderer, RendererKind::Billboards);
        assert_eq!(defaults.dlss, DlssQuality::Off);
        assert_eq!(defaults.dlss_feature, DlssFeature::SuperResolution);
        assert!(!defaults.hdr);
        let custom = parse(&[
            "--session-vram-budget-mib",
            "0",
            "--texture-budget-mib",
            "1024",
        ])
        .unwrap();
        assert_eq!(custom.session_vram_budget_mib, Some(0));
        assert_eq!(custom.texture_budget_mib, 1024);
        let capped = parse(&["--session-vram-budget-mib", "512"]).unwrap();
        assert_eq!(capped.session_vram_budget_mib, Some(512));
    }

    #[test]
    fn experimental_splat_and_dlss_flags_parse() {
        let args = parse(&[
            "--renderer",
            "splats",
            "--splat-budget-mib",
            "2048",
            "--splat-quality",
            "ultra",
            "--splat-lod",
            "12",
            "--splat-fill-radius",
            "4",
            "--splat-jitter",
            "off",
            "--splat-history-blend",
            "0.75",
            "--dlss",
            "quality",
            "--dlss-feature",
            "rr",
            "--hdr",
            "--tonemapping",
            "none",
            "--screenshot",
            "shot.png",
        ])
        .unwrap();

        assert_eq!(args.renderer, RendererKind::Splats);
        assert_eq!(args.splat_budget_mib, 2048);
        assert_eq!(args.splat_quality, Some(SplatQualityMode::Ultra));
        assert_eq!(args.splat_lod, Some(12.0));
        assert_eq!(args.splat_fill_radius, Some(4));
        assert_eq!(args.splat_jitter, Some(false));
        assert_eq!(args.splat_history_blend, Some(0.75));
        assert_eq!(args.dlss, DlssQuality::Quality);
        assert_eq!(args.dlss_feature, DlssFeature::RayReconstruction);
        assert!(args.hdr);
        assert_eq!(args.tonemapping, Some(ExperimentalTonemapping::None));
        assert_eq!(args.screenshot, Some(std::path::PathBuf::from("shot.png")));
    }

    #[test]
    fn invalid_experimental_flags_fail_loudly() {
        assert!(parse(&["--renderer", "voxel"]).is_err());
        assert!(parse(&["--splat-budget-mib", "0"]).is_err());
        assert!(parse(&["--splat-quality", "extreme"]).is_err());
        assert!(parse(&["--splat-lod", "0"]).is_err());
        assert!(parse(&["--splat-fill-radius", "33"]).is_err());
        assert!(parse(&["--splat-fill-radius", "4000000000"]).is_err());
        assert!(parse(&["--splat-jitter", "maybe"]).is_err());
        assert!(parse(&["--splat-history-blend", "1.0"]).is_err());
        assert!(parse(&["--splat-history-blend", "-0.1"]).is_err());
        assert!(parse(&["--dlss", "fast"]).is_err());
        assert!(parse(&["--dlss-feature", "fg"]).is_err());
        assert!(parse(&["--tonemapping", "filmic"]).is_err());
        assert!(parse(&["--tile-cache", "maybe"]).is_err());
        assert!(parse(&["--tile-cache-mib", "4"]).is_err());
        assert!(parse(&["--tile-cache-mib", "4096"]).is_err());
    }

    #[test]
    fn tile_cache_flags_parse_and_zero_disables_disk_cache() {
        let defaults = parse(&[]).unwrap();
        assert_eq!(defaults.tile_cache_enabled, None);
        assert_eq!(defaults.tile_cache_budget_mib, None);

        let custom = parse(&["--tile-cache", "on", "--tile-cache-mib", "256"]).unwrap();
        assert_eq!(custom.tile_cache_enabled, Some(true));
        assert_eq!(custom.tile_cache_budget_mib, Some(256));

        let disabled = parse(&["--tile-cache", "off"]).unwrap();
        assert_eq!(disabled.tile_cache_enabled, Some(false));

        let zero_mib = parse(&["--tile-cache-mib", "0"]).unwrap();
        assert_eq!(zero_mib.tile_cache_enabled, Some(false));
        assert_eq!(zero_mib.tile_cache_budget_mib, None);
    }

    fn token_file(name: &str, contents: &str) -> std::path::PathBuf {
        let directory = std::env::temp_dir().join(format!(
            "spatial_viewer_token_{}_{name}",
            std::process::id()
        ));
        std::fs::create_dir_all(&directory).unwrap();
        let path = directory.join("token");
        std::fs::write(&path, contents).unwrap();
        path
    }

    #[test]
    fn the_token_file_flag_beats_the_environment() {
        let flag = token_file("flag", "  from-flag\n");
        let env_file = token_file("env_file", "from-env-file");
        let resolved =
            resolve_api_token(Some(&flag), Some("from-env".into()), Some(env_file.clone()))
                .unwrap();
        assert_eq!(resolved.as_deref(), Some("from-flag"));
        let resolved =
            resolve_api_token(None, Some(" from-env \n".into()), Some(env_file.clone())).unwrap();
        assert_eq!(resolved.as_deref(), Some("from-env"));
        let resolved = resolve_api_token(None, None, Some(env_file)).unwrap();
        assert_eq!(resolved.as_deref(), Some("from-env-file"));
        assert_eq!(resolve_api_token(None, None, None).unwrap(), None);
    }

    #[test]
    fn an_unreadable_or_empty_token_source_is_an_error() {
        let missing = std::env::temp_dir().join("spatial_viewer_token_missing/none");
        assert!(resolve_api_token(Some(&missing), None, None).is_err());
        let empty = token_file("empty", " \n\t");
        assert!(resolve_api_token(Some(&empty), None, None).is_err());
        assert!(resolve_api_token(None, None, Some(empty.clone())).is_err());
        assert!(resolve_api_token(None, Some("  ".into()), None).is_err());
        // A named source that fails does not fall through to the next one.
        let good = token_file("good", "token");
        assert!(resolve_api_token(Some(&empty), Some("env".into()), Some(good)).is_err());
    }

    #[test]
    fn the_token_file_flag_parses() {
        assert_eq!(
            parse(&["--api-token-file", "t.txt"])
                .unwrap()
                .api_token_file,
            Some(std::path::PathBuf::from("t.txt"))
        );
        assert!(parse(&["--api-token-file"]).is_err());
        assert_eq!(parse(&[]).unwrap().api_token, None);
    }

    #[test]
    fn ui_gallery_flag_parses() {
        assert_eq!(
            parse(&["--ui-gallery", "out/gallery"]).unwrap().ui_gallery,
            Some(std::path::PathBuf::from("out/gallery"))
        );
        assert!(parse(&["--ui-gallery"]).is_err());
        assert_eq!(parse(&[]).unwrap().ui_gallery, None);
    }
}
