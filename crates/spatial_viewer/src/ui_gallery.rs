//! Exhaustive UI pages/panels gallery generator (`--ui-gallery <DIR>`).
//!
//! Renders every pause screen, Discover workspace, preview lightbox, and live
//! HUD layout in one offline viewer run with deterministic in-memory fixtures,
//! then writes `<id>.png`, a composite `sheet.png`, an interactive `index.html`,
//! and `stamp.json` (keyed by [`spatial_viewer_ui::gallery_stamp::compute_ui_stamp`]).
//!
//! Every [`PauseScreen`] and [`DiscoveryWorkspace`] variant is exhaustively
//! matched here so adding a new UI screen without registering a gallery fixture
//! fails to compile.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{
    atomic::{AtomicBool, Ordering},
    Arc, Mutex,
};

use bevy::asset::RenderAssetUsages;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use bevy::render::view::screenshot::{Screenshot, ScreenshotCaptured};
use image::imageops::FilterType;
use image::{ImageBuffer, Rgb, RgbImage};
use spatial_api::{
    CandidateScore, ControlPanel, ControlValue, ControlValues, CrawlBudget, CrawlPool, CrawlUsage,
    CrawlerOffer, DiscoveryJob, DiscoveryOffer, DisplayCoord, PluginRole, PluginRuntimeKind,
    PluginStatus, PluginSummary, PluginsListResponse, PoolEnd, PoolProgress, PoolRow, ReviewItem,
    ReviewOrder, SamplerOption, SamplerState, SourceEntry, TargetAxes, TargetDirectionSpec,
    TargetDisplay, TargetNeighbor, TargetRecipe, TargetRunRef, TargetSessionInfo,
    TargetStateSummary,
};
use spatial_viewer_ui::discovery_panel::{
    DiscoveryWorkspace, OriginalLoadStatus, Panel, PreviewTextureBank, TargetDirectionRow,
    TargetPhase,
};
use spatial_viewer_ui::gallery_stamp::{GalleryPageEntry, GalleryStamp};
use spatial_viewer_ui::scenery::{Preset, ScenerySettings};
use spatial_viewer_ui::{
    BillboardControls, ComponentAction, ComponentRow, ComponentsPage, ControlPanelState, MenuInk,
    PauseMenuState, PauseScreen, PluginsPanel, ScoreHudState, ViewerNotices,
};

use crate::image_loading::{BillboardSurfaceAssets, MediaBillboard};

/// Frames after app startup before populating fixtures and capturing.
const INITIAL_WARMUP_FRAMES: u32 = 12;
/// Frames to settle a standard UI page after switching state.
const STANDARD_SETTLE_FRAMES: u32 = 6;
/// Frames to settle pages that render an offscreen 3D viewport (Target).
const VIEWPORT_SETTLE_FRAMES: u32 = 14;
/// Safety ceiling on frames waiting for a single GPU screenshot readback.
const CAPTURE_WAIT_LIMIT: u32 = 240;

const SHEET_COLUMNS: u32 = 3;
const SHEET_TILE_W: u32 = 520;
const SHEET_TILE_H: u32 = 325;
const SHEET_PAD: u32 = 16;

/// One page or modal panel in the gallery.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GalleryPage {
    HudLive,
    Billboards,
    BillboardMatches,
    Pause(PauseScreen),
    DiscoverWorkspace(DiscoveryWorkspace),
    DiscoverPreview,
}

impl GalleryPage {
    /// Exhaustive page list generated directly from [`PauseScreen::ALL`] and
    /// [`DiscoveryWorkspace::ALL`], with `PauseScreen::Discover` expanded into
    /// each workspace tab plus the preview lightbox.
    ///
    /// Adding a variant to `PauseScreen` or `DiscoveryWorkspace` automatically
    /// fails to compile in the exhaustive matches below and includes the new
    /// screen in the gallery once registered.
    pub fn all() -> Vec<Self> {
        let mut pages = vec![Self::HudLive, Self::Billboards, Self::BillboardMatches];
        for &screen in PauseScreen::ALL {
            match screen {
                PauseScreen::Discover => {
                    for &ws in DiscoveryWorkspace::ALL {
                        pages.push(Self::DiscoverWorkspace(ws));
                    }
                    pages.push(Self::DiscoverPreview);
                }
                other => pages.push(Self::Pause(other)),
            }
        }
        pages
    }

    pub const fn id(self) -> &'static str {
        match self {
            Self::HudLive => "hud-live",
            Self::Billboards => "billboards",
            Self::BillboardMatches => "billboard-matches",
            Self::Pause(screen) => pause_screen_id(screen),
            Self::DiscoverWorkspace(ws) => discover_workspace_id(ws),
            Self::DiscoverPreview => "discover-preview",
        }
    }

    pub const fn title(self) -> &'static str {
        match self {
            Self::HudLive => "Live HUD & Controls",
            Self::Billboards => "Billboards",
            Self::BillboardMatches => "Billboards · Match highlighting",
            Self::Pause(PauseScreen::Main) => "Pause · Main",
            Self::Pause(PauseScreen::Settings) => "Pause · Settings",
            Self::Pause(PauseScreen::CatalogOptions) => "Pause · Catalog Sources",
            Self::Pause(PauseScreen::Discover) => "Discover",
            Self::Pause(PauseScreen::Controls) => "Pause · Controls",
            Self::Pause(PauseScreen::Animations) => "Pause · Animations",
            Self::Pause(PauseScreen::Windows) => "Pause · Live Windows",
            Self::Pause(PauseScreen::Plugins) => "Pause · Plugins",
            Self::Pause(PauseScreen::Experimental) => "Pause · Experimental",
            Self::Pause(PauseScreen::Scenery) => "Pause · Scenery",
            Self::Pause(PauseScreen::Components) => "Pause · Components",
            Self::DiscoverWorkspace(DiscoveryWorkspace::Target) => "Discover · Target 3D",
            Self::DiscoverWorkspace(DiscoveryWorkspace::Pools) => "Discover · Pools & Search",
            Self::DiscoverWorkspace(DiscoveryWorkspace::Review) => "Discover · Review Grid",
            Self::DiscoverPreview => "Discover · Preview Lightbox",
        }
    }

    pub const fn group(self) -> &'static str {
        match self {
            Self::HudLive | Self::Billboards | Self::BillboardMatches => "HUD",
            Self::Pause(_) => "Pause",
            Self::DiscoverWorkspace(_) | Self::DiscoverPreview => "Discover",
        }
    }

    const fn settle_frames(self) -> u32 {
        match self {
            Self::DiscoverWorkspace(DiscoveryWorkspace::Target) => VIEWPORT_SETTLE_FRAMES,
            _ => STANDARD_SETTLE_FRAMES,
        }
    }
}

/// Exhaustive compile-time mapping for every [`PauseScreen`] variant.
/// Adding a new variant forces registering it in [`GalleryPage::all`].
const fn pause_screen_id(screen: PauseScreen) -> &'static str {
    match screen {
        PauseScreen::Main => "pause-main",
        PauseScreen::Settings => "settings",
        PauseScreen::CatalogOptions => "catalog-options",
        PauseScreen::Discover => "discover",
        PauseScreen::Controls => "controls",
        PauseScreen::Animations => "animations",
        PauseScreen::Windows => "windows",
        PauseScreen::Plugins => "plugins",
        PauseScreen::Experimental => "experimental",
        PauseScreen::Scenery => "scenery",
        PauseScreen::Components => "components",
    }
}

/// Exhaustive compile-time mapping for every [`DiscoveryWorkspace`] variant.
/// Adding a new workspace forces registering it in [`GalleryPage::all`].
const fn discover_workspace_id(ws: DiscoveryWorkspace) -> &'static str {
    match ws {
        DiscoveryWorkspace::Target => "discover-target",
        DiscoveryWorkspace::Pools => "discover-pools",
        DiscoveryWorkspace::Review => "discover-review",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Phase {
    Warmup,
    SetupPage,
    Settling,
    WaitingCapture,
    Done,
}

/// Drives offline single-launch capture of every page in [`GalleryPage::all`].
#[derive(Resource)]
pub struct UiGalleryRun {
    out_dir: PathBuf,
    pages: Vec<GalleryPage>,
    frame: u32,
    page_index: usize,
    phase: Phase,
    settle_frames: u32,
    wait_frames: u32,
    seeded: bool,
    capture_done: Arc<AtomicBool>,
    captured_tiles: Arc<Mutex<Vec<(usize, RgbImage)>>>,
    capture_error: Arc<Mutex<Option<String>>>,
}

impl UiGalleryRun {
    pub fn new(out_dir: PathBuf) -> Self {
        Self {
            out_dir,
            pages: GalleryPage::all(),
            frame: 0,
            page_index: 0,
            phase: Phase::Warmup,
            settle_frames: 0,
            wait_frames: 0,
            seeded: false,
            capture_done: Arc::new(AtomicBool::new(false)),
            captured_tiles: Arc::new(Mutex::new(Vec::new())),
            capture_error: Arc::new(Mutex::new(None)),
        }
    }
}

/// Offline health capabilities advertised when running `--ui-gallery` without a host.
pub fn offline_health() -> spatial_api::HealthResponse {
    spatial_api::HealthResponse {
        status: "ok".to_owned(),
        capabilities: vec![
            spatial_api::CAPABILITY_PLUGINS_V1.to_owned(),
            spatial_api::CAPABILITY_VIEWER_PLUGINS_V1.to_owned(),
            spatial_api::CAPABILITY_DYNAMIC_SOURCES_V1.to_owned(),
            spatial_api::CAPABILITY_ITEM_ACTIONS_V1.to_owned(),
            spatial_api::CAPABILITY_SEMANTIC_DISCOVERY.to_owned(),
        ],
    }
}

#[allow(clippy::too_many_arguments)]
pub fn drive(
    mut run: ResMut<UiGalleryRun>,
    mut commands: Commands,
    mut pause: ResMut<PauseMenuState>,
    mut panel: ResMut<Panel>,
    mut previews: ResMut<PreviewTextureBank>,
    mut plugins_panel: ResMut<PluginsPanel>,
    mut controls: ResMut<ControlPanelState>,
    mut billboards: ResMut<BillboardControls>,
    mut scores: ResMut<ScoreHudState>,
    mut notices: ResMut<ViewerNotices>,
    mut images: ResMut<Assets<Image>>,
    mut scenery: Option<ResMut<ScenerySettings>>,
    mut exit: MessageWriter<AppExit>,
) {
    run.frame += 1;

    if !run.seeded && run.frame >= 2 {
        if let Err(err) = fs::create_dir_all(&run.out_dir) {
            eprintln!("ui-gallery: cannot create {}: {err}", run.out_dir.display());
            run.phase = Phase::Done;
            exit.write(AppExit::from_code(1));
            return;
        }
        // Invalidate any previous stamp before overwriting PNGs so an
        // interrupted run can never leave mixed outputs beside an old stamp.
        let stamp_path = run.out_dir.join("stamp.json");
        if stamp_path.exists() {
            if let Err(err) = fs::remove_file(&stamp_path) {
                eprintln!(
                    "ui-gallery: cannot clear old {}: {err}",
                    stamp_path.display()
                );
                run.phase = Phase::Done;
                exit.write(AppExit::from_code(1));
                return;
            }
        }
        seed_fixtures(
            &mut commands,
            &mut panel,
            &mut previews,
            &mut plugins_panel,
            &mut controls,
            &mut notices,
            &mut images,
        );
        run.seeded = true;
    }

    match run.phase {
        Phase::Warmup => {
            if run.frame >= INITIAL_WARMUP_FRAMES {
                run.phase = Phase::SetupPage;
            }
        }
        Phase::SetupPage => {
            if run.page_index >= run.pages.len() {
                finish_gallery(&mut run, &mut exit);
                return;
            }
            let page = run.pages[run.page_index];
            billboards.billboards_pill_expanded = matches!(
                page,
                GalleryPage::Billboards | GalleryPage::BillboardMatches
            );
            *scores = ScoreHudState::default();
            if page == GalleryPage::BillboardMatches {
                scores.has_scores = true;
                scores.label = Some("Similarity".to_owned());
                scores.match_count = 8;
            }
            apply_page(page, &mut pause, &mut panel);
            if let Some(scenery) = scenery.as_mut() {
                scenery.set_if_neq(page_scenery(page));
            }
            run.settle_frames = 0;
            run.phase = Phase::Settling;
        }
        Phase::Settling => {
            let page = run.pages[run.page_index];
            run.settle_frames += 1;
            if run.settle_frames >= page.settle_frames() {
                let path = run.out_dir.join(format!("{}.png", page.id()));
                let index = run.page_index;
                let done = Arc::clone(&run.capture_done);
                let tiles = Arc::clone(&run.captured_tiles);
                let err_slot = Arc::clone(&run.capture_error);
                done.store(false, Ordering::Release);
                commands.spawn(Screenshot::primary_window()).observe(
                    move |captured: On<ScreenshotCaptured>| {
                        match captured.image.clone().try_into_dynamic() {
                            Ok(dyn_img) => {
                                let rgb_bevy = dyn_img.to_rgb8();
                                let (w, h) = rgb_bevy.dimensions();
                                match RgbImage::from_raw(w, h, rgb_bevy.into_raw()) {
                                    Some(rgb) => {
                                        if let Err(err) = rgb.save(&path) {
                                            *err_slot.lock().unwrap() =
                                                Some(format!("save {}: {err}", path.display()));
                                        } else {
                                            let thumb = image::imageops::resize(
                                                &rgb,
                                                SHEET_TILE_W,
                                                SHEET_TILE_H,
                                                FilterType::Triangle,
                                            );
                                            tiles.lock().unwrap().push((index, thumb));
                                        }
                                    }
                                    None => {
                                        *err_slot.lock().unwrap() = Some(format!(
                                            "invalid RGB buffer dimensions {w}x{h} for {}",
                                            path.display()
                                        ));
                                    }
                                }
                            }
                            Err(err) => {
                                *err_slot.lock().unwrap() =
                                    Some(format!("convert {}: {err}", path.display()));
                            }
                        }
                        done.store(true, Ordering::Release);
                    },
                );
                run.wait_frames = 0;
                run.phase = Phase::WaitingCapture;
            }
        }
        Phase::WaitingCapture => {
            run.wait_frames += 1;
            if run.capture_done.load(Ordering::Acquire) {
                let err = run.capture_error.lock().unwrap().take();
                if let Some(err) = err {
                    eprintln!("ui-gallery: {err}");
                    run.phase = Phase::Done;
                    exit.write(AppExit::from_code(1));
                    return;
                }
                run.page_index += 1;
                run.phase = Phase::SetupPage;
            } else if run.wait_frames >= CAPTURE_WAIT_LIMIT {
                let page = run.pages[run.page_index];
                eprintln!("ui-gallery: timed out capturing '{}'", page.id());
                run.phase = Phase::Done;
                exit.write(AppExit::from_code(1));
            }
        }
        Phase::Done => {}
    }
}

fn apply_page(page: GalleryPage, pause: &mut PauseMenuState, panel: &mut Panel) {
    match page {
        GalleryPage::HudLive | GalleryPage::Billboards | GalleryPage::BillboardMatches => {
            pause.resume();
        }
        GalleryPage::Pause(screen) => {
            pause.close_discovery();
            pause.paused = true;
            pause.screen = screen;
        }
        GalleryPage::DiscoverWorkspace(ws) => {
            pause.open_discovery();
            panel.workspace = ws;
            panel.review.preview_digest = None;
        }
        GalleryPage::DiscoverPreview => {
            pause.open_discovery();
            panel.workspace = DiscoveryWorkspace::Review;
            panel.review.preview_digest =
                panel.review.items.first().map(|item| item.digest.clone());
        }
    }
}

/// The scenery each page is shown over: the Scenery page shows a preset
/// so its controls are live; every other page keeps the default, scenery
/// off. Gallery runs keep settings in memory, so nothing is saved.
fn page_scenery(page: GalleryPage) -> ScenerySettings {
    let mut scenery = ScenerySettings::default();
    if page == GalleryPage::Pause(PauseScreen::Scenery) {
        scenery.apply_preset(Preset::Lagoon);
    }
    scenery
}

fn finish_gallery(run: &mut UiGalleryRun, exit: &mut MessageWriter<AppExit>) {
    run.phase = Phase::Done;
    let mut tiles = run.captured_tiles.lock().unwrap();
    tiles.sort_by_key(|(idx, _)| *idx);

    if let Err(err) = write_contact_sheet(&run.out_dir.join("sheet.png"), &tiles) {
        eprintln!("ui-gallery: failed writing sheet.png: {err}");
        exit.write(AppExit::from_code(1));
        return;
    }

    let entries: Vec<GalleryPageEntry> = run
        .pages
        .iter()
        .map(|page| GalleryPageEntry {
            id: page.id().to_owned(),
            title: page.title().to_owned(),
            group: page.group().to_owned(),
            file: format!("{}.png", page.id()),
        })
        .collect();

    if let Err(err) = write_index_html(&run.out_dir.join("index.html"), &entries) {
        eprintln!("ui-gallery: failed writing index.html: {err}");
        exit.write(AppExit::from_code(1));
        return;
    }

    let stamp = GalleryStamp {
        hash: env!("SPATIAL_UI_GALLERY_STAMP").to_owned(),
        pages: entries,
    };
    if let Err(err) = fs::write(run.out_dir.join("stamp.json"), stamp.to_json_pretty()) {
        eprintln!("ui-gallery: failed writing stamp.json: {err}");
        exit.write(AppExit::from_code(1));
        return;
    }

    println!(
        "UI gallery wrote {} pages to {}",
        run.pages.len(),
        run.out_dir.display()
    );
    exit.write(AppExit::Success);
}

fn write_contact_sheet(path: &Path, tiles: &[(usize, RgbImage)]) -> image::ImageResult<()> {
    let count = tiles.len() as u32;
    let cols = SHEET_COLUMNS.min(count.max(1));
    let rows = count.div_ceil(cols).max(1);
    let width = cols * SHEET_TILE_W + (cols + 1) * SHEET_PAD;
    let height = rows * SHEET_TILE_H + (rows + 1) * SHEET_PAD;
    let mut sheet: RgbImage = ImageBuffer::from_pixel(width, height, Rgb([14, 15, 18]));
    for (slot, (_, tile)) in tiles.iter().enumerate() {
        let col = (slot as u32) % cols;
        let row = (slot as u32) / cols;
        let x0 = SHEET_PAD + col * (SHEET_TILE_W + SHEET_PAD);
        let y0 = SHEET_PAD + row * (SHEET_TILE_H + SHEET_PAD);
        image::imageops::overlay(&mut sheet, tile, i64::from(x0), i64::from(y0));
    }
    sheet.save(path)
}

fn write_index_html(path: &Path, pages: &[GalleryPageEntry]) -> std::io::Result<()> {
    let mut cards = String::new();
    for page in pages {
        cards.push_str(&format!(
            "    <figure class=\"card\">\n      <a href=\"{file}\"><img src=\"{file}\" alt=\"{title}\" loading=\"lazy\"></a>\n      <figcaption><span class=\"group\">{group}</span> <strong>{title}</strong> <code>{id}</code></figcaption>\n    </figure>\n",
            file = page.file,
            title = page.title,
            group = page.group,
            id = page.id,
        ));
    }
    let html = format!(
        "<!doctype html>\n<html lang=\"en\">\n<head>\n<meta charset=\"utf-8\">\n<title>Spatial Viewer UI Gallery</title>\n<style>\nbody{{margin:0;padding:24px;background:#0e0f12;color:#ece8df;font-family:system-ui,sans-serif;}}\nh1{{font-size:18px;margin:0 0 16px;letter-spacing:.04em;text-transform:uppercase;color:#d6d0c4;}}\n.grid{{display:grid;grid-template-columns:repeat(auto-fill,minmax(460px,1fr));gap:18px;}}\n.card{{margin:0;background:#17191e;border:1px solid #2b2f38;border-radius:8px;overflow:hidden;}}\n.card img{{display:block;width:100%;height:auto;}}\nfigcaption{{padding:10px 12px;font-size:13px;display:flex;gap:8px;align-items:center;}}\n.group{{background:#282c34;color:#f59e0b;padding:2px 6px;border-radius:4px;font-size:11px;text-transform:uppercase;}}\ncode{{margin-left:auto;color:#8e94a0;font-size:11px;}}\n</style>\n</head>\n<body>\n<h1>Spatial Viewer UI Gallery ({count} pages)</h1>\n<div class=\"grid\">\n{cards}</div>\n</body>\n</html>\n",
        count = pages.len(),
    );
    fs::write(path, html)
}

fn synthetic_image(seed: u32, w: u32, h: u32) -> Image {
    let mut rgba = Vec::with_capacity((w * h * 4) as usize);
    let hue = (seed * 67) % 360;
    for y in 0..h {
        let fy = y as f32 / h.max(1) as f32;
        for x in 0..w {
            let fx = x as f32 / w.max(1) as f32;
            let dx = fx - 0.5;
            let dy = fy - 0.5;
            let dist = (dx * dx + dy * dy).sqrt();
            let ring = ((dist * 10.0).sin() * 0.5 + 0.5) * 0.25;
            let angle = (hue as f32).to_radians();
            let r = (0.35 + 0.45 * (fx + angle.cos() * 0.4).clamp(0.0, 1.0) + ring).min(1.0);
            let g = (0.28 + 0.45 * (fy + angle.sin() * 0.4).clamp(0.0, 1.0) + ring).min(1.0);
            let b = (0.38 + 0.42 * (1.0 - fx * 0.6) + ring).min(1.0);
            rgba.extend_from_slice(&[(r * 255.0) as u8, (g * 255.0) as u8, (b * 255.0) as u8, 255]);
        }
    }
    Image::new(
        Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rgba,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD,
    )
}

fn spawn_billboard(
    commands: &mut Commands,
    key: &str,
    path: &str,
    id: usize,
    size: UVec2,
    texture: Handle<Image>,
) {
    commands.spawn(MediaBillboard {
        image_id: id,
        point_key: Some(key.into()),
        primary_rev: 1,
        settings_key: key.into(),
        path: path.into(),
        is_video: false,
        duration_seconds: None,
        source_size: Some(size),
        texture_side: 256,
        surface_assets: BillboardSurfaceAssets {
            texture_handle: Some(texture),
            ..default()
        },
    });
}

fn seed_fixtures(
    commands: &mut Commands,
    panel: &mut Panel,
    previews: &mut PreviewTextureBank,
    plugins_panel: &mut PluginsPanel,
    controls: &mut ControlPanelState,
    notices: &mut ViewerNotices,
    images: &mut Assets<Image>,
) {
    commands.insert_resource(spatial_viewer_ui::GraphicsSettings::default());
    commands.insert_resource(spatial_viewer_ui::GraphicsStatus {
        gpu_name: "Example discrete GPU".to_owned(),
        solari_unavailable: None,
        lighting: "Raster · default lighting",
    });

    // Live HUD controls + UTF-8 sample notice (verifies real UTF-8 fallback visually).
    let sample_panel: ControlPanel = serde_json::from_value(serde_json::json!({
        "revision": 1,
        "title": "Embeddings",
        "summary": "UMAP 3D · 1,240 items",
        "stats": [
            { "label": "Space", "value": "SigLIP-2 · 日本語 · Привет" },
            { "label": "Axes", "value": "X ↔ Y ▾ → Z" }
        ],
        "widgets": [
            {
                "kind": "choice",
                "id": "sampler",
                "label": "Sampler",
                "value": "umap",
                "options": [
                    { "value": "pca", "label": "PCA" },
                    { "value": "umap", "label": "UMAP" },
                    { "value": "tsne", "label": "t-SNE" },
                    { "value": "pacmap", "label": "PaCMAP" }
                ]
            },
            {
                "kind": "toggle",
                "id": "balance",
                "label": "Balance modalities",
                "value": true
            }
        ]
    }))
    .expect("valid sample control panel");
    controls.apply_panel(sample_panel, 1240, 1240);
    notices.post("Gallery UTF-8 check: UMAP ▾ ↔ → × 日本語 Привет".to_owned());

    let mut components = ComponentsPage::default();
    components.intro = "Optional programs the viewer uses.".to_owned();
    components.rows = vec![ComponentRow {
        id: "ffmpeg",
        name: "FFmpeg".to_owned(),
        status: "Not installed".to_owned(),
        status_ink: MenuInk::Warning,
        used_for: "Used for features such as video playback.".to_owned(),
        about: "Install runs the command below.".to_owned(),
        command: "/opt/homebrew/bin/brew install ffmpeg".to_owned(),
        note: "FFmpeg could not be installed.".to_owned(),
        note_ink: MenuInk::Error,
        output: "error: no space left on device".to_owned(),
        actions: vec![
            (ComponentAction::Install, "Install".to_owned()),
            (ComponentAction::NotNow, "Not now".to_owned()),
        ],
    }];
    commands.insert_resource(components);

    // Plugins panel fixture.
    plugins_panel.set_supported(true);
    plugins_panel.set_connected(true);
    plugins_panel.show_list(PluginsListResponse {
        plugins: vec![
            PluginSummary {
                id: "builtin:embeddings".into(),
                alias: "embeddings".into(),
                name: "Embeddings".into(),
                version: "1.4.0".into(),
                description: "PCA, UMAP, t-SNE & PaCMAP semantic layouts (日本語 / UTF-8)".into(),
                runtime: PluginRuntimeKind::Rust,
                roles: vec![PluginRole::Enricher, PluginRole::Layout],
                enabled: true,
                builtin: true,
                status: PluginStatus::Running,
                status_message: Some("Ready · 4 samplers".into()),
                not_responding: false,
                dependencies: vec![],
                dependents: vec![],
                permissions: vec!["catalog:read".into()],
                os_trusted: true,
                config_panel: None,
                can_rollback: false,
                updatable: false,
                bundled_override: false,
                viewer_modules: vec![],
            },
            PluginSummary {
                id: "builtin:url-catalog".into(),
                alias: "url-catalog".into(),
                name: "URL Catalog".into(),
                version: "1.2.0".into(),
                description: "Paginated web galleries & pooled media fetches".into(),
                runtime: PluginRuntimeKind::Rust,
                roles: vec![PluginRole::Source, PluginRole::Action],
                enabled: true,
                builtin: true,
                status: PluginStatus::Running,
                status_message: Some(
                    "Not responding: missed 3 health checks in a row, last at 14:03:12 UTC".into(),
                ),
                not_responding: true,
                dependencies: vec![],
                dependents: vec![],
                permissions: vec!["network".into()],
                os_trusted: true,
                config_panel: None,
                can_rollback: false,
                updatable: false,
                bundled_override: false,
                viewer_modules: vec![],
            },
        ],
        rollback_available: false,
    });

    // Discover capability offer + seed & neighbor billboards.
    panel.offer = DiscoveryOffer {
        crawlers: vec![CrawlerOffer {
            generation: (1, 1),
            plugin_id: "builtin:url-catalog".into(),
            label: "Web gallery".into(),
        }],
        semantic_target: true,
        batch_commit: true,
    };

    let seed_tex = images.add(synthetic_image(1, 256, 320));
    spawn_billboard(
        commands,
        "local:0:harbor-dusk.png",
        "catalog/harbor-dusk.png",
        1,
        UVec2::new(1024, 1280),
        seed_tex,
    );

    let mut neighbors = Vec::new();
    for i in 0..12u32 {
        let key = format!("local:0:neighbor-{i:02}.png");
        let path = format!("catalog/neighbor-{i:02}.png");
        let tex = images.add(synthetic_image(i + 10, 192, 192));
        spawn_billboard(
            commands,
            &key,
            &path,
            (i + 2) as usize,
            UVec2::new(1024, 1024),
            tex,
        );
        let theta = f64::from(i) * 2.399_963;
        let z = -0.65 + (f64::from(i) / 11.0) * 1.3;
        let r = (1.0 - z * z).max(0.0).sqrt() * 0.72;
        neighbors.push(TargetNeighbor {
            key,
            position: [r * theta.cos(), r * theta.sin(), z],
            distance: 0.18 + f64::from(i) * 0.03,
        });
    }

    let axes = TargetAxes {
        sampler: "umap".into(),
        x_neg: "studio".into(),
        x_pos: "twilight 夜景".into(),
        y_neg: "minimal".into(),
        y_pos: "ornate".into(),
        z_neg: String::new(),
        z_pos: String::new(),
        titles: [
            "studio ↔ twilight 夜景".into(),
            "minimal ↔ ornate".into(),
            "UMAP 3".into(),
        ],
    };
    let dir1 = [0.68, 0.52, 0.51];
    let dir2 = [-0.24, 0.86, 0.45];
    let session = TargetSessionInfo {
        target_id: "gallery-target".into(),
        frame_revision: 1,
        target_revision: 2,
        axes: axes.clone(),
        mean_neighbor_angle: 0.42,
        space_label: "SigLIP-2".into(),
        switch_to_image_space: None,
        neighbors,
        recipe: TargetRecipe {
            frames: vec![axes.clone()],
            directions: vec![
                TargetDirectionSpec {
                    id: 1,
                    frame_revision: 1,
                    direction_xyz: dir1,
                    weight: 0.85,
                },
                TargetDirectionSpec {
                    id: 2,
                    frame_revision: 1,
                    direction_xyz: dir2,
                    weight: 0.45,
                },
            ],
            force: 1.25,
            revision: 2,
        },
        samplers: vec![
            SamplerOption {
                value: "pca".into(),
                label: "PCA".into(),
                state: SamplerState::Ready,
            },
            SamplerOption {
                value: "umap".into(),
                label: "UMAP".into(),
                state: SamplerState::Ready,
            },
            SamplerOption {
                value: "tsne".into(),
                label: "t-SNE".into(),
                state: SamplerState::NeedsFit,
            },
            SamplerOption {
                value: "pacmap".into(),
                label: "PaCMAP".into(),
                state: SamplerState::NeedsFit,
            },
        ],
        fit: None,
        display: Some(TargetDisplay {
            frame_revision: 1,
            target_revision: 2,
            resultant: DisplayCoord::Available([0.42, 0.78, 0.46]),
            directions: vec![
                (1, DisplayCoord::Available(dir1)),
                (2, DisplayCoord::Available(dir2)),
            ],
        }),
    };

    panel.seed_point_key = Some("local:0:harbor-dusk.png".into());
    panel.target.seed_key = Some("local:0:harbor-dusk.png".into());
    panel.target.seed_name = "harbor-dusk.png".into();
    panel.target.phase = TargetPhase::Ready;
    panel.target.apply_session_info(session, false);
    panel.target.show_neighbors = true;
    panel.target.force = 1.25;
    panel.target.directions = vec![
        TargetDirectionRow {
            id: 1,
            frame_revision: 1,
            direction_xyz: dir1,
            display_xyz: dir1,
            display_coord: DisplayCoord::Available(dir1),
            aimed: true,
            weight: 0.85,
            locked_titles: axes.titles.clone(),
            sampler_label: "UMAP".into(),
        },
        TargetDirectionRow {
            id: 2,
            frame_revision: 1,
            direction_xyz: dir2,
            display_xyz: dir2,
            display_coord: DisplayCoord::Available(dir2),
            aimed: true,
            weight: 0.45,
            locked_titles: axes.titles,
            sampler_label: "UMAP".into(),
        },
    ];
    panel.target.live_index = 0;
    panel.target.acknowledged_target_revision = 2;
    panel.target.target_revision = 2;
    panel.target.summary = Some(TargetStateSummary {
        target_revision: 2,
        effective_angle_rad: 0.48,
        effective_force: 1.15,
        match_floor: Some(0.71),
        statuses: vec![],
        recipe: panel
            .target
            .session
            .as_ref()
            .map(|s| s.recipe.clone())
            .unwrap_or_default(),
        display: panel
            .target
            .session
            .as_ref()
            .and_then(|s| s.display.clone()),
    });

    // Pools & Search fixture.
    let mut pool_cfg = ControlValues::new();
    pool_cfg.insert(
        "url".into(),
        ControlValue::Text("https://gallery.example/search?q={query}&page=*".into()),
    );
    panel.pools.pools = vec![
        PoolRow {
            pool: CrawlPool {
                entry: SourceEntry {
                    plugin_id: "builtin:url-catalog".into(),
                    entry_id: "pool-1".into(),
                    config: pool_cfg.clone(),
                },
                enabled: true,
            },
            from_catalog: false,
            label: "Editorial Photography".into(),
            summary: "pages 1–6 · gallery-dl".into(),
            display_identity: "gallery.example/search".into(),
            uses_query: true,
            provider_available: true,
        },
        PoolRow {
            pool: CrawlPool {
                entry: SourceEntry {
                    plugin_id: "builtin:url-catalog".into(),
                    entry_id: "pool-2".into(),
                    config: BTreeMap::new(),
                },
                enabled: true,
            },
            from_catalog: true,
            label: "Archive Landscapes".into(),
            summary: "archive.example · 12 pages".into(),
            display_identity: "archive.example/landscapes".into(),
            uses_query: false,
            provider_available: true,
        },
    ];
    panel.pools.query = "harbor dusk 夜景".into();
    panel.pools.destinations = vec![
        "/catalog/editorial".into(),
        "/catalog/twilight-studies".into(),
    ];
    panel.pools.job = Some(DiscoveryJob {
        task_id: "job-1".into(),
        usage: CrawlUsage {
            pages: 6,
            candidates: 148,
            bytes: 42 << 20,
        },
        budget: CrawlBudget::default(),
        elapsed_ms: 8_420,
        staged: 12,
        skipped: 4,
        message: "Completed 6 pages · 12 candidates staged".into(),
        finished: true,
        cancelled: false,
        error: None,
        pools: vec![PoolProgress {
            entry_id: "pool-1".into(),
            page: 6,
            pages_total: Some(6),
            enumerated: 148,
            fetched: 16,
            staged: 12,
            skipped: 4,
            terminal: Some(PoolEnd::Done),
        }],
    });

    // Review grid + preview lightbox fixture.
    let target_ref = TargetRunRef {
        target_id: "gallery-target".into(),
        revision: 2,
    };
    let mut review_items = Vec::new();
    for i in 0..12u32 {
        let digest = format!("{i:064x}");
        let thumb_tex = images.add(synthetic_image(i + 40, 256, 320));
        for bucket in spatial_api::THUMBNAIL_BUCKETS {
            previews
                .thumbnails
                .insert((digest.clone(), bucket), thumb_tex.clone());
        }
        if i == 0 {
            let orig_tex = images.add(synthetic_image(40, 640, 800));
            previews.originals.insert(digest.clone(), orig_tex);
            previews
                .original_status
                .insert(digest.clone(), OriginalLoadStatus::Ready);
        }
        review_items.push(ReviewItem {
            digest,
            // The previewed item carries a long address so the gallery shows
            // the source well's ellipsis.
            source_url: if i == 0 {
                "https://gallery.example/photos/2026/harbor-at-dusk/long-exposure/harbor-00-original-4096x5120.png".into()
            } else {
                format!("https://gallery.example/photos/harbor-{i:02}.png")
            },
            plugin_id: "builtin:url-catalog".into(),
            width: 1920 + (i % 3) * 320,
            height: 2400 + (i % 2) * 400,
            format: if i % 2 == 0 { "png" } else { "webp" }.into(),
            bytes: 1_850_000 + u64::from(i) * 210_000,
            staged_seq: u64::from(12 - i),
            score: Some(CandidateScore {
                target: target_ref.clone(),
                digest: format!("{i:064x}"),
                match_score: 0.94 - f64::from(i) * 0.025,
                seed_match: 0.78 - f64::from(i) * 0.015,
                delta: 0.16 - f64::from(i) * 0.01,
                movement: 0.42,
                target_drift: 0.11,
                match_floor: Some(0.71),
                near_duplicate_cosine: None,
                duplicate_key: None,
            }),
            dhash: None,
            perceptual_duplicate: false,
            media_type: "image".into(),
        });
    }
    panel.review.order = ReviewOrder::BestMatch;
    panel.review.total_pending = review_items.len() as u32;
    panel.review.destination_id = Some("/catalog/editorial".into());
    for item in review_items.iter().take(3) {
        panel.review.selected.insert(item.digest.clone());
    }
    panel.pools.latest_staged = review_items.iter().take(4).cloned().collect();
    panel.review.items = review_items;
    panel.pending = panel.review.items.len();
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_viewer_ui::gallery_stamp::compute_ui_stamp;
    use std::collections::HashSet;

    #[test]
    fn gallery_landscape_keeps_the_viewers_default_raster_shadows() {
        let mut app = App::new();
        app.add_plugins(crate::graphics::GraphicsPlugin)
            .insert_resource(UiGalleryRun::new(PathBuf::new()))
            .insert_resource(page_scenery(GalleryPage::Pause(PauseScreen::Scenery)))
            .init_resource::<spatial_viewer_ui::ExperimentalSettings>()
            .init_resource::<Assets<StandardMaterial>>()
            .add_message::<AssetEvent<StandardMaterial>>();
        app.update();
        let lighting = app.world().resource::<crate::graphics::Lighting>();
        assert!(!lighting.ray_traced);
        assert!(lighting.shadow_maps);
    }

    #[test]
    fn gallery_pages_leave_discover_before_showing_pause_screens() {
        let mut pause = PauseMenuState::default();
        let mut panel = Panel::default();
        for page in GalleryPage::all() {
            apply_page(page, &mut pause, &mut panel);
            let discover = matches!(
                page,
                GalleryPage::DiscoverWorkspace(_) | GalleryPage::DiscoverPreview
            );
            assert_eq!(pause.discovering(), discover, "{}", page.id());
            if let GalleryPage::Pause(screen) = page {
                assert!(pause.paused);
                assert_eq!(pause.screen, screen);
            }
        }
    }

    #[test]
    fn gallery_covers_every_pause_screen_and_discover_workspace_uniquely() {
        let pages = GalleryPage::all();
        assert!(pages.contains(&GalleryPage::Billboards));
        assert!(pages.contains(&GalleryPage::BillboardMatches));
        let mut ids = HashSet::new();
        for &page in &pages {
            assert!(!page.id().is_empty());
            assert!(!page.title().is_empty());
            assert!(
                ids.insert(page.id()),
                "duplicate gallery page id: {}",
                page.id()
            );
        }

        for &screen in PauseScreen::ALL {
            if screen == PauseScreen::Discover {
                for &ws in DiscoveryWorkspace::ALL {
                    assert!(
                        pages.contains(&GalleryPage::DiscoverWorkspace(ws)),
                        "missing DiscoveryWorkspace::{ws:?} in GalleryPage::all()"
                    );
                }
                assert!(pages.contains(&GalleryPage::DiscoverPreview));
            } else {
                assert!(
                    pages.contains(&GalleryPage::Pause(screen)),
                    "missing PauseScreen::{screen:?} in GalleryPage::all()"
                );
            }
        }
    }

    #[test]
    fn compile_time_stamp_matches_runtime_stamp() {
        let viewer_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .parent()
            .and_then(Path::parent)
            .expect("viewer workspace root");
        let runtime_hash = compute_ui_stamp(viewer_root).expect("compute runtime stamp");
        assert_eq!(env!("SPATIAL_UI_GALLERY_STAMP"), runtime_hash);
    }
}
