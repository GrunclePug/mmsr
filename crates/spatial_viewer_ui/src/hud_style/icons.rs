//! Embedded SVG icons rasterized into crisp, tintable alpha-mask textures.
//!
//! Each icon ships as an SVG under `assets/icons/` and is rasterized
//! at startup via `resvg` into an oversampled `128×128` straight-alpha white
//! mask (`rgb = 255` everywhere, including transparent pixels, so bilinear
//! filtering never produces dark edge fringes). Tint with [`ImageNode::color`].

use bevy::asset::{uuid_handle, RenderAssetUsages};
use bevy::image::ImageSampler;
use bevy::prelude::*;
use bevy::render::render_resource::{Extent3d, TextureDimension, TextureFormat};
use resvg::{tiny_skia, usvg};

/// Oversampled texture resolution for embedded icons, crisp at high virtual DPI.
const ICON_RASTER_SIZE_PX: u32 = 128;

/// Embedded monochrome HUD icons.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HudIcon {
    Billboards,
    Folders,
    Search,
    Undo,
    Redo,
    Menu,
    Performance,
    ChevronLeft,
    ChevronRight,
    ChevronDown,
    Check,
    Expand,
    Minimize,
    ReturnArrow,
    OpenExternal,
    ResetView,
    Swap,
    Close,
}

const BILLBOARDS_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90101");
const FOLDERS_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90102");
const SEARCH_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90103");
const UNDO_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90104");
const REDO_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90105");
const MENU_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90106");
const PERFORMANCE_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90107");
const CHEVRON_LEFT_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90110");
const CHEVRON_RIGHT_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90108");
const CHEVRON_DOWN_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90109");
const CHECK_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90111");
const EXPAND_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90112");
const OPEN_EXTERNAL_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90113");
const RESET_VIEW_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90114");
const SWAP_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90115");
const MINIMIZE_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90116");
const RETURN_ARROW_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90117");
const CLOSE_HANDLE: Handle<Image> = uuid_handle!("37c91e95-7cb1-43c9-bf50-c78f8bb90118");

const CHECK_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="#ffffff" stroke-width="2.1" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12.5 9.5 17 19 7.5"/></svg>"##;
const EXPAND_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="#ffffff" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M14.5 3.5h6v6"/><path d="M9.5 20.5h-6v-6"/><path d="M20.5 3.5l-6.5 6.5"/><path d="M3.5 20.5l6.5-6.5"/></svg>"##;
const MINIMIZE_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="#ffffff" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M3.5 3.5l6.5 6.5"/><path d="M10 4.5v5.5H4.5"/><path d="M20.5 20.5l-6.5-6.5"/><path d="M14 19.5V14h5.5"/></svg>"##;
const RETURN_ARROW_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="#ffffff" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round"><path d="M5 12h14"/><path d="M13 6l6 6-6 6"/></svg>"##;
const OPEN_EXTERNAL_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M15 4h5v5"/><path d="M10 14 20 4"/><path d="M19 13v5a2 2 0 0 1-2 2H6a2 2 0 0 1-2-2V7a2 2 0 0 1 2-2h5"/></svg>"##;
const RESET_VIEW_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M3 12a9 9 0 1 0 3-6.7L3 8"/><path d="M3 3v5h5"/></svg>"##;
const SWAP_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="#ffffff" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="m7 4-4 4 4 4"/><path d="M3 8h18"/><path d="m17 20 4-4-4-4"/><path d="M21 16H3"/></svg>"##;
const CLOSE_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 24 24" width="24" height="24" fill="none" stroke="#ffffff" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M5 5l14 14"/><path d="M19 5 5 19"/></svg>"##;

const EMBEDDED_ICONS: [(HudIcon, Handle<Image>, &str); 18] = [
    (
        HudIcon::Billboards,
        BILLBOARDS_HANDLE,
        include_str!("../../../../assets/icons/billboards.svg"),
    ),
    (
        HudIcon::Folders,
        FOLDERS_HANDLE,
        include_str!("../../../../assets/icons/folders.svg"),
    ),
    (
        HudIcon::Search,
        SEARCH_HANDLE,
        include_str!("../../../../assets/icons/search.svg"),
    ),
    (
        HudIcon::Undo,
        UNDO_HANDLE,
        include_str!("../../../../assets/icons/undo.svg"),
    ),
    (
        HudIcon::Redo,
        REDO_HANDLE,
        include_str!("../../../../assets/icons/redo.svg"),
    ),
    (
        HudIcon::Menu,
        MENU_HANDLE,
        include_str!("../../../../assets/icons/menu.svg"),
    ),
    (
        HudIcon::Performance,
        PERFORMANCE_HANDLE,
        include_str!("../../../../assets/icons/performance.svg"),
    ),
    (
        HudIcon::ChevronLeft,
        CHEVRON_LEFT_HANDLE,
        include_str!("../../../../assets/icons/chevron-left.svg"),
    ),
    (
        HudIcon::ChevronRight,
        CHEVRON_RIGHT_HANDLE,
        include_str!("../../../../assets/icons/chevron-right.svg"),
    ),
    (
        HudIcon::ChevronDown,
        CHEVRON_DOWN_HANDLE,
        include_str!("../../../../assets/icons/chevron-down.svg"),
    ),
    (HudIcon::Check, CHECK_HANDLE, CHECK_SVG),
    (HudIcon::Expand, EXPAND_HANDLE, EXPAND_SVG),
    (HudIcon::Minimize, MINIMIZE_HANDLE, MINIMIZE_SVG),
    (HudIcon::ReturnArrow, RETURN_ARROW_HANDLE, RETURN_ARROW_SVG),
    (
        HudIcon::OpenExternal,
        OPEN_EXTERNAL_HANDLE,
        OPEN_EXTERNAL_SVG,
    ),
    (HudIcon::ResetView, RESET_VIEW_HANDLE, RESET_VIEW_SVG),
    (HudIcon::Swap, SWAP_HANDLE, SWAP_SVG),
    (HudIcon::Close, CLOSE_HANDLE, CLOSE_SVG),
];

impl HudIcon {
    /// Deterministic asset handle populated by [`super::HudStylePlugin`].
    pub fn handle(self) -> Handle<Image> {
        match self {
            Self::Billboards => BILLBOARDS_HANDLE,
            Self::Folders => FOLDERS_HANDLE,
            Self::Search => SEARCH_HANDLE,
            Self::Undo => UNDO_HANDLE,
            Self::Redo => REDO_HANDLE,
            Self::Menu => MENU_HANDLE,
            Self::Performance => PERFORMANCE_HANDLE,
            Self::ChevronLeft => CHEVRON_LEFT_HANDLE,
            Self::ChevronRight => CHEVRON_RIGHT_HANDLE,
            Self::ChevronDown => CHEVRON_DOWN_HANDLE,
            Self::Check => CHECK_HANDLE,
            Self::Expand => EXPAND_HANDLE,
            Self::Minimize => MINIMIZE_HANDLE,
            Self::ReturnArrow => RETURN_ARROW_HANDLE,
            Self::OpenExternal => OPEN_EXTERNAL_HANDLE,
            Self::ResetView => RESET_VIEW_HANDLE,
            Self::Swap => SWAP_HANDLE,
            Self::Close => CLOSE_HANDLE,
        }
    }
}

/// Rasterize an SVG document into a `size_px × size_px` white straight-alpha
/// Bevy [`Image`] mask suitable for tinting with [`ImageNode::color`].
pub(crate) fn rasterize_svg_icon(svg: &str, size_px: u32) -> Result<Image, String> {
    let options = usvg::Options::default();
    let tree = usvg::Tree::from_str(svg, &options).map_err(|error| error.to_string())?;
    let mut pixmap = tiny_skia::Pixmap::new(size_px, size_px)
        .ok_or_else(|| format!("invalid icon raster size {size_px}"))?;
    let svg_size = tree.size();
    let sx = size_px as f32 / svg_size.width().max(1.0);
    let sy = size_px as f32 / svg_size.height().max(1.0);
    let scale = sx.min(sy);
    let offset_x = (size_px as f32 - svg_size.width() * scale) * 0.5;
    let offset_y = (size_px as f32 - svg_size.height() * scale) * 0.5;
    let transform =
        tiny_skia::Transform::from_scale(scale, scale).post_translate(offset_x, offset_y);
    resvg::render(&tree, transform, &mut pixmap.as_mut());

    // Store pure white RGB everywhere (including transparent pixels) so GPU
    // bilinear filtering blends only alpha and never introduces dark fringes.
    let mut rgba = Vec::with_capacity((size_px * size_px * 4) as usize);
    for pixel in pixmap.pixels() {
        rgba.extend_from_slice(&[255, 255, 255, pixel.alpha()]);
    }
    let mut image = Image::new(
        Extent3d {
            width: size_px,
            height: size_px,
            depth_or_array_layers: 1,
        },
        TextureDimension::D2,
        rgba,
        TextureFormat::Rgba8UnormSrgb,
        RenderAssetUsages::RENDER_WORLD | RenderAssetUsages::MAIN_WORLD,
    );
    image.sampler = ImageSampler::linear();
    Ok(image)
}

/// Populate `Assets<Image>` with every embedded SVG icon. Without image
/// assets (e.g. minimal headless unit tests), this is a no-op.
pub(super) fn add_embedded_icons(app: &mut App) {
    let Some(mut images) = app.world_mut().get_resource_mut::<Assets<Image>>() else {
        return;
    };
    for (icon, handle, svg) in EMBEDDED_ICONS {
        match rasterize_svg_icon(svg, ICON_RASTER_SIZE_PX) {
            Ok(image) => {
                if let Err(error) = images.insert(handle.id(), image) {
                    error!("Could not add the {icon:?} icon: {error}");
                }
            }
            Err(error) => error!("Could not rasterize the embedded {icon:?} SVG icon: {error}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedded_svg_icons_rasterize_cleanly_as_white_alpha_masks() {
        for (icon, _, svg) in EMBEDDED_ICONS {
            let image = rasterize_svg_icon(svg, ICON_RASTER_SIZE_PX)
                .unwrap_or_else(|err| panic!("{icon:?} failed to rasterize: {err}"));
            let data = image.data.as_ref().expect("icon bytes");
            assert_eq!(
                data.len(),
                (ICON_RASTER_SIZE_PX * ICON_RASTER_SIZE_PX * 4) as usize
            );
            let mut non_zero_alpha = 0usize;
            for px in data.as_chunks::<4>().0 {
                assert_eq!(&px[..3], &[255, 255, 255], "{icon:?} has non-white RGB");
                if px[3] > 0 {
                    non_zero_alpha += 1;
                }
            }
            assert!(non_zero_alpha > 32, "{icon:?} rasterized empty");
        }
    }

    #[test]
    fn icons_load_into_the_app_at_their_handles() {
        let mut app = App::new();
        app.add_plugins((MinimalPlugins, AssetPlugin::default()))
            .init_asset::<Image>();
        add_embedded_icons(&mut app);
        let images = app.world().resource::<Assets<Image>>();
        for (icon, _, _) in EMBEDDED_ICONS {
            assert!(images.get(icon.handle().id()).is_some(), "{icon:?}");
        }
    }

    #[test]
    fn minimize_arrows_point_inward_and_return_arrow_points_right() {
        let sum_alpha = |img: &Image, x0: u32, y0: u32, x1: u32, y1: u32| -> u64 {
            let data = img.data.as_ref().expect("rgba bytes");
            let w = img.width();
            let mut sum = 0u64;
            for y in y0..y1 {
                for x in x0..x1 {
                    sum += u64::from(data[((y * w + x) * 4 + 3) as usize]);
                }
            }
            sum
        };
        let min_img = rasterize_svg_icon(MINIMIZE_SVG, ICON_RASTER_SIZE_PX).unwrap();
        // Inward arrowheads sit near the center (18..46), not out along the corner wings.
        let inner = sum_alpha(&min_img, 18, 18, 46, 46);
        let top_left_corner_wing = sum_alpha(&min_img, 14, 8, 26, 14);
        assert!(
            inner > top_left_corner_wing * 4,
            "minimize arrowheads should point inward toward center (inner={inner}, outer_wing={top_left_corner_wing})"
        );

        let arrow_img = rasterize_svg_icon(RETURN_ARROW_SVG, ICON_RASTER_SIZE_PX).unwrap();
        // Right-pointing (+X) arrow has more ink on the right half (arrowhead) than the left half (tail).
        let left_half = sum_alpha(
            &arrow_img,
            0,
            0,
            ICON_RASTER_SIZE_PX / 2,
            ICON_RASTER_SIZE_PX,
        );
        let right_half = sum_alpha(
            &arrow_img,
            ICON_RASTER_SIZE_PX / 2,
            0,
            ICON_RASTER_SIZE_PX,
            ICON_RASTER_SIZE_PX,
        );
        assert!(
            right_half > left_half,
            "return arrow must point +X (left={left_half}, right={right_half})"
        );
    }
}
