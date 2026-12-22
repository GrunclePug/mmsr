//! Machined chassis surfaces: panels, the dock, section trays, wells,
//! raised keys and translucent floating chips, drawn by one shader.

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::shader::ShaderRef;
use bevy::ui::UiGlobalTransform;
use bevy::ui_render::prelude::UiMaterial;
use spatial_theme::{Gradient, Theme};

use super::color::{srgb, srgb_with_alpha};
use super::interaction::HudInteraction;
use super::material::{HudMaterialSpec, NodeMetrics};
use super::shape::{Corner, CornerShape};

/// Radius that softens the vertices of a chamfer cut, in logical pixels.
pub const CHAMFER_SOFTEN_PX: f32 = 2.5;

/// Theme surface a [`Chassis`] node draws.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChassisSurface {
    /// Main floating panel: chassis gradient, chamfer, grain.
    Panel,
    /// Bottom dock: chassis gradient with the dock's radius and chamfer.
    Dock,
    /// Recessed section card.
    Tray,
    /// Sunken input well.
    Well,
    /// Raised neutral key.
    Raised,
    /// Translucent chip or overlay floating over the scene.
    Floating,
    /// Tooltip: darker than the panels it opens over, with a bright edge.
    Tip,
}

/// Perforated speaker-grille area inside a chassis node.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GrilleRegion {
    /// Area in logical pixels, relative to the node's upper-left corner.
    pub rect: Rect,
    /// Width of the soft fade at the left and right ends, as a fraction of
    /// the area's width (0 for hard ends).
    pub edge_fade: f32,
}

/// A themed chassis surface. Spawn it on a UI node; the HUD style plugin
/// adds and maintains its [`ChassisMaterial`] and sets the node's
/// `border_radius` to the smallest rounded box holding the silhouette, so
/// Bevy's shadows and outlines follow it.
///
/// The material draws inside the node only. Give the node a
/// [`chassis_drop_shadow`] or [`floating_drop_shadow`] for the lift shadow
/// under floating surfaces.
#[derive(Component, Debug, Clone, PartialEq)]
#[require(Node)]
pub struct Chassis {
    /// Theme surface.
    pub surface: ChassisSurface,
    /// Corners (in [`Corner`] order) that take the surface's chamfer, for
    /// panels and the dock.
    pub chamfers: [bool; 4],
    /// Draw the accent glow along chamfered corners.
    pub glow: bool,
    /// Optional speaker-grille perforation. A [`GrilleSlot`] child keeps it
    /// over its own laid-out rect.
    pub grille: Option<GrilleRegion>,
    /// Corner radius in logical pixels instead of the theme's, such as a
    /// pill radius for chips. Clamped to the node like any radius.
    pub radius: Option<f32>,
}

const ALL_CORNERS: [Corner; 4] = [
    Corner::TopLeft,
    Corner::TopRight,
    Corner::BottomRight,
    Corner::BottomLeft,
];

impl Chassis {
    /// A floating panel with its chamfer and glow at the upper right.
    pub const fn panel() -> Self {
        Self::chamfered(ChassisSurface::Panel)
    }

    /// The dock, chamfered and glowing at the upper right.
    pub const fn dock() -> Self {
        Self::chamfered(ChassisSurface::Dock)
    }

    /// A recessed section card.
    pub const fn tray() -> Self {
        Self::plain(ChassisSurface::Tray)
    }

    /// A sunken input well.
    pub const fn well() -> Self {
        Self::plain(ChassisSurface::Well)
    }

    /// A raised key.
    pub const fn raised() -> Self {
        Self::plain(ChassisSurface::Raised)
    }

    /// A translucent overlay with the theme's popover radius. Chips take a
    /// pill radius with [`Chassis::with_radius`].
    pub const fn floating() -> Self {
        Self::plain(ChassisSurface::Floating)
    }

    /// A tooltip.
    pub const fn tip() -> Self {
        Self::plain(ChassisSurface::Tip)
    }

    const fn chamfered(surface: ChassisSurface) -> Self {
        Self {
            surface,
            chamfers: [false, true, false, false],
            glow: true,
            grille: None,
            radius: None,
        }
    }

    const fn plain(surface: ChassisSurface) -> Self {
        Self {
            surface,
            chamfers: [false; 4],
            glow: false,
            grille: None,
            radius: None,
        }
    }

    /// The same chassis with its corners rounded by `radius` instead of the
    /// theme's radius.
    pub fn with_radius(mut self, radius: f32) -> Self {
        self.radius = Some(radius);
        self
    }

    /// The same chassis with a grille over `rect`.
    pub fn with_grille(mut self, rect: Rect, edge_fade: f32) -> Self {
        self.grille = Some(GrilleRegion { rect, edge_fade });
        self
    }

    /// The same chassis with its chamfer at `corner`, or none.
    pub fn with_chamfer(mut self, corner: Option<Corner>) -> Self {
        self.chamfers = [false; 4];
        if let Some(corner) = corner {
            self.chamfers[corner.index()] = true;
        }
        self
    }

    /// The same chassis with chamfers on each corner in `corners`.
    pub fn with_chamfers(mut self, corners: &[Corner]) -> Self {
        self.chamfers = [false; 4];
        for &corner in corners {
            self.chamfers[corner.index()] = true;
        }
        self
    }

    /// The same chassis with or without the chamfer glow.
    pub fn with_glow(mut self, glow: bool) -> Self {
        self.glow = glow;
        self
    }

    /// Outline under `theme`, for drawing and hit tests. Fit it to the
    /// node's size with [`CornerShape::fit`] for measurements.
    pub fn shape(&self, theme: &Theme) -> CornerShape {
        let shape = &theme.shape;
        let (radius, chamfer) = match self.surface {
            ChassisSurface::Panel => (shape.corner_radius_px, shape.chamfer_px),
            ChassisSurface::Dock => (shape.dock_radius_px, shape.dock_chamfer_px),
            ChassisSurface::Tray => (theme.section.radius_px, 0.0),
            ChassisSurface::Well | ChassisSurface::Raised => (shape.control_radius_px, 0.0),
            ChassisSurface::Floating | ChassisSurface::Tip => (shape.popover_radius_px, 0.0),
        };
        let mut outline = CornerShape::rounded(self.radius.unwrap_or(radius));
        if chamfer > 0.0 {
            for corner in ALL_CORNERS {
                if self.chamfers[corner.index()] {
                    outline = outline.with_chamfer(corner, chamfer, CHAMFER_SOFTEN_PX);
                }
            }
        }
        outline
    }
}

/// Bevy's shadow blur for a CSS blur radius. CSS blurs with a Gaussian of
/// half the radius as its standard deviation; Bevy takes the deviation.
pub fn css_blur(radius: f32) -> Val {
    Val::Px(radius * 0.5)
}

/// A shadow of `color` offset `y` pixels down, blurred like a CSS shadow
/// with blur radius `blur`.
pub fn css_shadow(color: Color, y: f32, blur: f32) -> ShadowStyle {
    ShadowStyle {
        color,
        x_offset: Val::ZERO,
        y_offset: Val::Px(y),
        spread_radius: Val::ZERO,
        blur_radius: css_blur(blur),
    }
}

/// A black drop shadow `y` pixels down with CSS blur radius `blur`.
#[allow(clippy::disallowed_methods)]
pub(crate) fn drop_shadow(alpha: f32, y: f32, blur: f32) -> ShadowStyle {
    css_shadow(Color::srgba(0.0, 0.0, 0.0, alpha), y, blur)
}

/// The lift shadow the design puts under the main panels and the dock. Bevy
/// draws it under the node's rounded box, which the chassis sets to the
/// smallest one holding its silhouette.
pub fn chassis_drop_shadow() -> BoxShadow {
    BoxShadow(vec![
        drop_shadow(0.5, 18.0, 26.0),
        drop_shadow(0.55, 3.0, 4.0),
    ])
}

/// The softer shadow under floating chips and overlays.
pub fn floating_drop_shadow() -> BoxShadow {
    BoxShadow(vec![drop_shadow(0.45, 6.0, 16.0)])
}

/// Marks a child node whose laid-out rect is the speaker grille of the
/// nearest [`Chassis`] above it, so the grille follows a responsive layout.
/// The slot owns that chassis's `grille`.
#[derive(Component, Debug, Clone, Copy, PartialEq, Default)]
#[require(Node)]
pub struct GrilleSlot {
    /// Width of the soft fade at the left and right ends, as a fraction of
    /// the slot's width (0 for hard ends).
    pub edge_fade: f32,
}

/// Upper-left corner of a laid-out node, in physical pixels.
fn node_origin(node: &ComputedNode, transform: &UiGlobalTransform) -> Vec2 {
    transform.translation - node.size() * 0.5
}

/// Point each slot's chassis grille at the slot's laid-out rect. Runs after
/// layout and before the material sync, which draws the result.
pub fn place_grille_slots(
    slots: Query<(&GrilleSlot, &ComputedNode, &UiGlobalTransform, &ChildOf)>,
    parents: Query<&ChildOf>,
    mut chassis: Query<(&mut Chassis, &ComputedNode, &UiGlobalTransform)>,
) {
    for (slot, node, transform, parent) in &slots {
        let owner = std::iter::once(parent.parent())
            .chain(parents.iter_ancestors(parent.parent()))
            .find(|entity| chassis.contains(*entity));
        let Some(Ok((mut chassis, frame, frame_transform))) =
            owner.map(|owner| chassis.get_mut(owner))
        else {
            continue;
        };
        let scale = node.inverse_scale_factor();
        let min = (node_origin(node, transform) - node_origin(frame, frame_transform)) * scale;
        let region = GrilleRegion {
            rect: Rect::from_corners(min, min + node.size() * scale),
            edge_fade: slot.edge_fade,
        };
        if chassis.grille != Some(region) {
            chassis.grille = Some(region);
        }
    }
}

/// Shader parameters for [`ChassisMaterial`]. Colors are sRGB with
/// straight alpha; lengths are logical pixels.
#[derive(ShaderType, Debug, Clone, Default, PartialEq)]
pub struct ChassisUniform {
    /// Upper gradient stop.
    pub fill_top: Vec4,
    /// Lower gradient stop.
    pub fill_bottom: Vec4,
    /// Inner line along the upper edge.
    pub top_line: Vec4,
    /// Inner line along the lower edge.
    pub bottom_line: Vec4,
    /// Hairline outline.
    pub outline: Vec4,
    /// Corner radii in [`Corner`] order.
    pub radii: Vec4,
    /// Corner cuts in [`Corner`] order.
    pub chamfers: Vec4,
    /// Cut softening, outline width, gradient end (0..1), scale factor.
    pub shape: Vec4,
    /// Inner shadow offset, blur and opacity, then grain strength.
    pub inset: Vec4,
    /// Grain tint.
    pub grain_tint: Vec4,
    /// Grille area: x, y, width, height (zero width disables it).
    pub grille_rect: Vec4,
    /// Grille pitch, hole radius, opacity and edge fade.
    pub grille: Vec4,
    /// Grille hole color.
    pub grille_recess: Vec4,
    /// Grille lower-lip color.
    pub grille_rim: Vec4,
    /// Chamfer glow start color.
    pub glow_start: Vec4,
    /// Chamfer glow end color.
    pub glow_end: Vec4,
    /// Glow corner bitmask (4-bit mask in [`Corner`] order, 0 = none),
    /// stroke width, halo blur and halo opacity.
    pub glow: Vec4,
}

/// UI material for [`Chassis`] surfaces.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct ChassisMaterial {
    /// Shader parameters.
    #[uniform(0)]
    pub uniform: ChassisUniform,
}

impl UiMaterial for ChassisMaterial {
    fn fragment_shader() -> ShaderRef {
        "embedded://spatial_viewer_ui/hud_style/shaders/chassis.wgsl".into()
    }
}

impl HudMaterialSpec for Chassis {
    type Material = ChassisMaterial;

    fn material(
        &self,
        theme: &Theme,
        node: NodeMetrics,
        _state: HudInteraction,
    ) -> ChassisMaterial {
        ChassisMaterial {
            uniform: chassis_uniform(self, theme, node),
        }
    }

    fn border_radius(&self, theme: &Theme) -> Option<BorderRadius> {
        Some(self.shape(theme).border_radius())
    }
}

/// Fill, inner lines and inner shadow of one surface. `alpha` scales the
/// fill as the theme's contrast guard assumes for that surface: the main
/// chassis by `chassis_alpha`, floating surfaces by `translucent_alpha`, and
/// trays, wells and keys not at all.
struct SurfaceLook {
    fill: Gradient,
    alpha: f32,
    gradient_end: f32,
    top_line: Vec4,
    bottom_line: Vec4,
    outline: Vec4,
    inset: Vec3,
    grain: f32,
}

fn surface_look(surface: ChassisSurface, theme: &Theme) -> SurfaceLook {
    let black = |alpha| Vec4::new(0.0, 0.0, 0.0, alpha);
    let specular = srgb(theme.border.specular);
    let subtle = srgb(theme.border.subtle);
    let grain = theme.surface.grain_strength;
    let chassis = |fill| SurfaceLook {
        fill,
        alpha: theme.surface.chassis_alpha,
        gradient_end: 0.8,
        top_line: specular,
        bottom_line: black(0.6),
        outline: subtle,
        inset: Vec3::ZERO,
        grain,
    };
    match surface {
        ChassisSurface::Panel | ChassisSurface::Dock => chassis(theme.surface.chassis),
        ChassisSurface::Raised => SurfaceLook {
            alpha: 1.0,
            gradient_end: 1.0,
            bottom_line: black(0.5),
            ..chassis(theme.surface.raised)
        },
        ChassisSurface::Floating => SurfaceLook {
            alpha: theme.surface.translucent_alpha,
            gradient_end: 1.0,
            bottom_line: Vec4::ZERO,
            outline: Vec4::ZERO,
            ..chassis(theme.surface.chassis)
        },
        ChassisSurface::Tip => SurfaceLook {
            alpha: 1.0,
            gradient_end: 1.0,
            top_line: Vec4::ZERO,
            bottom_line: Vec4::ZERO,
            outline: srgb_with_alpha(theme.ink.muted, 0.7),
            grain: 0.0,
            ..chassis(theme.surface.sunken)
        },
        ChassisSurface::Tray => SurfaceLook {
            fill: theme.surface.tray,
            alpha: 1.0,
            gradient_end: 1.0,
            top_line: Vec4::ZERO,
            bottom_line: subtle,
            outline: black(0.35),
            inset: Vec3::new(2.0, 6.0, 0.72),
            grain: 0.0,
        },
        ChassisSurface::Well => SurfaceLook {
            fill: theme.surface.sunken,
            alpha: 1.0,
            gradient_end: 1.0,
            top_line: Vec4::ZERO,
            bottom_line: subtle,
            outline: Vec4::ZERO,
            inset: Vec3::new(2.0, 5.0, 0.85),
            grain: 0.0,
        },
    }
}

/// Map a chassis spec and the theme onto shader parameters.
pub fn chassis_uniform(chassis: &Chassis, theme: &Theme, node: NodeMetrics) -> ChassisUniform {
    let look = surface_look(chassis.surface, theme);
    let shape = chassis.shape(theme).fit(node.size);
    let mut glow_mask = 0u32;
    if chassis.glow {
        for corner in ALL_CORNERS {
            let index = corner.index();
            if chassis.chamfers[index] && shape.chamfers[index] > 0.0 {
                glow_mask |= 1u32 << index;
            }
        }
    }
    let grille = &theme.grille;
    let (grille_rect, edge_fade) = chassis.grille.map_or((Vec4::ZERO, 0.0), |region| {
        let rect = region.rect;
        (
            Vec4::new(rect.min.x, rect.min.y, rect.width(), rect.height()),
            region.edge_fade,
        )
    });
    ChassisUniform {
        fill_top: srgb_with_alpha(look.fill.top, look.alpha),
        fill_bottom: srgb_with_alpha(look.fill.bottom, look.alpha),
        top_line: look.top_line,
        bottom_line: look.bottom_line,
        outline: look.outline,
        radii: shape.radii_vec(),
        chamfers: shape.chamfers_vec(),
        shape: Vec4::new(
            shape.soften,
            theme.border.hairline_px,
            look.gradient_end,
            node.scale,
        ),
        inset: look.inset.extend(look.grain),
        grain_tint: srgb(theme.ink.primary),
        grille_rect,
        grille: Vec4::new(grille.pitch_px, grille.radius_px, grille.opacity, edge_fade),
        grille_recess: srgb(grille.recess),
        grille_rim: srgb(grille.rim),
        glow_start: srgb(theme.shape.chamfer_glow_start),
        glow_end: srgb(theme.shape.chamfer_glow_end),
        glow: Vec4::new(glow_mask as f32, theme.border.chamfer_stroke_px, 6.0, 0.45),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_theme::{Rgba, ThemeRegistry, CLASSIC_PRESET_ID};

    const NODE: NodeMetrics = NodeMetrics {
        size: Vec2::new(400.0, 200.0),
        scale: 2.0,
    };

    #[test]
    fn panel_maps_theme_tokens_to_srgb_uniforms() {
        let theme = Theme::default();
        let uniform = chassis_uniform(&Chassis::panel(), &theme, NODE);
        let top = theme.surface.chassis.top;
        assert_eq!(
            uniform.fill_top,
            srgb_with_alpha(top, theme.surface.chassis_alpha)
        );
        // Uniforms keep the token's sRGB channels; shaders encode on output.
        assert_eq!(
            uniform.fill_top.truncate(),
            Vec4::from_array(top.0).truncate()
        );
        assert_eq!(uniform.chamfers.y, theme.shape.chamfer_px);
        assert_eq!(uniform.radii.x, theme.shape.corner_radius_px);
        assert_eq!(uniform.glow.x, (1u32 << Corner::TopRight.index()) as f32);
        assert_eq!(uniform.shape.w, 2.0);
        assert_eq!(uniform.inset.w, theme.surface.grain_strength);
    }

    #[test]
    fn multi_corner_chamfers_cut_and_glow_every_selected_corner() {
        let theme = Theme::default();
        let chassis = Chassis::panel().with_chamfers(&[Corner::TopRight, Corner::BottomLeft]);
        let uniform = chassis_uniform(&chassis, &theme, NODE);
        assert_eq!(uniform.chamfers.x, 0.0);
        assert_eq!(uniform.chamfers.y, theme.shape.chamfer_px);
        assert_eq!(uniform.chamfers.z, 0.0);
        assert_eq!(uniform.chamfers.w, theme.shape.chamfer_px);
        let expected_mask =
            (1u32 << Corner::TopRight.index()) | (1u32 << Corner::BottomLeft.index());
        assert_eq!(uniform.glow.x, expected_mask as f32);
        let radius = chassis.shape(&theme).border_radius();
        assert_eq!(radius.top_right, Val::Px(theme.shape.chamfer_px));
        assert_eq!(radius.bottom_left, Val::Px(theme.shape.chamfer_px));
    }

    #[test]
    fn classic_has_no_chamfer_or_glow() {
        let theme = ThemeRegistry::get(CLASSIC_PRESET_ID).expect("classic preset");
        let uniform = chassis_uniform(&Chassis::panel(), &theme, NODE);
        assert_eq!(uniform.chamfers, Vec4::ZERO);
        assert_eq!(uniform.glow.x, 0.0);
        assert_eq!(uniform.grille.z, 0.0);
    }

    #[test]
    fn grille_rect_and_trays() {
        let theme = Theme::default();
        let rect = Rect::new(10.0, 4.0, 210.0, 18.0);
        let chassis = Chassis::tray().with_grille(rect, 0.15);
        let uniform = chassis_uniform(&chassis, &theme, NODE);
        assert_eq!(uniform.grille_rect, Vec4::new(10.0, 4.0, 200.0, 14.0));
        assert_eq!(uniform.grille.w, 0.15);
        assert_eq!(uniform.radii.x, theme.section.radius_px);
        assert!(uniform.inset.z > 0.0);
        assert_eq!(uniform.fill_top, srgb(theme.surface.tray.top));
    }

    #[test]
    fn chassis_alpha_scales_the_fill() {
        let mut theme = Theme::default();
        theme.surface.chassis_alpha = 0.5;
        theme.surface.chassis.top = Rgba::new(0.2, 0.2, 0.2, 0.8);
        let uniform = chassis_uniform(&Chassis::dock(), &theme, NODE);
        assert!((uniform.fill_top.w - 0.4).abs() < 1e-6);
        assert_eq!(uniform.radii.x, theme.shape.dock_radius_px);
    }

    #[test]
    fn each_surface_takes_the_opacity_the_contrast_guard_assumes() {
        // Classic's chassis is translucent; its keys, trays and wells are
        // not, and floating chips use the translucent alpha.
        let theme = ThemeRegistry::get(CLASSIC_PRESET_ID).expect("classic preset");
        let surface = &theme.surface;
        assert!(surface.chassis_alpha < 1.0);
        let fill_alpha = |chassis: Chassis| chassis_uniform(&chassis, &theme, NODE).fill_top.w;
        let expected = [
            (
                Chassis::panel(),
                surface.chassis.top.0[3] * surface.chassis_alpha,
            ),
            (
                Chassis::dock(),
                surface.chassis.top.0[3] * surface.chassis_alpha,
            ),
            (Chassis::raised(), surface.raised.top.0[3]),
            (Chassis::tray(), surface.tray.top.0[3]),
            (Chassis::well(), surface.sunken.top.0[3]),
            (
                Chassis::floating(),
                surface.chassis.top.0[3] * surface.translucent_alpha,
            ),
        ];
        for (chassis, alpha) in expected {
            let surface_kind = chassis.surface;
            assert!(
                (fill_alpha(chassis) - alpha).abs() < 1e-6,
                "{surface_kind:?}"
            );
        }
    }

    #[test]
    fn floating_surfaces_take_a_radius_override() {
        let theme = Theme::default();
        let chip = Chassis::floating().with_radius(999.0);
        let size = Vec2::new(120.0, 24.0);
        let uniform = chassis_uniform(&chip, &theme, NodeMetrics { size, scale: 1.0 });
        // Fitted to the node: a pill.
        assert_eq!(uniform.radii, Vec4::splat(12.0));
        assert_eq!(uniform.bottom_line, Vec4::ZERO);
        let overlay = Chassis::floating().shape(&theme);
        assert_eq!(overlay.radii[0], theme.shape.popover_radius_px);
    }

    #[test]
    fn compact_panels_carry_the_clamped_cut() {
        let theme = Theme::default();
        let size = Vec2::new(220.0, 30.0);
        let uniform = chassis_uniform(&Chassis::panel(), &theme, NodeMetrics { size, scale: 2.0 });
        // The glow reads its cut from this uniform, so it follows the 15 px
        // outline rather than the theme's 22 px.
        assert_eq!(uniform.chamfers.y, 15.0);
        assert_eq!(uniform.glow.x, (1u32 << Corner::TopRight.index()) as f32);
        let line = Chassis::panel()
            .shape(&theme)
            .chamfer_line(size, Corner::TopRight)
            .expect("cut");
        assert_eq!(line.0, Vec2::new(size.x - uniform.chamfers.y, 0.0));
    }
}
