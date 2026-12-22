//! Dot-matrix LED displays: slider and meter fills, per-column bars and a
//! slider needle, over the theme's display glass.

use bevy::prelude::*;
use bevy::render::render_resource::{AsBindGroup, ShaderType};
use bevy::shader::ShaderRef;
use bevy::ui_render::prelude::UiMaterial;
use spatial_api::MeterDisplayStyle;
use spatial_theme::Theme;

use super::color::{srgb, srgb_scaled};
use super::interaction::HudInteraction;
use super::material::{HudMaterialSpec, NodeMetrics};

/// Most per-column values one display holds.
pub const MAX_LEVEL_COLUMNS: usize = 64;
/// Space between the glass edge and the LED grid, in logical pixels.
pub const MATRIX_PAD: Vec2 = Vec2::new(5.0, 3.0);
/// Vertical room above and below the glass for a slider needle's caps.
pub const NEEDLE_OVERHANG_PX: f32 = 7.0;
/// LED size as a fraction of the cell, for the matrix style.
const DOT_FILL: f32 = 0.64;
/// Fewest LED columns a display shows.
const MIN_COLUMNS: u32 = 4;

/// Color of the leading lit column of a fill.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatrixHead {
    /// Amber over vermilion, for sliders.
    Cursor,
    /// Bright ice, for meters.
    Core,
}

/// One column of a per-column display.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ColumnLevel {
    /// Lit height in 0..=1, from the bottom row.
    pub level: f32,
    /// Index into the theme's three meter ramp colors.
    pub tone: u8,
}

/// What the LEDs show.
#[derive(Debug, Clone, PartialEq)]
pub enum MatrixFill {
    /// Columns lit from the left up to a fraction of the width.
    Fraction {
        /// Lit fraction in 0..=1.
        fraction: f32,
        /// Color of the leading lit column.
        head: MatrixHead,
    },
    /// Per-column bars, stretched across the display's columns. At most
    /// [`MAX_LEVEL_COLUMNS`] values are used.
    Levels(Vec<ColumnLevel>),
}

/// A themed LED display. Spawn it on a UI node; the HUD style plugin adds
/// and maintains its [`DotMatrixMaterial`].
#[derive(Component, Debug, Clone, PartialEq)]
#[require(Node)]
pub struct DotMatrix {
    /// What the LEDs show.
    pub fill: MatrixFill,
    /// Needle position in 0..=1, drawn over the LEDs.
    pub marker: Option<f32>,
    /// Extra needle glow in 0..=1. Hover and press on a
    /// [`HudInteraction`] node raise it to 1 on their own.
    pub emphasis: f32,
    /// Space above and below the glass, where needle caps overhang.
    pub overhang: f32,
    /// Takes no input: dim LEDs and a grey needle, none of them glowing.
    pub disabled: bool,
}

impl DotMatrix {
    /// A slider: a filled display with an amber head and a needle. Make the
    /// node [`NEEDLE_OVERHANG_PX`] taller on each side than the glass.
    pub fn slider(fraction: f32) -> Self {
        Self {
            fill: MatrixFill::Fraction {
                fraction,
                head: MatrixHead::Cursor,
            },
            marker: Some(fraction),
            emphasis: 0.0,
            overhang: NEEDLE_OVERHANG_PX,
            disabled: false,
        }
    }

    /// A meter: a filled display with a bright head.
    pub fn meter(fraction: f32) -> Self {
        Self {
            fill: MatrixFill::Fraction {
                fraction,
                head: MatrixHead::Core,
            },
            marker: None,
            emphasis: 0.0,
            overhang: 0.0,
            disabled: false,
        }
    }

    /// Per-column bars such as variance bars or a spark meter.
    pub fn levels(levels: Vec<ColumnLevel>) -> Self {
        Self {
            fill: MatrixFill::Levels(levels),
            marker: None,
            emphasis: 0.0,
            overhang: 0.0,
            disabled: false,
        }
    }

    /// Fraction under the pointer at logical `x` from the node's left edge,
    /// on the same scale the fill and needle use.
    pub fn fraction_at(&self, width: f32, x: f32) -> f32 {
        let inner = (width - 2.0 * MATRIX_PAD.x).max(f32::EPSILON);
        ((x - MATRIX_PAD.x) / inner).clamp(0.0, 1.0)
    }

    /// This display showing `fraction` of a slider's range, clamped to
    /// 0..=1: the fill and the needle move together. A fill keeps its head;
    /// a levels display becomes a fill with the amber cursor head.
    pub fn with_slider_fraction(&self, fraction: f32) -> Self {
        let fraction = if fraction.is_nan() {
            0.0
        } else {
            fraction.clamp(0.0, 1.0)
        };
        let head = match self.fill {
            MatrixFill::Fraction { head, .. } => head,
            MatrixFill::Levels(_) => MatrixHead::Cursor,
        };
        Self {
            fill: MatrixFill::Fraction { fraction, head },
            marker: Some(fraction),
            emphasis: self.emphasis,
            overhang: self.overhang,
            disabled: self.disabled,
        }
    }
}

/// Show `fraction` of a slider's range on `display` (see
/// [`DotMatrix::with_slider_fraction`]). The display is marked changed only
/// when it shows something new. Returns whether it did.
pub fn set_slider_fraction(display: &mut Mut<DotMatrix>, fraction: f32) -> bool {
    let next = display.with_slider_fraction(fraction);
    display.set_if_neq(next)
}

/// Grid geometry of one display, in logical pixels.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MatrixLayout {
    /// LED columns.
    pub columns: u32,
    /// LED rows.
    pub rows: u32,
    /// Cell size.
    pub cell: Vec2,
    /// LED size.
    pub dot: Vec2,
    /// LED corner radius.
    pub radius: f32,
}

impl MatrixLayout {
    /// Lay out the theme's LED grid in a glass of `glass` size.
    pub fn new(theme: &Theme, glass: Vec2) -> Self {
        let matrix = &theme.meter.matrix;
        let inner = (glass - 2.0 * MATRIX_PAD).max(Vec2::ONE);
        let pitch = matrix.dot_pitch_px.max(1.0);
        let columns = ((inner.x / pitch).round() as u32).max(MIN_COLUMNS);
        let rows = match theme.meter.style {
            MeterDisplayStyle::Matrix | MeterDisplayStyle::Unknown => u32::from(matrix.dot_rows),
            MeterDisplayStyle::Bar | MeterDisplayStyle::Segmented => 1,
        }
        .max(1);
        let cell = inner / Vec2::new(columns as f32, rows as f32);
        let dot = match theme.meter.style {
            MeterDisplayStyle::Matrix | MeterDisplayStyle::Unknown => {
                Vec2::splat((cell.min_element() * DOT_FILL).max(2.0))
            }
            MeterDisplayStyle::Segmented => Vec2::new(cell.x * 0.7, cell.y * 0.8),
            // Columns overlap so the lit run reads as one bar.
            MeterDisplayStyle::Bar => Vec2::new(cell.x + 1.0, cell.y * 0.8),
        };
        Self {
            columns,
            rows,
            cell,
            dot,
            radius: matrix.dot_radius_px.min(dot.min_element() * 0.5),
        }
    }

    /// Columns a fill of `fraction` lights. NaN lights none.
    pub fn lit_columns(&self, fraction: f32) -> u32 {
        let fraction = if fraction.is_nan() { 0.0 } else { fraction };
        (fraction.clamp(0.0, 1.0) * self.columns as f32).round() as u32
    }
}

/// Pack per-column values for the shader: four per vector, each
/// `tone * 2 + level` so one float carries both. Returns the count used.
pub fn pack_levels(levels: &[ColumnLevel]) -> ([Vec4; MAX_LEVEL_COLUMNS / 4], u32) {
    let mut packed = [Vec4::ZERO; MAX_LEVEL_COLUMNS / 4];
    let used = &levels[..levels.len().min(MAX_LEVEL_COLUMNS)];
    for (index, column) in used.iter().enumerate() {
        let level = if column.level.is_nan() {
            0.0
        } else {
            column.level.clamp(0.0, 1.0)
        };
        packed[index / 4][index % 4] = f32::from(column.tone.min(2)) * 2.0 + level;
    }
    (packed, used.len() as u32)
}

/// Shader parameters for [`DotMatrixMaterial`]. Colors are sRGB with
/// straight alpha; lengths are logical pixels.
#[derive(ShaderType, Debug, Clone, Default, PartialEq)]
pub struct DotMatrixUniform {
    /// Display glass.
    pub glass: Vec4,
    /// Unlit LED.
    pub unlit: Vec4,
    /// Lit LED.
    pub lit: Vec4,
    /// Lit LED core.
    pub core: Vec4,
    /// Lit LED halo.
    pub glow: Vec4,
    /// Head color for the upper rows.
    pub head_top: Vec4,
    /// Head color for the lower rows.
    pub head_bottom: Vec4,
    /// Per-column tones.
    pub ramp: [Vec4; 3],
    /// Needle gradient: tip, middle, base.
    pub needle: [Vec4; 3],
    /// Needle upper cap.
    pub needle_cap: Vec4,
    /// Needle lower foot.
    pub needle_foot: Vec4,
    /// Cell width and height, LED width and height.
    pub cells: Vec4,
    /// Columns, rows, LED radius, glass corner radius.
    pub grid: Vec4,
    /// Glass inset from the top and bottom, then the grid padding.
    pub frame: Vec4,
    /// Mode (0 fill, 1 levels), lit columns, level count, scale factor.
    pub state: Vec4,
    /// Needle position (negative: none), glow boost and glow strength.
    pub marker: Vec4,
    /// Packed per-column values; see [`pack_levels`].
    pub levels: [Vec4; MAX_LEVEL_COLUMNS / 4],
}

/// UI material for [`DotMatrix`] displays.
#[derive(Asset, TypePath, AsBindGroup, Debug, Clone, PartialEq)]
pub struct DotMatrixMaterial {
    /// Shader parameters.
    #[uniform(0)]
    pub uniform: DotMatrixUniform,
}

impl UiMaterial for DotMatrixMaterial {
    fn fragment_shader() -> ShaderRef {
        "embedded://spatial_viewer_ui/hud_style/shaders/dot_matrix.wgsl".into()
    }
}

impl HudMaterialSpec for DotMatrix {
    type Material = DotMatrixMaterial;

    fn material(
        &self,
        theme: &Theme,
        node: NodeMetrics,
        state: HudInteraction,
    ) -> DotMatrixMaterial {
        DotMatrixMaterial {
            uniform: dot_matrix_uniform(self, theme, node, state),
        }
    }
}

/// Needle glow: the spec's, raised to full while the slider is engaged.
fn emphasis(matrix: &DotMatrix, state: HudInteraction) -> f32 {
    if state.engaged() {
        1.0
    } else {
        matrix.emphasis.clamp(0.0, 1.0)
    }
}

/// Map a display spec, its interaction state and the theme onto shader
/// parameters.
pub fn dot_matrix_uniform(
    matrix: &DotMatrix,
    theme: &Theme,
    node: NodeMetrics,
    state: HudInteraction,
) -> DotMatrixUniform {
    let overhang = matrix.overhang.clamp(0.0, node.size.y * 0.5);
    let glass = Vec2::new(node.size.x, node.size.y - 2.0 * overhang);
    let layout = MatrixLayout::new(theme, glass);
    let (mode, lit, head) = match &matrix.fill {
        MatrixFill::Fraction { fraction, head } => (0.0, layout.lit_columns(*fraction), *head),
        MatrixFill::Levels(_) => (1.0, 0, MatrixHead::Core),
    };
    let (levels, count) = match &matrix.fill {
        MatrixFill::Levels(levels) => pack_levels(levels),
        MatrixFill::Fraction { .. } => pack_levels(&[]),
    };
    let tokens = &theme.meter;
    let amber = theme.search.domain.accent;
    let (head_top, head_bottom) = match head {
        MatrixHead::Cursor => (srgb(amber), srgb(tokens.cursor)),
        MatrixHead::Core => (srgb(tokens.matrix.core), srgb(tokens.matrix.core)),
    };
    let glass_radius = (theme.shape.control_radius_px * 0.55).min(glass.y * 0.5);
    let marker = matrix
        .marker
        .filter(|marker| !marker.is_nan())
        .map_or(-1.0, |marker| marker.clamp(0.0, 1.0));
    let mut uniform = DotMatrixUniform {
        glass: srgb(tokens.matrix.glass),
        unlit: srgb(tokens.matrix.unlit),
        lit: srgb(tokens.matrix.lit),
        core: srgb(tokens.matrix.core),
        glow: srgb(tokens.matrix.glow),
        head_top,
        head_bottom,
        ramp: tokens.ramp.map(srgb),
        needle: [srgb(tokens.cursor_tip), srgb(amber), srgb(tokens.cursor)],
        needle_cap: srgb_scaled(amber, 0.77),
        needle_foot: srgb(theme.surface.raised.top),
        cells: Vec4::new(layout.cell.x, layout.cell.y, layout.dot.x, layout.dot.y),
        grid: Vec4::new(
            layout.columns as f32,
            layout.rows as f32,
            layout.radius,
            glass_radius,
        ),
        frame: Vec4::new(overhang, MATRIX_PAD.x, MATRIX_PAD.y, 0.0),
        state: Vec4::new(mode, lit as f32, count as f32, node.scale),
        marker: Vec4::new(marker, emphasis(matrix, state), 1.0, 0.0),
        levels,
    };
    if matrix.disabled {
        let grey = theme.ink.disabled;
        let dim = srgb(grey);
        (uniform.lit, uniform.core) = (dim, dim);
        (uniform.head_top, uniform.head_bottom) = (dim, dim);
        uniform.needle = [srgb(theme.ink.muted), dim, dim];
        uniform.needle_cap = srgb_scaled(grey, 0.77);
        uniform.glow.w = 0.0;
        uniform.marker.z = 0.0;
    }
    uniform
}

#[cfg(test)]
mod tests {
    use super::*;
    use spatial_theme::{ThemeRegistry, CLASSIC_PRESET_ID};

    fn node(width: f32, height: f32) -> NodeMetrics {
        NodeMetrics {
            size: Vec2::new(width, height),
            scale: 1.5,
        }
    }

    #[test]
    fn fraction_lights_rounded_columns() {
        let theme = Theme::default();
        // 280 px of glass less 10 px of padding at a 6 px pitch: 45 columns.
        let layout = MatrixLayout::new(&theme, Vec2::new(280.0, 24.0));
        assert_eq!(layout.columns, 45);
        assert_eq!(layout.rows, 4);
        assert_eq!(layout.lit_columns(0.0), 0);
        assert_eq!(layout.lit_columns(0.5), 23);
        assert_eq!(layout.lit_columns(1.0), 45);
        assert_eq!(layout.lit_columns(7.0), 45);
        assert_eq!(layout.lit_columns(-1.0), 0);
        assert_eq!(layout.lit_columns(f32::NAN), 0);
    }

    #[test]
    fn tiny_displays_keep_a_minimum_grid() {
        let layout = MatrixLayout::new(&Theme::default(), Vec2::new(4.0, 4.0));
        assert_eq!(layout.columns, MIN_COLUMNS);
        assert!(layout.dot.x >= 2.0);
        assert!(layout.radius <= layout.dot.x * 0.5);
    }

    #[test]
    fn slider_uniform_reserves_the_needle_overhang() {
        let theme = Theme::default();
        let uniform = dot_matrix_uniform(
            &DotMatrix::slider(0.25),
            &theme,
            node(280.0, 38.0),
            HudInteraction::default(),
        );
        assert_eq!(uniform.frame.x, NEEDLE_OVERHANG_PX);
        // Glass is 24 px tall: four rows of 4.5 px cells after padding.
        assert!((uniform.cells.y - 4.5).abs() < 1e-5);
        assert_eq!(uniform.state.x, 0.0);
        assert_eq!(uniform.state.y, 11.0);
        assert_eq!(uniform.marker.x, 0.25);
        assert_eq!(uniform.head_top, srgb(theme.search.domain.accent));
        assert_eq!(uniform.state.w, 1.5);
    }

    /// A disabled slider shows its value without a trace of the accents, and
    /// without a glow, even under the pointer.
    #[test]
    fn a_disabled_slider_is_grey_and_unlit() {
        let theme = Theme::default();
        let mut slider = DotMatrix::slider(0.25);
        slider.disabled = true;
        let uniform = dot_matrix_uniform(
            &slider,
            &theme,
            node(280.0, 38.0),
            HudInteraction {
                hovered: true,
                pressed: true,
            },
        );
        assert_eq!((uniform.state.y, uniform.marker.x), (11.0, 0.25));
        assert_eq!((uniform.glow.w, uniform.marker.z), (0.0, 0.0));
        for color in uniform.needle.into_iter().chain([
            uniform.lit,
            uniform.head_top,
            uniform.head_bottom,
            uniform.needle_cap,
        ]) {
            let rgb = color.truncate();
            assert!(rgb.max_element() - rgb.min_element() < 0.1, "{color}");
        }
        assert!(slider.with_slider_fraction(0.5).disabled);
    }

    #[test]
    fn levels_pack_tone_and_height_into_one_float() {
        let levels = [
            ColumnLevel {
                level: 1.0,
                tone: 0,
            },
            ColumnLevel {
                level: 0.25,
                tone: 1,
            },
            ColumnLevel {
                level: 0.5,
                tone: 9,
            },
            ColumnLevel {
                level: f32::NAN,
                tone: 2,
            },
            ColumnLevel {
                level: -3.0,
                tone: 0,
            },
        ];
        let (packed, count) = pack_levels(&levels);
        assert_eq!(count, 5);
        assert_eq!(packed[0], Vec4::new(1.0, 2.25, 4.5, 4.0));
        assert_eq!(packed[1].x, 0.0);
        // Decoding mirrors the shader: tone = floor(v / 2), level = v - 2 tone.
        let decode = |value: f32| {
            let tone = (value / 2.0).floor();
            (tone, value - tone * 2.0)
        };
        assert_eq!(decode(packed[0].x), (0.0, 1.0));
        assert_eq!(decode(packed[0].y), (1.0, 0.25));
        assert_eq!(decode(packed[0].z), (2.0, 0.5));
    }

    #[test]
    fn levels_cap_at_the_column_limit() {
        let levels = vec![
            ColumnLevel {
                level: 1.0,
                tone: 2
            };
            100
        ];
        let (packed, count) = pack_levels(&levels);
        assert_eq!(count as usize, MAX_LEVEL_COLUMNS);
        assert!(packed.iter().all(|values| *values == Vec4::splat(5.0)));
        let uniform = dot_matrix_uniform(
            &DotMatrix::levels(levels),
            &Theme::default(),
            node(200.0, 18.0),
            HudInteraction::default(),
        );
        assert_eq!(uniform.state.x, 1.0);
        assert_eq!(uniform.state.z, MAX_LEVEL_COLUMNS as f32);
    }

    #[test]
    fn bar_style_draws_one_overlapping_row() {
        let theme = ThemeRegistry::get(CLASSIC_PRESET_ID).expect("classic preset");
        let layout = MatrixLayout::new(&theme, Vec2::new(280.0, 24.0));
        assert_eq!(layout.rows, 1);
        assert!(layout.dot.x > layout.cell.x);
    }

    #[test]
    fn engaged_sliders_glow_their_needle() {
        let theme = Theme::default();
        let slider = DotMatrix::slider(0.5);
        let calm = dot_matrix_uniform(&slider, &theme, node(200.0, 38.0), default());
        assert_eq!(calm.marker.y, 0.0);
        let hovered = HudInteraction {
            hovered: true,
            ..default()
        };
        let lit = dot_matrix_uniform(&slider, &theme, node(200.0, 38.0), hovered);
        assert_eq!(lit.marker.y, 1.0);
    }

    #[test]
    fn slider_fraction_moves_fill_and_needle_together() {
        let mut meter = DotMatrix::meter(0.2);
        meter.emphasis = 0.4;
        let shown = meter.with_slider_fraction(0.75);
        let MatrixFill::Fraction { head, .. } = meter.fill else {
            panic!("meter fills a fraction");
        };
        assert_eq!(
            shown.fill,
            MatrixFill::Fraction {
                fraction: 0.75,
                head
            }
        );
        assert_eq!(shown.marker, Some(0.75));
        assert_eq!(shown.emphasis, 0.4);
        let clamped = DotMatrix::slider(0.0).with_slider_fraction(1.5);
        assert_eq!(clamped.marker, Some(1.0));
        let levels = DotMatrix::levels(Vec::new()).with_slider_fraction(f32::NAN);
        assert_eq!(
            levels.fill,
            MatrixFill::Fraction {
                fraction: 0.0,
                head: MatrixHead::Cursor
            }
        );
    }

    #[test]
    fn pointer_maps_to_the_fill_scale() {
        let slider = DotMatrix::slider(0.0);
        assert_eq!(slider.fraction_at(110.0, MATRIX_PAD.x), 0.0);
        assert_eq!(slider.fraction_at(110.0, 55.0), 0.5);
        assert_eq!(slider.fraction_at(110.0, 500.0), 1.0);
    }
}
