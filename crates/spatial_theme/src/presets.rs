use std::time::Duration;

use spatial_api::MeterDisplayStyle;

use crate::{contrast::derive_axis_label, tokens::*};

/// Identifier of the default viewer preset.
pub const DEFAULT_PRESET_ID: &str = "basalt_tungsten";
/// Identifier of the legacy viewer palette.
pub const CLASSIC_PRESET_ID: &str = "classic";

/// Lookup for built-in viewer presets.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ThemeRegistry;

impl ThemeRegistry {
    /// Built-in identifiers in display order.
    pub const IDS: [&str; 2] = [DEFAULT_PRESET_ID, CLASSIC_PRESET_ID];

    /// Return the preset with this exact identifier, if available.
    pub fn get(id: &str) -> Option<Theme> {
        match id {
            DEFAULT_PRESET_ID => Some(basalt_tungsten()),
            CLASSIC_PRESET_ID => Some(classic()),
            _ => None,
        }
    }
}

impl Default for Theme {
    fn default() -> Self {
        basalt_tungsten()
    }
}

const fn hex(rgb: u32) -> Rgba {
    Rgba::hex(rgb)
}

const fn transition(ms: u64, easing: Easing) -> Transition {
    Transition {
        duration: Duration::from_millis(ms),
        easing,
    }
}

fn basalt_tungsten() -> Theme {
    let ink = hex(0xf0ece4);
    let specular = hex(0xf2efe9);
    let vermilion = hex(0xff4633);
    let vermilion_rim = hex(0xff7461);
    let amber = hex(0xff9c38);
    let gold = hex(0xffd363);
    let filament = hex(0xffb968);
    let ice = hex(0x8ec5d9);
    let ice_core = hex(0xd2f1fc);
    let axes = [vermilion, hex(0x4ce098), hex(0x5e9aff)];
    let mut axis_tokens = AxisTokens {
        colors: axes,
        labels: axes,
        neg_label_lift: 0.15,
        neg_label_scale: 1.0,
        neg_axis_scale: 0.34,
        label_backdrop: hex(0x09090b).with_alpha(0.74),
    };
    // Preset halos are dark, so a derived label always exists; the preset
    // tests check every label is readable.
    axis_tokens.labels = axes.map(|axis| derive_axis_label(axis, &axis_tokens).unwrap_or(axis));

    Theme {
        preset_id: DEFAULT_PRESET_ID,
        name: "Basalt Tungsten".into(),
        void: VoidTokens {
            background: Gradient::new(hex(0x121216), hex(0x09090b)),
            grid_line: ink.with_alpha(0.30),
            orbital_arc: ice.with_alpha(0.20),
        },
        surface: SurfaceTokens {
            chassis: Gradient::new(hex(0x22242b), hex(0x16171c)),
            chassis_alpha: 1.0,
            raised: Gradient::new(hex(0x30323a), hex(0x23252c)),
            tray: Gradient::new(hex(0x111216), hex(0x101115)),
            sunken: Gradient::new(hex(0x09090c), hex(0x0d0e12)),
            translucent_alpha: 0.92,
            backdrop_blur_px: 6.0,
            grain_strength: 0.085,
        },
        ink: InkTokens {
            primary: ink,
            secondary: hex(0x8f949f),
            // Raised from the prototype's #5b5f69 to meet 3:1 contrast.
            muted: hex(0x777c87),
            disabled: hex(0x5b5f69),
            inverse: hex(0x20160d),
        },
        hardware: HardwareTokens {
            domain: AccentTokens {
                accent: vermilion,
                glow: vermilion.with_alpha(0.55),
                cap: Gradient::new(hex(0x9c281f), hex(0x5c1612)),
                surface_tint: vermilion.with_alpha(0.16),
                led_off: hex(0x2a1512),
            },
            highlight: vermilion_rim,
            pressed: hex(0xad3a2f),
        },
        search: SearchTokens {
            domain: AccentTokens {
                accent: amber,
                glow: filament.with_alpha(0.50),
                cap: Gradient::new(hex(0x8c4314), hex(0x57280b)),
                surface_tint: amber.with_alpha(0.12),
                led_off: hex(0x2a2212),
            },
            highlight: gold,
            filament,
        },
        meter: MeterTokens {
            matrix: MatrixTokens {
                glass: hex(0x07080a),
                lit: ice,
                core: hex(0xd6f3ff),
                unlit: ice.with_alpha(0.15),
                glow: ice.with_alpha(0.60),
                readout: ice_core,
                dot_pitch_px: 6.0,
                dot_radius_px: 1.0,
                dot_rows: 4,
            },
            cursor: hex(0xff5a3c),
            cursor_tip: hex(0xffcf8f),
            ramp: [ice, hex(0x6aa6bb), hex(0x4b8196)],
            style: MeterDisplayStyle::Matrix,
        },
        grille: GrilleTokens {
            pitch_px: 6.0,
            radius_px: 1.0,
            opacity: 0.95,
            recess: hex(0).with_alpha(0.80),
            rim: specular.with_alpha(0.08),
        },
        shape: ShapeTokens {
            chamfer_px: 22.0,
            corner_radius_px: 26.0,
            control_radius_px: 11.0,
            dock_chamfer_px: 20.0,
            dock_radius_px: 44.0,
            cruise_chamfer_px: 18.0,
            cruise_radius_px: 28.0,
            popover_radius_px: 18.0,
            pill_radius_px: 999.0,
            chamfer_glow_start: vermilion_rim.with_alpha(0.85),
            chamfer_glow_end: amber.with_alpha(0.85),
        },
        border: BorderTokens {
            subtle: specular.with_alpha(0.05),
            specular: specular.with_alpha(0.12),
            hairline_px: 1.0,
            chamfer_stroke_px: 1.5,
        },
        focus: FocusTokens {
            ring: gold.with_alpha(0.85),
            width_px: 2.0,
            offset_px: 2.0,
        },
        section: SectionTokens {
            header: hex(0xb9bcc4),
            badge: gold,
            dirty: amber.with_alpha(0.62),
            applied: axes[1],
            error: vermilion_rim,
            radius_px: 16.0,
        },
        status: StatusTokens {
            live: vermilion,
            info: ice,
            warning: amber,
            error: vermilion_rim,
            ok: axes[1],
        },
        axes: axis_tokens,
        spacing: SpacingTokens {
            xs_px: 3.0,
            sm_px: 6.0,
            md_px: 8.0,
            lg_px: 12.0,
            xl_px: 20.0,
        },
        typography: TypeTokens {
            sans_family: "Inter",
            mono_family: "Noto Sans Mono",
            display_family: "Doto",
            body_px: 12.5,
            control_px: 11.5,
            label_px: 9.5,
            title_px: 14.5,
            display_px: 27.0,
            uppercase_tracking_px: 1.615,
            regular_weight: 400,
            medium_weight: 500,
            semibold_weight: 600,
            bold_weight: 700,
            display_weight: 900,
        },
        motion: MotionTokens {
            press: transition(100, Easing::EASE),
            feedback: transition(120, Easing::EASE),
            panel_open: transition(300, Easing::CubicBezier(0.2, 0.8, 0.2, 1.0)),
            panel_close: transition(260, Easing::EASE),
            hud_fade: transition(280, Easing::EASE),
            live_pulse: transition(1600, Easing::EASE_IN_OUT),
            pending_blink: transition(
                1200,
                Easing::Steps {
                    count: 2,
                    jump_start: true,
                },
            ),
        },
        responsive: ResponsiveTokens {
            compact_max_width_px: 1180.0,
            compact: DensityTokens {
                dock_gap_px: 10.0,
                cap_gap_px: 4.0,
                section_gap_px: 12.0,
                dock_label_px: 10.5,
            },
            regular: DensityTokens {
                dock_gap_px: 14.0,
                cap_gap_px: 6.0,
                section_gap_px: 14.0,
                dock_label_px: 11.0,
            },
        },
    }
}

fn classic() -> Theme {
    // The existing HUD uses flat fills and shares button colors across panels.
    // Tokens for absent effects are neutral, with shared geometry and timing
    // defaults only where the HUD had no equivalent.
    let shared = basalt_tungsten();
    let clear = Rgba::rgb(0.025, 0.027, 0.032);
    let panel = Rgba::rgb(0.03, 0.035, 0.045);
    let dropdown = Rgba::new(0.045, 0.052, 0.068, 0.94);
    let field = Rgba::new(0.06, 0.07, 0.09, 0.95);
    let button = Rgba::rgb(0.11, 0.13, 0.17);
    let hover = Rgba::rgb(0.18, 0.20, 0.25);
    let active = Rgba::rgb(0.12, 0.40, 0.34);
    let active_hover = Rgba::rgb(0.18, 0.50, 0.42);
    let primary = Rgba::rgb(0.94, 0.96, 0.98);
    let accent = Rgba::rgb(0.22, 0.68, 1.0);
    let meter = Rgba::new(0.32, 0.74, 0.93, 0.82);
    let selection = Rgba::new(1.0, 0.86, 0.24, 0.85);
    let warning = Rgba::new(0.95, 0.70, 0.30, 0.75);
    let error = Rgba::rgb(1.0, 0.50, 0.45);
    let transparent = hex(0).with_alpha(0.0);

    Theme {
        preset_id: CLASSIC_PRESET_ID,
        name: "Classic".into(),
        void: VoidTokens {
            background: Gradient::solid(clear),
            grid_line: transparent,
            orbital_arc: transparent,
        },
        surface: SurfaceTokens {
            chassis: Gradient::solid(panel),
            chassis_alpha: 0.86,
            raised: Gradient::new(hover, button),
            tray: Gradient::solid(dropdown),
            sunken: Gradient::solid(field),
            translucent_alpha: 0.85,
            backdrop_blur_px: 0.0,
            grain_strength: 0.0,
        },
        ink: InkTokens {
            primary,
            secondary: Rgba::rgb(0.86, 0.90, 0.96),
            muted: Rgba::new(0.62, 0.68, 0.76, 0.90),
            disabled: Rgba::new(0.60, 0.64, 0.70, 0.55),
            inverse: hex(0x080a0e),
        },
        hardware: HardwareTokens {
            domain: AccentTokens {
                accent: active_hover,
                glow: transparent,
                cap: Gradient::solid(active),
                surface_tint: Rgba::new(0.85, 0.90, 0.98, 0.10),
                led_off: Rgba::new(0.08, 0.09, 0.12, 0.68),
            },
            highlight: hover,
            pressed: active,
        },
        search: SearchTokens {
            domain: AccentTokens {
                accent: selection,
                glow: transparent,
                cap: Gradient::solid(active),
                surface_tint: selection.with_alpha(0.10),
                led_off: button,
            },
            highlight: Rgba::rgb(0.98, 0.86, 0.46),
            filament: selection.with_alpha(1.0),
        },
        meter: MeterTokens {
            matrix: MatrixTokens {
                glass: field,
                lit: meter,
                core: meter,
                unlit: field,
                glow: transparent,
                readout: primary,
                ..shared.meter.matrix
            },
            cursor: accent,
            cursor_tip: accent,
            ramp: [meter; 3],
            style: MeterDisplayStyle::Bar,
        },
        grille: GrilleTokens {
            opacity: 0.0,
            ..shared.grille
        },
        shape: ShapeTokens {
            chamfer_px: 0.0,
            corner_radius_px: 15.0,
            control_radius_px: 6.0,
            dock_chamfer_px: 0.0,
            dock_radius_px: 15.0,
            cruise_chamfer_px: 0.0,
            cruise_radius_px: 15.0,
            popover_radius_px: 8.0,
            pill_radius_px: 15.0,
            chamfer_glow_start: transparent,
            chamfer_glow_end: transparent,
        },
        border: BorderTokens {
            subtle: Rgba::new(0.70, 0.76, 0.84, 0.55),
            specular: Rgba::new(0.78, 0.84, 0.92, 0.60),
            hairline_px: 1.0,
            chamfer_stroke_px: 0.0,
        },
        focus: FocusTokens {
            ring: accent,
            width_px: 1.0,
            offset_px: 0.0,
        },
        section: SectionTokens {
            header: Rgba::new(0.62, 0.74, 0.90, 0.95),
            badge: primary,
            dirty: warning,
            applied: active_hover,
            error,
            radius_px: 8.0,
        },
        status: StatusTokens {
            live: active_hover,
            info: accent,
            warning,
            error,
            ok: active_hover,
        },
        axes: AxisTokens {
            colors: [
                Rgba::rgb(0.95, 0.18, 0.24),
                Rgba::rgb(0.20, 0.92, 0.36),
                Rgba::rgb(0.20, 0.48, 1.0),
            ],
            labels: [hex(0xff848e), hex(0x84f29c), hex(0x8ab2ff)],
            neg_label_lift: 0.0,
            neg_label_scale: 0.90,
            neg_axis_scale: 0.72,
            label_backdrop: hex(0x080a0e),
        },
        spacing: SpacingTokens {
            xs_px: 3.0,
            sm_px: 6.0,
            md_px: 8.0,
            lg_px: 12.0,
            xl_px: 20.0,
        },
        typography: TypeTokens {
            sans_family: "Fira Mono",
            mono_family: "Fira Mono",
            display_family: "Fira Mono",
            body_px: 12.0,
            control_px: 11.5,
            label_px: 10.5,
            title_px: 14.0,
            display_px: 14.0,
            uppercase_tracking_px: 0.0,
            ..shared.typography
        },
        motion: MotionTokens {
            press: transition(0, Easing::Linear),
            feedback: transition(0, Easing::Linear),
            panel_open: transition(0, Easing::Linear),
            panel_close: transition(0, Easing::Linear),
            hud_fade: transition(0, Easing::Linear),
            live_pulse: transition(0, Easing::Linear),
            pending_blink: transition(0, Easing::Linear),
        },
        responsive: shared.responsive,
    }
}
