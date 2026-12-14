//! Theme color to shader uniform conversion.
//!
//! Theme tokens are straight-alpha sRGB, and the design blends its layers in
//! sRGB the way CSS does. HUD shaders therefore take sRGB uniforms, composite
//! in sRGB, and convert their result to linear RGB on output: Bevy's UI pass
//! renders into a linear target (an sRGB-encoded or float view texture) and
//! blends straight alpha there.

use bevy::color::Color;
use bevy::math::Vec4;
use spatial_theme::Rgba;

/// A theme color as a Bevy color, for text, backgrounds and borders.
#[allow(clippy::disallowed_methods)]
pub fn ui_color(color: Rgba) -> Color {
    let [r, g, b, a] = color.0;
    Color::srgba(r, g, b, a)
}

/// A theme color scaled by `factor` (e.g. dimmed negative axis tint) as a Bevy
/// color, keeping its alpha.
pub fn ui_color_scaled(color: Rgba, factor: f32) -> Color {
    let [r, g, b, a] = srgb_scaled(color, factor).to_array();
    ui_color(Rgba::new(r, g, b, a))
}

/// Straight-alpha sRGB shader uniform for a theme color.
pub fn srgb(color: Rgba) -> Vec4 {
    Vec4::from_array(color.0)
}

/// sRGB uniform with the theme alpha multiplied by `alpha`.
pub fn srgb_with_alpha(color: Rgba, alpha: f32) -> Vec4 {
    let mut out = srgb(color);
    out.w *= alpha;
    out
}

/// sRGB uniform of `color` with its channels scaled by `factor` (a lighter
/// or darker variant of a token), keeping its alpha.
pub fn srgb_scaled(color: Rgba, factor: f32) -> Vec4 {
    let rgb =
        (srgb(color).truncate() * factor).clamp(bevy::math::Vec3::ZERO, bevy::math::Vec3::ONE);
    rgb.extend(color.0[3])
}

/// sRGB uniform of `color` mixed toward white by `amount`, with alpha
/// replaced by `alpha`.
pub fn srgb_lightened(color: Rgba, amount: f32, alpha: f32) -> Vec4 {
    let rgb = srgb(color).truncate();
    rgb.lerp(bevy::math::Vec3::ONE, amount.clamp(0.0, 1.0))
        .extend(alpha)
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::color::{ColorToComponents, LinearRgba, Srgba};

    fn close(a: Vec4, b: Vec4) -> bool {
        (a - b).abs().max_element() < 1e-4
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn uniforms_carry_the_theme_srgb_values() {
        let token = Rgba::new(0.5, 0.0, 1.0, 0.5);
        assert_eq!(srgb(token), Vec4::new(0.5, 0.0, 1.0, 0.5));
        // Shaders encode with the sRGB transfer; sRGB 0.5 is 0.2140 linear.
        let linear = LinearRgba::from(Srgba::new(0.5, 0.0, 1.0, 0.5)).to_vec4();
        assert!(close(linear, Vec4::new(0.21404, 0.0, 1.0, 0.5)), "{linear}");
    }

    #[test]
    #[allow(clippy::disallowed_methods)]
    fn hex_tokens_match_bevy_srgb_colors() {
        let ink = Rgba::hex(0xf0ece4);
        let expected = Srgba::hex("f0ece4").expect("valid hex");
        assert!(close(srgb(ink), expected.to_vec4()));
        assert_eq!(ui_color(ink), Color::Srgba(expected));
    }

    #[test]
    fn scales_alpha_and_brightness() {
        let color = Rgba::new(0.4, 0.4, 0.4, 0.8);
        assert!((srgb_with_alpha(color, 0.5).w - 0.4).abs() < 1e-6);
        assert!(close(
            srgb_scaled(color, 2.0),
            Vec4::new(0.8, 0.8, 0.8, 0.8)
        ));
        assert!(close(
            srgb_scaled(color, 4.0),
            Vec4::new(1.0, 1.0, 1.0, 0.8)
        ));
        assert!(close(
            srgb_lightened(color, 0.5, 0.2),
            Vec4::new(0.7, 0.7, 0.7, 0.2)
        ));
    }
}
