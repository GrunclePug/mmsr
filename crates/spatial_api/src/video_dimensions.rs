//! Displayed video dimensions derived from FFprobe stream metadata.
//!
//! Phone and camera videos are often stored in landscape pixel buffers with a
//! quarter-turn `Display Matrix` side-data rotation (90° or 270°) so players
//! and FFmpeg's default auto-rotation decode them in portrait. Every probe
//! site in the workspace shares this module so catalog dimensions, media
//! probes, picking geometry, and playback controls agree on the displayed
//! orientation.

use serde_json::Value;

/// FFprobe `-show_entries` fragment that fetches the display matrix rotation
/// side data alongside stream fields.
pub const FFPROBE_DISPLAY_MATRIX_ENTRIES: &str =
    "stream_side_data=rotation,side_data_type,displaymatrix";

/// Whether a display-matrix rotation swaps a video's displayed width and
/// height. The decoder rounds the matrix angle before choosing a transpose.
fn rotation_swaps_dimensions(rotation_degrees: f64) -> bool {
    rotation_degrees.round().rem_euclid(180.0) == 90.0
}

/// Returns `(width, height)` in displayed orientation for a stream with stored
/// dimensions `(width, height)` and an optional display-matrix rotation in
/// degrees.
pub fn displayed_video_dimensions(
    width: u32,
    height: u32,
    rotation_degrees: Option<f64>,
) -> (u32, u32) {
    if rotation_degrees.is_some_and(rotation_swaps_dimensions) {
        (height, width)
    } else {
        (width, height)
    }
}

/// Extracts the display-matrix rotation angle (in degrees) from an FFprobe
/// `side_data_list` array.
///
/// Only `Display Matrix` entries (or entries omitting `side_data_type` when
/// FFprobe was asked only for `rotation`) are considered. Bare legacy
/// `tags.rotate` entries without a display matrix are intentionally ignored
/// because FFmpeg 5+ does not auto-rotate them during decoding.
pub fn display_matrix_rotation(side_data_list: &[Value]) -> Option<f64> {
    side_data_list.iter().find_map(|entry| {
        let is_display_matrix = match entry.get("side_data_type").and_then(Value::as_str) {
            Some(kind) => kind.eq_ignore_ascii_case("Display Matrix"),
            None => true,
        };
        if !is_display_matrix {
            return None;
        }
        // FFprobe truncates its reported angle. Use the matrix when present
        // so a rounded quarter turn agrees with FFmpeg's decoded orientation.
        entry
            .get("displaymatrix")
            .and_then(Value::as_str)
            .and_then(matrix_rotation)
            .or_else(|| parse_rotation_value(entry.get("rotation")?))
    })
}

fn matrix_rotation(matrix: &str) -> Option<f64> {
    let mut coefficients = matrix
        .lines()
        .filter_map(|row| row.split_once(':'))
        .flat_map(|(_, numbers)| numbers.split_whitespace());
    let mut next = || coefficients.next()?.parse::<i32>().ok().map(f64::from);
    let (a, b, _, c, d) = (next()?, next()?, next()?, next()?, next()?);
    let x_scale = a.hypot(c);
    let y_scale = b.hypot(d);
    if x_scale == 0.0 || y_scale == 0.0 {
        return None;
    }
    Some(-(b / y_scale).atan2(a / x_scale).to_degrees())
}

/// Extracts the display-matrix rotation angle (in degrees) from an FFprobe
/// JSON stream object.
fn ffprobe_stream_rotation(stream: &Value) -> Option<f64> {
    stream
        .get("side_data_list")
        .and_then(Value::as_array)
        .and_then(|list| display_matrix_rotation(list))
}

/// Extracts displayed `(width, height)` from an FFprobe JSON stream object,
/// swapping dimensions when a quarter-turn display matrix is present.
pub fn ffprobe_stream_displayed_dimensions(stream: &Value) -> Option<(u32, u32)> {
    let width = positive_u32(stream.get("width")?)?;
    let height = positive_u32(stream.get("height")?)?;
    Some(displayed_video_dimensions(
        width,
        height,
        ffprobe_stream_rotation(stream),
    ))
}

fn parse_rotation_value(value: &Value) -> Option<f64> {
    let degrees = match value {
        Value::Number(number) => number.as_f64()?,
        Value::String(text) => text.trim().parse::<f64>().ok()?,
        _ => return None,
    };
    degrees.is_finite().then_some(degrees)
}

fn positive_u32(value: &Value) -> Option<u32> {
    let size = u32::try_from(value.as_u64()?).ok()?;
    (size > 0).then_some(size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn quarter_turn_angles_swap_and_flat_or_oblique_angles_retain() {
        for deg in [
            90.0, -90.0, 270.0, -270.0, 450.0, 89.5, 90.49, 269.5, 270.49,
        ] {
            assert!(
                rotation_swaps_dimensions(deg),
                "expected {deg} deg to swap dimensions"
            );
            assert_eq!(displayed_video_dimensions(320, 180, Some(deg)), (180, 320));
        }

        for deg in [
            0.0,
            -0.0,
            180.0,
            -180.0,
            360.0,
            -360.0,
            45.0,
            89.0,
            90.5,
            91.0,
            269.0,
            270.5,
            271.0,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
        ] {
            assert!(
                !rotation_swaps_dimensions(deg),
                "expected {deg} deg to retain dimensions"
            );
            assert_eq!(displayed_video_dimensions(320, 180, Some(deg)), (320, 180));
        }

        assert_eq!(displayed_video_dimensions(320, 180, None), (320, 180));
    }

    #[test]
    fn ffprobe_display_matrix_uses_the_decoder_rounding_near_a_quarter_turn() {
        for (a, b, reported, expected) in
            [(571, 65533, 89, (180, 320)), (-1029, 65527, 90, (320, 180))]
        {
            let stream = json!({
                "width": 320,
                "height": 180,
                "side_data_list": [{
                    "side_data_type": "Display Matrix",
                    "displaymatrix": format!("\n00000000: {a} {} 0\n00000001: {b} {a} 0\n00000002: 0 0 1073741824\n", -b),
                    "rotation": reported
                }]
            });
            assert_eq!(ffprobe_stream_displayed_dimensions(&stream), Some(expected));
        }
    }

    #[test]
    fn ffprobe_stream_handles_display_matrix_variants_and_ignores_unrelated_side_data() {
        let rotated_90 = json!({
            "width": 320,
            "height": 180,
            "side_data_list": [
                {"side_data_type": "Mastering display metadata"},
                {"side_data_type": "Display Matrix", "rotation": 90}
            ]
        });
        assert_eq!(
            ffprobe_stream_displayed_dimensions(&rotated_90),
            Some((180, 320))
        );

        let rotated_270_str = json!({
            "width": 320,
            "height": 180,
            "side_data_list": [
                {"side_data_type": "Display Matrix", "rotation": "-90"}
            ]
        });
        assert_eq!(
            ffprobe_stream_displayed_dimensions(&rotated_270_str),
            Some((180, 320))
        );

        let rotated_180 = json!({
            "width": 320,
            "height": 180,
            "side_data_list": [
                {"side_data_type": "Display Matrix", "rotation": -180}
            ]
        });
        assert_eq!(
            ffprobe_stream_displayed_dimensions(&rotated_180),
            Some((320, 180))
        );

        let rotation_without_type = json!({
            "width": 320,
            "height": 180,
            "side_data_list": [
                {"rotation": 270.0}
            ]
        });
        assert_eq!(
            ffprobe_stream_displayed_dimensions(&rotation_without_type),
            Some((180, 320))
        );

        let bare_rotate_tag = json!({
            "width": 320,
            "height": 180,
            "tags": {"rotate": "90"}
        });
        assert_eq!(
            ffprobe_stream_displayed_dimensions(&bare_rotate_tag),
            Some((320, 180))
        );

        let invalid = json!({
            "width": 0,
            "height": 180,
            "side_data_list": [{"side_data_type": "Display Matrix", "rotation": 90}]
        });
        assert_eq!(ffprobe_stream_displayed_dimensions(&invalid), None);
    }
}
