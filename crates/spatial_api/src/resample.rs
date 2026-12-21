//! High-acuity linear-light image resampling shared by host staging and viewer
//! mipmap generation.
//!
//! Uses a strip-streamed separable 2-pass **Lanczos3** filter operating in
//! IEC 61966-2-1 linear light with premultiplied alpha and local main-lobe
//! min/max anti-ringing (`libplacebo` / `mpv` technique). This preserves full
//! passband sharpness without gamma darkening, invisible-RGB alpha edge bleed,
//! or negative-lobe ringing halos, while keeping scratch memory bounded to a
//! small rolling row ring even on 50 MP source images.

use std::sync::OnceLock;

const LANCZOS_A: f64 = 3.0;

/// Exact IEC 61966-2-1 sRGB `[0, 1]` to linear light `[0, 1]`.
#[inline]
pub fn srgb_f32_to_linear(s: f32) -> f32 {
    let s = s.clamp(0.0, 1.0);
    if s <= 0.04045 {
        s / 12.92
    } else {
        ((s + 0.055) / 1.055).powf(2.4)
    }
}

/// Exact IEC 61966-2-1 linear light `[0, 1]` to 8-bit sRGB.
#[inline]
pub fn linear_f32_to_srgb_u8(l: f32) -> u8 {
    let l = l.clamp(0.0, 1.0);
    let s = if l <= 0.003_130_8 {
        l * 12.92
    } else {
        1.055 * l.powf(1.0 / 2.4) - 0.055
    };
    (s * 255.0 + 0.5).clamp(0.0, 255.0) as u8
}

/// Cached 256-entry 8-bit sRGB to linear-light lookup table.
#[inline]
pub fn srgb_u8_to_linear_lut() -> &'static [f32; 256] {
    static LUT: OnceLock<[f32; 256]> = OnceLock::new();
    LUT.get_or_init(|| std::array::from_fn(|i| srgb_f32_to_linear(i as f32 / 255.0)))
}

/// Computes aspect-preserving dimensions that fit inside `max_side x max_side`
/// without upscaling when the source already fits.
pub fn fit_dimensions_in_cap(src_w: u32, src_h: u32, max_side: u32) -> (u32, u32) {
    let src_w = src_w.max(1);
    let src_h = src_h.max(1);
    let max_side = max_side.max(1);
    if src_w <= max_side && src_h <= max_side {
        return (src_w, src_h);
    }
    let wratio = f64::from(max_side) / f64::from(src_w);
    let hratio = f64::from(max_side) / f64::from(src_h);
    let ratio = wratio.min(hratio);
    let dst_w = (f64::from(src_w) * ratio)
        .round()
        .clamp(1.0, f64::from(max_side)) as u32;
    let dst_h = (f64::from(src_h) * ratio)
        .round()
        .clamp(1.0, f64::from(max_side)) as u32;
    (dst_w, dst_h)
}

#[inline]
fn sinc(x: f64) -> f64 {
    let ax = x.abs();
    if ax < 1e-8 {
        1.0
    } else {
        let px = std::f64::consts::PI * x;
        px.sin() / px
    }
}

#[inline]
fn lanczos3(x: f64) -> f64 {
    let ax = x.abs();
    if ax >= LANCZOS_A {
        0.0
    } else {
        sinc(x) * sinc(x / LANCZOS_A)
    }
}

struct TapSpan {
    /// First source index sampled.
    start: u32,
    /// Number of consecutive source indices sampled (`>= 1`).
    len: u32,
    /// Offset into the shared flattened `weights` array.
    weight_offset: usize,
    /// Contiguous relative range `[main_start, main_end)` within `0..len`
    /// belonging to the positive central main lobe (`|d| <= 1.0`), used as the
    /// local anti-ringing clamp neighborhood.
    main_start: u32,
    main_end: u32,
}

struct FilterTable {
    spans: Vec<TapSpan>,
    weights: Vec<f32>,
    max_span_len: usize,
}

fn build_filter_table(src_len: u32, dst_len: u32) -> FilterTable {
    let src_len = src_len.max(1);
    let dst_len = dst_len.max(1);
    let scale = f64::from(src_len) / f64::from(dst_len);
    let filter_scale = scale.max(1.0);
    let inv_filter_scale = 1.0 / filter_scale;
    let support = LANCZOS_A * filter_scale;

    let mut spans = Vec::with_capacity(dst_len as usize);
    let mut weights = Vec::with_capacity((dst_len as usize) * ((support.ceil() as usize * 2) + 2));
    let mut max_span_len = 1usize;

    for dst_i in 0..dst_len {
        let center = (f64::from(dst_i) + 0.5) * scale - 0.5;
        let i0 = (center - support).floor().max(0.0) as u32;
        let i1 = (center + support)
            .ceil()
            .min(f64::from(src_len - 1))
            .max(f64::from(i0)) as u32;
        let weight_offset = weights.len();
        let mut sum = 0.0f64;
        let mut main_start = u32::MAX;
        let mut main_end = 0u32;

        for src_i in i0..=i1 {
            let d = (f64::from(src_i) - center) * inv_filter_scale;
            let w = lanczos3(d);
            weights.push(w as f32);
            sum += w;
            if d.abs() <= 1.0 && w > 0.0 {
                let rel = src_i - i0;
                if main_start == u32::MAX {
                    main_start = rel;
                }
                main_end = rel + 1;
            }
        }
        let len = i1 - i0 + 1;
        if sum.abs() > 1e-12 {
            let inv_sum = (1.0 / sum) as f32;
            for w in &mut weights[weight_offset..weight_offset + len as usize] {
                *w *= inv_sum;
            }
        } else {
            let nearest = center.round().clamp(f64::from(i0), f64::from(i1)) as u32 - i0;
            for w in &mut weights[weight_offset..weight_offset + len as usize] {
                *w = 0.0;
            }
            weights[weight_offset + nearest as usize] = 1.0;
        }
        if main_start == u32::MAX || main_start >= main_end {
            let nearest = center.round().clamp(f64::from(i0), f64::from(i1)) as u32 - i0;
            main_start = nearest;
            main_end = nearest + 1;
        }
        max_span_len = max_span_len.max(len as usize);
        spans.push(TapSpan {
            start: i0,
            len,
            weight_offset,
            main_start,
            main_end,
        });
    }

    FilterTable {
        spans,
        weights,
        max_span_len,
    }
}

/// Estimates the rolling scratch memory (in bytes) required by
/// [`try_downsample_rows_linear_antiring_into`] (ring buffer + row scratch,
/// excluding the destination RGBA buffer) for `src_w x src_h -> dst_w x dst_h`.
pub fn resample_ring_scratch_bytes(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> u64 {
    let y_scale = (f64::from(src_h.max(1)) / f64::from(dst_h.max(1))).max(1.0);
    let ring_rows = ((2.0 * LANCZOS_A * y_scale).ceil() as u64).saturating_add(4);
    let dst_w = u64::from(dst_w.max(1));
    let src_w = u64::from(src_w.max(1));
    let ring_bytes = ring_rows.saturating_mul(dst_w).saturating_mul(16);
    let row_bufs = src_w
        .saturating_mul(16)
        .saturating_add(dst_w.saturating_mul(48));
    ring_bytes.saturating_add(row_bufs)
}

/// Estimates the rolling scratch + output memory (in bytes) required by
/// [`downsample_rows_linear_antiring`] for `src_w x src_h -> dst_w x dst_h`.
pub fn resample_scratch_bytes(src_w: u32, src_h: u32, dst_w: u32, dst_h: u32) -> u64 {
    let out_bytes = u64::from(dst_w.max(1))
        .saturating_mul(u64::from(dst_h.max(1)))
        .saturating_mul(4);
    resample_ring_scratch_bytes(src_w, src_h, dst_w, dst_h).saturating_add(out_bytes)
}

/// Fallible strip-streamed separable 2-pass linear-light premultiplied-alpha
/// anti-ringed Lanczos3 resampler writing tightly packed 8-bit sRGB RGBA
/// directly into caller-owned `out` (`out.len() == dst_w * dst_h * 4`).
///
/// `read_row(sy, row_buf)` is invoked strictly once per source row in ascending
/// order `0..src_h` and must fill `row_buf[0..src_w]` with linear-light
/// premultiplied `[r * a, g * a, b * a, a]` values in `[0.0, 1.0]`. Returning
/// `Err` aborts immediately without reading remaining rows.
pub fn try_downsample_rows_linear_antiring_into<E, F>(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    out: &mut [u8],
    mut read_row: F,
) -> Result<(), E>
where
    F: FnMut(u32, &mut [[f32; 4]]) -> Result<(), E>,
{
    let src_w = src_w.max(1);
    let src_h = src_h.max(1);
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    let dst_w_usize = dst_w as usize;
    let expected_out = dst_w_usize.saturating_mul(dst_h as usize).saturating_mul(4);
    assert_eq!(
        out.len(),
        expected_out,
        "destination RGBA buffer size mismatch: {} != {}",
        out.len(),
        expected_out
    );

    let horiz = build_filter_table(src_w, dst_w);
    let vert = build_filter_table(src_h, dst_h);

    let ring_len = vert.max_span_len + 1;
    let mut ring = vec![[0.0f32; 4]; ring_len * dst_w_usize];
    let mut src_row = vec![[0.0f32; 4]; src_w as usize];
    let mut acc = vec![[0.0f32; 4]; dst_w_usize];
    let mut lo = vec![[f32::INFINITY; 4]; dst_w_usize];
    let mut hi = vec![[f32::NEG_INFINITY; 4]; dst_w_usize];

    let mut loaded_until = 0u32;

    for (dy, v_span) in vert.spans.iter().enumerate() {
        let last_needed = v_span.start + v_span.len - 1;
        while loaded_until <= last_needed {
            read_row(loaded_until, &mut src_row)?;
            let slot = (loaded_until as usize) % ring_len;
            let dst_row = &mut ring[slot * dst_w_usize..(slot + 1) * dst_w_usize];
            if src_w == dst_w {
                dst_row.copy_from_slice(&src_row);
            } else {
                for (dx, h_span) in horiz.spans.iter().enumerate() {
                    let h_weights = &horiz.weights
                        [h_span.weight_offset..h_span.weight_offset + h_span.len as usize];
                    let src_slice =
                        &src_row[h_span.start as usize..(h_span.start + h_span.len) as usize];
                    let mut sum = [0.0f32; 4];
                    for (px, &w) in src_slice.iter().zip(h_weights.iter()) {
                        sum[0] += px[0] * w;
                        sum[1] += px[1] * w;
                        sum[2] += px[2] * w;
                        sum[3] += px[3] * w;
                    }
                    let mut min_v = [f32::INFINITY; 4];
                    let mut max_v = [f32::NEG_INFINITY; 4];
                    for px in &src_slice[h_span.main_start as usize..h_span.main_end as usize] {
                        for c in 0..4 {
                            min_v[c] = min_v[c].min(px[c]);
                            max_v[c] = max_v[c].max(px[c]);
                        }
                    }
                    dst_row[dx] = [
                        sum[0].clamp(min_v[0], max_v[0]),
                        sum[1].clamp(min_v[1], max_v[1]),
                        sum[2].clamp(min_v[2], max_v[2]),
                        sum[3].clamp(min_v[3], max_v[3]),
                    ];
                }
            }
            loaded_until += 1;
        }

        acc.fill([0.0f32; 4]);
        lo.fill([f32::INFINITY; 4]);
        hi.fill([f32::NEG_INFINITY; 4]);

        let v_weights =
            &vert.weights[v_span.weight_offset..v_span.weight_offset + v_span.len as usize];
        for (rel, &wy) in v_weights.iter().enumerate() {
            let sy = v_span.start + rel as u32;
            let slot = (sy as usize) % ring_len;
            let row = &ring[slot * dst_w_usize..(slot + 1) * dst_w_usize];
            let in_main = (rel as u32) >= v_span.main_start && (rel as u32) < v_span.main_end;
            if in_main {
                for dx in 0..dst_w_usize {
                    let px = row[dx];
                    let a = &mut acc[dx];
                    let mn = &mut lo[dx];
                    let mx = &mut hi[dx];
                    for c in 0..4 {
                        a[c] += px[c] * wy;
                        mn[c] = mn[c].min(px[c]);
                        mx[c] = mx[c].max(px[c]);
                    }
                }
            } else {
                for dx in 0..dst_w_usize {
                    let px = row[dx];
                    let a = &mut acc[dx];
                    for c in 0..4 {
                        a[c] += px[c] * wy;
                    }
                }
            }
        }

        let out_row = &mut out[dy * dst_w_usize * 4..(dy + 1) * dst_w_usize * 4];
        for dx in 0..dst_w_usize {
            let clamped_a = acc[dx][3].clamp(lo[dx][3], hi[dx][3]).clamp(0.0, 1.0);
            let o = dx * 4;
            if clamped_a > 1e-6 {
                let pr = acc[dx][0].clamp(lo[dx][0], hi[dx][0]);
                let pg = acc[dx][1].clamp(lo[dx][1], hi[dx][1]);
                let pb = acc[dx][2].clamp(lo[dx][2], hi[dx][2]);
                let inv_a = 1.0 / clamped_a;
                out_row[o] = linear_f32_to_srgb_u8(pr * inv_a);
                out_row[o + 1] = linear_f32_to_srgb_u8(pg * inv_a);
                out_row[o + 2] = linear_f32_to_srgb_u8(pb * inv_a);
                out_row[o + 3] = (clamped_a * 255.0 + 0.5).clamp(0.0, 255.0) as u8;
            } else {
                out_row[o..o + 4].fill(0);
            }
        }
    }

    Ok(())
}

/// Fallible strip-streamed separable 2-pass linear-light premultiplied-alpha
/// anti-ringed Lanczos3 resampler allocating and returning the destination RGBA
/// buffer (`dst_w * dst_h * 4` bytes).
pub fn try_downsample_rows_linear_antiring<E, F>(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    read_row: F,
) -> Result<Vec<u8>, E>
where
    F: FnMut(u32, &mut [[f32; 4]]) -> Result<(), E>,
{
    let dst_w = dst_w.max(1);
    let dst_h = dst_h.max(1);
    let mut out = vec![0u8; (dst_w as usize) * (dst_h as usize) * 4];
    try_downsample_rows_linear_antiring_into(src_w, src_h, dst_w, dst_h, &mut out, read_row)?;
    Ok(out)
}

/// Strip-streamed separable 2-pass linear-light premultiplied-alpha anti-ringed
/// Lanczos3 resampler writing directly into caller-owned `out`.
pub fn downsample_rows_linear_antiring_into<F>(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    out: &mut [u8],
    mut read_row: F,
) where
    F: FnMut(u32, &mut [[f32; 4]]),
{
    match try_downsample_rows_linear_antiring_into::<std::convert::Infallible, _>(
        src_w,
        src_h,
        dst_w,
        dst_h,
        out,
        |sy, buf| {
            read_row(sy, buf);
            Ok(())
        },
    ) {
        Ok(()) => {}
        Err(never) => match never {},
    }
}

/// Strip-streamed separable 2-pass linear-light premultiplied-alpha anti-ringed
/// Lanczos3 resampler.
///
/// `read_row(sy, row_buf)` must fill `row_buf[0..src_w]` with linear-light
/// premultiplied `[r * a, g * a, b * a, a]` values in `[0.0, 1.0]`.
/// Returns tightly packed 8-bit sRGB RGBA (`dst_w * dst_h * 4` bytes).
pub fn downsample_rows_linear_antiring<F>(
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    mut read_row: F,
) -> Vec<u8>
where
    F: FnMut(u32, &mut [[f32; 4]]),
{
    match try_downsample_rows_linear_antiring::<std::convert::Infallible, _>(
        src_w,
        src_h,
        dst_w,
        dst_h,
        |sy, buf| {
            read_row(sy, buf);
            Ok(())
        },
    ) {
        Ok(out) => out,
        Err(never) => match never {},
    }
}

/// Resamples a tightly packed 8-bit sRGB RGBA buffer (`src_w * src_h * 4` bytes)
/// directly into caller-owned `out` (`dst_w * dst_h * 4` bytes) using
/// linear-light premultiplied-alpha anti-ringed Lanczos3.
pub fn downsample_rgba8_linear_antiring_into(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
    out: &mut [u8],
) {
    let expected = (src_w as usize)
        .saturating_mul(src_h as usize)
        .saturating_mul(4);
    assert!(
        src.len() >= expected,
        "source RGBA buffer too small: {} < {}",
        src.len(),
        expected
    );
    if src_w == dst_w && src_h == dst_h {
        assert_eq!(out.len(), expected);
        out.copy_from_slice(&src[..expected]);
        return;
    }
    let lut = srgb_u8_to_linear_lut();
    let stride = src_w as usize * 4;
    downsample_rows_linear_antiring_into(src_w, src_h, dst_w, dst_h, out, |sy, buf| {
        let row = &src[sy as usize * stride..(sy as usize + 1) * stride];
        for (dst_px, px) in buf.iter_mut().zip(row.chunks_exact(4)) {
            let a = f32::from(px[3]) * (1.0 / 255.0);
            *dst_px = [
                lut[px[0] as usize] * a,
                lut[px[1] as usize] * a,
                lut[px[2] as usize] * a,
                a,
            ];
        }
    });
}

/// Resamples a tightly packed 8-bit sRGB RGBA buffer (`src_w * src_h * 4` bytes)
/// to `dst_w x dst_h` using linear-light premultiplied-alpha anti-ringed Lanczos3.
pub fn downsample_rgba8_linear_antiring(
    src: &[u8],
    src_w: u32,
    src_h: u32,
    dst_w: u32,
    dst_h: u32,
) -> Vec<u8> {
    let mut out = vec![0u8; (dst_w.max(1) as usize) * (dst_h.max(1) as usize) * 4];
    downsample_rgba8_linear_antiring_into(src, src_w, src_h, dst_w, dst_h, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn checkerboard_averages_in_linear_light_without_gamma_darkening() {
        let (w, h) = (128u32, 128u32);
        let mut src = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = if (x + y) % 2 == 0 { 255 } else { 0 };
                let i = ((y * w + x) * 4) as usize;
                src[i..i + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        let down = downsample_rgba8_linear_antiring(&src, w, h, 32, 32);
        let center = ((16 * 32 + 16) * 4) as usize;
        let lum = down[center];
        assert!(
            (184..=192).contains(&lum),
            "50/50 B&W checkerboard must average to ~188 sRGB (0.5 linear), got {lum}"
        );
    }

    #[test]
    fn premultiplied_alpha_prevents_invisible_rgb_bleed() {
        for (src_w, dst_w) in [(128u32, 64u32), (400u32, 100u32)] {
            let mut src = vec![0u8; (src_w * src_w * 4) as usize];
            for y in 0..src_w {
                for x in 0..src_w {
                    let i = ((y * src_w + x) * 4) as usize;
                    if x < src_w / 2 {
                        src[i..i + 4].copy_from_slice(&[255, 0, 0, 255]);
                    } else {
                        // Fully transparent blue must NEVER bleed into the visible red half.
                        src[i..i + 4].copy_from_slice(&[0, 0, 255, 0]);
                    }
                }
            }
            let down = downsample_rgba8_linear_antiring(&src, src_w, src_w, dst_w, dst_w);
            for px in down.chunks_exact(4) {
                if px[3] > 0 {
                    assert!(
                        px[2] <= 1,
                        "invisible blue leaked into visible edge ({src_w}->{dst_w}): {px:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn antiringing_eliminates_overshoot_halos_on_high_contrast_step_edges() {
        let (w, h) = (256u32, 64u32);
        let mut src = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = if x < 128 { 40u8 } else { 220u8 };
                let i = ((y * w + x) * 4) as usize;
                src[i..i + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        let down = downsample_rgba8_linear_antiring(&src, w, h, 100, 25);
        for px in down.chunks_exact(4) {
            assert!(
                (40..=220).contains(&px[0]),
                "anti-ringed Lanczos3 must never undershoot below 40 or overshoot above 220, got {}",
                px[0]
            );
        }
    }

    #[test]
    fn preserves_fine_stripe_acuity_across_odd_and_large_ratios() {
        // 4px-period stripes at 400x400 downscaled to 199x199 (odd, ~2.01x)
        // must keep high contrast rather than smearing out.
        let (w, h) = (400u32, 64u32);
        let mut src = vec![0u8; (w * h * 4) as usize];
        for y in 0..h {
            for x in 0..w {
                let v = if (x / 4) % 2 == 0 { 240 } else { 20 };
                let i = ((y * w + x) * 4) as usize;
                src[i..i + 4].copy_from_slice(&[v, v, v, 255]);
            }
        }
        let down = downsample_rgba8_linear_antiring(&src, w, h, 199, 32);
        let row = &down[16 * 199 * 4..17 * 199 * 4];
        let min_v = row.chunks_exact(4).map(|p| p[0]).min().unwrap();
        let max_v = row.chunks_exact(4).map(|p| p[0]).max().unwrap();
        assert!(
            max_v - min_v > 180,
            "fine stripe contrast must stay sharp across odd downscale ratios: min={min_v}, max={max_v}"
        );
    }

    #[test]
    fn identity_dimensions_return_exact_copy() {
        let src = vec![12u8, 34, 56, 255, 200, 150, 100, 128];
        let out = downsample_rgba8_linear_antiring(&src, 2, 1, 2, 1);
        assert_eq!(out, src);
    }
}
