//! Fixed-size RGBA8 software pixel buffer with dirty-rectangle tracking for Surface B.

use crate::font::{self, GLYPH_ADVANCE_X, GLYPH_HEIGHT, GLYPH_WIDTH, LINE_ADVANCE_Y};
use crate::surface::{self, PixelRect};
use crate::types::SurfaceId;

/// Straight-alpha RGBA8 sRGB color tuple `[r, g, b, a]`.
pub type Rgba = [u8; 4];

/// Constructs a straight-alpha RGBA8 color.
pub const fn rgba(r: u8, g: u8, b: u8, a: u8) -> Rgba {
    [r, g, b, a]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct DirtyBounds {
    min_x: u32,
    min_y: u32,
    max_x: u32,
    max_y: u32,
}

impl DirtyBounds {
    fn include_rect(&mut self, min_x: u32, min_y: u32, max_x: u32, max_y: u32) {
        self.min_x = self.min_x.min(min_x);
        self.min_y = self.min_y.min(min_y);
        self.max_x = self.max_x.max(max_x);
        self.max_y = self.max_y.max(max_y);
    }

    fn to_pixel_rect(self) -> PixelRect {
        PixelRect {
            x: self.min_x,
            y: self.min_y,
            width: self.max_x.saturating_sub(self.min_x),
            height: self.max_y.saturating_sub(self.min_y),
        }
    }
}

/// Fixed-size RGBA8 pixel buffer with incremental dirty-rectangle tracking.
#[derive(Debug, Clone)]
pub struct RgbaCanvas {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
    dirty: Option<DirtyBounds>,
}

impl RgbaCanvas {
    /// Creates a new zero-initialized RGBA8 canvas.
    /// Non-empty canvases start marked fully dirty so the first flush uploads the whole surface.
    pub fn new(width: u32, height: u32) -> Self {
        let len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        let dirty = (width > 0 && height > 0).then_some(DirtyBounds {
            min_x: 0,
            min_y: 0,
            max_x: width,
            max_y: height,
        });
        Self {
            width,
            height,
            pixels: vec![0; len],
            dirty,
        }
    }

    pub fn width(&self) -> u32 {
        self.width
    }

    pub fn height(&self) -> u32 {
        self.height
    }

    /// Raw tightly-packed RGBA8 pixel bytes (`width * height * 4`).
    pub fn pixels(&self) -> &[u8] {
        &self.pixels
    }

    /// Resizes the canvas, zero-clearing pixels and marking the entire surface dirty.
    pub fn resize(&mut self, width: u32, height: u32) {
        self.width = width;
        self.height = height;
        let len = (width as usize)
            .saturating_mul(height as usize)
            .saturating_mul(4);
        self.pixels.clear();
        self.pixels.resize(len, 0);
        self.mark_all_dirty();
    }

    /// Marks the entire canvas as dirty so the next upload sends a full frame.
    pub fn mark_all_dirty(&mut self) {
        self.dirty = (self.width > 0 && self.height > 0).then_some(DirtyBounds {
            min_x: 0,
            min_y: 0,
            max_x: self.width,
            max_y: self.height,
        });
    }

    /// Clears the pending dirty rectangle without modifying pixel contents.
    pub fn clear_dirty(&mut self) {
        self.dirty = None;
    }

    pub fn has_dirty(&self) -> bool {
        self.dirty.is_some()
    }

    /// Returns the current pending dirty rectangle without consuming it.
    pub fn dirty_rect(&self) -> Option<PixelRect> {
        self.dirty.map(DirtyBounds::to_pixel_rect)
    }

    /// Fills the entire buffer with `color` and marks the full canvas dirty.
    pub fn clear(&mut self, color: Rgba) {
        fill_rgba_slice(&mut self.pixels, color);
        self.mark_all_dirty();
    }

    /// Reads the pixel at `(x, y)`, returning `None` if out of bounds.
    pub fn get_pixel(&self, x: i32, y: i32) -> Option<Rgba> {
        let idx = self.pixel_offset(x, y)?;
        Some([
            self.pixels[idx],
            self.pixels[idx + 1],
            self.pixels[idx + 2],
            self.pixels[idx + 3],
        ])
    }

    /// Overwrites the pixel at `(x, y)` without alpha blending. Out-of-bounds coordinates are ignored.
    pub fn set_pixel(&mut self, x: i32, y: i32, color: Rgba) {
        let Some(idx) = self.pixel_offset(x, y) else {
            return;
        };
        self.pixels[idx..idx + 4].copy_from_slice(&color);
        let ux = x as u32;
        let uy = y as u32;
        self.mark_dirty_rect(ux, uy, ux + 1, uy + 1);
    }

    /// Composites `color` over the existing pixel at `(x, y)` using straight-alpha source-over blending.
    /// Out-of-bounds coordinates and fully transparent colors (`alpha == 0`) are ignored.
    pub fn blend_pixel(&mut self, x: i32, y: i32, color: Rgba) {
        if color[3] == 0 {
            return;
        }
        if color[3] == 255 {
            self.set_pixel(x, y, color);
            return;
        }
        let Some(idx) = self.pixel_offset(x, y) else {
            return;
        };
        let dst = [
            self.pixels[idx],
            self.pixels[idx + 1],
            self.pixels[idx + 2],
            self.pixels[idx + 3],
        ];
        let out = blend_straight_rgba(dst, color);
        self.pixels[idx..idx + 4].copy_from_slice(&out);
        let ux = x as u32;
        let uy = y as u32;
        self.mark_dirty_rect(ux, uy, ux + 1, uy + 1);
    }

    /// Fills a clipped rectangle `(x, y, w, h)` with `color` (alpha-blended when `color[3] < 255`).
    pub fn fill_rect(&mut self, x: i32, y: i32, w: i32, h: i32, color: Rgba) {
        if w <= 0 || h <= 0 || color[3] == 0 {
            return;
        }
        let Some((x0, y0, x1, y1)) = self.clip_rect(x, y, w, h) else {
            return;
        };
        let stride = (self.width as usize) * 4;
        if color[3] == 255 {
            let first_start = (y0 as usize) * stride + (x0 as usize) * 4;
            let row_len = ((x1 - x0) as usize) * 4;
            fill_rgba_slice(&mut self.pixels[first_start..first_start + row_len], color);
            for py in (y0 + 1)..y1 {
                let dst_start = (py as usize) * stride + (x0 as usize) * 4;
                self.pixels
                    .copy_within(first_start..first_start + row_len, dst_start);
            }
        } else {
            let sa = u32::from(color[3]);
            let inv_sa = 255 - sa;
            let sr = u32::from(color[0]) * sa;
            let sg = u32::from(color[1]) * sa;
            let sb = u32::from(color[2]) * sa;
            for py in y0..y1 {
                let row_start = (py as usize) * stride + (x0 as usize) * 4;
                let row_end = (py as usize) * stride + (x1 as usize) * 4;
                for px in self.pixels[row_start..row_end].as_chunks_mut::<4>().0 {
                    if px[3] == 255 {
                        px[0] = div255(sr + u32::from(px[0]) * inv_sa);
                        px[1] = div255(sg + u32::from(px[1]) * inv_sa);
                        px[2] = div255(sb + u32::from(px[2]) * inv_sa);
                    } else {
                        *px = blend_straight_rgba(*px, color);
                    }
                }
            }
        }
        self.mark_dirty_rect(x0, y0, x1, y1);
    }

    /// Draws a rectangular outline inset inside `(x, y, w, h)` without double-blending corners.
    pub fn stroke_rect(&mut self, x: i32, y: i32, w: i32, h: i32, thickness: i32, color: Rgba) {
        if w <= 0 || h <= 0 || thickness <= 0 || color[3] == 0 {
            return;
        }
        let t = i64::from(thickness.min(w).min(h));
        let xi = i64::from(x);
        let yi = i64::from(y);
        let wi = i64::from(w);
        let hi = i64::from(h);
        if t * 2 >= wi || t * 2 >= hi {
            self.fill_rect(x, y, w, h, color);
            return;
        }
        let t_i32 = t as i32;
        // Top and bottom spans cover the full width.
        self.fill_rect(x, y, w, t_i32, color);
        if let Ok(by) = i32::try_from(yi + hi - t) {
            self.fill_rect(x, by, w, t_i32, color);
        }
        // Left and right spans fit strictly between top and bottom to avoid corner overlap.
        let inner_h = (hi - 2 * t) as i32;
        if let Ok(ly) = i32::try_from(yi + t) {
            self.fill_rect(x, ly, t_i32, inner_h, color);
            if let Ok(rx) = i32::try_from(xi + wi - t) {
                self.fill_rect(rx, ly, t_i32, inner_h, color);
            }
        }
    }

    /// Draws an aliased 1px line from `(x0, y0)` to `(x1, y1)`, clipped to canvas bounds via
    /// Liang-Barsky before stepping Bresenham so off-canvas segments never truncate or waste fuel.
    pub fn draw_line(&mut self, x0: i32, y0: i32, x1: i32, y1: i32, color: Rgba) {
        if color[3] == 0 || self.width == 0 || self.height == 0 {
            return;
        }
        let Some((cx0, cy0, cx1, cy1)) = clip_line_to_rect(
            x0,
            y0,
            x1,
            y1,
            0,
            0,
            (self.width - 1) as i32,
            (self.height - 1) as i32,
        ) else {
            return;
        };

        let mut x = cx0;
        let mut y = cy0;
        let dx = (cx1 - cx0).abs();
        let dy = -(cy1 - cy0).abs();
        let sx = if cx0 < cx1 { 1 } else { -1 };
        let sy = if cy0 < cy1 { 1 } else { -1 };
        let mut err = dx + dy;

        loop {
            self.blend_pixel(x, y, color);
            if x == cx1 && y == cy1 {
                break;
            }
            let e2 = 2 * err;
            if e2 >= dy {
                err += dy;
                x += sx;
            }
            if e2 <= dx {
                err += dx;
                y += sy;
            }
        }
    }

    /// Draws a filled disk centered at `(cx, cy)` with `radius >= 0`, clipped to canvas bounds.
    pub fn fill_circle(&mut self, cx: i32, cy: i32, radius: i32, color: Rgba) {
        if radius < 0 || color[3] == 0 || self.width == 0 || self.height == 0 {
            return;
        }
        if radius == 0 {
            self.blend_pixel(cx, cy, color);
            return;
        }
        let r = i64::from(radius);
        let r2 = r * r;
        let min_y = (i64::from(cy) - r).clamp(0, i64::from(self.height) - 1) as i32;
        let max_y = (i64::from(cy) + r).clamp(0, i64::from(self.height) - 1) as i32;
        if i64::from(cy) + r < 0 || i64::from(cy) - r >= i64::from(self.height) {
            return;
        }

        for py in min_y..=max_y {
            let dy = i64::from(py) - i64::from(cy);
            let rem = r2 - dy * dy;
            if rem < 0 {
                continue;
            }
            let span = integer_sqrt(rem as u64) as i64;
            let x_start = (i64::from(cx) - span).max(0);
            let x_end = (i64::from(cx) + span).min(i64::from(self.width) - 1);
            if x_start <= x_end {
                let w = (x_end - x_start + 1) as i32;
                self.fill_rect(x_start as i32, py, w, 1, color);
            }
        }
    }

    /// Draws a 1px circle outline centered at `(cx, cy)` with `radius >= 0`, avoiding duplicate octant pixels.
    pub fn stroke_circle(&mut self, cx: i32, cy: i32, radius: i32, color: Rgba) {
        if radius < 0 || color[3] == 0 || self.width == 0 || self.height == 0 {
            return;
        }
        if radius == 0 {
            self.blend_pixel(cx, cy, color);
            return;
        }
        let cx_i = i128::from(cx);
        let cy_i = i128::from(cy);
        let r_i = i128::from(radius);
        let max_x = i128::from(self.width - 1);
        let max_y = i128::from(self.height - 1);

        // O(1) rejection when the circle's bounding box misses the canvas or the circle's
        // interior completely encloses the entire canvas (no perimeter pixel inside canvas).
        if cx_i + r_i < 0 || cx_i - r_i > max_x || cy_i + r_i < 0 || cy_i - r_i > max_y {
            return;
        }
        let r_sq = r_i * r_i;
        let near_x = cx_i.clamp(0, max_x) - cx_i;
        let near_y = cy_i.clamp(0, max_y) - cy_i;
        if near_x * near_x + near_y * near_y > r_sq {
            return;
        }
        let far_x = cx_i.abs().max((max_x - cx_i).abs());
        let far_y = cy_i.abs().max((max_y - cy_i).abs());
        if far_x * far_x + far_y * far_y < r_sq.saturating_sub(2 * r_i) {
            return;
        }

        // For huge radii clipped to the canvas, sample only visible rows/columns so runtime
        // stays O(width + height) instead of O(radius).
        let max_dim = i128::from(self.width.max(self.height));
        if r_i > max_dim * 4 {
            let y0 = (cy_i - r_i).clamp(0, max_y) as i32;
            let y1 = (cy_i + r_i).clamp(0, max_y) as i32;
            for py in y0..=y1 {
                let dy = i128::from(py) - cy_i;
                let rem = r_sq - dy * dy;
                if rem < 0 {
                    continue;
                }
                let span = integer_sqrt_u128(rem as u128) as i128;
                for px in [cx_i - span, cx_i + span] {
                    if px >= 0 && px <= max_x {
                        self.blend_pixel(px as i32, py, color);
                    }
                }
            }
            return;
        }

        let mut x = i64::from(radius);
        let mut y = 0_i64;
        let mut err = 1 - x;

        while x >= y {
            let mut pts = [(0_i64, 0_i64); 8];
            let candidates = [
                (i64::from(cx) + x, i64::from(cy) + y),
                (i64::from(cx) + y, i64::from(cy) + x),
                (i64::from(cx) - y, i64::from(cy) + x),
                (i64::from(cx) - x, i64::from(cy) + y),
                (i64::from(cx) - x, i64::from(cy) - y),
                (i64::from(cx) - y, i64::from(cy) - x),
                (i64::from(cx) + y, i64::from(cy) - x),
                (i64::from(cx) + x, i64::from(cy) - y),
            ];
            let mut unique_len = 0;
            for pt in candidates {
                if !pts[..unique_len].contains(&pt) {
                    pts[unique_len] = pt;
                    unique_len += 1;
                }
            }
            for &(px, py) in &pts[..unique_len] {
                if let (Ok(ix), Ok(iy)) = (i32::try_from(px), i32::try_from(py)) {
                    self.blend_pixel(ix, iy, color);
                }
            }
            y += 1;
            if err < 0 {
                err += 2 * y + 1;
            } else {
                x -= 1;
                err += 2 * (y - x) + 1;
            }
        }
    }

    /// Draws a filled triangle defined by integer pixel vertices, clipped to canvas bounds.
    pub fn fill_triangle(&mut self, p0: (i32, i32), p1: (i32, i32), p2: (i32, i32), color: Rgba) {
        if color[3] == 0 || self.width == 0 || self.height == 0 {
            return;
        }
        let min_x = p0.0.min(p1.0).min(p2.0).max(0);
        let max_x = p0.0.max(p1.0).max(p2.0).min(self.width as i32 - 1);
        let min_y = p0.1.min(p1.1).min(p2.1).max(0);
        let max_y = p0.1.max(p1.1).max(p2.1).min(self.height as i32 - 1);
        if min_x > max_x || min_y > max_y {
            return;
        }
        let area = edge_fn(p0, p1, p2);
        if area == 0 {
            return;
        }
        let sign = if area > 0 { 1 } else { -1 };
        for py in min_y..=max_y {
            for px in min_x..=max_x {
                let p = (px, py);
                let w0 = edge_fn(p1, p2, p) * sign;
                let w1 = edge_fn(p2, p0, p) * sign;
                let w2 = edge_fn(p0, p1, p) * sign;
                if w0 >= 0 && w1 >= 0 && w2 >= 0 {
                    self.blend_pixel(px, py, color);
                }
            }
        }
    }

    /// Blits a tightly-packed RGBA8 source image at `(dst_x, dst_y)` with straight-alpha blending.
    pub fn blit_rgba(&mut self, dst_x: i32, dst_y: i32, src_w: u32, src_h: u32, src_rgba: &[u8]) {
        let expected = (src_w as usize)
            .saturating_mul(src_h as usize)
            .saturating_mul(4);
        if src_w == 0 || src_h == 0 || src_rgba.len() < expected {
            return;
        }
        for sy in 0..src_h {
            let dy = dst_y.saturating_add(sy as i32);
            if dy < 0 || dy >= self.height as i32 {
                continue;
            }
            for sx in 0..src_w {
                let dx = dst_x.saturating_add(sx as i32);
                if dx < 0 || dx >= self.width as i32 {
                    continue;
                }
                let s_idx = ((sy as usize) * (src_w as usize) + (sx as usize)) * 4;
                let color = [
                    src_rgba[s_idx],
                    src_rgba[s_idx + 1],
                    src_rgba[s_idx + 2],
                    src_rgba[s_idx + 3],
                ];
                self.blend_pixel(dx, dy, color);
            }
        }
    }

    /// Copies a clipped sub-rectangle verbatim from a same-sized backing RGBA8 slice
    /// (`src.len() == width * height * 4`) and marks only that sub-rectangle dirty.
    /// Useful for restoring a static background layer before painting a moving overlay.
    pub fn restore_rect_from_layer(&mut self, src: &[u8], x: i32, y: i32, w: i32, h: i32) {
        if src.len() != self.pixels.len() || w <= 0 || h <= 0 {
            return;
        }
        let Some((x0, y0, x1, y1)) = self.clip_rect(x, y, w, h) else {
            return;
        };
        let stride = (self.width as usize) * 4;
        for py in y0..y1 {
            let row_start = (py as usize) * stride + (x0 as usize) * 4;
            let row_end = (py as usize) * stride + (x1 as usize) * 4;
            self.pixels[row_start..row_end].copy_from_slice(&src[row_start..row_end]);
        }
        self.mark_dirty_rect(x0, y0, x1, y1);
    }

    /// Copies a full same-sized backing RGBA8 slice into the canvas and marks the full canvas dirty.
    pub fn copy_from_layer(&mut self, src: &[u8]) {
        if src.len() != self.pixels.len() {
            return;
        }
        self.pixels.copy_from_slice(src);
        self.mark_all_dirty();
    }

    /// Measures `(width_px, height_px)` of `text` rendered with the built-in 5x7 bitmap font.
    pub fn measure_bitmap_text(text: &str, scale: i32) -> (i32, i32) {
        let scale = scale.max(1);
        if text.is_empty() {
            return (0, 0);
        }
        let mut max_w = 0_i32;
        let mut line_count = 0_i32;
        for line in text.split('\n') {
            line_count += 1;
            let count = line.chars().count() as i32;
            let w = if count == 0 {
                0
            } else {
                (count - 1) * GLYPH_ADVANCE_X * scale + GLYPH_WIDTH * scale
            };
            max_w = max_w.max(w);
        }
        let h = if line_count <= 1 {
            GLYPH_HEIGHT * scale
        } else {
            (line_count - 1) * LINE_ADVANCE_Y * scale + GLYPH_HEIGHT * scale
        };
        (max_w, h)
    }

    /// Draws ASCII text using the built-in crisp 5x7 pixel font at integer `scale >= 1`.
    /// Returns the total rendered width in pixels of the widest line.
    pub fn draw_bitmap_text(&mut self, x: i32, y: i32, text: &str, color: Rgba, scale: i32) -> i32 {
        let scale = scale.max(1);
        if text.is_empty() || color[3] == 0 {
            return 0;
        }
        let mut cursor_x = x;
        let mut cursor_y = y;
        let mut max_w = 0_i32;
        for ch in text.chars() {
            if ch == '\n' {
                cursor_x = x;
                cursor_y = cursor_y.saturating_add(LINE_ADVANCE_Y * scale);
                continue;
            }
            let byte = if ch.is_ascii() { ch as u8 } else { b'?' };
            let rows = font::glyph_rows(byte);
            for (row_idx, &bits) in rows.iter().enumerate() {
                for col_idx in 0..GLYPH_WIDTH {
                    if (bits & (1 << (GLYPH_WIDTH - 1 - col_idx))) != 0 {
                        let px = cursor_x.saturating_add(col_idx * scale);
                        let py = cursor_y.saturating_add((row_idx as i32) * scale);
                        if scale == 1 {
                            self.blend_pixel(px, py, color);
                        } else {
                            self.fill_rect(px, py, scale, scale, color);
                        }
                    }
                }
            }
            let end_w = cursor_x
                .saturating_sub(x)
                .saturating_add(GLYPH_WIDTH * scale);
            max_w = max_w.max(end_w);
            cursor_x = cursor_x.saturating_add(GLYPH_ADVANCE_X * scale);
        }
        max_w
    }

    /// Consumes the pending dirty rectangle and extracts a tightly packed RGBA8 sub-buffer
    /// (`rect.width * rect.height * 4` bytes) ready for `surface::update_surface`.
    pub fn take_dirty_rect(&mut self) -> Option<(PixelRect, Vec<u8>)> {
        let bounds = self.dirty.take()?;
        let rect = bounds.to_pixel_rect();
        if rect.width == 0 || rect.height == 0 {
            return None;
        }
        let bytes = self.extract_rect_bytes(rect);
        Some((rect, bytes))
    }

    /// Full-frame fallback: returns the entire canvas rect + tightly packed RGBA8 bytes
    /// and clears the dirty tracker. Returns `None` if width or height is 0.
    pub fn take_full_frame(&mut self) -> Option<(PixelRect, Vec<u8>)> {
        if self.width == 0 || self.height == 0 {
            self.dirty = None;
            return None;
        }
        self.dirty = None;
        Some(self.full_frame_bytes())
    }

    /// Non-consuming full-frame snapshot for fallback uploads or assertions.
    pub fn full_frame_bytes(&self) -> (PixelRect, Vec<u8>) {
        (
            PixelRect {
                x: 0,
                y: 0,
                width: self.width,
                height: self.height,
            },
            self.pixels.clone(),
        )
    }

    /// Flushes any pending dirty rectangle to the viewer host surface.
    /// Returns `Ok(true)` when pixels were uploaded, or `Ok(false)` when nothing was dirty.
    /// Borrows `self.pixels` directly without cloning when the full canvas is dirty.
    /// Preserves dirty state if the host upload returns an error so callers can retry.
    pub fn flush_to_surface(&mut self, surface_id: SurfaceId) -> Result<bool, String> {
        let Some(bounds) = self.dirty else {
            return Ok(false);
        };
        let rect = bounds.to_pixel_rect();
        if rect.width == 0 || rect.height == 0 {
            self.dirty = None;
            return Ok(false);
        }
        if rect.x == 0 && rect.y == 0 && rect.width == self.width && rect.height == self.height {
            surface::update_surface(surface_id, rect, &self.pixels)?;
        } else {
            let bytes = self.extract_rect_bytes(rect);
            surface::update_surface(surface_id, rect, &bytes)?;
        }
        self.dirty = None;
        Ok(true)
    }

    fn pixel_offset(&self, x: i32, y: i32) -> Option<usize> {
        if x < 0 || y < 0 {
            return None;
        }
        let ux = x as u32;
        let uy = y as u32;
        if ux >= self.width || uy >= self.height {
            return None;
        }
        Some(((uy as usize) * (self.width as usize) + (ux as usize)) * 4)
    }

    fn clip_rect(&self, x: i32, y: i32, w: i32, h: i32) -> Option<(u32, u32, u32, u32)> {
        if self.width == 0 || self.height == 0 || w <= 0 || h <= 0 {
            return None;
        }
        let x0 = i64::from(x).max(0);
        let y0 = i64::from(y).max(0);
        let x1 = (i64::from(x) + i64::from(w)).min(i64::from(self.width));
        let y1 = (i64::from(y) + i64::from(h)).min(i64::from(self.height));
        if x0 >= x1 || y0 >= y1 {
            return None;
        }
        Some((x0 as u32, y0 as u32, x1 as u32, y1 as u32))
    }

    fn mark_dirty_rect(&mut self, min_x: u32, min_y: u32, max_x: u32, max_y: u32) {
        if min_x >= max_x || min_y >= max_y {
            return;
        }
        match &mut self.dirty {
            Some(bounds) => bounds.include_rect(min_x, min_y, max_x, max_y),
            None => {
                self.dirty = Some(DirtyBounds {
                    min_x,
                    min_y,
                    max_x,
                    max_y,
                });
            }
        }
    }

    fn extract_rect_bytes(&self, rect: PixelRect) -> Vec<u8> {
        if rect.x == 0 && rect.y == 0 && rect.width == self.width && rect.height == self.height {
            return self.pixels.clone();
        }
        let row_bytes = (rect.width as usize) * 4;
        let stride = (self.width as usize) * 4;
        let mut out = Vec::with_capacity(row_bytes * (rect.height as usize));
        for row in 0..rect.height {
            let src_start = ((rect.y + row) as usize) * stride + (rect.x as usize) * 4;
            out.extend_from_slice(&self.pixels[src_start..src_start + row_bytes]);
        }
        out
    }
}

#[inline]
fn fill_rgba_slice(dst: &mut [u8], color: Rgba) {
    if dst.len() < 4 {
        return;
    }
    if color[0] == color[1] && color[1] == color[2] && color[2] == color[3] {
        dst.fill(color[0]);
        return;
    }
    // Exponential doubling via bulk `memory.copy` (`O(log N)` Wasm instructions).
    dst[..4].copy_from_slice(&color);
    let mut filled = 4_usize;
    while filled < dst.len() {
        let copy_len = filled.min(dst.len() - filled);
        dst.copy_within(0..copy_len, filled);
        filled += copy_len;
    }
}

/// Exact rounded division by 255 for `v <= 255 * 255` without hardware division.
#[inline(always)]
fn div255(v: u32) -> u8 {
    let t = v + 128;
    ((t + (t >> 8)) >> 8) as u8
}

fn blend_straight_rgba(dst: Rgba, src: Rgba) -> Rgba {
    let sa = u32::from(src[3]);
    let da = u32::from(dst[3]);
    if sa == 0 {
        return dst;
    }
    if sa == 255 || da == 0 {
        return src;
    }
    let inv_sa = 255 - sa;
    if da == 255 {
        return [
            div255(u32::from(src[0]) * sa + u32::from(dst[0]) * inv_sa),
            div255(u32::from(src[1]) * sa + u32::from(dst[1]) * inv_sa),
            div255(u32::from(src[2]) * sa + u32::from(dst[2]) * inv_sa),
            255,
        ];
    }
    // Scale out_a in [0..=255*255] for exact integer Porter-Duff source-over.
    let out_a_scaled = sa * 255 + da * inv_sa;
    if out_a_scaled == 0 {
        return [0, 0, 0, 0];
    }
    let out_a = div255(out_a_scaled);
    let blend_channel = |sc: u8, dc: u8| -> u8 {
        let numer = u32::from(sc) * sa * 255 + u32::from(dc) * da * inv_sa;
        ((numer + out_a_scaled / 2) / out_a_scaled).min(255) as u8
    };
    [
        blend_channel(src[0], dst[0]),
        blend_channel(src[1], dst[1]),
        blend_channel(src[2], dst[2]),
        out_a,
    ]
}

fn edge_fn(a: (i32, i32), b: (i32, i32), c: (i32, i32)) -> i64 {
    (i64::from(c.0) - i64::from(a.0)) * (i64::from(b.1) - i64::from(a.1))
        - (i64::from(c.1) - i64::from(a.1)) * (i64::from(b.0) - i64::from(a.0))
}

/// Clips an integer line segment `(x0, y0) -> (x1, y1)` to `[min_x..=max_x, min_y..=max_y]`
/// using exact Liang-Barsky clipping in `f64`. Returns `None` when completely outside.
#[allow(clippy::too_many_arguments)]
fn clip_line_to_rect(
    x0: i32,
    y0: i32,
    x1: i32,
    y1: i32,
    min_x: i32,
    min_y: i32,
    max_x: i32,
    max_y: i32,
) -> Option<(i32, i32, i32, i32)> {
    let x0f = f64::from(x0);
    let y0f = f64::from(y0);
    let dx = f64::from(x1) - x0f;
    let dy = f64::from(y1) - y0f;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;

    let checks = [
        (-dx, x0f - f64::from(min_x)),
        (dx, f64::from(max_x) - x0f),
        (-dy, y0f - f64::from(min_y)),
        (dy, f64::from(max_y) - y0f),
    ];
    for (p, q) in checks {
        if p == 0.0 {
            if q < 0.0 {
                return None;
            }
        } else {
            let r = q / p;
            if p < 0.0 {
                if r > t1 {
                    return None;
                }
                if r > t0 {
                    t0 = r;
                }
            } else {
                if r < t0 {
                    return None;
                }
                if r < t1 {
                    t1 = r;
                }
            }
        }
    }

    let cx0 = (x0f + t0 * dx)
        .round()
        .clamp(f64::from(min_x), f64::from(max_x)) as i32;
    let cy0 = (y0f + t0 * dy)
        .round()
        .clamp(f64::from(min_y), f64::from(max_y)) as i32;
    let cx1 = (x0f + t1 * dx)
        .round()
        .clamp(f64::from(min_x), f64::from(max_x)) as i32;
    let cy1 = (y0f + t1 * dy)
        .round()
        .clamp(f64::from(min_y), f64::from(max_y)) as i32;
    Some((cx0, cy0, cx1, cy1))
}

fn integer_sqrt(n: u64) -> u64 {
    if n < 2 {
        return n;
    }
    let mut x = (n as f64).sqrt() as u64;
    while x.saturating_mul(x) > n {
        x -= 1;
    }
    while (x + 1).saturating_mul(x + 1) <= n {
        x += 1;
    }
    x
}

fn integer_sqrt_u128(n: u128) -> u128 {
    if n < 2 {
        return n;
    }
    let mut x = (n as f64).sqrt() as u128;
    if x == 0 {
        x = 1;
    }
    // Refine via integer Newton iterations for full u128 precision.
    loop {
        let next = (x + n / x) >> 1;
        if next >= x {
            break;
        }
        x = next;
    }
    while (x + 1).saturating_mul(x + 1) <= n {
        x += 1;
    }
    while x.saturating_mul(x) > n {
        x -= 1;
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dirty_rect_tracks_compact_subregion_and_clears_after_take() {
        let mut canvas = RgbaCanvas::new(32, 24);
        // Starts fully dirty.
        let (full_rect, full_bytes) = canvas.take_dirty_rect().expect("initial dirty frame");
        assert_eq!(full_rect.x, 0);
        assert_eq!(full_rect.y, 0);
        assert_eq!(full_rect.width, 32);
        assert_eq!(full_rect.height, 24);
        assert_eq!(full_bytes.len(), 32 * 24 * 4);
        assert!(!canvas.has_dirty());
        assert!(canvas.take_dirty_rect().is_none());

        canvas.set_pixel(10, 5, rgba(255, 0, 0, 255));
        canvas.set_pixel(14, 8, rgba(0, 255, 0, 255));
        let (rect, bytes) = canvas.take_dirty_rect().expect("subregion dirty");
        assert_eq!(rect.x, 10);
        assert_eq!(rect.y, 5);
        assert_eq!(rect.width, 5);
        assert_eq!(rect.height, 4);
        assert_eq!(bytes.len(), 5 * 4 * 4);
        // First pixel in sub-buffer is (10, 5) = red.
        assert_eq!(&bytes[0..4], &[255, 0, 0, 255]);
        // Last pixel in sub-buffer is (14, 8) = green.
        let last = bytes.len() - 4;
        assert_eq!(&bytes[last..], &[0, 255, 0, 255]);
    }

    #[test]
    fn alpha_blending_respects_opaque_transparent_and_translucent_pixels() {
        let mut canvas = RgbaCanvas::new(4, 4);
        canvas.clear(rgba(20, 40, 60, 255));
        canvas.clear_dirty();

        // Alpha 0 does not alter pixels or mark dirty.
        canvas.blend_pixel(1, 1, rgba(255, 255, 255, 0));
        assert!(!canvas.has_dirty());
        assert_eq!(canvas.get_pixel(1, 1), Some(rgba(20, 40, 60, 255)));

        // ~50% red over opaque background.
        canvas.blend_pixel(1, 1, rgba(220, 40, 60, 128));
        let blended = canvas.get_pixel(1, 1).unwrap();
        assert_eq!(blended[3], 255);
        assert!((i16::from(blended[0]) - 120).abs() <= 1);
        assert_eq!(blended[1], 40);
        assert_eq!(blended[2], 60);

        // Semi-transparent over transparent pixel preserves source color cleanly.
        canvas.set_pixel(2, 2, rgba(0, 0, 0, 0));
        canvas.blend_pixel(2, 2, rgba(100, 150, 200, 120));
        assert_eq!(canvas.get_pixel(2, 2), Some(rgba(100, 150, 200, 120)));
    }

    #[test]
    fn rect_stroke_line_and_circle_clip_safely_at_edges() {
        let mut canvas = RgbaCanvas::new(16, 16);
        canvas.clear_dirty();

        // Out-of-bounds rect does not mark dirty.
        canvas.fill_rect(-10, -10, 5, 5, rgba(255, 0, 0, 255));
        assert!(!canvas.has_dirty());

        // Partially overlapping rect clips to [0..4, 0..3).
        canvas.fill_rect(-2, -1, 6, 4, rgba(10, 20, 30, 255));
        let rect = canvas.dirty_rect().unwrap();
        assert_eq!((rect.x, rect.y, rect.width, rect.height), (0, 0, 4, 3));
        assert_eq!(canvas.get_pixel(3, 2), Some(rgba(10, 20, 30, 255)));
        assert_eq!(canvas.get_pixel(4, 2), Some(rgba(0, 0, 0, 0)));

        // Stroke rect with semi-transparent color does not double-blend corners.
        canvas.clear(rgba(0, 0, 0, 255));
        canvas.clear_dirty();
        canvas.stroke_rect(2, 2, 6, 5, 1, rgba(200, 0, 0, 128));
        let corner = canvas.get_pixel(2, 2).unwrap();
        let edge = canvas.get_pixel(4, 2).unwrap();
        assert_eq!(corner, edge);
        assert_eq!(canvas.get_pixel(4, 4), Some(rgba(0, 0, 0, 255)));

        // Line clipping across negative & beyond-edge coordinates.
        canvas.clear(rgba(0, 0, 0, 255));
        canvas.clear_dirty();
        canvas.draw_line(-4, -4, 20, 20, rgba(0, 200, 255, 255));
        assert_eq!(canvas.get_pixel(0, 0), Some(rgba(0, 200, 255, 255)));
        assert_eq!(canvas.get_pixel(15, 15), Some(rgba(0, 200, 255, 255)));

        // Filled and stroked circles clip cleanly at edges.
        canvas.clear(rgba(0, 0, 0, 255));
        canvas.clear_dirty();
        canvas.fill_circle(0, 0, 4, rgba(50, 250, 50, 255));
        assert_eq!(canvas.get_pixel(0, 0), Some(rgba(50, 250, 50, 255)));
        assert_eq!(canvas.get_pixel(4, 0), Some(rgba(50, 250, 50, 255)));
        assert_eq!(canvas.get_pixel(5, 0), Some(rgba(0, 0, 0, 255)));
        let c_rect = canvas.dirty_rect().unwrap();
        assert_eq!(
            (c_rect.x, c_rect.y, c_rect.width, c_rect.height),
            (0, 0, 5, 5)
        );

        canvas.stroke_circle(8, 8, 4, rgba(255, 255, 0, 128));
        assert_eq!(canvas.get_pixel(8, 8), Some(rgba(0, 0, 0, 255)));
        assert_eq!(canvas.get_pixel(12, 8), canvas.get_pixel(8, 12));

        // Long off-canvas line segment clips cleanly and draws the entire visible diagonal.
        let mut big = RgbaCanvas::new(64, 64);
        big.clear(rgba(0, 0, 0, 255));
        big.clear_dirty();
        big.draw_line(-50_000, -50_000, 32, 32, rgba(255, 64, 0, 255));
        assert_eq!(big.get_pixel(0, 0), Some(rgba(255, 64, 0, 255)));
        assert_eq!(big.get_pixel(32, 32), Some(rgba(255, 64, 0, 255)));

        // Extreme coordinates in stroke_rect and huge/off-canvas stroke_circle do not panic or hang.
        big.clear_dirty();
        big.stroke_rect(
            i32::MIN + 10,
            i32::MIN + 10,
            i32::MAX,
            i32::MAX,
            2,
            rgba(1, 2, 3, 255),
        );
        big.clear_dirty();
        big.stroke_circle(-100_000, -100_000, 50_000, rgba(255, 0, 0, 255));
        big.stroke_circle(32, 32, 100_000, rgba(255, 0, 0, 255));
        assert!(!big.has_dirty());
    }

    #[test]
    fn bitmap_text_renders_crisp_glyphs_and_full_frame_fallback_works() {
        let mut canvas = RgbaCanvas::new(64, 24);
        canvas.clear(rgba(10, 12, 16, 255));
        canvas.clear_dirty();

        let (mw, mh) = RgbaCanvas::measure_bitmap_text("XZ 1.5X", 1);
        assert_eq!(mw, 6 * 6 + 5);
        assert_eq!(mh, 7);

        let rendered_w = canvas.draw_bitmap_text(4, 4, "XZ 1.5X", rgba(255, 255, 255, 255), 1);
        assert_eq!(rendered_w, mw);
        let dirty = canvas.dirty_rect().expect("text marks dirty");
        assert!(dirty.x >= 4 && dirty.y >= 4);
        assert!(dirty.width <= mw as u32 && dirty.height <= mh as u32);

        // Full-frame fallback always returns full canvas dimensions and clears dirty.
        let (full_rect, full_bytes) = canvas.take_full_frame().expect("full frame");
        assert_eq!(full_rect.width, 64);
        assert_eq!(full_rect.height, 24);
        assert_eq!(full_bytes.len(), 64 * 24 * 4);
        assert!(!canvas.has_dirty());
    }

    #[test]
    fn triangle_blit_and_layer_restore_track_tight_dirty_rects() {
        let mut base = RgbaCanvas::new(20, 20);
        base.clear(rgba(12, 16, 24, 255));
        let backing = base.pixels().to_vec();

        let mut canvas = RgbaCanvas::new(20, 20);
        canvas.copy_from_layer(&backing);
        canvas.clear_dirty();

        canvas.fill_triangle((10, 4), (6, 12), (14, 12), rgba(255, 180, 40, 255));
        assert_eq!(canvas.get_pixel(10, 9), Some(rgba(255, 180, 40, 255)));
        let tri_dirty = canvas.dirty_rect().unwrap();
        assert_eq!(
            (tri_dirty.x, tri_dirty.y, tri_dirty.width, tri_dirty.height),
            (6, 4, 9, 9)
        );

        canvas.clear_dirty();
        canvas.restore_rect_from_layer(&backing, 6, 4, 9, 9);
        assert_eq!(canvas.get_pixel(10, 9), Some(rgba(12, 16, 24, 255)));
        let rest_dirty = canvas.dirty_rect().unwrap();
        assert_eq!(
            (
                rest_dirty.x,
                rest_dirty.y,
                rest_dirty.width,
                rest_dirty.height
            ),
            (6, 4, 9, 9)
        );

        // Blit a 2x2 sprite clipped at bottom-right corner.
        canvas.clear_dirty();
        let sprite = [
            255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255, 255, 255, 255, 255,
        ];
        canvas.blit_rgba(19, 19, 2, 2, &sprite);
        assert_eq!(canvas.get_pixel(19, 19), Some(rgba(255, 0, 0, 255)));
        let blit_dirty = canvas.dirty_rect().unwrap();
        assert_eq!(
            (
                blit_dirty.x,
                blit_dirty.y,
                blit_dirty.width,
                blit_dirty.height
            ),
            (19, 19, 1, 1)
        );
    }

    #[test]
    fn fast_div255_matches_exact_rounded_division_across_full_domain() {
        for v in 0..=(255 * 255) {
            let expected = ((v + 127) / 255) as u8;
            assert_eq!(div255(v), expected, "mismatch at v={v}");
        }
    }
}
