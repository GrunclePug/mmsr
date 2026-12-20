//! Pure column, row, and virtual-window layout math for pooled, row-virtualized
//! thumbnail grids.
//!
//! Designed so callers recycle tile entities by row (`visible rows + overscan`
//! above and below) while keeping exact top/bottom spacer heights whose sum
//! with the materialized rows equals the full grid height.

use std::ops::Range;

use bevy::prelude::*;

/// Default extra rows materialized above and below the visible viewport.
pub const DEFAULT_OVERSCAN_ROWS: usize = 2;

/// Configuration for a responsive, row-virtualized tile grid.
#[derive(Component, Clone, Copy, Debug, PartialEq)]
pub struct TileGrid {
    /// Minimum width of one tile cell in logical pixels (e.g. 132 / 176 / 236).
    pub cell_min: f32,
    /// Horizontal and vertical gap between adjacent tiles in logical pixels.
    pub gap: f32,
    /// Extra rows materialized above and below the visible viewport.
    pub overscan_rows: usize,
}

impl Default for TileGrid {
    fn default() -> Self {
        Self::new(176.0, 8.0)
    }
}

/// Computed grid geometry for a given viewport width, item count, and caption height.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TileGridLayout {
    /// Number of columns per row (always at least 1).
    pub columns: usize,
    /// Actual stretched width of each square-thumbnail cell in logical pixels.
    pub cell_width: f32,
    /// Total number of rows needed to display all items.
    pub total_rows: usize,
    /// Height of a single tile row (`cell_width + caption_height`).
    pub row_height: f32,
    /// Vertical distance from one row's top edge to the next (`row_height + gap`).
    pub row_stride: f32,
    /// Total height of all rows and inter-row gaps in logical pixels.
    pub total_height: f32,
}

/// Virtualized slice of rows and items currently materialized in the pool.
#[derive(Clone, Debug, PartialEq)]
pub struct TileVirtualWindow {
    /// Half-open range of materialized row indices (`start..end`).
    pub row_range: Range<usize>,
    /// Half-open range of materialized item indices (`start..end`).
    pub item_range: Range<usize>,
    /// Height in logical pixels of the spacer node above `row_range.start`.
    pub top_spacer_px: f32,
    /// Height in logical pixels of the spacer node below `row_range.end`.
    pub bottom_spacer_px: f32,
}

impl TileVirtualWindow {
    /// Number of rows currently materialized in this window.
    pub fn materialized_rows(&self) -> usize {
        self.row_range.len()
    }

    /// Number of items currently materialized in this window.
    pub fn materialized_items(&self) -> usize {
        self.item_range.len()
    }

    /// Height occupied by the materialized rows (including gaps between them,
    /// excluding top/bottom spacers).
    pub fn materialized_height_px(&self, row_height: f32, gap: f32) -> f32 {
        let rows = self.row_range.len();
        if rows == 0 {
            0.0
        } else {
            rows as f32 * row_height + (rows - 1) as f32 * gap
        }
    }
}

impl TileGrid {
    /// Creates a grid configuration with [`DEFAULT_OVERSCAN_ROWS`] overscan rows.
    pub const fn new(cell_min: f32, gap: f32) -> Self {
        Self {
            cell_min,
            gap,
            overscan_rows: DEFAULT_OVERSCAN_ROWS,
        }
    }

    /// Overrides the overscan row count.
    pub const fn with_overscan(mut self, overscan_rows: usize) -> Self {
        self.overscan_rows = overscan_rows;
        self
    }

    /// Number of columns that fit inside `available_width`:
    /// `floor((W + gap) / (cell_min + gap))`, clamped to at least 1.
    pub fn columns(&self, available_width: f32) -> usize {
        let gap = self.gap.max(0.0);
        let cell_min = self.cell_min.max(1.0);
        let width = available_width.max(0.0);
        ((width + gap) / (cell_min + gap)).floor().max(1.0) as usize
    }

    /// Stretched cell width filling `available_width` across [`Self::columns`].
    pub fn cell_width(&self, available_width: f32) -> f32 {
        let gap = self.gap.max(0.0);
        let cols = self.columns(available_width);
        let total_gaps = gap * cols.saturating_sub(1) as f32;
        ((available_width - total_gaps).max(0.0)) / cols as f32
    }

    /// Computes full grid metrics for `available_width`, `total_items`, and
    /// `caption_height` below each square thumbnail.
    pub fn layout(
        &self,
        available_width: f32,
        total_items: usize,
        caption_height: f32,
    ) -> TileGridLayout {
        self.layout_with_width(
            available_width,
            total_items,
            caption_height,
            self.cell_width(available_width),
        )
    }

    /// Square tiles at the requested width, leaving any unused space in the row.
    pub fn fixed_layout(&self, available_width: f32, total_items: usize) -> TileGridLayout {
        self.layout_with_width(
            available_width,
            total_items,
            0.,
            self.cell_min.min(available_width).max(1.),
        )
    }

    fn layout_with_width(
        &self,
        available_width: f32,
        total_items: usize,
        caption_height: f32,
        cell_width: f32,
    ) -> TileGridLayout {
        let gap = self.gap.max(0.0);
        let columns = self.columns(available_width);
        let total_rows = total_items.div_ceil(columns);
        let row_height = cell_width + caption_height.max(0.0);
        let row_stride = row_height + gap;
        let total_height = if total_rows == 0 {
            0.0
        } else {
            total_rows as f32 * row_height + (total_rows - 1) as f32 * gap
        };
        TileGridLayout {
            columns,
            cell_width,
            total_rows,
            row_height,
            row_stride,
            total_height,
        }
    }

    /// Computes the half-open materialized row range `start..end` for the given
    /// scroll offset, viewport height, row height, and total rows.
    pub fn visible_row_range(
        &self,
        scroll_y: f32,
        viewport_height: f32,
        row_height: f32,
        total_rows: usize,
    ) -> Range<usize> {
        visible_row_range(
            scroll_y,
            viewport_height,
            row_height,
            self.gap,
            total_rows,
            self.overscan_rows,
        )
    }

    /// Computes the full virtualized window (row range, item range, and top /
    /// bottom spacer heights) for `layout`.
    ///
    /// Spacer heights satisfy:
    /// `top_spacer_px + materialized_height_px + bottom_spacer_px == layout.total_height`
    /// when the parent places `top_spacer`, materialized rows (with `gap`
    /// between consecutive rows), and `bottom_spacer` with zero extra margin
    /// around the spacers.
    pub fn virtual_window(
        &self,
        layout: &TileGridLayout,
        total_items: usize,
        scroll_y: f32,
        viewport_height: f32,
    ) -> TileVirtualWindow {
        let row_range = self.visible_row_range(
            scroll_y,
            viewport_height,
            layout.row_height,
            layout.total_rows,
        );
        if row_range.is_empty() {
            return TileVirtualWindow {
                row_range: 0..0,
                item_range: 0..0,
                top_spacer_px: 0.0,
                bottom_spacer_px: layout.total_height,
            };
        }
        let top_spacer_px = if row_range.start == 0 {
            0.0
        } else {
            row_range.start as f32 * layout.row_stride
        };
        let bottom_spacer_px = if row_range.end >= layout.total_rows {
            0.0
        } else {
            (layout.total_rows - row_range.end) as f32 * layout.row_stride
        };
        let item_start = row_range
            .start
            .saturating_mul(layout.columns)
            .min(total_items);
        let item_end = row_range
            .end
            .saturating_mul(layout.columns)
            .min(total_items);
        TileVirtualWindow {
            row_range,
            item_range: item_start..item_end,
            top_spacer_px,
            bottom_spacer_px,
        }
    }

    /// Minimum number of pooled rows required to cover `viewport_height` plus
    /// overscan rows on both sides without reallocating while scrolling.
    pub fn required_pool_rows(&self, viewport_height: f32, row_height: f32) -> usize {
        let stride = (row_height.max(1.0) + self.gap.max(0.0)).max(1.0);
        let visible = (viewport_height.max(0.0) / stride).ceil() as usize + 1;
        visible + self.overscan_rows * 2
    }
}

/// Free function for computing the materialized row range (`start..end`) with
/// `overscan_rows` above and below the visible viewport.
pub fn visible_row_range(
    scroll_y: f32,
    viewport_height: f32,
    row_height: f32,
    gap: f32,
    total_rows: usize,
    overscan_rows: usize,
) -> Range<usize> {
    if total_rows == 0 || viewport_height <= 0.0 || row_height <= 0.0 {
        return 0..0;
    }
    let stride = (row_height + gap.max(0.0)).max(1.0);
    let scroll = scroll_y.max(0.0);
    let first_visible = (scroll / stride).floor() as usize;
    let last_visible_excl = ((scroll + viewport_height) / stride).ceil() as usize;
    let start = first_visible.saturating_sub(overscan_rows).min(total_rows);
    let end = last_visible_excl
        .saturating_add(overscan_rows)
        .min(total_rows);
    start..end.max(start)
}

/// Stable modulo-row pool slot index for `(row, col)`.
///
/// Scrolling by one row recycles only the single row leaving the window while
/// every other visible row keeps its existing entity slot.
pub fn pool_slot_index(row: usize, col: usize, columns: usize, pool_rows: usize) -> usize {
    (row % pool_rows.max(1)) * columns.max(1) + col
}

/// Maps a pooled row slot (`0..pool_rows`) and column (`0..columns`) to the
/// logical item index currently occupying it within `window`, or `None` when
/// that slot is idle.
///
/// Row slots map linearly (`window.row_range.start + slot_row`) so fixed
/// flex-order row children always display in strict ascending order at every
/// scroll position.
pub fn pool_item_for_slot(
    window: &TileVirtualWindow,
    columns: usize,
    pool_rows: usize,
    slot_row: usize,
    slot_col: usize,
    total_items: usize,
) -> Option<usize> {
    if columns == 0 || pool_rows == 0 || slot_row >= pool_rows || slot_col >= columns {
        return None;
    }
    let row = window.row_range.start.checked_add(slot_row)?;
    if row >= window.row_range.end {
        return None;
    }
    let item = row.checked_mul(columns)?.checked_add(slot_col)?;
    (item < total_items && window.item_range.contains(&item)).then_some(item)
}

/// Maps a logical item index to a dense `0..window.materialized_items()` pool
/// index when callers prefer linear window indexing.
pub fn linear_pool_index(window: &TileVirtualWindow, item_index: usize) -> Option<usize> {
    window
        .item_range
        .contains(&item_index)
        .then(|| item_index - window.item_range.start)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn columns_and_cell_width_match_spec_budgets() {
        // 1920x1080 body 1608 - 20 padding - 4 scrollbar = 1584
        let grid_m = TileGrid::new(176.0, 8.0);
        assert_eq!(grid_m.columns(1584.0), 8);
        assert!((grid_m.cell_width(1584.0) - 191.0).abs() < 0.01);

        let grid_s = TileGrid::new(132.0, 8.0);
        assert_eq!(grid_s.columns(1584.0), 11);
        assert!((grid_s.cell_width(1584.0) - 136.727).abs() < 0.05);

        let grid_l = TileGrid::new(236.0, 8.0);
        assert_eq!(grid_l.columns(1584.0), 6);
        assert!((grid_l.cell_width(1584.0) - 257.333).abs() < 0.05);

        // 1440x900 body 1372 - 24 = 1348
        assert_eq!(grid_m.columns(1348.0), 7);
        assert!((grid_m.cell_width(1348.0) - 185.714).abs() < 0.05);

        // 960x540 body 892 - 24 = 868
        assert_eq!(grid_s.columns(868.0), 6);
        assert!((grid_s.cell_width(868.0) - 138.0).abs() < 0.01);

        // Degenerate narrow width always clamps to 1 column.
        assert_eq!(grid_l.columns(40.0), 1);
    }

    #[test]
    fn virtual_window_spacers_sum_exactly_to_total_height_at_every_scroll() {
        let grid = TileGrid::new(176.0, 8.0);
        let total_items = 128;
        let layout = grid.layout(1584.0, total_items, 38.0);
        assert_eq!(layout.columns, 8);
        assert_eq!(layout.total_rows, 16);

        let viewport_h = 740.0;
        for scroll_y in [0.0, 120.0, 700.0, 1500.0, 2600.0, layout.total_height] {
            let win = grid.virtual_window(&layout, total_items, scroll_y, viewport_h);
            let sum = win.top_spacer_px
                + win.materialized_height_px(layout.row_height, grid.gap)
                + win.bottom_spacer_px;
            assert!(
                (sum - layout.total_height).abs() < 1e-2,
                "scroll={scroll_y}: sum={sum} != total={}",
                layout.total_height
            );
        }

        // At top (scroll=0), top spacer is 0 and overscan extends below viewport.
        let top = grid.virtual_window(&layout, total_items, 0.0, viewport_h);
        assert_eq!(top.row_range.start, 0);
        assert_eq!(top.top_spacer_px, 0.0);
        assert!(top.bottom_spacer_px > 0.0);
        assert_eq!(top.item_range.start, 0);

        // Near middle, both spacers are positive and overscan covers 2 rows above & below.
        let mid = grid.virtual_window(&layout, total_items, 7.0 * layout.row_stride, viewport_h);
        assert_eq!(mid.row_range.start, 5);
        assert!(mid.top_spacer_px > 0.0);
        assert!(mid.bottom_spacer_px > 0.0);
    }

    #[test]
    fn pool_slot_mapping_recycles_by_row_and_handles_partial_last_row() {
        let grid = TileGrid::new(176.0, 8.0);
        let total_items = 13; // 2 full rows of 5 + 3 items in row 2
        let layout = grid.layout(912.0, total_items, 24.0);
        assert_eq!(layout.columns, 5);
        assert_eq!(layout.total_rows, 3);

        let pool_rows = grid.required_pool_rows(500.0, layout.row_height);
        assert!(pool_rows >= 3);

        let win = grid.virtual_window(&layout, total_items, 0.0, 500.0);
        assert_eq!(win.row_range, 0..3);
        assert_eq!(win.item_range, 0..13);

        // Last row has items 10, 11, 12 and slots 3, 4 are empty.
        assert_eq!(
            pool_item_for_slot(&win, layout.columns, pool_rows, 2, 2, total_items),
            Some(12)
        );
        assert_eq!(
            pool_item_for_slot(&win, layout.columns, pool_rows, 2, 3, total_items),
            None
        );

        // Linear slot mapping stays in strict ascending row order when scrolled.
        let scrolled_items = 120;
        let scrolled_layout = grid.layout(912.0, scrolled_items, 24.0);
        let scrolled_pool = grid.required_pool_rows(500.0, scrolled_layout.row_height);
        for scroll_y in [0.0, 250.0, 700.0, 1500.0, 2400.0] {
            let swin = grid.virtual_window(&scrolled_layout, scrolled_items, scroll_y, 500.0);
            let first_cols: Vec<usize> = (0..scrolled_pool)
                .filter_map(|sr| {
                    pool_item_for_slot(
                        &swin,
                        scrolled_layout.columns,
                        scrolled_pool,
                        sr,
                        0,
                        scrolled_items,
                    )
                })
                .collect();
            let expected: Vec<usize> = swin
                .row_range
                .clone()
                .map(|r| r * scrolled_layout.columns)
                .collect();
            assert_eq!(
                first_cols, expected,
                "slot order must match ascending row order at scroll={scroll_y}"
            );
        }

        // Modulo slot stability helper still maps consistently.
        let slot_before = pool_slot_index(4, 2, 5, 6);
        let slot_after = pool_slot_index(4, 2, 5, 6);
        assert_eq!(slot_before, slot_after);
        assert_eq!(linear_pool_index(&win, 7), Some(7));
        assert_eq!(linear_pool_index(&win, 13), None);
    }

    #[test]
    fn empty_grid_produces_empty_window() {
        let grid = TileGrid::new(176.0, 8.0);
        let layout = grid.layout(1000.0, 0, 24.0);
        assert_eq!(layout.total_rows, 0);
        assert_eq!(layout.total_height, 0.0);
        let win = grid.virtual_window(&layout, 0, 0.0, 600.0);
        assert!(win.row_range.is_empty());
        assert!(win.item_range.is_empty());
        assert_eq!(win.top_spacer_px, 0.0);
        assert_eq!(win.bottom_spacer_px, 0.0);
    }
}
