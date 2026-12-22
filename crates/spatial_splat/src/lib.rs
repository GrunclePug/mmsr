//! The `.splat` sidecar format: a fitted 2D gaussian encoding of one image.
//!
//! An image is stored as a list of 2D gaussians rather than a grid of texels.
//! This exists for two properties the block-compressed billboard textures do
//! not have:
//!
//! * **Size.** At the default quality a gaussian encoding costs ~0.36x what
//!   BC7 costs for the same image, so ~2.8x more images stay resident in the
//!   same VRAM budget. Frame rate degrades once that budget fills, so
//!   residency is the point.
//! * **Level of detail.** Gaussians are written in descending order of
//!   contribution, so *any prefix of the list is a valid, lower-quality
//!   render of the whole image*. A distant billboard splats a few hundred
//!   gaussians instead of twenty thousand, with no second copy of the data
//!   and no ladder of pre-sized textures.
//!
//! The tradeoff is fidelity per byte: measured on this catalog, BC7 reaches
//! 50.7 dB where a same-size gaussian fit reaches ~41 dB. That is expected —
//! a flat 2D image is what block compression is already near-optimal for.
//!
//! # Layout
//!
//! A 32-byte header followed by `gaussian_count` records of
//! [`PackedGaussian`], each 18 bytes. Every field is little-endian, which is
//! also the byte order the GPU storage buffer wants, so the record array is
//! uploaded verbatim without a conversion pass.

use bytemuck::{Pod, Zeroable};
use half::f16;

/// Magic bytes opening every file: `SPLT` in ASCII.
pub const MAGIC: [u8; 4] = *b"SPLT";

/// Format version. Bump on any layout change; readers reject anything else
/// rather than silently misreading a differently-shaped record.
pub const VERSION: u16 = 1;

/// Bytes on disk (and in the GPU buffer) per gaussian.
///
/// Nine `f16` fields: `mean.xy`, `log_scale.xy`, `rotation`, `rgb`, `opacity`.
pub const BYTES_PER_GAUSSIAN: usize = 18;

/// Bytes in the header preceding the record array.
pub const HEADER_BYTES: usize = 32;

/// One fitted gaussian, exactly as it is stored and uploaded.
///
/// `repr(C)` with `f16` fields gives the 18-byte record with no padding.
///
/// Geometry is stored in **normalized image space**: `mean` runs `0..1` across
/// the image, and `scale` is a fraction of the image's longer side. The fit
/// runs on a downscaled copy, so pixel coordinates would silently mean the fit
/// grid rather than the source — a reader that assumed source pixels would
/// place every gaussian in the top-left corner. Normalizing removes the
/// question: the numbers mean the same thing at any resolution.
#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Pod, Zeroable)]
pub struct PackedGaussian {
    /// Centre in normalized image space: `0..1` across width and height.
    pub mean_x: f16,
    pub mean_y: f16,
    /// Natural log of the standard deviation along each local axis, as a
    /// fraction of the image's longer side. Stored as a log so the optimizer
    /// can move across orders of magnitude in even steps and can never
    /// produce a negative scale.
    pub log_scale_x: f16,
    pub log_scale_y: f16,
    /// Rotation of the local axes, radians, counter-clockwise.
    pub rotation: f16,
    /// Linear (not sRGB-encoded) colour in `[0, 1]`.
    pub red: f16,
    pub green: f16,
    pub blue: f16,
    /// Peak opacity at the centre, in `[0, 1]`.
    pub opacity: f16,
}

const _: () = assert!(std::mem::size_of::<PackedGaussian>() == BYTES_PER_GAUSSIAN);

impl PackedGaussian {
    /// Builds a record from `f32` values, quantizing to `f16`.
    pub fn new(
        mean: [f32; 2],
        log_scale: [f32; 2],
        rotation: f32,
        color: [f32; 3],
        opacity: f32,
    ) -> Self {
        Self {
            mean_x: f16::from_f32(mean[0]),
            mean_y: f16::from_f32(mean[1]),
            log_scale_x: f16::from_f32(log_scale[0]),
            log_scale_y: f16::from_f32(log_scale[1]),
            rotation: f16::from_f32(rotation),
            red: f16::from_f32(color[0]),
            green: f16::from_f32(color[1]),
            blue: f16::from_f32(color[2]),
            opacity: f16::from_f32(opacity),
        }
    }

    pub fn mean(&self) -> [f32; 2] {
        [self.mean_x.to_f32(), self.mean_y.to_f32()]
    }

    pub fn log_scale(&self) -> [f32; 2] {
        [self.log_scale_x.to_f32(), self.log_scale_y.to_f32()]
    }

    pub fn color(&self) -> [f32; 3] {
        [self.red.to_f32(), self.green.to_f32(), self.blue.to_f32()]
    }

    /// How much of the image this gaussian is responsible for: peak opacity
    /// times footprint area. Sorting by this descending is what makes a
    /// prefix of the list a usable lower-quality render.
    pub fn contribution(&self) -> f32 {
        let [log_sx, log_sy] = self.log_scale();
        self.opacity.to_f32() * log_sx.exp() * log_sy.exp()
    }
}

/// Everything in a `.splat` file except the gaussians themselves.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SplatHeader {
    /// Number of [`PackedGaussian`] records following the header.
    pub gaussian_count: u32,
    /// Dimensions of the original image, in pixels. Geometry is normalized,
    /// so this is only needed to know the aspect the fit assumed — not to
    /// interpret any gaussian's position.
    pub source_width: u16,
    pub source_height: u16,
    /// Gaussians per source texel the fit was asked for. Recorded so a cache
    /// sweep can tell a file fitted at one quality from another, and re-fit
    /// only what actually needs it.
    pub quality_fraction: f32,
    /// Mean squared error of the fit against the source, linear `[0, 1]`
    /// scale. Kept so quality can be audited across a catalog without
    /// re-running any fits; [`SplatHeader::psnr_db`] reads it directly.
    pub fit_mse: f32,
    /// CRC-32 of the record array. A `.splat` sits next to the image it came
    /// from and is written by a long batch job, so a run interrupted midway
    /// leaves truncated files behind; without a checksum those would be read
    /// back as a valid short list and render as a partial image.
    pub records_crc32: u32,
}

impl SplatHeader {
    /// Peak signal-to-noise ratio of the fit, in decibels.
    ///
    /// Returns `None` for a perfect fit, where PSNR is unbounded.
    pub fn psnr_db(&self) -> Option<f32> {
        if self.fit_mse <= 0.0 {
            return None;
        }
        Some(10.0 * (1.0 / self.fit_mse).log10())
    }

    /// Total size of a file with this header.
    pub fn file_bytes(&self) -> usize {
        HEADER_BYTES + self.gaussian_count as usize * BYTES_PER_GAUSSIAN
    }
}

/// Why a `.splat` file could not be read.
#[derive(Clone, Debug, PartialEq)]
pub enum SplatError {
    /// Fewer bytes than a header, or fewer than the header's own record count
    /// promises. Both mean the file is truncated.
    Truncated { expected: usize, found: usize },
    /// The file does not begin with [`MAGIC`] — not a `.splat` at all.
    BadMagic { found: [u8; 4] },
    /// A version this build does not know how to read.
    UnsupportedVersion { found: u16 },
    /// The records do not match the checksum recorded for them: the file was
    /// written partially or has been corrupted since.
    ChecksumMismatch { expected: u32, found: u32 },
}

impl std::fmt::Display for SplatError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Truncated { expected, found } => write!(
                f,
                "splat file is truncated: expected at least {expected} bytes, found {found}"
            ),
            Self::BadMagic { found } => {
                write!(
                    f,
                    "not a splat file: magic was {found:?}, expected {MAGIC:?}"
                )
            }
            Self::UnsupportedVersion { found } => write!(
                f,
                "splat version {found} is not supported by this build (expected {VERSION})"
            ),
            Self::ChecksumMismatch { expected, found } => write!(
                f,
                "splat records failed checksum: expected {expected:#010x}, computed {found:#010x}"
            ),
        }
    }
}

impl std::error::Error for SplatError {}

/// Serializes a header and its gaussians into a complete file image.
pub fn encode(header: &SplatHeader, gaussians: &[PackedGaussian]) -> Vec<u8> {
    debug_assert_eq!(header.gaussian_count as usize, gaussians.len());
    let records = bytemuck::cast_slice::<PackedGaussian, u8>(gaussians);

    let mut out = Vec::with_capacity(HEADER_BYTES + records.len());
    out.extend_from_slice(&MAGIC);
    out.extend_from_slice(&VERSION.to_le_bytes());
    out.extend_from_slice(&(BYTES_PER_GAUSSIAN as u16).to_le_bytes());
    out.extend_from_slice(&header.gaussian_count.to_le_bytes());
    out.extend_from_slice(&header.source_width.to_le_bytes());
    out.extend_from_slice(&header.source_height.to_le_bytes());
    out.extend_from_slice(&header.quality_fraction.to_le_bytes());
    out.extend_from_slice(&header.fit_mse.to_le_bytes());
    out.extend_from_slice(&crc32(records).to_le_bytes());
    // Reserved, and zeroed so a future field can be added without moving any
    // existing one.
    out.extend_from_slice(&[0u8; 4]);
    debug_assert_eq!(out.len(), HEADER_BYTES);

    out.extend_from_slice(records);
    out
}

/// Parses and validates only the fixed-size header.
///
/// Lets a caller reject bad magic, unsupported versions, or oversized gaussian
/// counts before allocating or reading the record payload off disk.
pub fn decode_header(bytes: &[u8]) -> Result<SplatHeader, SplatError> {
    if bytes.len() < HEADER_BYTES {
        return Err(SplatError::Truncated {
            expected: HEADER_BYTES,
            found: bytes.len(),
        });
    }

    let magic: [u8; 4] = bytes[0..4].try_into().expect("checked length");
    if magic != MAGIC {
        return Err(SplatError::BadMagic { found: magic });
    }

    let version = u16::from_le_bytes(bytes[4..6].try_into().expect("checked length"));
    if version != VERSION {
        return Err(SplatError::UnsupportedVersion { found: version });
    }

    // The record stride is stored rather than assumed: a build reading a file
    // whose records are a different width would otherwise slice the array at
    // the wrong boundaries and return plausible nonsense.
    let stride = u16::from_le_bytes(bytes[6..8].try_into().expect("checked length"));
    if stride as usize != BYTES_PER_GAUSSIAN {
        return Err(SplatError::UnsupportedVersion { found: version });
    }

    Ok(SplatHeader {
        gaussian_count: u32::from_le_bytes(bytes[8..12].try_into().expect("checked length")),
        source_width: u16::from_le_bytes(bytes[12..14].try_into().expect("checked length")),
        source_height: u16::from_le_bytes(bytes[14..16].try_into().expect("checked length")),
        quality_fraction: f32::from_le_bytes(bytes[16..20].try_into().expect("checked length")),
        fit_mse: f32::from_le_bytes(bytes[20..24].try_into().expect("checked length")),
        records_crc32: u32::from_le_bytes(bytes[24..28].try_into().expect("checked length")),
    })
}

/// Verifies that raw record bytes match the length and CRC32 recorded in
/// `header`.
pub fn verify_records(header: &SplatHeader, records: &[u8]) -> Result<(), SplatError> {
    let expected_records = header.gaussian_count as usize * BYTES_PER_GAUSSIAN;
    if records.len() < expected_records {
        return Err(SplatError::Truncated {
            expected: HEADER_BYTES + expected_records,
            found: HEADER_BYTES + records.len(),
        });
    }
    let found_crc = crc32(&records[..expected_records]);
    if found_crc != header.records_crc32 {
        return Err(SplatError::ChecksumMismatch {
            expected: header.records_crc32,
            found: found_crc,
        });
    }
    Ok(())
}

/// Parses a complete file image.
///
/// The records are returned as an owned `Vec` rather than borrowed from
/// `bytes`: an 18-byte record is 2-byte aligned at best, and a byte buffer
/// read off disk carries no alignment guarantee, so casting in place would
/// fault on a misaligned read.
pub fn decode(bytes: &[u8]) -> Result<(SplatHeader, Vec<PackedGaussian>), SplatError> {
    let header = decode_header(bytes)?;
    let expected = header.file_bytes();
    if bytes.len() < expected {
        return Err(SplatError::Truncated {
            expected,
            found: bytes.len(),
        });
    }

    let records = &bytes[HEADER_BYTES..expected];
    verify_records(&header, records)?;

    let gaussians = bytemuck::pod_collect_to_vec::<u8, PackedGaussian>(records);
    Ok((header, gaussians))
}

/// Side of the level-of-detail stratification grid, in cells.
///
/// 16x16 = 256 cells: fine enough that a 5% prefix of a ~13k-gaussian image
/// still reaches most cells, coarse enough that cells are not mostly empty for
/// the smaller images in a catalog.
const STRATIFICATION_GRID_SIDE: u32 = 16;

/// Orders gaussians so that **every** prefix of the list is a valid render of
/// the whole image.
///
/// This is what makes level of detail work: a distant billboard splats the
/// first K records and stops. That is only sound if a short prefix still
/// covers the frame.
///
/// **Sorting by contribution alone does not achieve that.** Measured on a real
/// sidecar, a contribution-ordered 5% prefix covered 65.9% of pixels at
/// 10.0 dB -- a third of the image had no gaussian over it, because the
/// largest, most opaque blobs cluster in the busy region and leave flat areas
/// unrepresented. Holes read as torn geometry, which is far worse than the
/// PSNR alone suggests.
///
/// So the order is built by **spatial stratification**: the image is divided
/// into a coarse grid and gaussians are emitted in rounds, taking the best
/// remaining gaussian from each occupied cell before any cell gets a second.
/// Within a cell the order is still by descending contribution, so a long
/// prefix still front-loads what matters most.
pub fn sort_by_contribution(gaussians: &mut [PackedGaussian]) {
    if gaussians.len() < 2 {
        return;
    }

    let cells = (STRATIFICATION_GRID_SIDE * STRATIFICATION_GRID_SIDE) as usize;
    let mut buckets: Vec<Vec<PackedGaussian>> = vec![Vec::new(); cells];
    for gaussian in gaussians.iter() {
        buckets[stratification_cell(gaussian)].push(*gaussian);
    }
    for bucket in &mut buckets {
        bucket.sort_by(descending_contribution);
    }

    // Round-robin across cells, densest cell first within each round. Ordering
    // by remaining count means a detailed region -- which needs more gaussians
    // to look right -- gets its share earliest, while every occupied cell
    // still receives one gaussian per round.
    let mut cursors = vec![0usize; buckets.len()];
    let mut active: Vec<usize> = (0..buckets.len())
        .filter(|index| !buckets[*index].is_empty())
        .collect();
    let mut ordered = Vec::with_capacity(gaussians.len());

    while !active.is_empty() {
        active.sort_by_key(|index| std::cmp::Reverse(buckets[*index].len() - cursors[*index]));
        for index in &active {
            ordered.push(buckets[*index][cursors[*index]]);
            cursors[*index] += 1;
        }
        active.retain(|index| cursors[*index] < buckets[*index].len());
    }

    debug_assert_eq!(ordered.len(), gaussians.len());
    gaussians.copy_from_slice(&ordered);
}

/// Which stratification cell a gaussian's centre falls in.
///
/// Means are normalized `0..1`, but a fitted mean can drift slightly outside
/// that range, so the coordinate is clamped rather than trusted -- an
/// out-of-range index here would panic on a file that is otherwise fine.
fn stratification_cell(gaussian: &PackedGaussian) -> usize {
    let [x, y] = gaussian.mean();
    let side = STRATIFICATION_GRID_SIDE;
    let last = (side - 1) as i32;
    let cell_x = ((x * side as f32) as i32).clamp(0, last) as u32;
    let cell_y = ((y * side as f32) as i32).clamp(0, last) as u32;
    (cell_y * side + cell_x) as usize
}

/// Descending contribution, NaN last.
///
/// A degenerate fit can produce a NaN contribution. `partial_cmp` returns
/// `None` for it, and treating that as `Equal` would leave the gaussian
/// wherever it happened to sit -- including inside the shortest prefix, where
/// a distant billboard would draw nothing but that garbage.
fn descending_contribution(a: &PackedGaussian, b: &PackedGaussian) -> std::cmp::Ordering {
    let (left, right) = (a.contribution(), b.contribution());
    match (left.is_nan(), right.is_nan()) {
        (true, true) => std::cmp::Ordering::Equal,
        (true, false) => std::cmp::Ordering::Greater,
        (false, true) => std::cmp::Ordering::Less,
        (false, false) => right.total_cmp(&left),
    }
}

/// CRC-32 (IEEE 802.3 polynomial, reflected), computed bytewise.
///
/// Written out rather than pulled from a crate: this is the only checksum in
/// the workspace and it runs once per file on a job already dominated by
/// gradient descent, so a dependency would buy nothing.
fn crc32(bytes: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in bytes {
        crc ^= byte as u32;
        for _ in 0..8 {
            let mask = (crc & 1).wrapping_neg();
            crc = (crc >> 1) ^ (0xEDB8_8320 & mask);
        }
    }
    !crc
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_gaussians() -> Vec<PackedGaussian> {
        vec![
            PackedGaussian::new([12.0, 34.0], [1.5, -0.25], 0.75, [0.1, 0.5, 0.9], 0.8),
            PackedGaussian::new([200.5, 7.25], [0.0, 2.0], -1.25, [1.0, 0.0, 0.25], 0.3),
        ]
    }

    fn sample_header(gaussians: &[PackedGaussian]) -> SplatHeader {
        let records = bytemuck::cast_slice::<PackedGaussian, u8>(gaussians);
        SplatHeader {
            gaussian_count: gaussians.len() as u32,
            source_width: 640,
            source_height: 480,
            quality_fraction: 0.02,
            fit_mse: 1.0e-4,
            records_crc32: crc32(records),
        }
    }

    #[test]
    fn round_trip_preserves_every_field() {
        let gaussians = sample_gaussians();
        let header = sample_header(&gaussians);

        let (read_header, read_gaussians) =
            decode(&encode(&header, &gaussians)).expect("round trip should decode");

        assert_eq!(read_header, header);
        // Bit-exact: the values went in as f16 and must not be requantized.
        assert_eq!(read_gaussians, gaussians);
    }

    #[test]
    fn header_reports_exact_file_size() {
        let gaussians = sample_gaussians();
        let header = sample_header(&gaussians);
        assert_eq!(encode(&header, &gaussians).len(), header.file_bytes());
    }

    #[test]
    fn truncated_file_is_rejected_rather_than_read_short() {
        // The failure this guards: a batch encode interrupted midway leaves a
        // partial file that would otherwise parse as a valid shorter list.
        let gaussians = sample_gaussians();
        let bytes = encode(&sample_header(&gaussians), &gaussians);

        let cut = bytes.len() - BYTES_PER_GAUSSIAN;
        match decode(&bytes[..cut]) {
            Err(SplatError::Truncated { expected, found }) => {
                assert_eq!(expected, bytes.len());
                assert_eq!(found, cut);
            }
            other => panic!("expected Truncated, got {other:?}"),
        }
    }

    #[test]
    fn header_only_file_is_rejected() {
        assert!(matches!(
            decode(&[0u8; 8]),
            Err(SplatError::Truncated { .. })
        ));
    }

    #[test]
    fn corrupted_records_fail_the_checksum() {
        let gaussians = sample_gaussians();
        let mut bytes = encode(&sample_header(&gaussians), &gaussians);
        // Flip one bit in the record array, leaving the length intact.
        bytes[HEADER_BYTES] ^= 0b1000_0000;

        assert!(matches!(
            decode(&bytes),
            Err(SplatError::ChecksumMismatch { .. })
        ));
    }

    #[test]
    fn foreign_file_is_rejected_by_magic() {
        let mut bytes = encode(&sample_header(&[]), &[]);
        bytes[0..4].copy_from_slice(b"PNG\x1a");
        assert!(matches!(decode(&bytes), Err(SplatError::BadMagic { .. })));
    }

    #[test]
    fn future_version_is_rejected() {
        let mut bytes = encode(&sample_header(&[]), &[]);
        bytes[4..6].copy_from_slice(&(VERSION + 1).to_le_bytes());
        assert!(matches!(
            decode(&bytes),
            Err(SplatError::UnsupportedVersion { .. })
        ));
    }

    #[test]
    fn empty_gaussian_list_round_trips() {
        let header = sample_header(&[]);
        let (read_header, read_gaussians) =
            decode(&encode(&header, &[])).expect("empty list should decode");
        assert_eq!(read_header.gaussian_count, 0);
        assert!(read_gaussians.is_empty());
    }

    #[test]
    fn within_one_region_the_largest_contributor_comes_first() {
        // Both centres fall in the same stratification cell, so the spatial
        // pass cannot reorder them and contribution alone decides.
        let faint_and_small =
            PackedGaussian::new([0.51, 0.51], [0.0, 0.0], 0.0, [1.0, 1.0, 1.0], 0.05);
        let broad_and_opaque =
            PackedGaussian::new([0.52, 0.52], [3.0, 3.0], 0.0, [1.0, 1.0, 1.0], 0.9);

        let mut gaussians = vec![faint_and_small, broad_and_opaque];
        sort_by_contribution(&mut gaussians);

        assert_eq!(gaussians[0], broad_and_opaque);
        assert_eq!(gaussians[1], faint_and_small);
    }

    /// Builds a grid of `per_cell` gaussians in every stratification cell,
    /// with opacity rising towards one corner -- the adversarial case for
    /// ordering by contribution alone.
    fn clustered_grid(per_cell: u32) -> Vec<PackedGaussian> {
        let side = STRATIFICATION_GRID_SIDE;
        let mut gaussians = Vec::new();
        for cell_y in 0..side {
            for cell_x in 0..side {
                for k in 0..per_cell {
                    let jitter = (k as f32 + 0.5) / per_cell as f32;
                    let x = (cell_x as f32 + jitter) / side as f32;
                    let y = (cell_y as f32 + jitter) / side as f32;
                    gaussians.push(PackedGaussian::new(
                        [x, y],
                        [0.0, 0.0],
                        0.0,
                        [1.0, 1.0, 1.0],
                        0.05 + 0.9 * x * y,
                    ));
                }
            }
        }
        gaussians
    }

    /// Fraction of stratification cells reached by a prefix.
    fn cell_coverage(gaussians: &[PackedGaussian]) -> f32 {
        let cells = (STRATIFICATION_GRID_SIDE * STRATIFICATION_GRID_SIDE) as usize;
        let mut seen = vec![false; cells];
        for gaussian in gaussians {
            seen[stratification_cell(gaussian)] = true;
        }
        seen.iter().filter(|hit| **hit).count() as f32 / cells as f32
    }

    #[test]
    fn a_prefix_covers_the_whole_image_rather_than_one_region() {
        // The defect this ordering exists to fix. Measured on a real sidecar,
        // a contribution-ordered 5% prefix covered 65.9% of pixels: a third of
        // the frame had no gaussian over it, which reads as torn geometry.
        let mut gaussians = clustered_grid(8);
        let prefix = gaussians.len() / 4;

        let mut contribution_only = gaussians.clone();
        contribution_only.sort_by(descending_contribution);
        let before = cell_coverage(&contribution_only[..prefix]);

        sort_by_contribution(&mut gaussians);
        let after = cell_coverage(&gaussians[..prefix]);

        assert!(
            before < 0.6,
            "expected contribution-only ordering to leave holes, covered {:.1}%",
            before * 100.0
        );
        assert!(
            after > 0.99,
            "a quarter prefix must cover the whole frame, covered {:.1}% (was {:.1}%)",
            after * 100.0,
            before * 100.0
        );
    }

    #[test]
    fn even_a_very_short_prefix_spreads_across_the_frame() {
        // Below one gaussian per cell full coverage is impossible; what matters
        // is that the prefix spreads instead of clustering in one corner.
        let mut gaussians = clustered_grid(8);
        let prefix = gaussians.len() / 20;

        let mut contribution_only = gaussians.clone();
        contribution_only.sort_by(descending_contribution);
        let before = cell_coverage(&contribution_only[..prefix]);

        sort_by_contribution(&mut gaussians);
        let after = cell_coverage(&gaussians[..prefix]);

        let cells = (STRATIFICATION_GRID_SIDE * STRATIFICATION_GRID_SIDE) as f32;
        let best_possible = (prefix as f32 / cells).min(1.0);
        assert!(
            after >= best_possible * 0.95,
            "expected near-maximal spread, covered {:.1}% of a possible {:.1}%",
            after * 100.0,
            best_possible * 100.0
        );
        assert!(
            after > before * 1.5,
            "stratified must beat contribution-only: {:.1}% vs {:.1}%",
            after * 100.0,
            before * 100.0
        );
    }

    #[test]
    fn reordering_keeps_every_gaussian_exactly_once() {
        // A reorder that dropped or duplicated records would change what the
        // file contains, not just its order.
        let mut gaussians = clustered_grid(3);
        let original = gaussians.clone();

        sort_by_contribution(&mut gaussians);

        assert_eq!(gaussians.len(), original.len());
        let mut sorted_before: Vec<[u8; BYTES_PER_GAUSSIAN]> = original
            .iter()
            .map(|g| bytemuck::bytes_of(g).try_into().expect("record"))
            .collect();
        let mut sorted_after: Vec<[u8; BYTES_PER_GAUSSIAN]> = gaussians
            .iter()
            .map(|g| bytemuck::bytes_of(g).try_into().expect("record"))
            .collect();
        sorted_before.sort_unstable();
        sorted_after.sort_unstable();
        assert_eq!(
            sorted_before, sorted_after,
            "the multiset must be unchanged"
        );
    }

    #[test]
    fn a_single_gaussian_is_left_alone() {
        let one = PackedGaussian::new([0.5, 0.5], [0.0, 0.0], 0.0, [1.0; 3], 0.5);
        let mut gaussians = vec![one];
        sort_by_contribution(&mut gaussians);
        assert_eq!(gaussians, vec![one]);
    }

    #[test]
    fn sorting_tolerates_a_degenerate_fit() {
        // A NaN scale must not panic the sort; it is dropped to the end.
        let healthy = PackedGaussian::new([0.5, 0.5], [1.0, 1.0], 0.0, [1.0; 3], 0.5);
        let degenerate = PackedGaussian::new([0.5, 0.5], [f32::NAN, 1.0], 0.0, [1.0; 3], f32::NAN);

        let mut gaussians = vec![degenerate, healthy];
        sort_by_contribution(&mut gaussians);
        assert_eq!(gaussians[0], healthy);
    }

    #[test]
    fn psnr_is_reported_from_the_stored_error() {
        let mut header = sample_header(&[]);
        // 1e-4 MSE is 40 dB by definition; the encoder's quality gate reads
        // this field, so the conversion must be right.
        header.fit_mse = 1.0e-4;
        let psnr = header.psnr_db().expect("finite error has a psnr");
        assert!((psnr - 40.0).abs() < 1.0e-3, "psnr was {psnr}");

        header.fit_mse = 0.0;
        assert_eq!(header.psnr_db(), None);
    }

    #[test]
    fn crc_matches_a_known_vector() {
        // Pins the polynomial and reflection against the standard check value
        // for CRC-32/ISO-HDLC, so a rewrite cannot silently change the format.
        assert_eq!(crc32(b"123456789"), 0xCBF4_3926);
    }
}
