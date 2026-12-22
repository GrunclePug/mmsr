//! Getting `.splat` sidecars off disk and onto the GPU.
//!
//! This is the splat counterpart to `image_loading`'s decode path, and it is
//! deliberately much smaller: a sidecar needs no decode and no block
//! compression, just a read and a header check. That is the whole point of
//! precomputing them — the work that made the billboard path CPU-bound is
//! already done, so the remaining cost is the disk read, which is exactly
//! where the bottleneck was wanted.

use std::io::Read;
use std::path::PathBuf;
use std::sync::Arc;

use bevy::prelude::*;

use crate::background_work::{spawn_background, CancelToken, CompletedWork};
use spatial_splat::SplatHeader;

/// Where an image's sidecar lives.
///
/// The extension is **appended**, not replaced: `a.png` -> `a.png.splat`. A
/// replaced extension would make `a.png` and `a.jpg` collide on one sidecar,
/// and this catalog does contain such pairs.
pub fn sidecar_path(image_path: &str) -> PathBuf {
    PathBuf::from(format!("{image_path}.splat"))
}

/// A sidecar read and validated, ready to upload.
///
/// `Debug` skips the record bytes: printing megabytes of gaussians into a
/// failing assertion helps nobody.
pub struct LoadedSplat {
    pub image_id: usize,
    pub header: SplatHeader,
    /// The records exactly as they will sit in the GPU buffer. Kept as raw
    /// bytes rather than parsed structs: the GPU format is the disk format, so
    /// parsing and re-serialising would be pure cost.
    pub records: Vec<u8>,
    /// Source aspect, for placing the gaussians on a square quad.
    pub source_size: UVec2,
}

/// Why a sidecar could not be used.
#[derive(Debug)]
pub enum SplatLoadError {
    /// No sidecar next to the image. Expected until the encoder has been run
    /// over the catalog, so the caller falls back rather than reporting it as
    /// a failure.
    Missing,
    /// Sidecar requests more gaussians than the negotiated GPU buffer holds.
    Oversized {
        gaussians: u32,
        capacity: u32,
    },
    Io(std::io::Error),
    Format(spatial_splat::SplatError),
    Cancelled,
}

impl std::fmt::Debug for LoadedSplat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LoadedSplat")
            .field("image_id", &self.image_id)
            .field("gaussians", &self.header.gaussian_count)
            .field("source_size", &self.source_size)
            .field("record_bytes", &self.records.len())
            .finish()
    }
}

impl std::fmt::Display for SplatLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Missing => write!(f, "no .splat sidecar"),
            Self::Oversized {
                gaussians,
                capacity,
            } => write!(
                f,
                "sidecar requires {gaussians} gaussians, exceeding buffer capacity ({capacity})"
            ),
            Self::Io(error) => write!(f, "reading sidecar: {error}"),
            Self::Format(error) => write!(f, "invalid sidecar: {error}"),
            Self::Cancelled => write!(f, "cancelled"),
        }
    }
}

/// Result delivered back to the main thread.
pub type SplatLoadResult = (usize, Result<LoadedSplat, SplatLoadError>);

/// Reads and validates one sidecar, bounding allocation and disk reads by
/// `max_gaussians` after validating the fixed-size header. Runs on a worker
/// thread.
pub fn load_sidecar(
    image_id: usize,
    image_path: &str,
    max_gaussians: u32,
    cancel: &CancelToken,
) -> Result<LoadedSplat, SplatLoadError> {
    if cancel.is_cancelled() {
        return Err(SplatLoadError::Cancelled);
    }
    let path = sidecar_path(image_path);
    let mut file = match std::fs::File::open(&path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Err(SplatLoadError::Missing);
        }
        Err(error) => return Err(SplatLoadError::Io(error)),
    };

    let mut header_bytes = [0u8; spatial_splat::HEADER_BYTES];
    let mut read_header = 0usize;
    while read_header < header_bytes.len() {
        let n = file
            .read(&mut header_bytes[read_header..])
            .map_err(SplatLoadError::Io)?;
        if n == 0 {
            return Err(SplatLoadError::Format(
                spatial_splat::SplatError::Truncated {
                    expected: spatial_splat::HEADER_BYTES,
                    found: read_header,
                },
            ));
        }
        read_header += n;
    }
    let header = spatial_splat::decode_header(&header_bytes).map_err(SplatLoadError::Format)?;
    if header.gaussian_count > max_gaussians {
        return Err(SplatLoadError::Oversized {
            gaussians: header.gaussian_count,
            capacity: max_gaussians,
        });
    }
    let record_bytes = (header.gaussian_count as usize)
        .checked_mul(spatial_splat::BYTES_PER_GAUSSIAN)
        .ok_or(SplatLoadError::Oversized {
            gaussians: header.gaussian_count,
            capacity: max_gaussians,
        })?;
    let expected_file_bytes = (spatial_splat::HEADER_BYTES as u64)
        .checked_add(record_bytes as u64)
        .ok_or(SplatLoadError::Oversized {
            gaussians: header.gaussian_count,
            capacity: max_gaussians,
        })?;
    if let Ok(metadata) = file.metadata() {
        if metadata.len() < expected_file_bytes {
            return Err(SplatLoadError::Format(
                spatial_splat::SplatError::Truncated {
                    expected: expected_file_bytes as usize,
                    found: metadata.len() as usize,
                },
            ));
        }
    }
    if cancel.is_cancelled() {
        return Err(SplatLoadError::Cancelled);
    }

    let mut records = vec![0u8; record_bytes];
    let mut offset = 0usize;
    while offset < records.len() {
        if cancel.is_cancelled() {
            return Err(SplatLoadError::Cancelled);
        }
        let n = file
            .read(&mut records[offset..])
            .map_err(SplatLoadError::Io)?;
        if n == 0 {
            return Err(SplatLoadError::Format(
                spatial_splat::SplatError::Truncated {
                    expected: spatial_splat::HEADER_BYTES + record_bytes,
                    found: spatial_splat::HEADER_BYTES + offset,
                },
            ));
        }
        offset += n;
    }

    // Verify the CRC32 before uploading so a corrupted or truncated file never
    // splats garbage geometry.
    spatial_splat::verify_records(&header, &records).map_err(SplatLoadError::Format)?;

    Ok(LoadedSplat {
        image_id,
        header,
        records,
        source_size: UVec2::new(
            u32::from(header.source_width),
            u32::from(header.source_height),
        ),
    })
}

/// Dispatches a sidecar read onto the background pool.
pub fn spawn_sidecar_load(
    image_id: usize,
    image_path: Arc<str>,
    max_gaussians: u32,
    cancel: CancelToken,
    completed: CompletedWork<SplatLoadResult>,
) {
    spawn_background(move || {
        let result = load_sidecar(image_id, &image_path, max_gaussians, &cancel);
        completed.push((image_id, result));
    });
}

/// World-space extent of a billboard quad showing an image of `source_size`.
///
/// The quad is square, images are not. Fitting the longer side to the quad and
/// shrinking the other keeps the aspect ratio without ever exceeding the
/// billboard's footprint — the same convention the BC7 path's transparent
/// padding produces, so the two renderers place images identically.
pub fn billboard_extent(source_size: UVec2, world_size: f32) -> Vec2 {
    let width = source_size.x.max(1) as f32;
    let height = source_size.y.max(1) as f32;
    let longest = width.max(height);
    Vec2::new(world_size * width / longest, world_size * height / longest)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ffmpeg_pipe::test_support::TempDirGuard;
    use spatial_splat::PackedGaussian;

    #[test]
    fn the_sidecar_extension_is_appended_not_replaced() {
        // Replacing would collide a.png and a.jpg onto one sidecar, and this
        // catalog contains such pairs.
        assert_eq!(
            sidecar_path("E:/art/a.png"),
            PathBuf::from("E:/art/a.png.splat")
        );
        assert_ne!(sidecar_path("E:/art/a.png"), sidecar_path("E:/art/a.jpg"));
    }

    #[test]
    fn a_square_image_fills_the_quad() {
        let extent = billboard_extent(UVec2::new(512, 512), 4.0);
        assert_eq!(extent, Vec2::new(4.0, 4.0));
    }

    #[test]
    fn a_portrait_image_keeps_its_aspect_within_the_quad() {
        let extent = billboard_extent(UVec2::new(512, 1024), 4.0);

        assert_eq!(extent.y, 4.0, "the longer side fills the quad");
        assert_eq!(extent.x, 2.0, "the shorter side shrinks proportionally");
        // Never larger than the quad, or images would overlap their neighbours.
        assert!(extent.x <= 4.0 && extent.y <= 4.0);
    }

    #[test]
    fn a_landscape_image_keeps_its_aspect_within_the_quad() {
        let extent = billboard_extent(UVec2::new(1024, 256), 4.0);
        assert_eq!(extent, Vec2::new(4.0, 1.0));
    }

    #[test]
    fn a_degenerate_size_does_not_produce_a_nan_extent() {
        // A zero dimension would divide by zero and place every gaussian at
        // NaN, which propagates into the atomic and corrupts the frame.
        let extent = billboard_extent(UVec2::new(0, 0), 4.0);
        assert!(
            extent.x.is_finite() && extent.y.is_finite(),
            "got {extent:?}"
        );
    }

    #[test]
    fn a_missing_sidecar_is_reported_as_missing_not_as_an_error() {
        // Every image lacks a sidecar until the encoder has run, so this is
        // the common path and must be distinguishable from a real failure.
        let result = load_sidecar(1, "E:/definitely/not/here.png", 10_000, &CancelToken::new());
        assert!(matches!(result, Err(SplatLoadError::Missing)), "{result:?}");
    }

    #[test]
    fn a_truncated_sidecar_is_rejected_rather_than_uploaded() {
        // An interrupted encode leaves a partial file. Uploading those bytes
        // would splat garbage geometry across the scene.
        let dir = TempDirGuard::new("splat_loading");
        let image = dir.path().join("truncated.png");
        let sidecar = sidecar_path(image.to_str().expect("path"));

        let gaussians =
            vec![PackedGaussian::new([0.5, 0.5], [-2.0, -2.0], 0.0, [1.0, 0.0, 0.0], 1.0); 4];
        let header = SplatHeader {
            gaussian_count: gaussians.len() as u32,
            source_width: 64,
            source_height: 64,
            quality_fraction: 0.02,
            fit_mse: 0.001,
            records_crc32: 0,
        };
        let mut encoded = spatial_splat::encode(&header, &gaussians);
        encoded.truncate(encoded.len() - spatial_splat::BYTES_PER_GAUSSIAN);
        std::fs::write(&sidecar, &encoded).expect("write");

        let result = load_sidecar(
            1,
            image.to_str().expect("path"),
            10_000,
            &CancelToken::new(),
        );
        assert!(
            matches!(result, Err(SplatLoadError::Format(_))),
            "{result:?}"
        );
    }

    #[test]
    fn a_valid_sidecar_round_trips_to_the_bytes_the_gpu_will_see() {
        let dir = TempDirGuard::new("splat_loading");
        let image = dir.path().join("valid.png");
        let sidecar = sidecar_path(image.to_str().expect("path"));

        let gaussians: Vec<PackedGaussian> = (0..8)
            .map(|i| {
                let t = i as f32 / 8.0;
                PackedGaussian::new([t, 1.0 - t], [-3.0, -3.0], 0.25, [t, 0.5, 1.0 - t], 0.8)
            })
            .collect();
        let header = SplatHeader {
            gaussian_count: gaussians.len() as u32,
            source_width: 800,
            source_height: 600,
            quality_fraction: 0.02,
            fit_mse: 0.002,
            records_crc32: 0,
        };
        std::fs::write(&sidecar, spatial_splat::encode(&header, &gaussians)).expect("write");

        let loaded = load_sidecar(
            9,
            image.to_str().expect("path"),
            10_000,
            &CancelToken::new(),
        )
        .expect("valid sidecar");

        assert_eq!(loaded.image_id, 9);
        assert_eq!(loaded.header.gaussian_count, 8);
        assert_eq!(loaded.source_size, UVec2::new(800, 600));
        assert_eq!(
            loaded.records.len(),
            8 * spatial_splat::BYTES_PER_GAUSSIAN,
            "the record block must be exactly the gaussians, no header"
        );
        // The bytes must be the records themselves -- if the header leaked in,
        // every gaussian would be shifted and the image would be noise.
        let first: &PackedGaussian =
            bytemuck::from_bytes(&loaded.records[..spatial_splat::BYTES_PER_GAUSSIAN]);
        assert_eq!(*first, gaussians[0]);
    }

    #[test]
    fn an_oversized_header_is_rejected_before_reading_records() {
        let dir = TempDirGuard::new("splat_loading");
        let image = dir.path().join("oversized.png");
        let sidecar = sidecar_path(image.to_str().expect("path"));

        // Craft a valid 32-byte header claiming 500,000,000 gaussians (~9 GiB)
        // with zero payload bytes on disk: must fail as Oversized immediately
        // without trying to allocate 9 GiB.
        let mut raw = vec![0u8; spatial_splat::HEADER_BYTES];
        raw[0..4].copy_from_slice(&spatial_splat::MAGIC);
        raw[4..6].copy_from_slice(&spatial_splat::VERSION.to_le_bytes());
        raw[6..8].copy_from_slice(&(spatial_splat::BYTES_PER_GAUSSIAN as u16).to_le_bytes());
        raw[8..12].copy_from_slice(&500_000_000u32.to_le_bytes());
        raw[12..14].copy_from_slice(&64u16.to_le_bytes());
        raw[14..16].copy_from_slice(&64u16.to_le_bytes());
        std::fs::write(&sidecar, &raw).expect("write");

        let result = load_sidecar(1, image.to_str().expect("path"), 1_000, &CancelToken::new());
        assert!(
            matches!(
                result,
                Err(SplatLoadError::Oversized {
                    gaussians: 500_000_000,
                    capacity: 1_000
                })
            ),
            "{result:?}"
        );
    }

    #[test]
    fn a_cancelled_load_does_not_touch_the_disk() {
        let cancel = CancelToken::new();
        cancel.cancel();
        let result = load_sidecar(1, "E:/whatever.png", 10_000, &cancel);
        assert!(
            matches!(result, Err(SplatLoadError::Cancelled)),
            "{result:?}"
        );
    }
}
