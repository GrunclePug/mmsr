use super::*;
use crate::core_builtin::DECODE;
#[cfg(test)]
use crate::core_builtin::{DecodeGate, DECODE_MEMORY as MEMORY};
use image::{
    codecs::png::{CompressionType as PngCompression, FilterType as PngFilter, PngEncoder},
    ExtendedColorType, ImageDecoder, ImageEncoder, ImageFormat, ImageReader,
};
use std::io::Cursor;
const MAX_PIXELS: u64 = 50_000_000;
/// Videos are probed with ffprobe and posterized through the shared bounded
/// `core_builtin::video_poster_sized` gate (admitting up to DCI 16K
/// 16384x9216 = 151 MP exclusively while keeping concurrent peak RSS bounded).
const MAX_VIDEO_PIXELS: u64 = 16_384 * 9_216;

// Segment lengths include their own two bytes. Only entropy-coded scans
// permit literal data, stuffed FF bytes and restart markers.
fn jpeg_memory(bytes: &[u8], width: u64, height: u64) -> Result<u64> {
    ensure!(bytes.starts_with(&[0xff, 0xd8]), "Missing JPEG SOI");
    let mut rest = &bytes[2..];
    let mut frame = None;
    let mut scan = false;
    let mut scanned = false;
    loop {
        if scan {
            let next = rest
                .iter()
                .position(|&b| b == 0xff)
                .context("Missing JPEG EOI")?;
            rest = &rest[next..];
        }
        ensure!(rest.first() == Some(&0xff), "Expected JPEG marker");
        while rest.first() == Some(&0xff) {
            rest = &rest[1..];
        }
        let (&marker, tail) = rest.split_first().context("Missing JPEG marker")?;
        rest = tail;
        match marker {
            0 | 0xd0..=0xd7 if scan => continue,
            0xd9 if scanned => return frame.context("Missing JPEG frame"),
            0 | 0xd0..=0xd9 => anyhow::bail!("Unexpected JPEG marker"),
            1 => continue,
            _ => {}
        }
        ensure!(rest.len() >= 2, "Truncated JPEG segment");
        let len = u16::from_be_bytes([rest[0], rest[1]]) as usize;
        let segment = rest.get(2..len).context("Invalid JPEG segment length")?;
        rest = &rest[len..];
        scan = marker == 0xda;
        scanned |= scan;
        match marker {
            0xc0..=0xc2 => {
                ensure!(
                    frame.is_none() && !scanned && segment.len() >= 6,
                    "Invalid JPEG frame"
                );
                let components = u64::from(segment[5]);
                ensure!(
                    matches!(components, 1 | 3 | 4) && segment.len() == 6 + components as usize * 3,
                    "Invalid JPEG components"
                );
                // zune-jpeg writes sequential scans into the output. Progressive
                // scans also retain i16 DCT blocks per component. Charge full
                // resolution (4:4:4) including MCU edge padding.
                let output = width * height * components.min(3);
                let coefficients = if marker == 0xc2 {
                    width.next_multiple_of(32) * height.next_multiple_of(32) * components * 2
                } else {
                    0
                };
                // ImageReader copies the input. Allow another copy for metadata.
                frame = Some(output + coefficients + 2 * bytes.len() as u64);
            }
            0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf => {
                anyhow::bail!("Unsupported JPEG frame")
            }
            _ => {}
        }
    }
}

// Return the offset of the optional alpha hint to set on a private decoder
// input, and the working set excluding fixed decoder/thumbnail scratch.
fn webp_memory(bytes: &[u8], w: u64, h: u64) -> Result<(Option<usize>, u64)> {
    ensure!(
        bytes.len() >= 12
            && u32::from_le_bytes(bytes[4..8].try_into()?) as usize == bytes.len() - 8,
        "Invalid WebP length"
    );
    let mut rest = &bytes[12..];
    let mut extended = None;
    let mut still = None;
    let mut vp8l_offset = None;
    let mut alpha = false;
    while !rest.is_empty() {
        let chunk_offset = bytes.len() - rest.len();
        ensure!(rest.len() >= 8, "Truncated WebP chunk");
        let len = u32::from_le_bytes(rest[4..8].try_into()?) as usize;
        let body = &rest[8..];
        ensure!(
            len <= body.len() && len + len % 2 <= body.len(),
            "Invalid WebP chunk length"
        );
        let data = &body[..len];
        match &rest[..4] {
            b"ANIM" | b"ANMF" => anyhow::bail!("Animated WebP"),
            b"VP8X" => {
                ensure!(data.first().is_some_and(|b| b & 2 == 0), "Animated WebP");
                ensure!(
                    len == 10 && rest.len() == bytes.len() - 12,
                    "Invalid VP8X header"
                );
                extended = Some(20);
                alpha = data[0] & 16 != 0;
            }
            b"VP8L" | b"VP8 " => {
                ensure!(still.is_none(), "Multiple WebP images");
                ensure!(
                    extended.is_some() || chunk_offset == 12,
                    "Unexpected chunk before WebP image"
                );
                let lossless = &rest[..4] == b"VP8L";
                let dims = if lossless {
                    ensure!(len >= 5 && data[0] == 0x2f, "Invalid VP8L header");
                    vp8l_offset = Some(chunk_offset + 8 + 4);
                    let bits = u32::from_le_bytes(data[1..5].try_into()?);
                    (
                        u64::from(bits & 0x3fff) + 1,
                        u64::from((bits >> 14) & 0x3fff) + 1,
                    )
                } else {
                    ensure!(len >= 10, "Invalid VP8 header");
                    let dim = |i| u64::from(u16::from_le_bytes([data[i], data[i + 1]]) & 0x3fff);
                    (dim(6), dim(8))
                };
                ensure!(dims == (w, h), "Inconsistent WebP dimensions");
                still = Some(lossless);
            }
            _ => {}
        }
        rest = &body[len + len % 2..];
    }
    let pixels = w * h;
    let input = bytes.len() as u64;
    if still.context("Missing WebP image")? {
        // image-webp otherwise decodes opaque VP8L into RGBA and copies to
        // RGB (7 B/px). Request direct RGBA output (4 B/px), plus up to
        // three quarter-resolution-per-axis transform maps and input copy.
        let hint = extended
            .or(vp8l_offset)
            .context("Missing VP8L alpha offset")?;
        Ok((
            (bytes[hint] & 16 == 0).then_some(hint),
            4 * pixels + 12 * w.div_ceil(4) * h.div_ceil(4) + input,
        ))
    } else {
        // VP8 retains padded YUV420 planes and compressed partitions.
        // Compressed ALPH needs a separate RGBA scratch and green plane.
        let planes = w.next_multiple_of(16) * h.next_multiple_of(16) * 3 / 2;
        Ok((None, planes + input + pixels * if alpha { 9 } else { 3 }))
    }
}

// Hash the already decoded image. The 9 × 8 luminance grid yields 64 horizontal comparisons.
fn dhash(image: &image::DynamicImage) -> u64 {
    let pixels = image.thumbnail_exact(9, 8).to_luma8();
    pixels
        .as_raw()
        .as_chunks::<9>()
        .0
        .iter()
        .flat_map(|row| row.windows(2))
        .fold(0, |bits, p| (bits << 1) | u64::from(p[0] > p[1]))
}
type Verified = (u32, u32, &'static str, Vec<u8>, u64);
fn bounded_video_poster(
    path: &Path,
    work_dir: &Path,
    cancel: &impl Fn() -> bool,
) -> Result<Vec<u8>> {
    // Shared FFmpeg + PAM + resampler admission is enforced inside
    // `core_builtin::video_poster_sized` for both catalog probes and staging.
    let poster =
        crate::core_builtin::video_poster_sized(path, work_dir, MAX_THUMBNAIL_SIDE, cancel)
            .context("Video poster failed")?;
    let spatial_plugin_protocol::RepresentationAccess::FilePath { path } = poster.access else {
        anyhow::bail!("Missing poster file")
    };
    let thumb = fs::read(path)?;
    let stamped = stamp_png_v3(thumb);
    if is_current_thumbnail_master(&stamped) && stamped.len() as u64 <= MAX_PREVIEW_BYTES {
        return Ok(stamped);
    }
    shrink(stamped, MAX_THUMBNAIL_SIDE)
}

fn check_video_pixels(width: u32, height: u32) -> Result<()> {
    let pixels = u64::from(width)
        .checked_mul(u64::from(height))
        .context("Video pixel overflow")?;
    ensure!(
        (1..=MAX_VIDEO_PIXELS).contains(&pixels),
        "Video exceeds 16K resolution limit"
    );
    Ok(())
}
fn verify(bytes: &[u8], cancel: impl Fn() -> bool) -> Result<Verified> {
    let Some(format) = spatial_api::discovery_video_format(bytes) else {
        return verify_image_inner(bytes, cancel, true, true);
    };
    use spatial_plugin_protocol::FacetValue;
    ensure!(
        bytes.len() as u64 <= MAX_ORIGINAL_BYTES,
        "Original exceeds size limit"
    );
    ensure!(!cancel(), "Cancelled");
    let dir = tempfile::tempdir()?;
    let path = dir.path().join(format!("clip.{format}"));
    fs::write(&path, bytes)?;
    // Reuse the host's cancellable, time-bounded probe and first-stream poster.
    let metadata = crate::core_builtin::av_metadata(&path, &cancel).context("Unreadable video")?;
    let dimension = |name: &str| -> Result<u32> {
        let Some(FacetValue::Int(value)) = metadata.get(name) else {
            anyhow::bail!("Missing {name}")
        };
        Ok(u32::try_from(*value)?)
    };
    let width = dimension("std.width")?;
    let height = dimension("std.height")?;
    check_video_pixels(width, height)?;
    ensure!(!cancel(), "Cancelled");
    let thumb = bounded_video_poster(&path, dir.path(), &cancel)?;
    let decoded = image::load_from_memory(&thumb)?;
    Ok((width, height, format, thumb, dhash(&decoded)))
}
pub(super) fn verify_image(
    bytes: &[u8],
    cancel: impl Fn() -> bool,
    preview: bool,
) -> Result<Verified> {
    verify_image_inner(bytes, cancel, preview, true)
}
fn verify_image_inner(
    bytes: &[u8],
    cancel: impl Fn() -> bool,
    preview: bool,
    compute_dhash: bool,
) -> Result<Verified> {
    ensure!(
        bytes.len() as u64 <= MAX_ORIGINAL_BYTES,
        "Original exceeds size limit"
    );
    let format = image::guess_format(bytes)?;
    if format == ImageFormat::WebP && bytes.get(12..16) == Some(b"VP8X") {
        ensure!(bytes.get(20).is_some_and(|b| b & 2 == 0), "Animated WebP");
    }
    let size = imagesize::blob_size(bytes)?;
    let (w, h) = (size.width as u64, size.height as u64);
    let pixels = w.checked_mul(h).context("Pixel overflow")?;
    ensure!((1..=MAX_PIXELS).contains(&pixels), "Image exceeds 50 MP");
    let mut hint = None;
    let (ext, working) = match format {
        ImageFormat::Jpeg => ("jpg", jpeg_memory(bytes, w, h)?),
        ImageFormat::Png if bytes.len() >= 33 && bytes.ends_with(b"\0\0\0\0IEND\xaeB\x60\x82") => {
            // A compressed payload or metadata may itself contain "acTL".
            let mut chunks = &bytes[8..];
            while !chunks.is_empty() {
                ensure!(chunks.len() >= 12, "Truncated PNG chunk");
                let len = u32::from_be_bytes(chunks[..4].try_into()?) as usize;
                ensure!(len <= chunks.len() - 12, "Invalid PNG chunk length");
                ensure!(&chunks[4..8] != b"acTL", "Animated PNG");
                chunks = &chunks[len + 12..];
            }
            ("png", pixels * if bytes[24] == 16 { 8 } else { 4 })
        }
        ImageFormat::WebP => {
            let (offset, memory) = webp_memory(bytes, w, h)?;
            hint = offset;
            ("webp", memory)
        }
        _ => anyhow::bail!("Expected a complete static JPEG, PNG or WebP"),
    };
    // Account for the bounded rolling strip buffer of the linear-light
    // anti-ringed Lanczos3 resampler whenever the image needs downscaling.
    let resize_scratch = if preview && w.max(h) > u64::from(MAX_THUMBNAIL_SIDE) {
        let (dw, dh) =
            spatial_api::resample::fit_dimensions_in_cap(w as u32, h as u32, MAX_THUMBNAIL_SIDE);
        spatial_api::resample::resample_scratch_bytes(w as u32, h as u32, dw, dh)
    } else {
        0
    };
    let decode_limit = working + (12 << 20);
    let weight = decode_limit.saturating_add(resize_scratch);
    let _reservation = DECODE.acquire(weight, &cancel)?;
    let mut input = std::borrow::Cow::Borrowed(bytes);
    if let Some(offset) = hint {
        input.to_mut()[offset] |= 16;
    }
    let bytes = input.as_ref();
    let mut reader = ImageReader::with_format(Cursor::new(bytes), format);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(size.width.try_into()?);
    limits.max_image_height = Some(size.height.try_into()?);
    limits.max_alloc = Some(decode_limit);
    reader.limits(limits);
    let decoded = reader.decode()?;
    let (w, h) = (decoded.width(), decoded.height());
    ensure!(
        w as usize == size.width && h as usize == size.height && !cancel(),
        "Image size mismatch or cancellation"
    );
    let hash = if compute_dhash { dhash(&decoded) } else { 0 };
    let thumb = if preview {
        if format == ImageFormat::Png
            && w.max(h) <= MAX_THUMBNAIL_SIDE
            && (bytes.len() + THUMB_PNG_V3_CHUNK.len()) as u64 <= MAX_PREVIEW_BYTES
        {
            stamp_png_v3(bytes.to_vec())
        } else {
            encode_thumbnail(decoded, MAX_THUMBNAIL_SIDE)?
        }
    } else {
        Vec::new()
    };
    Ok((w, h, ext, thumb, hash))
}

pub(super) fn sweep_transfers(data: &Path) -> Result<()> {
    let path = data.join(DISCOVERY_TRANSFER);
    if !path.try_exists()? {
        return Ok(());
    }
    approval::Directory::open(&path)?;
    for entry in path.read_dir()? {
        let entry = entry?;
        if entry.file_type()?.is_dir() && entry.file_name().to_string_lossy().starts_with("fetch-")
        {
            fs::remove_dir_all(entry.path())?;
        }
    }
    Ok(())
}

pub(super) struct Transfer {
    dir: approval::Directory,
    tmp: tempfile::TempDir,
}
impl Transfer {
    pub(super) fn new(data: &Path) -> Result<Self> {
        let path = data.join(DISCOVERY_TRANSFER);
        fs::create_dir_all(&path)?;
        approval::Directory::open(&path)?;
        let mut builder = tempfile::Builder::new();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            builder.permissions(fs::Permissions::from_mode(0o700));
        }
        let tmp = builder.prefix("fetch-").tempdir_in(path)?;
        Ok(Self {
            dir: approval::Directory::open(tmp.path())?,
            tmp,
        })
    }
    pub(super) fn id(&self) -> String {
        self.tmp
            .path()
            .file_name()
            .unwrap()
            .to_string_lossy()
            .into_owned()
    }
    pub(super) fn read(&self, artifact: &TemporaryArtifact) -> Result<Vec<u8>> {
        self.dir.check()?;
        read_original(self.dir.file(&artifact.relative_path, false)?)
    }
}
pub(super) fn read_original(file: File) -> Result<Vec<u8>> {
    let meta = file.metadata()?;
    ensure!(
        meta.is_file() && meta.len() <= MAX_ORIGINAL_BYTES,
        "Expected bounded regular file"
    );
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        ensure!(meta.nlink() == 1, "Multiple links to artifact");
    }
    let mut bytes = Vec::with_capacity(meta.len() as usize);
    file.take(MAX_ORIGINAL_BYTES + 1).read_to_end(&mut bytes)?;
    ensure!(
        bytes.len() as u64 <= MAX_ORIGINAL_BYTES,
        "Original too large"
    );
    Ok(bytes)
}
const MAX_PENDING: usize = 1024;
const MAX_STAGED_BYTES: u64 = 4 << 30;

#[derive(Serialize, Deserialize)]
pub(super) struct Rejection {
    #[serde(flatten)]
    pub request: RejectRequest,
    #[serde(default)]
    pub source_url: String,
}
/// Arrival numbers are reserved on disk in blocks, so one is never reused
/// after a restart even when its image is gone.
const SEQ_BLOCK: u64 = 1024;

#[derive(Default)]
pub(super) struct ReviewIndex {
    pub pending: BTreeMap<String, ReviewItem>,
    bytes: u64,
    rejected: BTreeSet<String>,
    seen: BTreeSet<[u8; 32]>,
    error: Option<String>,
    last_seq: u64,
    reserved_seq: u64,
    pub commits: commit::Records,
    /// Requests whose last journal write failed without saying how far it
    /// got.
    pub unsettled: BTreeSet<String>,
    pub hold: Option<commit::Hold>,
}
pub(super) fn canonical(raw: &str) -> String {
    match url::Url::parse(raw) {
        Ok(mut url) => {
            url.set_fragment(None);
            url.into()
        }
        Err(_) => raw.into(),
    }
}
fn url_key(url: &str) -> [u8; 32] {
    Sha256::digest(canonical(url)).into()
}

impl ReviewIndex {
    pub fn load(root: &Path) -> Self {
        let mut index = Self::default();
        if let Err(error) = index.restore(root) {
            eprintln!("Discovery index unavailable: {error}");
            index.error = Some(error.to_string());
        }
        index
    }
    pub fn available(&self) -> Result<()> {
        if let Some(error) = &self.error {
            anyhow::bail!("Discovery index unavailable: {error}")
        }
        Ok(())
    }
    /// Everything waiting for a decision.
    pub fn visible(&self) -> impl Iterator<Item = &ReviewItem> {
        self.pending
            .values()
            .filter(|item| self.is_visible(&item.digest))
    }
    /// Held discards are already decided, and so is everything in the
    /// rejection log, even while its files are still on disk.
    pub fn is_visible(&self, id: &str) -> bool {
        self.pending.contains_key(id)
            && !self.rejected.contains(id)
            && self
                .hold
                .as_ref()
                .is_none_or(|hold| !hold.digests.contains(id))
    }
    fn next_seq(&mut self, root: &Path) -> Result<u64> {
        let next = self.last_seq + 1;
        if next > self.reserved_seq {
            let reserved = next + SEQ_BLOCK;
            save(&root.join("staged_seq.json"), &reserved)?;
            self.reserved_seq = reserved;
        }
        self.last_seq = next;
        Ok(next)
    }
    /// Continues the numbering and numbers images staged before it existed,
    /// in the order they were written.
    fn restore_seq(&mut self, root: &Path) -> Result<()> {
        let path = root.join("staged_seq.json");
        if path.try_exists()? {
            self.last_seq = load(&path)?;
        }
        let staged = self.pending.values().map(|item| item.staged_seq).max();
        self.last_seq = self.last_seq.max(staged.unwrap_or(0));
        let mut unnumbered = vec![];
        for item in self.pending.values().filter(|item| item.staged_seq == 0) {
            let path = root.join("pending").join(format!("{}.json", item.digest));
            unnumbered.push((path.metadata()?.modified()?, item.digest.clone(), path));
        }
        unnumbered.sort();
        for (_, id, path) in unnumbered {
            let staged_seq = self.next_seq(root)?;
            let item = self.pending.get_mut(&id).expect("pending item");
            item.staged_seq = staged_seq;
            save(&path, item)?;
        }
        Ok(())
    }
    pub fn append_rejections(
        &mut self,
        root: &Path,
        records: impl IntoIterator<Item = Rejection>,
    ) -> Result<()> {
        use std::io::{Seek, SeekFrom};
        let mut lines = String::new();
        let mut digests = vec![];
        for record in records {
            if !self.rejected.contains(&record.request.digest) {
                lines.push_str(&serde_json::to_string(&record)?);
                lines.push('\n');
                digests.push(record.request.digest);
            }
        }
        if digests.is_empty() {
            return Ok(());
        }
        let mut file = File::options()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(root.join("rejected.jsonl"))?;
        let prev_len = file.metadata()?.len();
        file.seek(SeekFrom::End(0))?;
        if let Err(err) = file
            .write_all(lines.as_bytes())
            .and_then(|()| file.sync_all())
        {
            let _ = file.set_len(prev_len);
            let _ = file.sync_all();
            return Err(err.into());
        }
        self.rejected.extend(digests);
        Ok(())
    }
    /// Deletes staged files. The metadata goes last, so an interrupted
    /// removal is found again on the next start.
    pub fn remove(&mut self, root: &Path, items: &[ReviewItem]) -> Result<()> {
        let pending = root.join("pending");
        for item in items {
            let id = &item.digest;
            for path in [
                pending.join(format!("{id}.{}", item.format)),
                root.join("thumbnails").join(id),
                pending.join(format!("{id}.json")),
            ] {
                if path.try_exists()? {
                    fs::remove_file(path)?;
                }
            }
            if let Some(removed) = self.pending.remove(id) {
                self.bytes -= removed.bytes;
            }
        }
        if !items.is_empty() {
            sync_dir(&pending)?;
        }
        Ok(())
    }
    fn restore(&mut self, root: &Path) -> Result<()> {
        self.restore_items(root)?;
        self.restore_rejections(root)?;
        self.sweep_rejected(root);
        self.restore_seq(root)?;
        self.recover_commits(root)
    }
    /// Finishes rejections that a crash interrupted after they were logged.
    /// Files that cannot be deleted stay hidden until the next start.
    fn sweep_rejected(&mut self, root: &Path) {
        let items: Vec<_> = self
            .pending
            .values()
            .filter(|item| self.rejected.contains(&item.digest))
            .cloned()
            .collect();
        if let Err(error) = self.remove(root, &items) {
            eprintln!("Discovery rejection cleanup failed: {error}");
        }
    }
    fn restore_items(&mut self, root: &Path) -> Result<()> {
        #[derive(Deserialize)]
        struct Provenance {
            item: ReviewItem,
        }
        for kind in ["pending", "provenance"] {
            let dir = root.join(kind);
            if !dir.try_exists()? {
                continue;
            }
            for entry in dir.read_dir()? {
                let path = entry?.path();
                if kind == "pending"
                    && path
                        .file_name()
                        .and_then(|s| s.to_str())
                        .is_some_and(|s| s.starts_with("scoring-"))
                {
                    let _ = fs::remove_file(&path);
                    continue;
                }
                if path.extension().is_none_or(|s| s != "json") {
                    continue;
                }
                let Some(id) = path
                    .file_stem()
                    .and_then(|s| s.to_str())
                    .filter(|s| valid_digest(s))
                else {
                    continue;
                };
                if kind == "pending" {
                    let item: ReviewItem = load(&path)?;
                    ensure!(
                        item.digest == id
                            && matches!(
                                item.format.as_str(),
                                "jpg"
                                    | "png"
                                    | "webp"
                                    | "mp4"
                                    | "webm"
                                    | "mkv"
                                    | "mov"
                                    | "m4v"
                                    | "avi"
                            )
                            && item.bytes <= MAX_ORIGINAL_BYTES,
                        "Invalid review metadata"
                    );
                    self.insert(item);
                } else {
                    self.seen
                        .insert(url_key(&load::<Provenance>(&path)?.item.source_url));
                }
            }
        }
        Ok(())
    }
    fn restore_rejections(&mut self, root: &Path) -> Result<()> {
        use std::io::{BufRead, BufReader};
        let path = root.join("rejected.jsonl");
        if !path.try_exists()? {
            return Ok(());
        }
        let mut reader = BufReader::new(File::open(&path)?);
        let mut offset = 0;
        let mut line = Vec::new();
        while reader.read_until(b'\n', &mut line)? != 0 {
            match serde_json::from_slice::<Rejection>(&line) {
                Ok(record) => {
                    self.rejected.insert(record.request.digest);
                    if !record.source_url.is_empty() {
                        self.seen.insert(url_key(&record.source_url));
                    }
                    if !line.ends_with(b"\n") {
                        File::options().append(true).open(&path)?.write_all(b"\n")?;
                    }
                }
                Err(error) if reader.fill_buf()?.is_empty() => {
                    eprintln!("Ignoring torn last discovery rejection: {error}");
                    File::options().write(true).open(&path)?.set_len(offset)?;
                }
                Err(error) => return Err(error.into()),
            }
            offset += line.len() as u64;
            line.clear();
        }
        Ok(())
    }
    fn insert(&mut self, item: ReviewItem) {
        self.bytes += item.bytes;
        self.seen.insert(url_key(&item.source_url));
        self.pending.insert(item.digest.clone(), item);
    }
    pub fn capacity_for(&self, extra_count: usize, extra_bytes: u64) -> Result<bool> {
        self.available()?;
        Ok(
            self.pending.len().saturating_add(extra_count) <= MAX_PENDING
                && self.bytes.saturating_add(extra_bytes) <= MAX_STAGED_BYTES,
        )
    }
    fn page(
        &self,
        cursor: &str,
        limit: usize,
        target: Option<&TargetRunRef>,
        order: ReviewOrder,
    ) -> ReviewPage {
        match target {
            Some(target) if order == ReviewOrder::BestMatch => {
                self.ranked_page(cursor, limit, target)
            }
            _ => self.newest_page(cursor, limit),
        }
    }
    fn newest_page(&self, cursor: &str, limit: usize) -> ReviewPage {
        const PREFIX: &str = "newest:";
        let mut rows: Vec<_> = self.visible().collect();
        let key = |item: &ReviewItem| (std::cmp::Reverse(item.staged_seq), item.digest.clone());
        rows.sort_by_cached_key(|item| key(item));
        // The cursor names a position, not an image, so it survives the
        // removal of that image. A cursor from another order starts over.
        let start = cursor
            .strip_prefix(PREFIX)
            .and_then(|cursor| cursor.split_once(':'))
            .and_then(|(seq, digest)| Some((seq.parse().ok()?, digest.to_owned())))
            .map_or(0, |(seq, digest)| {
                let last = (std::cmp::Reverse(seq), digest);
                rows.partition_point(|item| key(item) <= last)
            });
        paged(&rows, start, limit, |last| {
            format!("{PREFIX}{}:{}", last.staged_seq, last.digest)
        })
    }
    fn ranked_page(&self, cursor: &str, limit: usize, target: &TargetRunRef) -> ReviewPage {
        let mut rows: Vec<_> = self.visible().collect();
        let rank = |i: &ReviewItem| {
            i.score
                .as_ref()
                .filter(|s| &s.target == target)
                .map(|s| s.match_score)
        };
        let compare = |a: Option<f64>, b: Option<f64>| match (a, b) {
            (Some(x), Some(y)) => y.total_cmp(&x),
            (Some(_), None) => std::cmp::Ordering::Less,
            (None, Some(_)) => std::cmp::Ordering::Greater,
            _ => std::cmp::Ordering::Equal,
        };
        rows.sort_by(|a, b| compare(rank(a), rank(b)).then_with(|| a.digest.cmp(&b.digest)));
        // Carry both ordering keys so removing a reviewed item between pages
        // does not restart pagination. Reset it when the active target
        // changes, including in the digest-only tail of a ranked queue.
        let prefix = format!("{}:{}:", hex::encode(&target.target_id), target.revision);
        let cursor = cursor.strip_prefix(&prefix).unwrap_or_default();
        let start = if cursor.is_empty() {
            0
        } else {
            let (score, digest) = cursor
                .split_once(':')
                .map_or((None, cursor), |(score, id)| (score.parse().ok(), id));
            rows.partition_point(|row| {
                compare(rank(row), score)
                    .then_with(|| row.digest.as_str().cmp(digest))
                    .is_le()
            })
        };
        paged(&rows, start, limit, |last| {
            rank(last).map_or_else(
                || format!("{prefix}{}", last.digest),
                |score| format!("{prefix}{score}:{}", last.digest),
            )
        })
    }
}
fn paged(
    rows: &[&ReviewItem],
    start: usize,
    limit: usize,
    cursor: impl Fn(&ReviewItem) -> String,
) -> ReviewPage {
    let end = (start + limit.clamp(1, 100)).min(rows.len());
    ReviewPage {
        items: rows[start..end].iter().copied().cloned().collect(),
        next_cursor: (end < rows.len()).then(|| cursor(rows[end - 1])),
        total: rows.len() as u32,
    }
}
pub(super) const QUEUE_FULL: &str = "Review queue full. Approve or reject images to continue.";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum PublishOutcome {
    Staged,
    Duplicate,
    QueueFull,
}

pub(super) struct Prepared {
    pub item: ReviewItem,
    pub file: tempfile::NamedTempFile,
    thumb: Vec<u8>,
}
impl Discovery {
    pub(super) fn seen(&self, url: &str) -> bool {
        self.review_index
            .lock()
            .unwrap()
            .seen
            .contains(&url_key(url))
    }
    #[cfg(test)]
    pub(super) fn stage(
        &self,
        bytes: &[u8],
        url: &str,
        plugin: &str,
        cancel: impl Fn() -> bool,
    ) -> Result<bool> {
        let catalog = CatalogHashes::default();
        let Some(candidate) = self.prepare(bytes, url, plugin, &catalog, &cancel)? else {
            return Ok(false);
        };
        match self.publish(candidate, &catalog, &cancel)? {
            PublishOutcome::Staged => Ok(true),
            PublishOutcome::Duplicate => Ok(false),
            PublishOutcome::QueueFull => anyhow::bail!("{QUEUE_FULL}"),
        }
    }
    pub(super) fn prepare(
        &self,
        bytes: &[u8],
        url: &str,
        plugin: &str,
        catalog: &CatalogHashes,
        cancel: impl Fn() -> bool,
    ) -> Result<Option<Prepared>> {
        let id = digest(bytes);
        if catalog.digests.contains(&id) || self.known(&id)? {
            return Ok(None);
        }
        let (width, height, format, thumb, hash) = verify(bytes, &cancel)?;
        ensure!(!cancel(), "Cancelled");
        let item = ReviewItem {
            digest: id,
            source_url: canonical(url),
            plugin_id: plugin.into(),
            width,
            height,
            format: format.into(),
            bytes: bytes.len() as u64,
            staged_seq: 0,
            score: None,
            dhash: Some(hash),
            perceptual_duplicate: false,
            media_type: if matches!(format, "mp4" | "webm" | "mkv" | "mov" | "m4v" | "avi") {
                "video".into()
            } else {
                "image".into()
            },
        };
        let dir = self.root.join("pending");
        fs::create_dir_all(&dir)?;
        let mut file = tempfile::Builder::new()
            .prefix("scoring-")
            .suffix(&format!(".{format}"))
            .tempfile_in(dir)?;
        file.write_all(bytes)?;
        file.as_file().sync_all()?;
        Ok(Some(Prepared { file, item, thumb }))
    }
    fn known(&self, id: &str) -> Result<bool> {
        Ok(self.pending(id, "json").try_exists()?
            || self.provenance(id).try_exists()?
            || self.review_index.lock().unwrap().rejected.contains(id))
    }
    pub(super) fn publish(
        &self,
        candidate: Prepared,
        catalog: &CatalogHashes,
        cancel: impl Fn() -> bool,
    ) -> Result<PublishOutcome> {
        let Prepared {
            file,
            mut item,
            thumb,
        } = candidate;
        let id = item.digest.clone();
        let lock = self.candidate_lock(&id);
        let _guard = lock.lock().unwrap();
        if self.known(&id)? {
            return Ok(PublishOutcome::Duplicate);
        }
        let mut index = self.review_index.lock().unwrap();
        if !index.capacity_for(1, item.bytes)? {
            return Ok(PublishOutcome::QueueFull);
        }
        ensure!(!cancel(), "Cancelled");
        item.perceptual_duplicate = item.dhash.is_some_and(|hash| {
            catalog
                .hashes
                .iter()
                .copied()
                .chain(index.pending.values().filter_map(|i| i.dhash))
                .any(|other| (other ^ hash).count_ones() <= 4)
        });
        item.staged_seq = index.next_seq(&self.root)?;
        let original = self.pending(&id, &item.format);
        let thumbnail = self.root.join("thumbnails").join(&id);
        let metadata = self.pending(&id, "json");
        file.persist(&original)?;
        let result = atomic(&thumbnail, &thumb).and_then(|_| save(&metadata, &item));
        if result.is_ok() || metadata.try_exists()? {
            self.checked_legacy_thumbs
                .lock()
                .unwrap()
                .insert(id.clone());
            index.insert(item);
            self.count(&index);
        } else {
            let _ = fs::remove_file(original);
            let _ = fs::remove_file(thumbnail);
        }
        result.map(|()| PublishOutcome::Staged)
    }
    pub(super) fn pending(&self, id: &str, ext: &str) -> PathBuf {
        self.root.join("pending").join(format!("{id}.{ext}"))
    }
    pub(super) fn provenance(&self, id: &str) -> PathBuf {
        self.root.join("provenance").join(format!("{id}.json"))
    }
    pub(super) fn item(&self, id: &str) -> Result<ReviewItem> {
        ensure!(valid_digest(id), "Invalid digest");
        let item: ReviewItem = load(&self.pending(id, "json"))?;
        ensure!(
            item.digest == id
                && matches!(
                    item.format.as_str(),
                    "jpg" | "png" | "webp" | "mp4" | "webm" | "mkv" | "mov" | "m4v" | "avi"
                ),
            "Invalid review metadata"
        );
        Ok(item)
    }
    /// Publishes how many images wait for a decision.
    pub(super) fn count(&self, index: &ReviewIndex) {
        self.pending
            .store(index.visible().count(), Ordering::Release);
    }
    pub(super) fn clear(&self, index: &mut ReviewIndex, item: &ReviewItem) -> Result<()> {
        index.remove(&self.root, std::slice::from_ref(item))?;
        self.forget_thumbnails([&item.digest]);
        self.count(index);
        Ok(())
    }
    pub(super) fn forget_thumbnails<'a>(&self, digests: impl IntoIterator<Item = &'a String>) {
        let mut cache = self.thumbnails.lock().unwrap();
        let mut checked = self.checked_legacy_thumbs.lock().unwrap();
        for digest in digests {
            checked.remove(digest);
            for side in THUMBNAIL_BUCKETS {
                cache.remove(&(digest.clone(), side));
            }
        }
    }
    pub fn review(
        &self,
        sessions: &Sessions,
        id: &str,
        cursor: &str,
        limit: usize,
        target: Option<TargetRunRef>,
        order: ReviewOrder,
    ) -> Result<ReviewPage> {
        sessions.discovery_context(id)?;
        let index = self.view()?;
        Ok(index.page(cursor, limit, target.as_ref(), order))
    }
    pub fn thumbnail(
        &self,
        sessions: &Sessions,
        id: &str,
        digest: &str,
        max_side: Option<&str>,
    ) -> Result<Arc<Vec<u8>>> {
        sessions.discovery_context(id)?;
        self.sized_thumbnail(digest, max_side.and_then(bucket))
    }
    fn sized_thumbnail(&self, digest: &str, bucket: Option<u32>) -> Result<Arc<Vec<u8>>> {
        let item = self.item(digest)?;
        ensure!(
            !self.review_index.lock().unwrap().rejected.contains(digest),
            NOT_STAGED
        );
        let key = bucket.map(|side| (digest.to_owned(), side));
        if let Some(hit) = key
            .as_ref()
            .and_then(|key| self.thumbnails.lock().unwrap().get(key))
        {
            return Ok(hit);
        }
        // Hold the per-digest lock from cache miss through disk read, optional
        // legacy upgrade, shrink, and cache insertion so a concurrent request
        // can never read stale pre-upgrade bytes and populate the cache after
        // another thread finishes migrating the file.
        let lock = self.candidate_lock(digest);
        let _guard = lock.lock().unwrap();
        ensure!(
            !self.review_index.lock().unwrap().rejected.contains(digest),
            NOT_STAGED
        );
        if let Some(hit) = key
            .as_ref()
            .and_then(|key| self.thumbnails.lock().unwrap().get(key))
        {
            return Ok(hit);
        }
        let target_side = bucket.unwrap_or(MAX_THUMBNAIL_SIDE);
        // Never downscale or re-encode a static image whose original already
        // fits the requested size: serve the exact unmodified original bytes.
        if !spatial_api::review_item_is_video(&item)
            && item.width > 0
            && item.height > 0
            && item.width.max(item.height) <= target_side
            && item.bytes <= MAX_PREVIEW_BYTES
        {
            if let Ok((file, _, _)) = self.open_original_locked(digest) {
                if let Ok(original) = read_original(file) {
                    if original.len() as u64 <= MAX_PREVIEW_BYTES {
                        let passthrough = Arc::new(original);
                        if let Some(key) = key {
                            let index = self.review_index.lock().unwrap();
                            if index.pending.contains_key(digest) {
                                self.thumbnails.lock().unwrap().insert(
                                    key,
                                    passthrough.clone(),
                                    passthrough.len(),
                                );
                            }
                        }
                        return Ok(passthrough);
                    }
                }
            }
        }
        let mut stored = vec![];
        File::open(self.root.join("thumbnails").join(digest))?
            .take(MAX_PREVIEW_BYTES + 1)
            .read_to_end(&mut stored)?;
        ensure!(
            stored.len() as u64 <= MAX_PREVIEW_BYTES,
            "Preview too large"
        );
        let is_legacy_master = !is_current_thumbnail_master(&stored);
        let mut upgrade_failed = false;
        if is_legacy_master && !self.checked_legacy_thumbs.lock().unwrap().contains(digest) {
            if let Some(upgraded) = self.upgrade_stored_thumbnail_locked(&item) {
                stored = upgraded;
            } else {
                upgrade_failed = true;
            }
        }
        let Some(key) = key else {
            return Ok(Arc::new(stored));
        };
        let sized = Arc::new(shrink(stored, key.1)?);
        // Never cache a stale legacy payload when an upgrade failed, and only
        // cache still-pending items.
        if !(upgrade_failed && is_legacy_master) {
            let index = self.review_index.lock().unwrap();
            if index.pending.contains_key(digest) {
                self.thumbnails
                    .lock()
                    .unwrap()
                    .insert(key, sized.clone(), sized.len());
            }
        }
        Ok(sized)
    }
    /// Regenerates an undersized or legacy-opaque on-disk thumbnail (e.g. an
    /// older 448 px JPEG preview or a 400 px transparent PNG saved as JPEG) from
    /// its still-pending original. Caller MUST hold `self.candidate_lock(&item.digest)`.
    fn upgrade_stored_thumbnail_locked(&self, item: &ReviewItem) -> Option<Vec<u8>> {
        let (file, _, _) = self.open_original_locked(&item.digest).ok()?;
        let upgraded = if spatial_api::review_item_is_video(item) {
            drop(file);
            let dir = tempfile::tempdir().ok()?;
            let pending_path = self.pending(&item.digest, &item.format);
            bounded_video_poster(&pending_path, dir.path(), &|| false).ok()?
        } else {
            let original = read_original(file).ok()?;
            let (_, _, _, thumb, _) = verify_image_inner(&original, || false, true, false).ok()?;
            thumb
        };
        if self.review_index.lock().unwrap().is_visible(&item.digest) {
            atomic(&self.root.join("thumbnails").join(&item.digest), &upgraded).ok()?;
            // Invalidate any previously cached bucket sizes for this digest and
            // publish the checked mark only AFTER the new master is on disk.
            let mut cache = self.thumbnails.lock().unwrap();
            for side in THUMBNAIL_BUCKETS {
                cache.remove(&(item.digest.clone(), side));
            }
            drop(cache);
            self.checked_legacy_thumbs
                .lock()
                .unwrap()
                .insert(item.digest.clone());
        }
        Some(upgraded)
    }
    /// Opens the staged original for streaming. The decision locks are held
    /// only until the handle exists; it then outlives any decision.
    pub fn original(
        &self,
        sessions: &Sessions,
        id: &str,
        digest: &str,
    ) -> Result<(File, u64, &'static str)> {
        sessions.discovery_context(id)?;
        self.open_original(digest)
    }
    pub(super) fn open_original(&self, digest: &str) -> Result<(File, u64, &'static str)> {
        let lock = self.candidate_lock(digest);
        let _candidate = lock.lock().unwrap();
        self.open_original_locked(digest)
    }
    fn open_original_locked(&self, digest: &str) -> Result<(File, u64, &'static str)> {
        let decided = || Refusal::new(410, "Image is no longer staged (already decided)");
        let index = self.view()?;
        if !index.is_visible(digest) {
            return Err(decided().into());
        }
        let format = &index.pending[digest].format;
        let mime =
            crate::core_builtin::mime_for_extension(format).unwrap_or("application/octet-stream");
        let file = approval::Directory::open(&self.root.join("pending"))
            .and_then(|dir| dir.file(&format!("{digest}.{format}"), false))
            .map_err(|error| {
                if is_missing(&error) {
                    decided().into()
                } else {
                    error
                }
            })?;
        let meta = file.metadata()?;
        ensure!(meta.is_file(), "Expected a regular file");
        if meta.len() > MAX_ORIGINAL_BYTES {
            return Err(Refusal::new(413, "Original image exceeds 32 MiB limit").into());
        }
        Ok((file, meta.len(), mime))
    }
    pub fn reject(&self, sessions: &Sessions, req: RejectRequest) -> Result<ReviewDecision> {
        sessions.discovery_context(&req.session_id)?;
        self.reject_one(req)
    }
    pub(super) fn reject_one(&self, req: RejectRequest) -> Result<ReviewDecision> {
        let lock = self.candidate_lock(&req.digest);
        let _candidate = lock.lock().unwrap();
        ensure!(
            valid_digest(&req.digest) && !req.request_id.is_empty(),
            "Invalid rejection"
        );
        let mut index = self.decide()?;
        ensure!(
            !self.intent(&req.digest).try_exists()?,
            "Approval in progress"
        );
        let item = index.pending.get(&req.digest).cloned();
        if !index.rejected.contains(&req.digest) {
            ensure!(index.is_visible(&req.digest), NOT_STAGED);
            index.append_rejections(
                &self.root,
                item.iter().map(|item| Rejection {
                    request: req.clone(),
                    source_url: item.source_url.clone(),
                }),
            )?;
        }
        if let Some(item) = item {
            self.clear(&mut index, &item)?;
        }
        Ok(ReviewDecision {
            digest: req.digest,
            path: None,
        })
    }
}
/// Resized previews by digest and bucket.
pub(super) type Thumbnails = lru::Lru<(String, u32), Arc<Vec<u8>>>;
pub(super) const NOT_STAGED: &str = "No longer staged";
pub(super) fn is_missing(error: &anyhow::Error) -> bool {
    error
        .downcast_ref::<std::io::Error>()
        .is_some_and(|error| error.kind() == std::io::ErrorKind::NotFound)
}
/// Rounds a requested side up to a size the host keeps. Anything that is not
/// a positive number means the stored preview.
fn bucket(max_side: &str) -> Option<u32> {
    let side = max_side.parse::<u32>().ok().filter(|side| *side > 0)?;
    let largest = THUMBNAIL_BUCKETS[THUMBNAIL_BUCKETS.len() - 1];
    Some(
        THUMBNAIL_BUCKETS
            .into_iter()
            .find(|bucket| side <= *bucket)
            .unwrap_or(largest),
    )
}
const PNG_SIG: &[u8; 8] = b"\x89PNG\r\n\x1a\n";
const PNG_IEND: &[u8; 12] = b"\0\0\0\0IEND\xaeB\x60\x82";

const fn png_crc32(chunk_type: &[u8; 4], data: &[u8]) -> u32 {
    let mut crc = 0xffff_ffffu32;
    let mut i = 0usize;
    while i < 4 {
        crc ^= chunk_type[i] as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        i += 1;
    }
    let mut j = 0usize;
    while j < data.len() {
        crc ^= data[j] as u32;
        let mut bit = 0;
        while bit < 8 {
            crc = if crc & 1 != 0 {
                (crc >> 1) ^ 0xedb8_8320
            } else {
                crc >> 1
            };
            bit += 1;
        }
        j += 1;
    }
    !crc
}

const fn make_png_v3_chunk() -> [u8; 21] {
    let kind = *b"tEXt";
    let payload = *b"smr-th\0v3";
    let len = (payload.len() as u32).to_be_bytes();
    let crc = png_crc32(&kind, &payload).to_be_bytes();
    [
        len[0], len[1], len[2], len[3], kind[0], kind[1], kind[2], kind[3], payload[0], payload[1],
        payload[2], payload[3], payload[4], payload[5], payload[6], payload[7], payload[8], crc[0],
        crc[1], crc[2], crc[3],
    ]
}

/// Ancillary PNG `tEXt` chunk (`smr-th\0v3`) placed directly before `IEND` on
/// v3 lossless linear-light anti-ringed masters so restarts never re-decode
/// them while every legacy v1/v2 JPEG or old box-filtered PNG migrates cleanly.
const THUMB_PNG_V3_CHUNK: [u8; 21] = make_png_v3_chunk();

fn has_transparency(img: &image::DynamicImage) -> bool {
    match img {
        image::DynamicImage::ImageRgba8(buf) => buf.as_raw().chunks_exact(4).any(|px| px[3] < 255),
        image::DynamicImage::ImageLumaA8(buf) => buf.as_raw().chunks_exact(2).any(|px| px[1] < 255),
        image::DynamicImage::ImageRgba16(buf) => {
            buf.as_raw().chunks_exact(4).any(|px| px[3] < u16::MAX)
        }
        image::DynamicImage::ImageLumaA16(buf) => {
            buf.as_raw().chunks_exact(2).any(|px| px[1] < u16::MAX)
        }
        image::DynamicImage::ImageRgba32F(buf) => {
            buf.as_raw().chunks_exact(4).any(|px| px[3] < 1.0)
        }
        _ => false,
    }
}

fn stamp_png_v3(png: Vec<u8>) -> Vec<u8> {
    if is_current_thumbnail_master(&png) {
        return png;
    }
    if png.len() >= PNG_SIG.len() + PNG_IEND.len()
        && png.starts_with(PNG_SIG)
        && png.ends_with(PNG_IEND)
    {
        let split = png.len() - PNG_IEND.len();
        let mut stamped = Vec::with_capacity(png.len() + THUMB_PNG_V3_CHUNK.len());
        stamped.extend_from_slice(&png[..split]);
        stamped.extend_from_slice(&THUMB_PNG_V3_CHUNK);
        stamped.extend_from_slice(PNG_IEND);
        stamped
    } else {
        png
    }
}

fn is_current_thumbnail_master(bytes: &[u8]) -> bool {
    let min_len = PNG_SIG.len() + THUMB_PNG_V3_CHUNK.len() + PNG_IEND.len();
    bytes.len() >= min_len
        && bytes.starts_with(PNG_SIG)
        && bytes.ends_with(PNG_IEND)
        && bytes
            [bytes.len() - PNG_IEND.len() - THUMB_PNG_V3_CHUNK.len()..bytes.len() - PNG_IEND.len()]
            == THUMB_PNG_V3_CHUNK
}

/// Strip-streamed linear-light premultiplied-alpha anti-ringed Lanczos3
/// downsampler reading directly from `&image::DynamicImage` (preserving full
/// 16-bit precision without allocating a second full-resolution pixel copy).
fn downsample_dynamic_linear_antiring(
    decoded: &image::DynamicImage,
    dst_w: u32,
    dst_h: u32,
) -> image::RgbaImage {
    let src_w = decoded.width();
    let src_h = decoded.height();
    let lut = spatial_api::resample::srgb_u8_to_linear_lut();
    let out = spatial_api::resample::downsample_rows_linear_antiring(
        src_w,
        src_h,
        dst_w,
        dst_h,
        |sy, dst_row| match decoded {
            image::DynamicImage::ImageRgb8(buf) => {
                let row_start = (sy as usize) * (src_w as usize) * 3;
                let row = &buf.as_raw()[row_start..row_start + (src_w as usize) * 3];
                for (out_px, px) in dst_row.iter_mut().zip(row.chunks_exact(3)) {
                    *out_px = [
                        lut[px[0] as usize],
                        lut[px[1] as usize],
                        lut[px[2] as usize],
                        1.0,
                    ];
                }
            }
            image::DynamicImage::ImageRgba8(buf) => {
                let row_start = (sy as usize) * (src_w as usize) * 4;
                let row = &buf.as_raw()[row_start..row_start + (src_w as usize) * 4];
                for (out_px, px) in dst_row.iter_mut().zip(row.chunks_exact(4)) {
                    let a = f32::from(px[3]) * (1.0 / 255.0);
                    *out_px = [
                        lut[px[0] as usize] * a,
                        lut[px[1] as usize] * a,
                        lut[px[2] as usize] * a,
                        a,
                    ];
                }
            }
            image::DynamicImage::ImageRgb16(buf) => {
                let row_start = (sy as usize) * (src_w as usize) * 3;
                let row = &buf.as_raw()[row_start..row_start + (src_w as usize) * 3];
                for (out_px, px) in dst_row.iter_mut().zip(row.chunks_exact(3)) {
                    *out_px = [
                        spatial_api::resample::srgb_f32_to_linear(
                            f32::from(px[0]) * (1.0 / 65535.0),
                        ),
                        spatial_api::resample::srgb_f32_to_linear(
                            f32::from(px[1]) * (1.0 / 65535.0),
                        ),
                        spatial_api::resample::srgb_f32_to_linear(
                            f32::from(px[2]) * (1.0 / 65535.0),
                        ),
                        1.0,
                    ];
                }
            }
            image::DynamicImage::ImageRgba16(buf) => {
                let row_start = (sy as usize) * (src_w as usize) * 4;
                let row = &buf.as_raw()[row_start..row_start + (src_w as usize) * 4];
                for (out_px, px) in dst_row.iter_mut().zip(row.chunks_exact(4)) {
                    let a = f32::from(px[3]) * (1.0 / 65535.0);
                    *out_px = [
                        spatial_api::resample::srgb_f32_to_linear(
                            f32::from(px[0]) * (1.0 / 65535.0),
                        ) * a,
                        spatial_api::resample::srgb_f32_to_linear(
                            f32::from(px[1]) * (1.0 / 65535.0),
                        ) * a,
                        spatial_api::resample::srgb_f32_to_linear(
                            f32::from(px[2]) * (1.0 / 65535.0),
                        ) * a,
                        a,
                    ];
                }
            }
            image::DynamicImage::ImageLuma16(buf) => {
                let row_start = (sy as usize) * (src_w as usize);
                let row = &buf.as_raw()[row_start..row_start + (src_w as usize)];
                for (out_px, &y) in dst_row.iter_mut().zip(row.iter()) {
                    let l =
                        spatial_api::resample::srgb_f32_to_linear(f32::from(y) * (1.0 / 65535.0));
                    *out_px = [l, l, l, 1.0];
                }
            }
            image::DynamicImage::ImageLumaA16(buf) => {
                let row_start = (sy as usize) * (src_w as usize) * 2;
                let row = &buf.as_raw()[row_start..row_start + (src_w as usize) * 2];
                for (out_px, px) in dst_row.iter_mut().zip(row.chunks_exact(2)) {
                    let a = f32::from(px[1]) * (1.0 / 65535.0);
                    let l = spatial_api::resample::srgb_f32_to_linear(
                        f32::from(px[0]) * (1.0 / 65535.0),
                    ) * a;
                    *out_px = [l, l, l, a];
                }
            }
            other => {
                use image::GenericImageView;
                for (sx, out_px) in dst_row.iter_mut().enumerate() {
                    let px = other.get_pixel(sx as u32, sy);
                    let a = f32::from(px[3]) * (1.0 / 255.0);
                    *out_px = [
                        lut[px[0] as usize] * a,
                        lut[px[1] as usize] * a,
                        lut[px[2] as usize] * a,
                        a,
                    ];
                }
            }
        },
    );
    image::RgbaImage::from_raw(dst_w, dst_h, out).expect("rgba dimensions match")
}

fn encode_png_lossless_stamped(
    width: u32,
    height: u32,
    pixels: &[u8],
    color: ExtendedColorType,
    compression: PngCompression,
) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let encoder = PngEncoder::new_with_quality(&mut out, compression, PngFilter::Adaptive);
    encoder.write_image(pixels, width, height, color)?;
    Ok(stamp_png_v3(out))
}

fn encode_rgba_bounded_lossless(
    rgba: &image::RgbaImage,
    transparent: bool,
) -> Result<Option<Vec<u8>>> {
    let (w, h) = rgba.dimensions();
    let rgb_buf;
    let (pixels, color) = if transparent {
        (rgba.as_raw().as_slice(), ExtendedColorType::Rgba8)
    } else {
        let mut rgb = Vec::with_capacity((w as usize) * (h as usize) * 3);
        for px in rgba.as_raw().chunks_exact(4) {
            rgb.extend_from_slice(&px[..3]);
        }
        rgb_buf = rgb;
        (rgb_buf.as_slice(), ExtendedColorType::Rgb8)
    };
    for compression in [PngCompression::Fast, PngCompression::Default] {
        let stamped = encode_png_lossless_stamped(w, h, pixels, color, compression)?;
        if stamped.len() as u64 <= MAX_PREVIEW_BYTES {
            return Ok(Some(stamped));
        }
    }
    Ok(None)
}

fn encode_thumbnail(decoded: image::DynamicImage, max_side: u32) -> Result<Vec<u8>> {
    let transparent = has_transparency(&decoded);
    let mut rgba = if decoded.width() > max_side || decoded.height() > max_side {
        let (dst_w, dst_h) = spatial_api::resample::fit_dimensions_in_cap(
            decoded.width(),
            decoded.height(),
            max_side,
        );
        let reduced = downsample_dynamic_linear_antiring(&decoded, dst_w, dst_h);
        drop(decoded);
        reduced
    } else {
        decoded.into_rgba8()
    };

    // Always encode perceptually identical lossless PNG (RGB8 when opaque,
    // RGBA8 when transparent) — never lossy 4:2:0 JPEG.
    loop {
        let keep_alpha = transparent && rgba.as_raw().chunks_exact(4).any(|px| px[3] < 255);
        if let Some(bytes) = encode_rgba_bounded_lossless(&rgba, keep_alpha)? {
            return Ok(bytes);
        }
        let current_max = rgba.width().max(rgba.height());
        if current_max <= THUMBNAIL_BUCKETS[0] {
            anyhow::bail!("Thumbnail too large");
        }
        let next_side = (current_max * 3 / 4).max(THUMBNAIL_BUCKETS[0]);
        let (dst_w, dst_h) =
            spatial_api::resample::fit_dimensions_in_cap(rgba.width(), rgba.height(), next_side);
        let resized = spatial_api::resample::downsample_rgba8_linear_antiring(
            rgba.as_raw(),
            rgba.width(),
            rgba.height(),
            dst_w,
            dst_h,
        );
        rgba = image::RgbaImage::from_raw(dst_w, dst_h, resized).expect("rgba dimensions match");
    }
}

fn shrink(stored: Vec<u8>, side: u32) -> Result<Vec<u8>> {
    let format = image::guess_format(&stored)?;
    let (src_w, src_h, output_bytes) = {
        let mut probe = ImageReader::with_format(Cursor::new(&stored), format);
        probe.no_limits();
        let decoder = probe.into_decoder()?;
        let (w, h) = decoder.dimensions();
        (w, h, decoder.total_bytes())
    };
    ensure!(src_w > 0 && src_h > 0, "Empty stored thumbnail");
    if src_w.max(src_h) <= side {
        return Ok(stored);
    }
    let pixels = u64::from(src_w)
        .checked_mul(u64::from(src_h))
        .context("Stored thumbnail pixel overflow")?;
    ensure!(
        (1..=MAX_PIXELS).contains(&pixels),
        "Stored thumbnail exceeds 50 MP"
    );
    let (dw, dh) = spatial_api::resample::fit_dimensions_in_cap(src_w, src_h, side);
    let decode_limit = output_bytes.saturating_add(12 << 20);
    let scratch = spatial_api::resample::resample_scratch_bytes(src_w, src_h, dw, dh);
    let _reservation = DECODE.acquire(decode_limit.saturating_add(scratch), &|| false)?;
    let mut reader = ImageReader::with_format(Cursor::new(&stored), format);
    let mut limits = image::Limits::default();
    limits.max_image_width = Some(src_w);
    limits.max_image_height = Some(src_h);
    limits.max_alloc = Some(decode_limit);
    reader.limits(limits);
    let image = reader.decode()?;
    if image.width().max(image.height()) <= side {
        return Ok(stored);
    }
    encode_thumbnail(image, side)
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    fn encoded(format: ImageFormat) -> Vec<u8> {
        let mut data = Cursor::new(vec![]);
        image::DynamicImage::new_rgb8(32, 22)
            .write_to(&mut data, format)
            .unwrap();
        data.into_inner()
    }
    #[test]
    fn discovery_only_complete_static_images() {
        for format in [ImageFormat::Png, ImageFormat::Jpeg, ImageFormat::WebP] {
            let mut bytes = encoded(format);
            let (w, h, _, thumb, _) = verify(&bytes, || false).unwrap();
            assert_eq!((w, h), (32, 22));
            assert_eq!(image::guess_format(&thumb).unwrap(), ImageFormat::Png);
            assert!(is_current_thumbnail_master(&thumb));
            assert!(verify(&bytes, || true).is_err());
            bytes.truncate(bytes.len() / 2);
            assert!(verify(&bytes, || false).is_err());
        }
        for bad in [b"GIF89a".as_slice(), b"PK\x03\x04", b"\xff\xd8\xff\xd9"] {
            assert!(verify(bad, || false).is_err())
        }
        let mut png = encoded(ImageFormat::Png);
        png.splice(
            33..33,
            b"\0\0\0\x08acTL\0\0\0\x02\0\0\0\0\0\0\0\0".iter().copied(),
        );
        assert!(verify(&png, || false)
            .unwrap_err()
            .to_string()
            .contains("Animated"));
        let mut webp = encoded(ImageFormat::WebP);
        webp[12..16].copy_from_slice(b"VP8X");
        webp[20] = 2;
        assert!(verify(&webp, || false)
            .unwrap_err()
            .to_string()
            .contains("Animated"));
        let mut huge = encoded(ImageFormat::Png);
        huge[16..24].copy_from_slice(&[0, 0, 40, 0, 0, 0, 40, 0]);
        assert!(verify(&huge, || false).is_err());
    }
    fn mp4_bytes(width: u32, height: u32) -> Option<Vec<u8>> {
        let dir = tempfile::tempdir().ok()?;
        let path = dir.path().join("clip.mp4");
        let status = std::process::Command::new("ffmpeg")
            .args([
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                &format!("color=c=red:s={width}x{height}"),
                "-frames:v",
                "1",
                "-pix_fmt",
                "yuv420p",
            ])
            .arg(&path)
            .status()
            .ok()?;
        if !status.success() {
            return None;
        }
        fs::read(&path).ok()
    }
    #[test]
    fn discovery_stages_videos_with_a_poster_thumbnail() {
        let Some(bytes) = mp4_bytes(64, 64) else {
            return;
        };
        let tmp = tempfile::tempdir().unwrap();
        let service = service(tmp.path());
        assert!(service
            .stage(&bytes, "https://example.org/clip.mp4", "test", || false)
            .unwrap());
        let page = service
            .review_index
            .lock()
            .unwrap()
            .page("", 10, None, ReviewOrder::Newest);
        assert_eq!(page.items.len(), 1);
        let item = &page.items[0];
        assert_eq!(
            (
                item.width,
                item.height,
                item.format.as_str(),
                item.media_type.as_str()
            ),
            (64, 64, "mp4", "video")
        );
        let thumb = fs::read(service.root.join("thumbnails").join(&item.digest)).unwrap();
        assert_eq!(image::guess_format(&thumb).unwrap(), ImageFormat::Png);
        assert!(is_current_thumbnail_master(&thumb));
        let (_, _, mime) = service.open_original(&item.digest).unwrap();
        assert_eq!(mime, "video/mp4");
        assert_eq!(
            spatial_api::sniff_image_extension(&bytes, Some(mime)),
            "mp4"
        );
        let mut truncated = bytes;
        truncated.truncate(truncated.len() / 2);
        assert!(verify(&truncated, || false).is_err());
    }

    #[test]
    fn discovery_static_container_boundaries() {
        let mut jpeg = encoded(ImageFormat::Jpeg);
        jpeg.extend_from_slice(b"padding");
        verify(&jpeg, || false).unwrap();
        let mut truncated = encoded(ImageFormat::Jpeg);
        truncated.truncate(truncated.len() - 2);
        truncated.splice(2..2, [0xff, 0xfe, 0, 4, 0xff, 0xd9]);
        assert!(verify(&truncated, || false).is_err());
        for tag in [b"ANIM", b"ANMF", b"JUNK"] {
            let mut webp = encoded(ImageFormat::WebP);
            webp.extend_from_slice(tag);
            webp.extend_from_slice(&(if tag == b"JUNK" { 100u32 } else { 0 }).to_le_bytes());
            let len = webp.len() as u32 - 8;
            webp[4..8].copy_from_slice(&len.to_le_bytes());
            assert!(verify(&webp, || false).is_err());
        }
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn discovery_large_decode_peak() {
        // Measure VmHWM in a clean process so other test threads cannot inflate it.
        if std::env::var_os("SPATIAL_DECODE_PROBE").is_none() {
            let output = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "discovery::staging::tests::discovery_large_decode_peak",
                    "--nocapture",
                ])
                .env("SPATIAL_DECODE_PROBE", "1")
                .output()
                .unwrap();
            let log = String::from_utf8_lossy(&output.stderr);
            eprintln!("{log}");
            assert!(output.status.success() && log.contains("WebP peak"));
            return;
        }
        let peak = || {
            fs::read_to_string("/proc/self/status")
                .unwrap()
                .lines()
                .find_map(|s| s.strip_prefix("VmHWM:"))
                .unwrap()
                .split_whitespace()
                .next()
                .unwrap()
                .parse::<u64>()
                .unwrap()
                * 1024
        };
        // Solid 8000 x 6000 RGB, encoded with cjpeg -progressive and lossless WebP.
        let jpeg = include_bytes!("../../tests/data/discovery/progressive.jpg");
        assert!(verify(jpeg, || false)
            .unwrap_err()
            .to_string()
            .contains("memory limit"));
        eprintln!("JPEG peak {} bytes", peak());
        assert_eq!(DECODE.used_bytes(), 0);
        let mut invalid = encoded(ImageFormat::Png);
        invalid[32] ^= 1; // bad IHDR checksum, after reservation
        assert!(verify(&invalid, || false).is_err());
        assert_eq!(DECODE.used_bytes(), 0);
        let webp = include_bytes!("../../tests/data/discovery/still.webp");
        let (w, h, ..) = verify(webp, || false).unwrap();
        assert_eq!((w, h), (8000, 6000));
        eprintln!("WebP peak {} bytes", peak());
        assert!(peak() <= MEMORY);
        assert_eq!(DECODE.used_bytes(), 0);
    }
    fn ranked(
        index: &ReviewIndex,
        cursor: &str,
        limit: usize,
        target: &TargetRunRef,
    ) -> ReviewPage {
        index.page(cursor, limit, Some(target), ReviewOrder::BestMatch)
    }
    #[test]
    fn discovery_ranked_cursor_survives_removal_and_ties() {
        let mut index = ReviewIndex::default();
        for (digest, score) in [
            ("c", Some(0.4)),
            ("d", Some(0.9)),
            ("b", Some(0.4)),
            ("a", None),
        ] {
            index.insert(ReviewItem {
                digest: digest.into(),
                source_url: digest.into(),
                plugin_id: "test".into(),
                format: "jpg".into(),
                width: 1,
                height: 1,
                bytes: 1,
                staged_seq: 0,
                score: score.map(|match_score| CandidateScore {
                    match_score,
                    ..Default::default()
                }),
                dhash: None,
                perceptual_duplicate: false,
                media_type: "image".into(),
            });
        }
        let active = TargetRunRef::default();
        let first = ranked(&index, "", 2, &active);
        assert_eq!(first.items[0].digest, "d");
        assert_eq!(first.items[1].digest, "b");
        index.pending.remove("b");
        let second = ranked(&index, &first.next_cursor.unwrap(), 2, &active);
        assert_eq!(second.items[0].digest, "c");
        assert_eq!(second.items[1].digest, "a");
        let rev2 = TargetRunRef {
            target_id: "current".into(),
            revision: 2,
        };
        let mut other = rev2.clone();
        other.target_id = "other".into();
        let mut rev1 = rev2.clone();
        rev1.revision = 1;
        for (id, target, score) in [
            ("c", rev2.clone(), 0.1),
            ("d", rev1.clone(), 0.99),
            ("e", other, 1.),
        ] {
            let mut item = index.pending["c"].clone();
            item.digest = id.into();
            item.score = Some(CandidateScore {
                target,
                match_score: score,
                ..Default::default()
            });
            index.pending.insert(id.into(), item);
        }
        let first = ranked(&index, "", 1, &rev2);
        assert_eq!(first.items[0].digest, "c");
        let cursor = first.next_cursor.unwrap();
        let tail = ranked(&index, &cursor, 2, &rev2);
        assert_eq!(
            tail.items
                .iter()
                .map(|i| i.digest.as_str())
                .collect::<Vec<_>>(),
            ["a", "d"]
        );
        assert_eq!(
            ranked(&index, &tail.next_cursor.unwrap(), 1, &rev2).items[0].digest,
            "e"
        );
        assert_eq!(ranked(&index, &cursor, 1, &rev1).items[0].digest, "d");
        // Without a target the arrival order applies from its start.
        let plain = index.page(&cursor, 1, None, ReviewOrder::BestMatch);
        assert_eq!((plain.items[0].digest.as_str(), plain.total), ("a", 4));
    }
    #[test]
    fn discovery_index_restores_urls_torn_log_and_bounded_pages() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let log = root.join("rejected.jsonl");
        let record = Rejection {
            request: RejectRequest {
                session_id: "s".into(),
                digest: "a".repeat(64),
                request_id: "r".into(),
            },
            source_url: "https://EXAMPLE.org:443/rejected#view".into(),
        };
        let line = serde_json::to_string(&record).unwrap();
        fs::write(&log, format!("{line}\n{{\"sour")).unwrap();
        for (kind, c) in [("pending", "b"), ("pending", "c"), ("provenance", "d")] {
            let id = c.repeat(64);
            let item = ReviewItem {
                digest: id.clone(),
                source_url: format!("https://example.org/{c}"),
                plugin_id: "p".into(),
                format: "jpg".into(),
                width: 1,
                height: 1,
                bytes: 1,
                staged_seq: 0,
                score: None,
                dhash: None,
                perceptual_duplicate: false,
                media_type: "image".into(),
            };
            let path = root.join(kind).join(format!("{id}.json"));
            if kind == "pending" {
                save(&path, &item).unwrap()
            } else {
                save(&path, &serde_json::json!({"item":item})).unwrap()
            }
        }
        let orphan = root.join("pending/scoring-orphan.png");
        fs::write(&orphan, b"abandoned").unwrap();
        let mut index = ReviewIndex::load(root);
        assert!(!orphan.exists());
        assert!(index.error.is_none());
        assert_eq!(fs::read_to_string(&log).unwrap(), format!("{line}\n"));
        for path in ["b", "c", "d", "rejected"] {
            assert!(index
                .seen
                .contains(&url_key(&format!("https://example.org/{path}"))));
        }
        fs::remove_dir_all(root.join("pending")).unwrap();
        let page = index.page("", 1, None, ReviewOrder::Newest);
        assert_eq!(page.total, 2);
        let second = index.page(&page.next_cursor.unwrap(), 1, None, ReviewOrder::Newest);
        assert!(second.next_cursor.is_none());
        let mut ids = [&page.items[0].digest, &second.items[0].digest];
        ids.sort();
        assert_eq!(ids, [&"b".repeat(64), &"c".repeat(64)]);
        index.bytes = MAX_STAGED_BYTES;
        assert!(!index.capacity_for(1, 1).unwrap());
        index.bytes = 0;
        for n in 2..MAX_PENDING {
            index.pending.insert(n.to_string(), page.items[0].clone());
        }
        assert!(!index.capacity_for(1, 1).unwrap());
    }

    pub(in super::super) fn png(size: u32) -> Vec<u8> {
        let mut data = Cursor::new(vec![]);
        image::DynamicImage::new_rgb8(size, size)
            .write_to(&mut data, ImageFormat::Png)
            .unwrap();
        data.into_inner()
    }
    pub(in super::super) fn service(root: &Path) -> Arc<Discovery> {
        fs::create_dir_all(root).unwrap();
        Discovery::new(
            root,
            Supervisor::start(root, None, &[]).unwrap(),
            Scheduler::default(),
        )
    }
    /// Stages one image per size and returns their digests.
    pub(in super::super) fn staged(service: &Discovery, sizes: &[u32]) -> Vec<String> {
        sizes
            .iter()
            .map(|size| {
                let bytes = png(*size);
                let url = format!("https://example.org/{size}.png");
                assert!(service.stage(&bytes, &url, "test", || false).unwrap());
                digest(&bytes)
            })
            .collect()
    }
    fn widths(page: &ReviewPage) -> Vec<u32> {
        page.items.iter().map(|item| item.width).collect()
    }
    #[test]
    fn discovery_newest_order_is_persisted_and_pages_survive_removals() {
        let tmp = tempfile::tempdir().unwrap();
        let newest = |service: &Discovery, cursor: &str, limit| {
            let index = service.review_index.lock().unwrap();
            index.page(cursor, limit, None, ReviewOrder::Newest)
        };
        let first = service(tmp.path());
        let ids = staged(&first, &[10, 11, 12, 13, 14]);
        let page = newest(&first, "", 2);
        assert_eq!((widths(&page), page.total), (vec![14, 13], 5));
        // The image under the cursor and the next one are both decided.
        for id in &ids[2..4] {
            first
                .reject_one(RejectRequest {
                    session_id: "s".into(),
                    digest: id.clone(),
                    request_id: "r".into(),
                })
                .unwrap();
        }
        staged(&first, &[15]);
        let cursor = page.next_cursor.unwrap();
        let rest = newest(&first, &cursor, 2);
        assert_eq!((widths(&rest), rest.total), (vec![11, 10], 4));
        assert!(rest.next_cursor.is_none());
        // Removing the newest image must not free its number.
        let last = newest(&first, "", 1).items[0].clone();
        first
            .clear(&mut first.review_index.lock().unwrap(), &last)
            .unwrap();
        drop(first);
        let second = service(tmp.path());
        staged(&second, &[16]);
        let page = newest(&second, "", 10);
        assert_eq!(widths(&page), [16, 14, 11, 10]);
        assert!(page.items[0].staged_seq > last.staged_seq);
        // A cursor that belongs to the other order starts over.
        assert_eq!(widths(&newest(&second, "abc:1:0.5:digest", 1)), [16]);
    }
    #[test]
    fn discovery_images_staged_before_numbering_get_arrival_numbers_once() {
        let tmp = tempfile::tempdir().unwrap();
        let first = service(tmp.path());
        let ids = staged(&first, &[10, 11, 12]);
        drop(first);
        let pending = tmp.path().join("discovery/pending");
        let start = std::time::SystemTime::now();
        // Written in an order unlike both their digests and their names.
        for (age, id) in [(30, &ids[1]), (20, &ids[2]), (10, &ids[0])] {
            let path = pending.join(format!("{id}.json"));
            let mut item: serde_json::Value = load(&path).unwrap();
            item.as_object_mut().unwrap().remove("staged_seq");
            save(&path, &item).unwrap();
            let file = File::options().write(true).open(path).unwrap();
            file.set_modified(start - Duration::from_secs(age)).unwrap();
        }
        let numbers = || {
            let service = service(tmp.path());
            let index = service.review_index.lock().unwrap();
            let page = index.page("", 10, None, ReviewOrder::Newest);
            assert_eq!(widths(&page), [10, 12, 11]);
            page.items.iter().map(|i| i.staged_seq).collect::<Vec<_>>()
        };
        let assigned = numbers();
        assert!(assigned.windows(2).all(|pair| pair[0] > pair[1]) && assigned[2] > 0);
        assert_eq!(numbers(), assigned);
    }
    #[test]
    fn discovery_thumbnail_buckets_round_up_and_reuse_the_cache() {
        for (asked, side) in [
            ("1", Some(512)),
            ("200", Some(512)),
            ("512", Some(512)),
            ("600", Some(1024)),
            ("1024", Some(1024)),
            ("1200", Some(1536)),
            ("1536", Some(1536)),
            ("1537", Some(2048)),
            ("4000", Some(2048)),
            ("0", None),
            ("-5", None),
            ("", None),
            ("big", None),
        ] {
            assert_eq!(bucket(asked), side, "{asked}");
        }
        let tmp = tempfile::tempdir().unwrap();
        let service = service(tmp.path());
        // Use an image larger than MAX_THUMBNAIL_SIDE (2048) to exercise all 4 buckets,
        // plus a smaller image to verify unmodified original passthrough.
        let mut wide = Cursor::new(vec![]);
        image::DynamicImage::new_rgb8(3000, 2000)
            .write_to(&mut wide, ImageFormat::Png)
            .unwrap();
        let wide = wide.into_inner();
        service
            .stage(&wide, "https://example.org/wide", "test", || false)
            .unwrap();
        let id = digest(&wide);
        let size = |side| {
            let bytes = service.sized_thumbnail(&id, side).unwrap();
            assert_eq!(image::guess_format(&bytes).unwrap(), ImageFormat::Png);
            let image = image::load_from_memory(&bytes).unwrap();
            (image.width(), image.height())
        };
        let stored = fs::read(service.root.join("thumbnails").join(&id)).unwrap();
        assert!(is_current_thumbnail_master(&stored));
        assert_eq!(size(None), (2048, 1365));
        assert_eq!(*service.sized_thumbnail(&id, None).unwrap(), stored);
        assert_eq!(*service.sized_thumbnail(&id, Some(2048)).unwrap(), stored);
        assert_eq!(size(Some(512)), (512, 341));
        assert_eq!(size(Some(1024)), (1024, 683));
        assert_eq!(size(Some(1536)), (1536, 1024));
        assert_eq!(service.thumbnails.lock().unwrap().len(), 4);
        let again = service.sized_thumbnail(&id, Some(512)).unwrap();
        assert!(Arc::ptr_eq(
            &again,
            &service.sized_thumbnail(&id, Some(512)).unwrap()
        ));

        // Images whose original already fits the requested bucket are served
        // directly as exact unmodified original bytes (zero re-encoding).
        let mut exact_jpeg = Cursor::new(vec![]);
        image::DynamicImage::new_rgb8(900, 600)
            .write_to(&mut exact_jpeg, ImageFormat::Jpeg)
            .unwrap();
        let exact_jpeg = exact_jpeg.into_inner();
        service
            .stage(&exact_jpeg, "https://example.org/exact.jpg", "test", || {
                false
            })
            .unwrap();
        let exact_id = digest(&exact_jpeg);
        assert_eq!(
            *service.sized_thumbnail(&exact_id, Some(1024)).unwrap(),
            exact_jpeg,
            "static image fitting requested bucket must serve unmodified original bytes"
        );
        // Requesting a smaller bucket still downscales losslessly to PNG.
        let smaller = service.sized_thumbnail(&exact_id, Some(512)).unwrap();
        assert_eq!(image::guess_format(&smaller).unwrap(), ImageFormat::Png);
        let smaller_img = image::load_from_memory(&smaller).unwrap();
        assert_eq!((smaller_img.width(), smaller_img.height()), (512, 341));

        let small = staged(&service, &[20]).remove(0);
        service.sized_thumbnail(&small, Some(512)).unwrap();
        for id in [id, exact_id, small] {
            service
                .reject_one(RejectRequest {
                    session_id: "s".into(),
                    digest: id.clone(),
                    request_id: "r".into(),
                })
                .unwrap();
            assert!(service.sized_thumbnail(&id, Some(512)).is_err());
        }
        assert_eq!(service.thumbnails.lock().unwrap().len(), 0);
    }

    #[test]
    fn discovery_thumbnail_preserves_alpha_and_upgrades_undersized_legacy_previews() {
        let tmp = tempfile::tempdir().unwrap();
        let service = service(tmp.path());

        // Large (> 2048px) transparent PNG retains alpha in its lossless PNG
        // thumbnail instead of turning opaque black.
        let mut rgba = image::RgbaImage::new(2400, 1600);
        for (x, y, px) in rgba.enumerate_pixels_mut() {
            *px = if x < 1200 {
                image::Rgba([220, 40, 60, 255])
            } else {
                image::Rgba([0, 0, 0, if y < 800 { 0 } else { 128 }])
            };
        }
        let mut png_bytes = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(rgba)
            .write_to(&mut png_bytes, ImageFormat::Png)
            .unwrap();
        let png_bytes = png_bytes.into_inner();
        service
            .stage(&png_bytes, "https://example.org/alpha.png", "test", || {
                false
            })
            .unwrap();
        let alpha_id = digest(&png_bytes);
        let alpha_thumb = service.sized_thumbnail(&alpha_id, Some(512)).unwrap();
        assert_eq!(image::guess_format(&alpha_thumb).unwrap(), ImageFormat::Png);
        let decoded_alpha = image::load_from_memory(&alpha_thumb).unwrap().to_rgba8();
        assert_eq!(decoded_alpha.dimensions(), (512, 341));
        assert_eq!(decoded_alpha.get_pixel(500, 10)[3], 0);

        // Overwrite the on-disk thumbnail with a legacy 448 px JPEG and verify
        // requesting a larger bucket upgrades it back to 2048 px lossless v3 PNG
        // from the pending original.
        let legacy = {
            let mut buf = Cursor::new(Vec::new());
            image::DynamicImage::new_rgb8(448, 299)
                .write_to(&mut buf, ImageFormat::Jpeg)
                .unwrap();
            buf.into_inner()
        };
        let thumb_path = service.root.join("thumbnails").join(&alpha_id);
        fs::write(&thumb_path, &legacy).unwrap();
        service.forget_thumbnails([&alpha_id]);
        let upgraded = service.sized_thumbnail(&alpha_id, Some(2048)).unwrap();
        assert!(is_current_thumbnail_master(&upgraded));
        let upgraded_size = imagesize::blob_size(&upgraded).unwrap();
        assert_eq!((upgraded_size.width, upgraded_size.height), (2048, 1365));
        let persisted = fs::read(&thumb_path).unwrap();
        assert_eq!(persisted, *upgraded);

        // Legacy 400 px transparent PNG that kept a 400 px opaque JPEG thumbnail
        // serves the exact unmodified original PNG directly (bypassing the stale
        // legacy JPEG altogether).
        let mut small_alpha = image::RgbaImage::new(400, 300);
        for (x, _, px) in small_alpha.enumerate_pixels_mut() {
            *px = if x < 200 {
                image::Rgba([255, 0, 0, 255])
            } else {
                image::Rgba([0, 0, 255, 0])
            };
        }
        let mut small_png = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(small_alpha)
            .write_to(&mut small_png, ImageFormat::Png)
            .unwrap();
        let small_png = small_png.into_inner();
        service
            .stage(
                &small_png,
                "https://example.org/small-alpha.png",
                "test",
                || false,
            )
            .unwrap();
        let small_id = digest(&small_png);
        let legacy_same_size = {
            let mut buf = Cursor::new(Vec::new());
            image::DynamicImage::new_rgb8(400, 300)
                .write_to(&mut buf, ImageFormat::Jpeg)
                .unwrap();
            buf.into_inner()
        };
        let small_thumb_path = service.root.join("thumbnails").join(&small_id);
        fs::write(&small_thumb_path, &legacy_same_size).unwrap();
        service.forget_thumbnails([&small_id]);
        let served_small = service.sized_thumbnail(&small_id, Some(512)).unwrap();
        assert_eq!(
            *served_small, small_png,
            "small transparent PNG fitting requested bucket serves exact unmodified original"
        );

        // Concurrent requests on a legacy 448 px thumbnail must serialize through
        // candidate_lock so no thread can read pre-upgrade bytes and later cache
        // them under the 2048 px bucket after another thread finishes migration.
        let legacy_448 = {
            let mut buf = Cursor::new(Vec::new());
            image::DynamicImage::new_rgb8(448, 448)
                .write_to(&mut buf, ImageFormat::Jpeg)
                .unwrap();
            buf.into_inner()
        };
        let thumb_path = service.root.join("thumbnails").join(&alpha_id);
        fs::write(&thumb_path, &legacy_448).unwrap();
        service.forget_thumbnails([&alpha_id]);
        let barrier = Arc::new(std::sync::Barrier::new(4));
        let results: Vec<Vec<u8>> = std::thread::scope(|scope| {
            let mut handles = Vec::new();
            for _ in 0..4 {
                let b = barrier.clone();
                let svc = &service;
                let id = alpha_id.as_str();
                handles.push(scope.spawn(move || {
                    b.wait();
                    svc.sized_thumbnail(id, Some(2048))
                        .unwrap()
                        .as_ref()
                        .clone()
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });
        for bytes in results {
            let dim = imagesize::blob_size(&bytes).unwrap();
            assert_eq!(
                dim.width.max(dim.height),
                2048,
                "concurrent legacy upgrade must return 2048 px to every caller"
            );
            assert!(is_current_thumbnail_master(&bytes));
        }
        // Cached follow-up hit must also be the upgraded 2048 px v3 PNG, never stale 448 px.
        let cached = service.sized_thumbnail(&alpha_id, Some(2048)).unwrap();
        let cached_dim = imagesize::blob_size(&cached).unwrap();
        assert_eq!(cached_dim.width.max(cached_dim.height), 2048);
        assert!(is_current_thumbnail_master(&cached));

        // Legacy v2 JPEG (with smr-th2 COM marker) on a >2048px image must
        // automatically migrate to a v3 lossless PNG master.
        let mut legacy_v2 = Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(1024, 683)
            .write_to(&mut legacy_v2, ImageFormat::Jpeg)
            .unwrap();
        let mut legacy_v2 = legacy_v2.into_inner();
        legacy_v2.splice(2..2, b"\xff\xfe\x00\x09smr-th2".iter().copied());
        fs::write(&thumb_path, &legacy_v2).unwrap();
        service.forget_thumbnails([&alpha_id]);
        let migrated_v3 = service.sized_thumbnail(&alpha_id, Some(2048)).unwrap();
        assert!(
            is_current_thumbnail_master(&migrated_v3),
            "legacy smr-th2 JPEG master must migrate to v3 lossless PNG"
        );

        // Opaque PNG whose v3 master is stamped PNG must NOT re-read or
        // re-decode its original after a host restart (fresh Discovery instance).
        let mut opaque_png = Cursor::new(Vec::new());
        image::DynamicImage::new_rgb8(400, 300)
            .write_to(&mut opaque_png, ImageFormat::Png)
            .unwrap();
        let opaque_png = opaque_png.into_inner();
        service
            .stage(
                &opaque_png,
                "https://example.org/opaque.png",
                "test",
                || false,
            )
            .unwrap();
        let opaque_id = digest(&opaque_png);
        let master_bytes = fs::read(service.root.join("thumbnails").join(&opaque_id)).unwrap();
        assert!(is_current_thumbnail_master(&master_bytes));
        // Simulate host restart with an empty in-memory checked set and remove
        // the pending original: serving the thumbnail must fall back cleanly to
        // the stamped v3 master without attempting a migration decode.
        fs::remove_file(service.pending(&opaque_id, "png")).unwrap();
        let restarted = super::tests::service(tmp.path());
        let after_restart = restarted.sized_thumbnail(&opaque_id, Some(512)).unwrap();
        assert!(is_current_thumbnail_master(&after_restart));
    }

    #[test]
    fn discovery_thumbnail_resize_premultiplies_alpha_without_invisible_color_bleed() {
        // Test BOTH <= 2x and > 2x downscale ratios through the single shared
        // linear-light premultiplied-alpha anti-ringed Lanczos3 resampler:
        // opaque red beside fully transparent blue must never bleed blue into the edge.
        for (src_w, src_h, target_side) in [(128u32, 128u32, 64u32), (400u32, 400u32, 128u32)] {
            let mut rgba = image::RgbaImage::new(src_w, src_h);
            for (x, _, px) in rgba.enumerate_pixels_mut() {
                *px = if x < src_w / 2 {
                    image::Rgba([255, 0, 0, 255])
                } else {
                    image::Rgba([0, 0, 255, 0])
                };
            }
            let encoded =
                encode_thumbnail(image::DynamicImage::ImageRgba8(rgba), target_side).unwrap();
            assert_eq!(image::guess_format(&encoded).unwrap(), ImageFormat::Png);
            assert!(is_current_thumbnail_master(&encoded));
            let out = image::load_from_memory(&encoded).unwrap().to_rgba8();
            for px in out.pixels() {
                if px[3] > 0 {
                    assert!(
                        px[2] <= 1,
                        "invisible blue leaked into visible edge for {src_w}x{src_h}->{target_side}: {px:?}"
                    );
                }
            }
        }

        // Linear-light averaging: 50% black / 50% white checkerboard averages
        // to 0.5 linear (~188 sRGB), not gamma-darkened 128 sRGB.
        let mut checker = image::RgbImage::new(256, 256);
        for (x, y, px) in checker.enumerate_pixels_mut() {
            let v = if (x + y) % 2 == 0 { 255 } else { 0 };
            *px = image::Rgb([v, v, v]);
        }
        let down =
            downsample_dynamic_linear_antiring(&image::DynamicImage::ImageRgb8(checker), 64, 64);
        let mid = down.get_pixel(32, 32)[0];
        assert!(
            (184..=192).contains(&mid),
            "linear-light downsample of 50/50 B&W checkerboard should be ~188 sRGB, got {mid}"
        );
    }
    /// A crash after the rejection was logged but before its files were gone.
    #[test]
    fn discovery_logged_rejection_wins_over_files_left_on_disk() {
        let tmp = tempfile::tempdir().unwrap();
        let out = tmp.path().join("out");
        fs::create_dir(&out).unwrap();
        let state = tmp.path().join("state");
        let first = service(&state);
        let ids = staged(&first, &[10, 11]);
        let (rejected, kept) = (&ids[0], &ids[1]);
        let item = first.item(rejected).unwrap();
        first
            .review_index
            .lock()
            .unwrap()
            .append_rejections(
                &first.root,
                [Rejection {
                    request: RejectRequest {
                        session_id: "s".into(),
                        digest: rejected.clone(),
                        request_id: "r".into(),
                    },
                    source_url: item.source_url,
                }],
            )
            .unwrap();
        let refused = |service: &Discovery| {
            assert!(service.approve_into(&out, rejected, "approve").is_err());
            assert_eq!(status(service.open_original(rejected).unwrap_err()), 410);
            assert!(service.sized_thumbnail(rejected, None).is_err());
            assert!(!service.intent(rejected).exists());
            let index = service.review_index.lock().unwrap();
            let page = index.page("", 10, None, ReviewOrder::Newest);
            assert_eq!((page.total, &page.items[0].digest), (1, kept));
        };
        // Already before the restart, while the files are still there.
        assert!(first.pending(rejected, "png").exists());
        refused(&first);
        drop(first);
        let second = service(&state);
        refused(&second);
        assert_eq!(second.pending_count(), 1);
        for file in [
            second.pending(rejected, "png"),
            second.pending(rejected, "json"),
            second.root.join("thumbnails").join(rejected),
        ] {
            assert!(!file.exists(), "{}", file.display());
        }
        assert!(second.approve_into(&out, kept, "approve").unwrap().fresh);
        assert_eq!(out.read_dir().unwrap().count(), 1);
    }
    #[test]
    fn discovery_missing_staging_directory_reads_as_decided() {
        let tmp = tempfile::tempdir().unwrap();
        let service = service(tmp.path());
        let id = staged(&service, &[10]).remove(0);
        fs::remove_file(service.pending(&id, "png")).unwrap();
        assert_eq!(status(service.open_original(&id).unwrap_err()), 410);
        fs::remove_dir_all(service.root.join("pending")).unwrap();
        assert_eq!(status(service.open_original(&id).unwrap_err()), 410);
        let out = tmp.path().join("out");
        fs::create_dir(&out).unwrap();
        let error = service.approve_into(&out, &id, "r").err().unwrap();
        assert!(error.is::<approval::Terminal>(), "{error}");
    }
    fn status(error: anyhow::Error) -> u16 {
        error.downcast_ref::<Refusal>().expect("typed error").status
    }
    #[test]
    fn discovery_original_is_complete_or_already_decided() {
        let tmp = tempfile::tempdir().unwrap();
        let service = service(tmp.path());
        let read = |id: &str| -> Result<Vec<u8>> {
            let (file, length, mime) = service.open_original(id)?;
            assert_eq!(mime, "image/png");
            let mut bytes = vec![];
            file.take(length).read_to_end(&mut bytes)?;
            Ok(bytes)
        };
        for size in 10..30 {
            let id = staged(&service, &[size]).remove(0);
            assert_eq!(read(&id).unwrap(), png(size));
            std::thread::scope(|scope| {
                let reader = scope.spawn(|| read(&id));
                service
                    .reject_one(RejectRequest {
                        session_id: "s".into(),
                        digest: id.clone(),
                        request_id: "r".into(),
                    })
                    .unwrap();
                match reader.join().unwrap() {
                    Ok(bytes) => assert_eq!(bytes, png(size)),
                    Err(error) => assert_eq!(status(error), 410),
                }
            });
            assert_eq!(status(read(&id).unwrap_err()), 410);
        }
        assert_eq!(status(read("../pools").unwrap_err()), 410);
        // An open handle outlives the decision.
        let id = staged(&service, &[40]).remove(0);
        let (mut file, ..) = service.open_original(&id).unwrap();
        let item = service.item(&id).unwrap();
        let large = service.pending(&id, "png");
        File::options()
            .write(true)
            .open(&large)
            .unwrap()
            .set_len(MAX_ORIGINAL_BYTES + 1)
            .unwrap();
        assert_eq!(status(read(&id).unwrap_err()), 413);
        fs::write(&large, png(40)).unwrap();
        service
            .clear(&mut service.review_index.lock().unwrap(), &item)
            .unwrap();
        let mut bytes = vec![];
        file.read_to_end(&mut bytes).unwrap();
        assert_eq!(bytes, png(40));
    }
    #[test]
    fn discovery_aggregate_memory_high_water_and_release() {
        use std::sync::{atomic::AtomicU64, Barrier};
        let gate = DecodeGate::new(MEMORY);
        let barrier = Barrier::new(8);
        let full = Barrier::new(4);
        let high = AtomicU64::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    barrier.wait();
                    let _guard = gate.acquire(64 << 20, &|| false).unwrap();
                    let used = gate.used_bytes();
                    assert!(used <= MEMORY);
                    high.fetch_max(used, Ordering::SeqCst);
                    full.wait();
                });
            }
        });
        assert_eq!(high.load(Ordering::SeqCst), MEMORY);
        assert_eq!(gate.used_bytes(), 0);
        assert!(gate.acquire(MEMORY + 1, &|| false).is_err());
        let _all = gate.acquire(MEMORY, &|| false).unwrap();
        assert!(gate.acquire(1, &|| true).is_err());
    }
    #[cfg(unix)]
    #[test]
    fn discovery_transfer_rejects_escape_and_large_files() {
        let tmp = tempfile::tempdir().unwrap();
        let transfer = Transfer::new(tmp.path()).unwrap();
        let dir = transfer.tmp.path().to_owned();
        let outside = tmp.path().join("outside");
        fs::write(&outside, b"keep").unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("link")).unwrap();
        File::create(dir.join("large"))
            .unwrap()
            .set_len(MAX_ORIGINAL_BYTES + 1)
            .unwrap();
        fs::hard_link(&outside, dir.join("hard")).unwrap();
        for path in [
            "../outside",
            "link",
            "hard",
            "large",
            "/absolute",
            "nested/path",
        ] {
            assert!(transfer
                .read(&TemporaryArtifact {
                    relative_path: path.into()
                })
                .is_err())
        }
        assert_eq!(fs::read(outside).unwrap(), b"keep");
        assert!(dir.join("large").exists() && dir.join("hard").exists());
        drop(transfer);
        assert!(!dir.exists());
        let orphan = Transfer::new(tmp.path()).unwrap().tmp.keep();
        fs::write(orphan.join("lost"), b"data").unwrap();
        sweep_transfers(tmp.path()).unwrap();
        assert!(!orphan.exists());
    }
    #[test]
    fn discovery_video_staging_admits_16k_and_rejects_oversize() {
        check_video_pixels(3840, 2160).unwrap();
        check_video_pixels(7680, 4320).unwrap();
        check_video_pixels(8640, 8640).unwrap();
        check_video_pixels(15_360, 8640).unwrap();
        check_video_pixels(16_384, 8640).unwrap();
        assert!(check_video_pixels(0, 8640).is_err());
        assert!(check_video_pixels(20_000, 10_000).is_err());

        // Exercise real ffprobe + poster verification on a tiny synthetic 16K clip
        // when ffmpeg/ffprobe are available on the machine.
        // MJPEG, because VP9 takes 13 GB of memory for one frame of this size.
        let dir = tempfile::tempdir().unwrap();
        let clip = dir.path().join("16k.mkv");
        let generated = std::process::Command::new("ffmpeg")
            .args([
                "-nostdin",
                "-v",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                "color=c=black:s=15360x8640:r=1:d=1",
                "-frames:v",
                "1",
                "-c:v",
                "mjpeg",
                "-q:v",
                "31",
                "-threads",
                "1",
            ])
            .arg(&clip)
            .status();
        // Without ffmpeg this part is skipped; with it, a clip that cannot be made is a failure.
        let generated = match generated {
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => false,
            status => {
                let status = status.unwrap();
                assert!(
                    status.success(),
                    "ffmpeg could not make the 16K clip: {status}"
                );
                true
            }
        };
        if generated {
            let bytes = fs::read(&clip).unwrap();
            let (w, h, fmt, thumb, _) = verify(&bytes, || false).expect("16K video verifies");
            assert_eq!((w, h, fmt), (15_360, 8640, "mkv"));
            assert!(is_current_thumbnail_master(&thumb));
            let decoded = image::load_from_memory(&thumb).unwrap();
            assert_eq!((decoded.width(), decoded.height()), (2048, 1152));
        }

        // Verify resized video posters preserve linear-light luminance AND true
        // alpha (no gamma-space ffmpeg scaling, no alpha stripping).
        let alpha_png = dir.path().join("alpha_frame.png");
        let mut rgba_src = image::RgbaImage::new(2400, 1200);
        for (x, y, px) in rgba_src.enumerate_pixels_mut() {
            *px = if x < 1200 {
                let v = if (x + y) % 2 == 0 { 255 } else { 0 };
                image::Rgba([v, v, v, 255])
            } else {
                image::Rgba([0, 0, 255, 0])
            };
        }
        rgba_src.save(&alpha_png).unwrap();
        let alpha_clip = dir.path().join("alpha_2400.mkv");
        let alpha_ok = std::process::Command::new("ffmpeg")
            .args(["-nostdin", "-v", "error", "-y", "-loop", "1", "-i"])
            .arg(&alpha_png)
            .args(["-frames:v", "1", "-c:v", "png"])
            .arg(&alpha_clip)
            .status()
            .is_ok_and(|s| s.success());
        if alpha_ok {
            let poster =
                crate::core_builtin::video_poster_sized(&alpha_clip, dir.path(), 600, &|| false)
                    .expect("resized alpha video poster");
            let spatial_plugin_protocol::RepresentationAccess::FilePath { path } = poster.access
            else {
                panic!("expected poster file path");
            };
            let out = image::open(path).unwrap().to_rgba8();
            assert_eq!(out.dimensions(), (600, 300));
            // Left half is 50/50 B&W checkerboard -> linear-light average ~188 sRGB (not 128).
            let mid_lum = out.get_pixel(150, 150)[0];
            assert!(
                (184..=192).contains(&mid_lum),
                "video poster must downscale in linear light (~188 sRGB), got {mid_lum}"
            );
            // Right half stays genuinely transparent (alpha preserved).
            assert_eq!(
                out.get_pixel(450, 150)[3],
                0,
                "resized video poster must preserve alpha transparency"
            );
        }

        // Verify transparent VP9 WebM with a huge 120 KiB stream title tag
        // (> 64 KiB OS pipe buffer) still probes cleanly without deadlocking,
        // selects `libvpx-vp9`, and preserves alpha == 0.
        let alpha_webm = dir.path().join("alpha_vp9.webm");
        let long_title = "T".repeat(120_000);
        let webm_ok = std::process::Command::new("ffmpeg")
            .args(["-nostdin", "-v", "error", "-y", "-loop", "1", "-i"])
            .arg(&alpha_png)
            .args([
                "-frames:v",
                "1",
                "-c:v",
                "libvpx-vp9",
                "-pix_fmt",
                "yuva420p",
                "-auto-alt-ref",
                "0",
                "-crf",
                "10",
                "-b:v",
                "0",
                "-threads",
                "1",
                "-metadata:s:v:0",
                &format!("title={long_title}"),
            ])
            .arg(&alpha_webm)
            .status()
            .is_ok_and(|s| s.success());
        if webm_ok {
            let webm_bytes = fs::read(&alpha_webm).unwrap();
            let (w, h, fmt, thumb, _) =
                verify(&webm_bytes, || false).expect("transparent VP9 WebM verifies");
            assert_eq!((w, h, fmt), (2400, 1200, "webm"));
            assert!(is_current_thumbnail_master(&thumb));
            let out = image::load_from_memory(&thumb).unwrap().to_rgba8();
            assert_eq!(out.dimensions(), (2048, 1024));
            assert_eq!(
                out.get_pixel(1536, 512)[3],
                0,
                "transparent VP9 WebM poster must preserve alpha == 0 via libvpx-vp9 even with >64 KiB stream metadata"
            );
            assert!(
                out.get_pixel(512, 512)[3] >= 250,
                "opaque half of VP9 WebM poster must stay opaque"
            );
        }

        // Unconditionally test the FFmpeg pixel-layout descriptor parser on
        // fixed input (works even when `ffmpeg` is not installed on PATH).
        let parsed = crate::core_builtin::parse_ffmpeg_pix_fmts_table(
            "FLAGS NAME NB_COMPONENTS BITS_PER_PIXEL BIT_DEPTHS\n\
             -----\n\
             IO... yuv420p 3 12 8-8-8\n\
             IO... p410le 3 30 10-10-10\n\
             IO... p416le 3 48 16-16-16\n\
             IO... yuv444p9le 3 27 9-9-9\n\
             IO... rgba64be 4 64 16-16-16-16\n\
             IO... rgb0 3 24 8-8-8\n\
             IO... xv48le 3 48 16-16-16\n\
             I..P. pal8 1 8 8\n\
             IO... gbrapf32le 4 128 32-32-32-32\n",
        );
        assert_eq!(parsed.get("yuv420p"), Some(&2));
        assert_eq!(parsed.get("p410le"), Some(&6));
        assert_eq!(parsed.get("p416le"), Some(&6));
        assert_eq!(parsed.get("yuv444p9le"), Some(&6));
        assert_eq!(parsed.get("rgba64be"), Some(&8));
        assert_eq!(parsed.get("rgb0"), Some(&4));
        assert_eq!(parsed.get("xv48le"), Some(&8));
        assert_eq!(parsed.get("pal8"), Some(&2));
        assert_eq!(parsed.get("gbrapf32le"), Some(&16));

        // Live FFmpeg descriptor & RSS estimate checks run only when `ffmpeg`
        // is available on PATH (otherwise `source_frame_bytes_per_pixel` falls
        // back conservatively to 8 B/px).
        if generated {
            assert_eq!(
                crate::core_builtin::source_frame_bytes_per_pixel(Some("p410le")),
                6
            );
            assert_eq!(
                crate::core_builtin::source_frame_bytes_per_pixel(Some("p416le")),
                6
            );
            assert_eq!(
                crate::core_builtin::source_frame_bytes_per_pixel(Some("yuv444p9le")),
                6
            );
            assert!(
                crate::core_builtin::estimated_video_poster_bytes(
                    7680,
                    4320,
                    2048,
                    Some("yuv420p"),
                    false,
                ) > MEMORY
                    && crate::core_builtin::estimated_video_poster_bytes(
                        16_384,
                        9_216,
                        2048,
                        Some("yuv420p"),
                        false,
                    ) <= crate::core_builtin::VIDEO_POSTER_MEMORY
                    && crate::core_builtin::estimated_video_poster_bytes(
                        16_384,
                        9_216,
                        2048,
                        Some("rgba64be"),
                        true,
                    ) > crate::core_builtin::VIDEO_POSTER_MEMORY,
                "video poster estimates must admit 16K yuv420p while rejecting 16K rgba64be above VIDEO_POSTER_MEMORY"
            );
        }
    }

    #[test]
    fn discovery_16bit_png_stage_and_shrink_to_1024_succeeds() {
        // A 2048x2048 RGBA16 PNG is preserved directly as the v3 master, so a
        // 1024px Review thumbnail request must reserve the decoder's actual
        // 32 MiB RGBA16 output buffer instead of assuming 4 bytes/px.
        let mut img = image::ImageBuffer::<image::Rgba<u16>, Vec<u16>>::new(2048, 2048);
        for (x, y, px) in img.enumerate_pixels_mut() {
            *px = if x < 1024 {
                let v = if (x + y) % 2 == 0 { u16::MAX } else { 0 };
                image::Rgba([v, v, v, u16::MAX])
            } else {
                image::Rgba([0, 0, u16::MAX, 0])
            };
        }
        let mut raw_png = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba16(img)
            .write_to(&mut raw_png, ImageFormat::Png)
            .unwrap();
        let bytes = raw_png.into_inner();
        let (w, h, ext, master, _) =
            verify(&bytes, || false).expect("2048x2048 RGBA16 PNG stages cleanly");
        assert_eq!((w, h, ext), (2048, 2048, "png"));
        assert!(is_current_thumbnail_master(&master));

        let shrunk = shrink(master, 1024).expect(
            "shrinking 2048x2048 RGBA16 master to 1024px must succeed without InsufficientMemory",
        );
        let decoded = image::load_from_memory(&shrunk).unwrap().to_rgba8();
        assert_eq!(decoded.dimensions(), (1024, 1024));
        let mid_lum = decoded.get_pixel(256, 512)[0];
        assert!(
            (184..=192).contains(&mid_lum),
            "16-bit PNG shrink must stay linear-light (~188 sRGB), got {mid_lum}"
        );
        assert_eq!(
            decoded.get_pixel(768, 512)[3],
            0,
            "16-bit PNG shrink must preserve transparency"
        );
    }
}
