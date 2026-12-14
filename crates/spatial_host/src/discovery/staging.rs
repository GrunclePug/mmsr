use super::*;
use image::{ImageFormat, ImageReader};
use std::{io::Cursor, sync::Condvar};
const MEMORY: u64 = 256 << 20;
const MAX_PIXELS: u64 = 50_000_000;
static DECODE: DecodeGate = DecodeGate(Mutex::new(0), Condvar::new());
struct DecodeGate(Mutex<u64>, Condvar);
struct Reservation<'a> {
    gate: &'a DecodeGate,
    weight: u64,
}
impl DecodeGate {
    fn acquire(&self, weight: u64, cancel: &impl Fn() -> bool) -> Result<Reservation<'_>> {
        ensure!(weight <= MEMORY, "Image exceeds decode memory limit");
        let mut used = self.0.lock().unwrap();
        loop {
            ensure!(!cancel(), "Cancelled");
            if *used <= MEMORY - weight {
                *used += weight;
                return Ok(Reservation { gate: self, weight });
            }
            used = self
                .1
                .wait_timeout(used, Duration::from_millis(50))
                .unwrap()
                .0;
        }
    }
}
impl Drop for Reservation<'_> {
    fn drop(&mut self) {
        *self.gate.0.lock().unwrap() -= self.weight;
        self.gate.1.notify_all();
    }
}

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

fn verify(bytes: &[u8], cancel: impl Fn() -> bool) -> Result<(u32, u32, &'static str, Vec<u8>)> {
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
    let weight = working + (12 << 20);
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
    limits.max_alloc = Some(weight);
    reader.limits(limits);
    let decoded = reader.decode()?;
    let (w, h) = (decoded.width(), decoded.height());
    ensure!(
        w as usize == size.width && h as usize == size.height && !cancel(),
        "Image size mismatch or cancellation"
    );
    let mut thumb = Cursor::new(Vec::new());
    decoded
        .thumbnail(448, 448)
        .to_rgb8()
        .write_to(&mut thumb, ImageFormat::Jpeg)?;
    ensure!(
        thumb.get_ref().len() as u64 <= MAX_PREVIEW_BYTES,
        "Thumbnail too large"
    );
    Ok((w, h, ext, thumb.into_inner()))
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
struct Rejection {
    #[serde(flatten)]
    request: RejectRequest,
    #[serde(default)]
    source_url: String,
}

#[derive(Default)]
pub(super) struct ReviewIndex {
    pub pending: BTreeMap<String, ReviewItem>,
    bytes: u64,
    rejected: BTreeSet<String>,
    seen: BTreeSet<[u8; 32]>,
    error: Option<String>,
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
    fn restore(&mut self, root: &Path) -> Result<()> {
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
                            && matches!(item.format.as_str(), "jpg" | "png" | "webp")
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
    pub fn capacity(&self, extra: u64) -> Result<()> {
        if let Some(error) = &self.error {
            anyhow::bail!("Discovery index unavailable: {error}")
        }
        ensure!(
            self.pending.len() < MAX_PENDING && self.bytes + extra <= MAX_STAGED_BYTES,
            "Review queue full. Approve or reject images to continue."
        );
        Ok(())
    }
    fn page(&self, cursor: &str, limit: usize) -> ReviewPage {
        use std::ops::Bound::{Excluded, Unbounded};
        let mut rows = self.pending.range::<str, _>((Excluded(cursor), Unbounded));
        let items: Vec<_> = rows
            .by_ref()
            .take(limit.clamp(1, 100))
            .map(|(_, item)| item.clone())
            .collect();
        let next_cursor = rows
            .next()
            .and_then(|_| items.last().map(|i| i.digest.clone()));
        ReviewPage { items, next_cursor }
    }
}
impl Discovery {
    pub(super) fn seen(&self, url: &str) -> bool {
        self.review_index
            .lock()
            .unwrap()
            .seen
            .contains(&url_key(url))
    }
    pub(super) fn stage(
        &self,
        bytes: &[u8],
        url: &str,
        plugin: &str,
        cancel: impl Fn() -> bool,
    ) -> Result<bool> {
        let id = digest(bytes);
        let lock = self.candidate_lock(&id);
        let _candidate = lock.lock().unwrap();
        ensure!(!cancel(), "Cancelled");
        {
            let index = self.review_index.lock().unwrap();
            index.capacity(bytes.len() as u64)?;
            if self.pending(&id, "json").try_exists()?
                || self.provenance(&id).try_exists()?
                || index.rejected.contains(&id)
            {
                return Ok(false);
            }
        }
        let (width, height, format, thumb) = verify(bytes, &cancel)?;
        ensure!(!cancel(), "Cancelled");
        let item = ReviewItem {
            digest: id.clone(),
            source_url: canonical(url),
            plugin_id: plugin.into(),
            width,
            height,
            format: format.into(),
            bytes: bytes.len() as u64,
            score: None,
        };
        let mut index = self.review_index.lock().unwrap();
        index.capacity(item.bytes)?;
        ensure!(!cancel(), "Cancelled");
        let original = self.pending(&id, format);
        let thumbnail = self.root.join("thumbnails").join(&id);
        let metadata = self.pending(&id, "json");
        let result = atomic(&original, bytes)
            .and_then(|_| atomic(&thumbnail, &thumb))
            .and_then(|_| save(&metadata, &item));
        if result.is_ok() || metadata.try_exists()? {
            index.insert(item);
            self.pending.store(index.pending.len(), Ordering::Release);
        } else {
            let _ = fs::remove_file(original);
            let _ = fs::remove_file(thumbnail);
        }
        result.map(|()| true)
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
            item.digest == id && matches!(item.format.as_str(), "jpg" | "png" | "webp"),
            "Invalid review metadata"
        );
        Ok(item)
    }
    pub(super) fn clear(&self, item: &ReviewItem) -> Result<()> {
        let mut index = self.review_index.lock().unwrap();
        let id = &item.digest;
        for path in [
            self.pending(id, &item.format),
            self.root.join("thumbnails").join(id),
            self.pending(id, "json"),
        ] {
            if path.try_exists()? {
                fs::remove_file(path)?;
            }
        }
        if let Some(removed) = index.pending.remove(id) {
            index.bytes -= removed.bytes;
        }
        self.pending.store(index.pending.len(), Ordering::Release);
        sync_dir(&self.root.join("pending"))
    }
    pub fn review(
        &self,
        sessions: &Sessions,
        id: &str,
        cursor: &str,
        limit: usize,
    ) -> Result<ReviewPage> {
        sessions.discovery_context(id)?;
        let index = self.review_index.lock().unwrap();
        if let Some(error) = &index.error {
            anyhow::bail!("Discovery index unavailable: {error}")
        }
        Ok(index.page(cursor, limit))
    }
    pub fn thumbnail(&self, sessions: &Sessions, id: &str, digest: &str) -> Result<Vec<u8>> {
        sessions.discovery_context(id)?;
        self.item(digest)?;
        let mut bytes = vec![];
        File::open(self.root.join("thumbnails").join(digest))?
            .take(MAX_PREVIEW_BYTES + 1)
            .read_to_end(&mut bytes)?;
        ensure!(bytes.len() as u64 <= MAX_PREVIEW_BYTES, "Preview too large");
        Ok(bytes)
    }
    pub fn reject(&self, sessions: &Sessions, req: RejectRequest) -> Result<ReviewDecision> {
        sessions.discovery_context(&req.session_id)?;
        let lock = self.candidate_lock(&req.digest);
        let _candidate = lock.lock().unwrap();
        ensure!(
            valid_digest(&req.digest) && !req.request_id.is_empty(),
            "Invalid rejection"
        );
        ensure!(
            !self.intent(&req.digest).try_exists()?,
            "Approval in progress"
        );
        let mut index = self.review_index.lock().unwrap();
        if let Some(error) = &index.error {
            anyhow::bail!("Discovery index unavailable: {error}")
        }
        if !index.rejected.contains(&req.digest) {
            use std::io::{Seek, SeekFrom};
            let item = self.item(&req.digest)?;
            let mut file = File::options()
                .create(true)
                .read(true)
                .write(true)
                .open(self.root.join("rejected.jsonl"))?;
            let prev_len = file.metadata()?.len();
            file.seek(SeekFrom::End(0))?;
            let record = Rejection {
                request: req.clone(),
                source_url: item.source_url,
            };
            let line = format!("{}\n", serde_json::to_string(&record)?);
            if let Err(err) = file
                .write_all(line.as_bytes())
                .and_then(|()| file.sync_all())
            {
                let _ = file.set_len(prev_len);
                let _ = file.sync_all();
                return Err(err.into());
            }
            index.rejected.insert(req.digest.clone());
        }
        drop(index);
        if self.pending(&req.digest, "json").try_exists()? {
            self.clear(&self.item(&req.digest)?)?
        }
        Ok(ReviewDecision {
            digest: req.digest,
            path: None,
        })
    }
}

#[cfg(test)]
mod tests {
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
            let (w, h, _, thumb) = verify(&bytes, || false).unwrap();
            assert_eq!((w, h), (32, 22));
            assert_eq!(image::guess_format(&thumb).unwrap(), ImageFormat::Jpeg);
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
        assert_eq!(*DECODE.0.lock().unwrap(), 0);
        let mut invalid = encoded(ImageFormat::Png);
        invalid[32] ^= 1; // bad IHDR checksum, after reservation
        assert!(verify(&invalid, || false).is_err());
        assert_eq!(*DECODE.0.lock().unwrap(), 0);
        let webp = include_bytes!("../../tests/data/discovery/still.webp");
        let (w, h, ..) = verify(webp, || false).unwrap();
        assert_eq!((w, h), (8000, 6000));
        eprintln!("WebP peak {} bytes", peak());
        assert!(peak() <= MEMORY);
        assert_eq!(*DECODE.0.lock().unwrap(), 0);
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
                score: None,
            };
            let path = root.join(kind).join(format!("{id}.json"));
            if kind == "pending" {
                save(&path, &item).unwrap()
            } else {
                save(&path, &serde_json::json!({"item":item})).unwrap()
            }
        }
        let mut index = ReviewIndex::load(root);
        assert!(index.error.is_none());
        assert_eq!(fs::read_to_string(&log).unwrap(), format!("{line}\n"));
        for path in ["b", "c", "d", "rejected"] {
            assert!(index
                .seen
                .contains(&url_key(&format!("https://example.org/{path}"))));
        }
        fs::remove_dir_all(root.join("pending")).unwrap();
        let page = index.page("", 1);
        assert_eq!(page.items[0].digest, "b".repeat(64));
        let second = index.page(&page.next_cursor.unwrap(), 1);
        assert_eq!(second.items[0].digest, "c".repeat(64));
        assert!(second.next_cursor.is_none());
        index.bytes = MAX_STAGED_BYTES;
        assert!(index.capacity(1).is_err());
        index.bytes = 0;
        for n in 2..MAX_PENDING {
            index.pending.insert(n.to_string(), page.items[0].clone());
        }
        assert!(index.capacity(1).is_err());
    }

    #[test]
    fn discovery_aggregate_memory_high_water_and_release() {
        use std::sync::{atomic::AtomicU64, Barrier};
        let gate = DecodeGate(Mutex::new(0), Condvar::new());
        let barrier = Barrier::new(8);
        let full = Barrier::new(4);
        let high = AtomicU64::new(0);
        std::thread::scope(|s| {
            for _ in 0..8 {
                s.spawn(|| {
                    barrier.wait();
                    let _guard = gate.acquire(64 << 20, &|| false).unwrap();
                    let used = *gate.0.lock().unwrap();
                    assert!(used <= MEMORY);
                    high.fetch_max(used, Ordering::SeqCst);
                    full.wait();
                });
            }
        });
        assert_eq!(high.load(Ordering::SeqCst), MEMORY);
        assert_eq!(*gate.0.lock().unwrap(), 0);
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
}
