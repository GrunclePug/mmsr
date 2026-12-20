//! The colors of every item in the catalog, at 16 by 16 cells each.
//!
//! A morph needs them for the whole catalog, of which the viewer only ever
//! loads a small part. Reading the rest can take minutes, so it happens on a
//! few threads of its own, smallest file first, and what was read is kept on
//! disk for the next time.

use std::{
    collections::{HashMap, HashSet},
    fs, io,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicUsize, Ordering},
        Arc, Mutex, MutexGuard, PoisonError,
    },
    time::{Duration, Instant, SystemTime, UNIX_EPOCH},
};

use bevy::prelude::{warn, UVec2};
use crossbeam_channel::{Receiver, Sender};
use spatial_morph::{Thumbnail, THUMBNAIL_CELLS};

use crate::{
    background_work::CancelToken,
    image_loading::BillboardPoint,
    kind_tile::{render_tile, TileFace},
    media_decode::{decode_video_still, open_image_file, DecodedImage},
};

/// How often what was read so far is saved.
const SAVE_INTERVAL: Duration = Duration::from_secs(60);
/// Pictures remembered before the ones this run did not ask for are dropped.
/// Each takes about 900 bytes.
const MAX_CACHED: usize = 200_000;
const PAUSE_POLL: Duration = Duration::from_millis(50);
const VIDEO_STILL_SIDE: u32 = 256;
const CACHE_HEADER: &[u8] = b"spatial-viewer thumbnails 1\n";

/// What an item is drawn from, and the name its colors are known under.
#[derive(Clone, Debug)]
pub(super) struct Face {
    pub key: Arc<str>,
    media_rev: u64,
    source: FaceSource,
}

#[derive(Clone, Debug, PartialEq)]
enum FaceSource {
    Image(Arc<str>),
    Video(Arc<str>),
    Card(TileFace),
}

impl FaceSource {
    fn of(point: &BillboardPoint) -> Option<Self> {
        if !point.is_decodable() {
            return None;
        }
        if let Some(card) = &point.tile {
            return Some(Self::Card(card.clone()));
        }
        let path = point.display_face_path.clone()?;
        Some(if point.decodes_video_still() {
            Self::Video(path)
        } else {
            Self::Image(path)
        })
    }
}

impl Face {
    /// `None` for an item that has no picture.
    pub(super) fn of(point: &BillboardPoint) -> Option<Self> {
        let source = FaceSource::of(point)?;
        Some(Self {
            key: format!("{} {source:?}", point.media_rev).into(),
            media_rev: point.media_rev,
            source,
        })
    }

    /// Whether this is still what the item shows.
    pub(super) fn is_of(&self, point: &BillboardPoint) -> bool {
        self.media_rev == point.media_rev
            && FaceSource::of(point).is_some_and(|source| source == self.source)
    }

    fn file(&self) -> Option<&str> {
        match &self.source {
            FaceSource::Image(path) | FaceSource::Video(path) => Some(path),
            FaceSource::Card(_) => None,
        }
    }

    /// Its pixels, where a video's are at most `video_side` along the longest
    /// side.
    pub(super) fn decode(&self, video_side: u32) -> anyhow::Result<(Vec<u8>, UVec2)> {
        Ok(match &self.source {
            FaceSource::Image(path) => {
                let picture = open_image_file(Path::new(&**path))?;
                let size = UVec2::from(picture.dimensions());
                (picture.into_raw(), size)
            }
            FaceSource::Video(path) => {
                content_of(&decode_video_still(Path::new(&**path), 0.0, video_side)?)
            }
            FaceSource::Card(card) => content_of(&render_tile(card)),
        })
    }

    fn thumbnail(&self) -> Option<Thumbnail> {
        let (rgba, size) = self.decode(VIDEO_STILL_SIDE).ok()?;
        Thumbnail::from_rgba(&rgba, size.x as usize, size.y as usize)
    }
}

/// The picture itself, without the square it was letterboxed into.
pub(super) fn content_of(image: &DecodedImage) -> (Vec<u8>, UVec2) {
    let stride = image.side as usize * 4;
    let content = image.content;
    let rgba = (content.min.y..content.max.y)
        .flat_map(|row| {
            let start = row as usize * stride;
            &image.rgba[start + content.min.x as usize * 4..start + content.max.x as usize * 4]
        })
        .copied()
        .collect();
    (rgba, content.size())
}

/// Colors read so far, and the threads reading more.
#[derive(Default)]
pub(super) struct Thumbnails {
    /// `None` for a picture that cannot be read.
    known: HashMap<Arc<str>, Option<Arc<Thumbnail>>>,
    /// How many faces were last asked for.
    wanted: usize,
    reading: Option<Reading>,
    cache: Arc<Cache>,
}

struct Reading {
    unread: HashSet<Arc<str>>,
    results: Receiver<(Arc<str>, Option<Arc<Thumbnail>>)>,
    cancelled: CancelToken,
    paused: Arc<AtomicBool>,
}

impl Drop for Reading {
    fn drop(&mut self) {
        self.cancelled.cancel();
    }
}

impl Thumbnails {
    /// Reads whichever of `faces` are not known yet, instead of what was being
    /// read before.
    pub(super) fn read(&mut self, faces: impl IntoIterator<Item = Face>) {
        self.receive();
        let faces: HashMap<Arc<str>, Face> = faces
            .into_iter()
            .map(|face| (face.key.clone(), face))
            .collect();
        self.wanted = faces.len();
        let unread: HashMap<Arc<str>, Face> = faces
            .into_iter()
            .filter(|(key, _)| !self.known.contains_key(key))
            .collect();
        let unread_keys: HashSet<Arc<str>> = unread.keys().cloned().collect();
        if self
            .reading
            .as_ref()
            .is_some_and(|reading| reading.unread == unread_keys)
        {
            return;
        }
        if unread.is_empty() {
            self.reading = None;
            return;
        }
        let (sender, results) = crossbeam_channel::unbounded();
        let cancelled = CancelToken::new();
        let paused = Arc::new(AtomicBool::new(false));
        let reader = Reader {
            cache: self.cache.clone(),
            results: sender,
            cancelled: cancelled.clone(),
            paused: paused.clone(),
        };
        std::thread::spawn(move || reader.run(unread.into_values().collect()));
        self.reading = Some(Reading {
            unread: unread_keys,
            results,
            cancelled,
            paused,
        });
    }

    /// Takes in what was read since the last call.
    pub(super) fn receive(&mut self) {
        let Some(reading) = &mut self.reading else {
            return;
        };
        loop {
            match reading.results.try_recv() {
                Ok((key, thumbnail)) => {
                    reading.unread.remove(&key);
                    self.known.insert(key, thumbnail);
                }
                Err(crossbeam_channel::TryRecvError::Empty) => return,
                Err(crossbeam_channel::TryRecvError::Disconnected) => break,
            }
        }
        self.reading = None;
    }

    /// Faces read, and how many were asked for.
    pub(super) fn progress(&self) -> (usize, usize) {
        let unread = self
            .reading
            .as_ref()
            .map_or(0, |reading| reading.unread.len());
        (self.wanted - unread, self.wanted)
    }

    pub(super) fn is_reading(&self) -> bool {
        self.reading.is_some()
    }

    /// Holds reading back while something more urgent needs the disk.
    pub(super) fn set_paused(&self, paused: bool) {
        if let Some(reading) = &self.reading {
            reading.paused.store(paused, Ordering::Relaxed);
        }
    }

    pub(super) fn shared(&self, key: &str) -> Option<Arc<Thumbnail>> {
        self.known.get(key)?.clone()
    }

    /// The outer `None` means not read yet; the inner one, unreadable.
    pub(super) fn get(&self, key: &str) -> Option<Option<&Thumbnail>> {
        self.known.get(key).map(Option::as_deref)
    }

    #[cfg(test)]
    pub(super) fn with_cache_file(file: PathBuf) -> Self {
        Self {
            cache: Arc::new(Cache {
                file: Some(file),
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[cfg(test)]
    pub(super) fn insert(&mut self, key: Arc<str>, thumbnail: Thumbnail) {
        self.known.insert(key, Some(Arc::new(thumbnail)));
    }
}

/// Runs on a thread of its own until everything is read or it is cancelled.
struct Reader {
    cache: Arc<Cache>,
    results: Sender<(Arc<str>, Option<Arc<Thumbnail>>)>,
    cancelled: CancelToken,
    paused: Arc<AtomicBool>,
}

impl Reader {
    fn run(self, faces: Vec<Face>) {
        self.cache.load();
        let unreadable = AtomicUsize::new(0);
        let mut unread: Vec<(Face, Option<FileVersion>)> = Vec::new();
        for face in faces {
            if self.cancelled.is_cancelled() {
                return;
            }
            let version = face.file().map(|file| FileVersion::of(Path::new(file)));
            match version {
                Some(Err(_)) => {
                    unreadable.fetch_add(1, Ordering::Relaxed);
                    let _ = self.results.send((face.key, None));
                }
                Some(Ok(version)) => {
                    let file = face.file().unwrap_or_default();
                    match self.cache.get(file, version) {
                        Some(thumbnail) => {
                            let _ = self.results.send((face.key, Some(thumbnail)));
                        }
                        None => unread.push((face, Some(version))),
                    }
                }
                None => unread.push((face, None)),
            }
        }
        // The colors of most of the catalog arrive long before the largest
        // files do. Ties are broken by name so the order is always the same.
        unread.sort_by(|(left, left_version), (right, right_version)| {
            let bytes = |version: &Option<FileVersion>| version.map_or(0, |version| version.bytes);
            bytes(left_version)
                .cmp(&bytes(right_version))
                .then_with(|| left.key.cmp(&right.key))
        });

        let workers = std::thread::available_parallelism()
            .map_or(2, |threads| threads.get() / 4)
            .clamp(2, 8)
            .min(unread.len());
        let next = AtomicUsize::new(0);
        std::thread::scope(|scope| {
            let running: Vec<_> = (0..workers)
                .map(|_| scope.spawn(|| self.read_faces(&unread, &next, &unreadable)))
                .collect();
            let mut saved_at = Instant::now();
            while running.iter().any(|worker| !worker.is_finished()) {
                std::thread::sleep(PAUSE_POLL);
                if saved_at.elapsed() >= SAVE_INTERVAL {
                    self.cache.save();
                    saved_at = Instant::now();
                }
            }
        });
        if !unread.is_empty() {
            self.cache.save();
        }
        let unreadable = unreadable.into_inner();
        if unreadable > 0 {
            warn!("{unreadable} pictures could not be read and morph without their colors");
        }
    }

    fn read_faces(
        &self,
        faces: &[(Face, Option<FileVersion>)],
        next: &AtomicUsize,
        unreadable: &AtomicUsize,
    ) {
        while let Some((face, version)) = faces.get(next.fetch_add(1, Ordering::Relaxed)) {
            while self.paused.load(Ordering::Relaxed) && !self.cancelled.is_cancelled() {
                std::thread::sleep(PAUSE_POLL);
            }
            if self.cancelled.is_cancelled() {
                return;
            }
            let thumbnail = face.thumbnail().map(Arc::new);
            if thumbnail.is_none() {
                unreadable.fetch_add(1, Ordering::Relaxed);
            }
            if let (Some(thumbnail), Some(file), Some(version)) = (&thumbnail, face.file(), version)
            {
                self.cache.insert(file, *version, thumbnail.clone());
            }
            let _ = self.results.send((face.key.clone(), thumbnail));
        }
    }
}

/// Tells whether a file is still the one that was read.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FileVersion {
    bytes: u64,
    modified_nanos: u64,
}

impl FileVersion {
    fn of(file: &Path) -> io::Result<Self> {
        let metadata = fs::metadata(file)?;
        let modified = metadata.modified().unwrap_or(SystemTime::UNIX_EPOCH);
        Ok(Self {
            bytes: metadata.len(),
            modified_nanos: modified
                .duration_since(UNIX_EPOCH)
                .map_or(0, |elapsed| elapsed.as_nanos() as u64),
        })
    }
}

/// Thumbnails by file, kept on disk between runs.
struct Cache {
    /// `None` when the platform has no place for caches.
    file: Option<PathBuf>,
    /// `None` until loaded.
    entries: Mutex<Option<HashMap<Arc<str>, CacheEntry>>>,
}

struct CacheEntry {
    version: FileVersion,
    thumbnail: Arc<Thumbnail>,
    /// Asked for or read in this run.
    used: bool,
}

impl Default for Cache {
    fn default() -> Self {
        Self {
            file: dirs::cache_dir()
                .map(|directory| directory.join("spatial_viewer").join("thumbnails.bin")),
            entries: Mutex::default(),
        }
    }
}

impl Cache {
    fn lock(&self) -> MutexGuard<'_, Option<HashMap<Arc<str>, CacheEntry>>> {
        self.entries.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn load(&self) {
        let mut entries = self.lock();
        if entries.is_none() {
            let contents = self
                .file
                .as_deref()
                .and_then(|file| fs::read(file).ok())
                .unwrap_or_default();
            *entries = Some(parse_cache(&contents));
        }
    }

    fn get(&self, file: &str, version: FileVersion) -> Option<Arc<Thumbnail>> {
        let mut entries = self.lock();
        let entry = entries.as_mut()?.get_mut(file)?;
        entry.used = true;
        (entry.version == version).then(|| entry.thumbnail.clone())
    }

    fn insert(&self, file: &str, version: FileVersion, thumbnail: Arc<Thumbnail>) {
        self.lock().get_or_insert_default().insert(
            file.into(),
            CacheEntry {
                version,
                thumbnail,
                used: true,
            },
        );
    }

    fn save(&self) {
        let Some(file) = &self.file else {
            return;
        };
        // Held until the file is written, so that the last one written is also
        // the latest.
        let mut entries = self.lock();
        let Some(entries) = entries.as_mut() else {
            return;
        };
        if entries.len() > MAX_CACHED {
            entries.retain(|_, entry| entry.used);
        }
        if let Err(error) = replace_file(file, &serialize_cache(entries)) {
            warn!("could not save {}: {error}", file.display());
        }
    }
}

fn serialize_cache(entries: &HashMap<Arc<str>, CacheEntry>) -> Vec<u8> {
    let mut contents = CACHE_HEADER.to_vec();
    for (file, entry) in entries {
        contents.extend((file.len() as u32).to_le_bytes());
        contents.extend(file.as_bytes());
        contents.extend(entry.version.bytes.to_le_bytes());
        contents.extend(entry.version.modified_nanos.to_le_bytes());
        contents.extend(entry.thumbnail.0.as_flattened());
    }
    contents
}

/// Reads as many whole entries as there are; a damaged file just costs reading
/// the rest again.
fn parse_cache(contents: &[u8]) -> HashMap<Arc<str>, CacheEntry> {
    fn take<'a>(rest: &mut &'a [u8], count: usize) -> Option<&'a [u8]> {
        let (taken, remaining) = rest.split_at_checked(count)?;
        *rest = remaining;
        Some(taken)
    }
    fn entry(rest: &mut &[u8]) -> Option<(Arc<str>, CacheEntry)> {
        let length = u32::from_le_bytes(take(rest, 4)?.try_into().ok()?);
        let file = std::str::from_utf8(take(rest, length as usize)?).ok()?;
        let version = FileVersion {
            bytes: u64::from_le_bytes(take(rest, 8)?.try_into().ok()?),
            modified_nanos: u64::from_le_bytes(take(rest, 8)?.try_into().ok()?),
        };
        let mut thumbnail = Thumbnail::flat([0; 3]);
        thumbnail
            .0
            .as_flattened_mut()
            .copy_from_slice(take(rest, THUMBNAIL_CELLS * 3)?);
        let entry = CacheEntry {
            version,
            thumbnail: Arc::new(thumbnail),
            used: false,
        };
        Some((file.into(), entry))
    }
    let Some(mut rest) = contents.strip_prefix(CACHE_HEADER) else {
        return HashMap::new();
    };
    std::iter::from_fn(|| entry(&mut rest)).collect()
}

/// Writes beside the file, then moves the result over it, so neither a crash
/// nor a second viewer leaves half a file.
fn replace_file(file: &Path, contents: &[u8]) -> io::Result<()> {
    if let Some(directory) = file.parent() {
        fs::create_dir_all(directory)?;
    }
    let staging = file.with_extension(format!("{}.saving", std::process::id()));
    fs::write(&staging, contents)?;
    fs::rename(&staging, file)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_all(thumbnails: &mut Thumbnails, faces: &[Face]) {
        thumbnails.read(faces.iter().cloned());
        let started = Instant::now();
        while thumbnails.is_reading() {
            thumbnails.receive();
            assert!(started.elapsed() < Duration::from_secs(20), "reading hung");
            std::thread::sleep(Duration::from_millis(5));
        }
    }

    fn image_face(path: &Path) -> Face {
        Face {
            key: path.to_string_lossy().into(),
            media_rev: 0,
            source: FaceSource::Image(path.to_string_lossy().into()),
        }
    }

    #[test]
    fn colors_are_read_once_and_again_only_when_the_file_changes() {
        let directory = std::env::temp_dir().join(format!("morph_cache_{}", std::process::id()));
        fs::create_dir_all(&directory).unwrap();
        let cache = directory.join("cache.bin");
        let picture = directory.join("picture.png");
        let broken = directory.join("broken.png");
        image::RgbaImage::from_pixel(40, 20, image::Rgba([200, 10, 30, 255]))
            .save(&picture)
            .unwrap();
        fs::write(&broken, b"not a picture").unwrap();
        let faces = [
            image_face(&picture),
            image_face(&broken),
            image_face(&directory.join("missing.png")),
        ];
        let color = |thumbnails: &Thumbnails, index: usize| {
            thumbnails
                .get(&faces[index].key)
                .expect("every face is settled")
                .map(|thumbnail| thumbnail.0[0])
        };

        let mut first = Thumbnails::with_cache_file(cache.clone());
        read_all(&mut first, &faces);
        assert_eq!(color(&first, 0), Some([200, 10, 30]));
        assert_eq!(color(&first, 1), None);
        assert_eq!(color(&first, 2), None);

        // Same length and time, other contents: only the cache can still
        // answer with the old color.
        let modified = fs::metadata(&picture).unwrap().modified().unwrap();
        let length = fs::metadata(&picture).unwrap().len();
        fs::write(&picture, vec![0; length as usize]).unwrap();
        let file = fs::File::options().write(true).open(&picture).unwrap();
        file.set_modified(modified).unwrap();
        let mut second = Thumbnails::with_cache_file(cache.clone());
        read_all(&mut second, &faces);
        assert_eq!(color(&second, 0), Some([200, 10, 30]));

        file.set_modified(modified + Duration::from_secs(5))
            .unwrap();
        let mut third = Thumbnails::with_cache_file(cache);
        read_all(&mut third, &faces);
        assert_eq!(color(&third, 0), None);
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn saving_from_several_threads_loses_nothing() {
        let directory = std::env::temp_dir().join(format!("morph_savers_{}", std::process::id()));
        let cache = Cache {
            file: Some(directory.join("cache.bin")),
            ..Default::default()
        };
        let version = FileVersion {
            bytes: 1,
            modified_nanos: 2,
        };
        let insert = |file: String| {
            cache.insert(&file, version, Arc::new(Thumbnail::flat([0; 3])));
        };
        // Enough to write that two savers are at it at the same time.
        const BEFORE: usize = 5000;
        (0..BEFORE).for_each(|index| insert(format!("before {index}")));
        for round in 1..=20 {
            std::thread::scope(|scope| {
                for thread in 0..4 {
                    let (insert, cache) = (&insert, &cache);
                    scope.spawn(move || {
                        insert(format!("{round} {thread}"));
                        cache.save();
                    });
                }
            });
            let saved = parse_cache(&fs::read(directory.join("cache.bin")).unwrap());
            assert_eq!(saved.len(), BEFORE + round * 4);
        }
        fs::remove_dir_all(&directory).unwrap();
    }

    #[test]
    fn a_damaged_cache_keeps_its_whole_entries() {
        let entries: HashMap<Arc<str>, CacheEntry> = (0u8..20)
            .map(|index| {
                let entry = CacheEntry {
                    version: FileVersion {
                        bytes: u64::from(index),
                        modified_nanos: 7,
                    },
                    thumbnail: Arc::new(Thumbnail::flat([index; 3])),
                    used: true,
                };
                (format!("/pictures/é{index}.png").into(), entry)
            })
            .collect();
        let contents = serialize_cache(&entries);
        assert_eq!(parse_cache(&contents).len(), 20);
        for length in 0..contents.len() {
            let parsed = parse_cache(&contents[..length]);
            assert!(parsed.len() < 20);
            for (file, entry) in &parsed {
                assert_eq!(entry.thumbnail, entries[file].thumbnail);
                assert_eq!(entry.version, entries[file].version);
            }
        }
        let mut garbage = CACHE_HEADER.to_vec();
        garbage.extend([0xff; 64]);
        assert!(parse_cache(&garbage).is_empty());
        assert!(parse_cache(b"something else").is_empty());
    }

    #[cfg(unix)]
    #[test]
    fn hanging_video_still_completes_reading_and_marks_video_unreadable() {
        use crate::ffmpeg_pipe::test_support::{
            assert_single_pid_reaped, write_hanging_stand_in, TempDirGuard,
        };
        use crate::media_decode::VideoStillFfmpegGuard;

        let dir = TempDirGuard::new("morph_hanging_video");
        let directory = dir.path();

        let pid_file = directory.join("pids.txt");
        let (script, _cleanup) = write_hanging_stand_in(directory, &pid_file);
        let _ffmpeg_guard = VideoStillFfmpegGuard::new(&script, Duration::from_millis(750));

        let cache = directory.join("cache.bin");
        let picture = directory.join("good.png");
        let video = directory.join("hang.mp4");
        image::RgbaImage::from_pixel(16, 16, image::Rgba([40, 180, 90, 255]))
            .save(&picture)
            .unwrap();
        fs::write(&video, b"synthetic video").unwrap();

        let video_face = Face {
            key: video.to_string_lossy().into(),
            media_rev: 0,
            source: FaceSource::Video(video.to_string_lossy().into()),
        };
        let faces = [video_face.clone(), image_face(&picture)];

        let started = Instant::now();
        let mut thumbnails = Thumbnails::with_cache_file(cache);
        read_all(&mut thumbnails, &faces);
        let elapsed = started.elapsed();

        assert!(
            elapsed < Duration::from_secs(4),
            "Image Morph thumbnail reading took too long on hanging video: {elapsed:?}"
        );
        assert!(!thumbnails.is_reading());
        assert_eq!(thumbnails.progress(), (2, 2));
        assert_eq!(
            thumbnails.get(&video_face.key),
            Some(None),
            "hanging video must settle as unreadable (None)"
        );
        assert!(
            thumbnails.get(&faces[1].key).flatten().is_some(),
            "readable sibling image must still succeed"
        );
        assert_single_pid_reaped(&pid_file, "Image Morph");
    }
}
