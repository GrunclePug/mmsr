//! The opt-in animal catalog. Search only for missing photos, stream each
//! completed batch, and keep just one compact file per photo.

mod search;

use std::collections::{BTreeMap, HashSet};
use std::fs::{self, File};
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};

use anyhow::{ensure, Context, Result};
use image::{DynamicImage, ImageDecoder, ImageFormat, ImageReader, Limits};
use reqwest::Url;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use spatial_api::{resample, CrawlBudget, CrawlUsage};
use spatial_sdk::CancelToken;
use url_catalog::{FetchEvent, FetchedItem, MediaKind, UrlHierarchy};

use crate::crawler::transport;
use crate::media::publish_file;

pub(super) const CACHE_NAME: &str = "animal-demo-v1";
const TOTAL: usize = 1_000;
const PER_ANIMAL: usize = 35;
const WORKERS: usize = 6;
const MAX_SIDE: u32 = 512;
const MAX_BYTES: u64 = 4 << 20;

const ANIMALS: [&str; 35] = [
    "Red fox",
    "Snow leopard",
    "African elephant",
    "King penguin",
    "Giant panda",
    "Sea otter",
    "Bengal tiger",
    "Koala",
    "Giraffe",
    "Bald eagle",
    "Zebra",
    "Red panda",
    "Humpback whale",
    "Arctic wolf",
    "Flamingo",
    "Orangutan",
    "Cheetah",
    "Atlantic puffin",
    "Kangaroo",
    "Green sea turtle",
    "Grizzly bear",
    "Scarlet macaw",
    "Lion",
    "Ring-tailed lemur",
    "Bottlenose dolphin",
    "Moose",
    "Snowy owl",
    "Rhinoceros",
    "Capybara",
    "Peacock",
    "Red-eyed tree frog",
    "Polar bear",
    "Monarch butterfly",
    "Meerkat",
    "Hummingbird",
];

#[derive(Debug)]
struct Candidate {
    original: Url,
    download: Url,
}

fn download(url: Url, bytes: u64, cancel: &CancelToken) -> Result<Vec<u8>> {
    let budget = CrawlBudget {
        bytes,
        millis: 12_000,
        ..Default::default()
    };
    let (_, body) = transport::download(url, budget, bytes, &mut CrawlUsage::default(), cancel)?;
    Ok(body)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
enum PhotoFormat {
    #[default]
    Jpeg,
    Png,
    WebP,
}

impl PhotoFormat {
    fn extension(self) -> &'static str {
        match self {
            Self::Jpeg => "jpg",
            Self::Png => "png",
            Self::WebP => "webp",
        }
    }
}

fn encode(bytes: Vec<u8>) -> Result<(PhotoFormat, Vec<u8>)> {
    ensure!(bytes.len() as u64 <= MAX_BYTES, "Image too large");
    let mut reader = ImageReader::new(Cursor::new(&bytes)).with_guessed_format()?;
    let format = match reader.format() {
        Some(ImageFormat::Jpeg) => PhotoFormat::Jpeg,
        Some(ImageFormat::Png) => PhotoFormat::Png,
        Some(ImageFormat::WebP) => PhotoFormat::WebP,
        _ => anyhow::bail!("Unsupported demo image format"),
    };
    let mut limits = Limits::default();
    limits.max_image_width = Some(4096);
    limits.max_image_height = Some(4096);
    limits.max_alloc = Some(48 << 20);
    reader.limits(limits);
    let mut decoder = reader.into_decoder()?;
    let (w, h) = decoder.dimensions();
    ensure!(
        w.min(h) >= 48 && decoder.total_bytes() <= 48 << 20,
        "Unusable image dimensions"
    );
    let orientation = decoder.orientation()?;
    let mut image = DynamicImage::from_decoder(decoder)?;
    if w.max(h) <= MAX_SIDE {
        // Verify the complete image above, then keep the provider's encoded
        // bytes. Most search thumbnails need no further processing.
        return Ok((format, bytes));
    }
    image.apply_orientation(orientation);
    let (w, h) = (image.width(), image.height());
    let (dw, dh) = resample::fit_dimensions_in_cap(w, h, MAX_SIDE);
    let pixels = resample::downsample_rgba8_linear_antiring(&image.into_rgba8(), w, h, dw, dh);
    let mut png = Vec::new();
    use image::codecs::png::{CompressionType, FilterType, PngEncoder};
    use image::{ExtendedColorType, ImageEncoder};
    PngEncoder::new_with_quality(&mut png, CompressionType::Default, FilterType::Adaptive)
        .write_image(&pixels, dw, dh, ExtendedColorType::Rgba8)?;
    Ok((PhotoFormat::Png, png))
}

#[derive(Serialize, Deserialize)]
struct Photo {
    original: String,
    digest: String,
    // Early demo indexes contained JPEGs only.
    #[serde(default)]
    format: PhotoFormat,
}

// Hold the exclusive lock across recovery, transfer and publication. Different
// source ingests (or two viewer instances) may share the same plugin cache.
struct Cache {
    directory: PathBuf,
    _lock: File,
    sources: HashSet<String>,
    digests: HashSet<String>,
}

impl Cache {
    fn open(directory: &Path) -> Result<Self> {
        fs::create_dir_all(directory)?;
        let lock = File::options()
            .create(true)
            .read(true)
            .write(true)
            .truncate(false)
            .open(directory.join(".lock"))?;
        lock.try_lock().context("Animal demo is already loading")?;
        Ok(Self {
            directory: directory.to_owned(),
            _lock: lock,
            sources: HashSet::new(),
            digests: HashSet::new(),
        })
    }

    fn count(&self) -> usize {
        self.digests.len()
    }
}

struct Group {
    animal: &'static str,
    photos: BTreeMap<usize, Photo>,
    remaining: Option<std::vec::IntoIter<Candidate>>,
}

impl Group {
    fn index(&self, directory: &Path) -> PathBuf {
        directory.join(format!("{}.json", self.animal))
    }

    // Only built-in names, bounded slots and known image types enter paths.
    fn path(&self, directory: &Path, slot: usize, format: PhotoFormat) -> PathBuf {
        directory.join(format!("{} {slot:02}.{}", self.animal, format.extension()))
    }

    fn item(&self, directory: &Path, slot: usize) -> FetchEvent {
        let photo = &self.photos[&slot];
        FetchEvent::Item(Box::new(FetchedItem {
            path: self.path(directory, slot, photo.format),
            media_kind: MediaKind::Image,
            media_url: photo.original.clone(),
            page_url: search::page_url(self.animal).to_string(),
            links_to: None,
            stream: None,
            hierarchy: UrlHierarchy {
                catalog: "Animal demo".into(),
                page: self.animal.into(),
                linked_page: self.animal.into(),
            },
            page_number: None,
        }))
    }

    fn restore(
        animal: &'static str,
        cache: &mut Cache,
        cancel: &CancelToken,
        emit: &mut impl FnMut(FetchEvent) -> Result<()>,
    ) -> Result<Self> {
        let mut group = Self {
            animal,
            photos: BTreeMap::new(),
            remaining: None,
        };
        let path = group.index(&cache.directory);
        let file = match File::open(&path) {
            Ok(file) => file,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(group),
            Err(error) => return Err(error).with_context(|| format!("Read {}", path.display())),
        };
        // A truncated index is recoverable by searching for this animal again.
        let index: BTreeMap<usize, Photo> =
            serde_json::from_reader(file.take(1 << 20)).unwrap_or_default();
        for (slot, photo) in index {
            cancel.check()?;
            if !(1..=PER_ANIMAL).contains(&slot)
                || cache.sources.contains(&photo.original)
                || !cached_photo(&group.path(&cache.directory, slot, photo.format), &photo)
                || !cache.digests.insert(photo.digest.clone())
            {
                continue;
            }
            cache.sources.insert(photo.original.clone());
            group.photos.insert(slot, photo);
            emit(group.item(&cache.directory, slot))?;
            if cache.count() == TOTAL {
                break;
            }
        }
        Ok(group)
    }

    fn fill(
        &mut self,
        goal: usize,
        cache: &mut Cache,
        cancel: &CancelToken,
        fetch: &(impl Fn(Url) -> Result<Vec<u8>> + Sync),
        emit: &mut impl FnMut(FetchEvent) -> Result<()>,
    ) -> Result<()> {
        while self.photos.len() < goal && cache.count() < TOTAL {
            cancel.check()?;
            let needed = WORKERS
                .min(goal - self.photos.len())
                .min(TOTAL - cache.count());
            let candidates: Vec<_> = self
                .remaining
                .as_mut()
                .context("Missing animal search results")?
                .by_ref()
                .filter(|candidate| cache.sources.insert(candidate.original.to_string()))
                .take(needed)
                .collect();
            if candidates.is_empty() {
                break;
            }
            let encoded = url_catalog::parallel_map(&candidates, WORKERS, |candidate| {
                cancel.check()?;
                let bytes = fetch(candidate.download.clone())?;
                cancel.check()?;
                encode(bytes)
            });
            cancel.check()?;
            let mut added = Vec::new();
            for (candidate, result) in candidates.into_iter().zip(encoded) {
                let Ok((format, bytes)) = result else {
                    continue;
                };
                let digest = hex::encode(Sha256::digest(&bytes));
                if !cache.digests.insert(digest.clone()) {
                    continue;
                }
                let slot = (1..=PER_ANIMAL)
                    .find(|n| !self.photos.contains_key(n))
                    .context("Animal demo group full")?;
                publish_file(&self.path(&cache.directory, slot, format), |file| {
                    Ok(file.write_all(&bytes)?)
                })?;
                self.photos.insert(
                    slot,
                    Photo {
                        original: candidate.original.into(),
                        digest,
                        format,
                    },
                );
                added.push(slot);
            }
            if added.is_empty() {
                continue;
            }
            // Commit the index before announcing this batch, so an interrupted
            // ingest can replay every item the host has already seen.
            publish_file(&self.index(&cache.directory), |file| {
                Ok(serde_json::to_writer(file, &self.photos)?)
            })?;
            for slot in added {
                cancel.check()?;
                emit(self.item(&cache.directory, slot))?;
            }
            emit(FetchEvent::Progress(format!(
                "Animal demo · {} / {TOTAL} · {}",
                cache.count(),
                self.animal
            )))?;
        }
        Ok(())
    }
}

fn cached_photo(path: &Path, photo: &Photo) -> bool {
    let Ok(file) = File::open(path) else {
        return false;
    };
    let mut bytes = Vec::new();
    file.take(MAX_BYTES + 1).read_to_end(&mut bytes).is_ok()
        && bytes.len() as u64 <= MAX_BYTES
        && image::guess_format(&bytes)
            .is_ok_and(|format| format.extensions_str().contains(&photo.format.extension()))
        && hex::encode(Sha256::digest(&bytes)) == photo.digest
        && Url::parse(&photo.original).is_ok_and(|url| transport::check_url(&url).is_ok())
}

pub(super) fn load(
    directory: &Path,
    cancel: &CancelToken,
    emit: impl FnMut(FetchEvent) -> Result<()>,
) -> Result<()> {
    let mut search = search::Search::default();
    load_with(
        directory,
        cancel,
        |animal, progress| search.images(animal, cancel, progress),
        |url| download(url, MAX_BYTES, cancel),
        emit,
    )
}

fn load_with(
    directory: &Path,
    cancel: &CancelToken,
    mut search: impl FnMut(&str, &mut dyn FnMut(&str) -> Result<()>) -> Result<Vec<Candidate>>,
    fetch: impl Fn(Url) -> Result<Vec<u8>> + Sync,
    mut emit: impl FnMut(FetchEvent) -> Result<()>,
) -> Result<()> {
    cancel.check()?;
    let mut cache = Cache::open(directory)?;

    // Read all groups before searching so a complete catalog always opens offline,
    // even when an earlier search yielded fewer usable images than expected.
    let mut groups = Vec::new();
    for animal in ANIMALS {
        cancel.check()?;
        groups.push(Group::restore(animal, &mut cache, cancel, &mut emit)?);
        if cache.count() == TOTAL {
            return Ok(());
        }
    }

    // Give every animal 28 or 29 places first. Fill holes left by duplicates
    // and failed transfers from the same searches, never past 35 per animal.
    for fill in [false, true] {
        for (index, group) in groups.iter_mut().enumerate() {
            cancel.check()?;
            let goal = if fill {
                PER_ANIMAL
            } else {
                TOTAL / ANIMALS.len() + usize::from(index < TOTAL % ANIMALS.len())
            };
            if group.photos.len() >= goal {
                continue;
            }
            if group.remaining.is_none() {
                emit(FetchEvent::Progress(format!(
                    "Animal demo · {} / {TOTAL} · Searching for {}",
                    cache.count(),
                    group.animal
                )))?;
                let results = search(group.animal, &mut |msg| {
                    emit(FetchEvent::Progress(msg.into()))
                });
                cancel.check()?;
                let mut candidates = match results {
                    Ok(candidates) => candidates,
                    Err(error) => {
                        emit(FetchEvent::Warning(format!(
                            "Animal demo · {} / {TOTAL}. {error:#}. Load again to resume.",
                            cache.count()
                        )))?;
                        return Ok(());
                    }
                };
                candidates.truncate(PER_ANIMAL);
                group.remaining = Some(candidates.into_iter());
            }
            group.fill(goal, &mut cache, cancel, &fetch, &mut emit)?;
            if cache.count() == TOTAL {
                return Ok(());
            }
        }
    }
    emit(FetchEvent::Warning(format!(
        "Animal demo · {} / {TOTAL} distinct photos available. Load again to retry missing images.",
        cache.count()
    )))
}

#[cfg(test)]
mod tests;
