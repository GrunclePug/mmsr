use super::*;
use image::{Rgb, RgbImage, Rgba, RgbaImage};
use std::sync::atomic::{AtomicUsize, Ordering};

fn fixture(id: usize, width: u32, height: u32) -> Vec<u8> {
    let rgb = Rgb([
        (id % 16 * 16) as u8,
        (id / 16 % 16 * 16) as u8,
        (id / 256 * 16) as u8,
    ]);
    let mut bytes = Cursor::new(Vec::new());
    RgbImage::from_pixel(width, height, rgb)
        .write_to(&mut bytes, ImageFormat::Png)
        .unwrap();
    bytes.into_inner()
}

fn candidates(animal: &str) -> Vec<Candidate> {
    let index = ANIMALS.iter().position(|&name| name == animal).unwrap();
    (0..50)
        .map(|n| {
            let id = index * 50 + n;
            Candidate {
                original: Url::parse(&format!("https://original.example/{id}.png")).unwrap(),
                download: Url::parse(&format!("https://thumb.example/{id}")).unwrap(),
            }
        })
        .collect()
}

fn image_id(url: &Url) -> usize {
    url.path()[1..].parse().unwrap()
}

#[test]
fn fitting_images_keep_their_encoded_bytes_and_unusable_inputs_are_rejected() {
    let image = RgbImage::from_pixel(80, MAX_SIDE, Rgb([17, 99, 255]));
    for (input, expected) in [
        (ImageFormat::Jpeg, PhotoFormat::Jpeg),
        (ImageFormat::Png, PhotoFormat::Png),
        (ImageFormat::WebP, PhotoFormat::WebP),
    ] {
        let mut buffer = Cursor::new(Vec::new());
        image.write_to(&mut buffer, input).unwrap();
        let original = buffer.into_inner();
        let (format, saved) = encode(original.clone()).unwrap();
        assert_eq!(format, expected);
        assert_eq!(saved, original);
    }
    assert!(encode(b"not a photo".to_vec()).is_err());
    assert!(encode(fixture(0, 1, 1)).is_err());
    assert!(encode(fixture(0, 4097, 64)).is_err());
    assert!(encode(vec![0; MAX_BYTES as usize + 1]).is_err());
}

#[test]
fn oversized_images_use_linear_light_and_preserve_alpha_without_color_bleed() {
    let pixels = RgbaImage::from_fn(1024, 128, |x, y| match (y < 64, x % 2) {
        (true, 0) => Rgba([255, 255, 255, 255]),
        (true, _) => Rgba([0, 0, 0, 255]),
        (false, 0) => Rgba([255, 0, 0, 255]),
        (false, _) => Rgba([0, 255, 0, 0]),
    });
    let mut original = Cursor::new(Vec::new());
    pixels.write_to(&mut original, ImageFormat::Png).unwrap();
    let (format, saved) = encode(original.into_inner()).unwrap();
    assert_eq!(format, PhotoFormat::Png);
    let output = image::load_from_memory(&saved).unwrap().into_rgba8();
    assert_eq!(output.dimensions(), (512, 64));
    let [r, g, b, a] = output.get_pixel(100, 10).0;
    assert!((186..=189).contains(&r) && g == r && b == r && a == 255);
    let [r, g, b, a] = output.get_pixel(100, 50).0;
    assert_eq!([r, g, b], [255, 0, 0]);
    assert!((127..=128).contains(&a));
}

#[test]
fn detailed_image_is_reduced_before_being_written_to_the_cache() {
    let mut state = 99_u32;
    let pixels = RgbImage::from_fn(1024, 512, |_, _| {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        let [_, r, g, b] = state.to_le_bytes();
        Rgb([r, g, b])
    });
    let mut png = Cursor::new(Vec::new());
    pixels.write_to(&mut png, ImageFormat::Png).unwrap();
    let png = png.into_inner();
    let tmp = tempfile::tempdir().unwrap();
    let mut files = Vec::new();
    load_with(
        tmp.path(),
        &CancelToken::default(),
        |animal, _| {
            let mut rows = candidates(animal);
            rows.truncate(usize::from(animal == ANIMALS[0]));
            Ok(rows)
        },
        |_| Ok(png.clone()),
        |event| {
            if let FetchEvent::Item(item) = event {
                files.push(item.path);
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(files.len(), 1);
    let saved = fs::read(&files[0]).unwrap();
    assert!(saved.len() < png.len() / 3);
    assert_eq!(image::guess_format(&saved).unwrap(), ImageFormat::Png);
    assert_eq!(image::image_dimensions(&files[0]).unwrap(), (512, 256));
}

#[test]
fn balances_1000_unique_images_and_reopens_offline_even_after_short_searches() {
    let tmp = tempfile::tempdir().unwrap();
    let cancel = CancelToken::default();
    let calls = AtomicUsize::new(0);
    let mut searched = HashSet::new();
    let mut photos = HashSet::new();
    let mut counts = BTreeMap::<String, usize>::new();
    load_with(
        tmp.path(),
        &cancel,
        |animal, _| {
            assert!(
                searched.insert(animal.to_owned()),
                "repeated search for {animal}"
            );
            let mut rows = candidates(animal);
            if animal == ANIMALS[1] {
                rows.truncate(8);
            }
            Ok(rows)
        },
        |url| {
            calls.fetch_add(1, Ordering::SeqCst);
            let id = image_id(&url);
            assert!(id % 50 < 35, "read past the search limit");
            match id {
                1 => Ok(vec![]),
                2 => anyhow::bail!("missing picture"),
                3 => Ok(fixture(0, 64, 48)), // identical image, distinct URL
                _ => Ok(fixture(id, 64, 48)),
            }
        },
        |event| {
            match event {
                FetchEvent::Item(item) => {
                    assert!(item.path.is_file());
                    assert_eq!(item.path.extension().unwrap(), "png");
                    assert!(photos.insert(item.media_url));
                    *counts.entry(item.hierarchy.page).or_default() += 1;
                }
                FetchEvent::Warning(message) => panic!("{message}"),
                FetchEvent::Progress(_) => (),
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(photos.len(), 1000);
    assert_eq!(counts.len(), 35);
    assert_eq!(counts[ANIMALS[1]], 8);
    assert!(counts.values().all(|&count| count <= 35));
    assert_eq!(calls.into_inner(), 1003);
    let mut files = 0;
    for entry in fs::read_dir(tmp.path()).unwrap() {
        let path = entry.unwrap().path();
        if path.file_name().unwrap() == ".lock" {
            continue;
        }
        match path.extension().unwrap().to_str().unwrap() {
            "png" => files += 1,
            "json" => (),
            other => panic!("unexpected cache file {other}"),
        }
    }
    assert_eq!(files, 1000);
    load_with(
        tmp.path(),
        &cancel,
        |_, _| panic!("searched on cache hit"),
        |_| panic!("downloaded on cache hit"),
        |event| {
            if let FetchEvent::Item(item) = event {
                assert!(photos.remove(&item.media_url));
            }
            Ok(())
        },
    )
    .unwrap();
    assert!(photos.is_empty());
}

#[test]
fn cancellation_preserves_completed_batches_and_resume_repairs_a_corrupt_file() {
    let tmp = tempfile::tempdir().unwrap();
    let directory = tmp.path().join(CACHE_NAME);
    let cancel = CancelToken::default();
    cancel.cancel();
    assert!(load_with(
        &directory,
        &cancel,
        |_, _| unreachable!(),
        |_| unreachable!(),
        |_| unreachable!()
    )
    .is_err());
    assert!(!directory.exists());

    let cancel = CancelToken::default();
    let mut saved = Vec::new();
    let result = load_with(
        &directory,
        &cancel,
        |animal, _| Ok(candidates(animal)),
        |url| Ok(fixture(image_id(&url), 64, 48)),
        |event| {
            if let FetchEvent::Item(item) = event {
                saved.push(item.path);
                if saved.len() == WORKERS {
                    cancel.cancel();
                }
            }
            Ok(())
        },
    );
    assert!(result.is_err());
    assert_eq!(saved.len(), WORKERS);
    fs::write(&saved[0], b"incomplete").unwrap();
    let cancel = CancelToken::default();
    let fetched = AtomicUsize::new(0);
    let mut seen = HashSet::new();
    let mut warning = String::new();
    load_with(
        &directory,
        &cancel,
        |animal, _| {
            if animal == ANIMALS[0] {
                Ok(candidates(animal))
            } else {
                anyhow::bail!("offline")
            }
        },
        |url| {
            assert!(
                !(1..WORKERS).contains(&image_id(&url)),
                "re-downloaded a valid cached image"
            );
            fetched.fetch_add(1, Ordering::SeqCst);
            Ok(fixture(image_id(&url), 64, 48))
        },
        |event| {
            match event {
                FetchEvent::Item(item) => {
                    assert!(seen.insert(item.media_url));
                }
                FetchEvent::Warning(message) => warning = message,
                _ => (),
            }
            Ok(())
        },
    )
    .unwrap();
    assert_eq!(seen.len(), 29);
    assert_eq!(fetched.into_inner(), 29 - WORKERS + 1);
    assert!(image::open(&saved[0]).is_ok());
    assert!(warning.contains("offline") && warning.contains("29 / 1000"));
}
