use std::fs;

use spatial_sdk::{file_stamp, protocol::ContentStamp, stamp_of};

/// #57: a stamp names the file, not its size and modification time, and a
/// path's stamp is the stamp of the file opened at that path.
#[test]
fn a_stamp_tells_a_file_from_another_with_its_size_and_mtime() {
    let dir = tempfile::tempdir().unwrap();
    let path = dir.path().join("photo.png");
    fs::write(&path, b"scanned").unwrap();
    let scanned = file_stamp(&path).unwrap();
    assert_eq!(stamp_of(&fs::File::open(&path).unwrap()).unwrap(), scanned);

    // Made before the rename, so it cannot reuse the first file's index.
    let replacement = dir.path().join("replacement.png");
    fs::write(&replacement, b"swapped").unwrap();
    fs::File::options()
        .write(true)
        .open(&replacement)
        .unwrap()
        .set_modified(fs::metadata(&path).unwrap().modified().unwrap())
        .unwrap();
    fs::rename(&replacement, &path).unwrap();

    let replaced = file_stamp(&path).unwrap();
    let (
        ContentStamp::File { size, mtime_ns, .. },
        ContentStamp::File {
            size: new_size,
            mtime_ns: new_mtime_ns,
            ..
        },
    ) = (&scanned, &replaced)
    else {
        panic!("local files have file stamps")
    };
    assert_eq!((size, mtime_ns), (new_size, new_mtime_ns));
    assert_ne!(replaced, scanned);
}
