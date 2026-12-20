//! File stamps in the host's file-fencing format. The host stamps a file
//! when it scans it and again when it reads it, and plugins stamp the files
//! they hand the host, so every stamp is made here.

use std::fs::{File, Metadata};
use std::io;
use std::path::Path;
use std::time::UNIX_EPOCH;

use spatial_plugin_protocol::ContentStamp;

/// The `(dev, ino)` identity of an open file: its device and inode on Unix,
/// its volume serial number and file index on Windows.
pub fn file_identity(file: &File) -> io::Result<(u64, u64)> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let metadata = file.metadata()?;
        Ok((metadata.dev(), metadata.ino()))
    }
    #[cfg(windows)]
    {
        use std::mem::MaybeUninit;
        use std::os::windows::io::AsRawHandle;
        use windows_sys::Win32::Storage::FileSystem::{
            GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION,
        };
        let mut info = MaybeUninit::<BY_HANDLE_FILE_INFORMATION>::zeroed();
        // SAFETY: the handle is open for as long as `file` is borrowed, and
        // `info` is written on success.
        if unsafe { GetFileInformationByHandle(file.as_raw_handle(), info.as_mut_ptr()) } == 0 {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: the call succeeded.
        let info = unsafe { info.assume_init() };
        Ok((
            u64::from(info.dwVolumeSerialNumber),
            (u64::from(info.nFileIndexHigh) << 32) | u64::from(info.nFileIndexLow),
        ))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = file;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "file identity unavailable on this platform",
        ))
    }
}

/// Stamps an open file: its identity, size and modification time.
pub fn stamp_of(file: &File) -> io::Result<ContentStamp> {
    let metadata = file.metadata()?;
    #[cfg(unix)]
    let identity = {
        use std::os::unix::fs::MetadataExt;
        (metadata.dev(), metadata.ino())
    };
    #[cfg(not(unix))]
    let identity = file_identity(file)?;
    stamp(&metadata, identity)
}

/// Stamps the file at `path`, following links as `fs::metadata` does.
///
/// On Unix this reads the metadata without opening the file, which could
/// block on a FIFO. On Windows only a handle gives the file index, so this
/// opens the file the way `fs::metadata` does: for no data access, which
/// neither waits on nor blocks other programs' opens, and with
/// `FILE_FLAG_BACKUP_SEMANTICS`, which also opens a directory. Unlike
/// `fs::metadata`, it fails on the few system files, like `pagefile.sys`,
/// that refuse even that open: a stamp without the file's identity would
/// never match one with it.
pub fn file_stamp(path: &Path) -> io::Result<ContentStamp> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        let metadata = std::fs::metadata(path)?;
        stamp(&metadata, (metadata.dev(), metadata.ino()))
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::OpenOptionsExt;
        use windows_sys::Win32::Storage::FileSystem::FILE_FLAG_BACKUP_SEMANTICS;
        let file = std::fs::OpenOptions::new()
            .access_mode(0)
            .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
            .open(path)?;
        stamp_of(&file)
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = path;
        Err(io::Error::new(
            io::ErrorKind::Unsupported,
            "file stamps unavailable on this platform",
        ))
    }
}

fn stamp(metadata: &Metadata, (dev, ino): (u64, u64)) -> io::Result<ContentStamp> {
    let nanos = match metadata.modified()?.duration_since(UNIX_EPOCH) {
        Ok(duration) => duration.as_nanos() as i128,
        Err(error) => -(error.duration().as_nanos() as i128),
    };
    Ok(ContentStamp::File {
        dev,
        ino,
        size: metadata.len(),
        mtime_ns: nanos.clamp(i64::MIN as i128, i64::MAX as i128) as i64,
    })
}
