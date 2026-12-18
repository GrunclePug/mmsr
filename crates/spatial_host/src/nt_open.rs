//! Handle-relative opens on Windows, the analog of Unix `openat`: an open
//! directory handle, not a path, names where a component is looked up, so
//! nothing renamed or relinked above it can redirect the open.
use std::{
    ffi::OsStr,
    fs::File,
    io,
    mem::size_of,
    os::windows::{
        ffi::OsStrExt,
        io::{AsRawHandle, FromRawHandle},
    },
    ptr::{null, null_mut},
};
use windows_sys::{
    Wdk::{Foundation::OBJECT_ATTRIBUTES, Storage::FileSystem::NtCreateFile},
    Win32::{
        Foundation::{RtlNtStatusToDosError, UNICODE_STRING},
        Storage::FileSystem::{
            FILE_ATTRIBUTE_NORMAL, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
        },
        System::IO::IO_STATUS_BLOCK,
    },
};

/// Turns a failed NT status into the matching Win32 I/O error.
pub(crate) fn check(status: i32) -> io::Result<()> {
    if status < 0 {
        // SAFETY: pure translation of an NT status to a Win32 error.
        let code = unsafe { RtlNtStatusToDosError(status) };
        return Err(io::Error::from_raw_os_error(code as i32));
    }
    Ok(())
}

/// How [`open_relative`] opens one component.
pub(crate) struct Relative {
    /// `OBJECT_ATTRIBUTES.Attributes`, such as `OBJ_CASE_INSENSITIVE`.
    pub attributes: u32,
    /// The access mask requested on the new handle.
    pub access: u32,
    /// `FILE_OPEN`, `FILE_CREATE` and the like.
    pub disposition: u32,
    /// `NtCreateFile` create options, such as `FILE_DIRECTORY_FILE`.
    pub options: u32,
}

/// Opens `name`, a single path component, inside the directory `dir`. The
/// caller validates `name`: apart from refusing an empty name, which would
/// reopen `dir` itself, this passes it to the file system as it is.
pub(crate) fn open_relative(dir: &File, name: &OsStr, how: &Relative) -> io::Result<File> {
    if name.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "empty path component",
        ));
    }
    let mut wide: Vec<u16> = name.encode_wide().collect();
    let len = u16::try_from(wide.len() * 2)
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path component too long"))?;
    let component = UNICODE_STRING {
        Buffer: wide.as_mut_ptr(),
        Length: len,
        MaximumLength: len,
    };
    let attrs = OBJECT_ATTRIBUTES {
        Length: size_of::<OBJECT_ATTRIBUTES>() as u32,
        RootDirectory: dir.as_raw_handle(),
        ObjectName: &component,
        Attributes: how.attributes,
        ..Default::default()
    };
    let mut handle = null_mut();
    let mut ios = IO_STATUS_BLOCK::default();
    // SAFETY: both the object attributes and their counted name remain live
    // until this synchronous open completes.
    check(unsafe {
        NtCreateFile(
            &mut handle,
            how.access,
            &attrs,
            &mut ios,
            null(),
            FILE_ATTRIBUTE_NORMAL,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            how.disposition,
            how.options,
            null(),
            0,
        )
    })?;
    // SAFETY: the successful open returned an owned handle.
    Ok(unsafe { File::from_raw_handle(handle) })
}
