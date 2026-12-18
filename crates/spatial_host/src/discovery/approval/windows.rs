//! Use the pinned directory handle as RootDirectory for both opens and
//! renames. No path is reconstructed after directory validation.
use super::*;
use crate::nt_open::{check, open_relative, Relative};
use std::{
    ffi::OsStr,
    mem::{offset_of, size_of},
    os::windows::{fs::MetadataExt, io::AsRawHandle},
};
use windows_sys::{
    Wdk::Storage::FileSystem::{
        FileDispositionInformation, FileRenameInformation, NtSetInformationFile, FILE_CREATE,
        FILE_DISPOSITION_INFORMATION, FILE_NON_DIRECTORY_FILE, FILE_OPEN, FILE_OPEN_REPARSE_POINT,
        FILE_RENAME_INFORMATION, FILE_SYNCHRONOUS_IO_NONALERT,
    },
    Win32::{
        Storage::FileSystem::{
            DELETE, FILE_ATTRIBUTE_REPARSE_POINT, FILE_GENERIC_READ, FILE_GENERIC_WRITE,
        },
        System::IO::IO_STATUS_BLOCK,
    },
};

pub(super) fn open(dir: &File, name: &str, create: bool, delete: bool) -> Result<File> {
    open_access(dir, name, create, delete, create)
}
pub(super) fn sync(dir: &File, name: &str) -> Result<()> {
    open_access(dir, name, false, false, true)?.sync_all()?;
    Ok(())
}
fn open_access(dir: &File, name: &str, create: bool, delete: bool, write: bool) -> Result<File> {
    leaf(name)?;
    let mut access = FILE_GENERIC_READ;
    if write {
        access |= FILE_GENERIC_WRITE;
    }
    if delete {
        access |= DELETE;
    }
    // FILE_CREATE is exclusive.
    let file = open_relative(
        dir,
        OsStr::new(name),
        &Relative {
            attributes: 0,
            access,
            disposition: if create { FILE_CREATE } else { FILE_OPEN },
            options: FILE_NON_DIRECTORY_FILE
                | FILE_OPEN_REPARSE_POINT
                | FILE_SYNCHRONOUS_IO_NONALERT,
        },
    )?;
    ensure!(
        file.metadata()?.file_attributes() & FILE_ATTRIBUTE_REPARSE_POINT == 0,
        "Unexpected reparse point"
    );
    use windows_sys::Win32::Storage::FileSystem::{
        GetFileInformationByHandle, BY_HANDLE_FILE_INFORMATION,
    };
    let mut info = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: the handle remains open and info is writable for the call.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle(), &mut info) } == 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    ensure!(info.nNumberOfLinks == 1, "Multiple links to artifact");
    Ok(file)
}

pub(super) fn remove(dir: &File, name: &str) -> Result<()> {
    let file = open(dir, name, false, true)?;
    let info = FILE_DISPOSITION_INFORMATION { DeleteFile: true };
    // SAFETY: the class, size, and live buffer agree. Delete on close.
    check(unsafe {
        NtSetInformationFile(
            file.as_raw_handle(),
            &mut IO_STATUS_BLOCK::default(),
            (&raw const info).cast(),
            size_of::<FILE_DISPOSITION_INFORMATION>() as u32,
            FileDispositionInformation,
        )
    })
    .map_err(Into::into)
}

pub(super) fn publish(dir: &File, prepared: &File, name: &str) -> Result<()> {
    let wide: Vec<u16> = name.encode_utf16().collect();
    let len = wide.len() * 2;
    let bytes = size_of::<FILE_RENAME_INFORMATION>() + len;
    // Pointer-aligned storage includes the variable-length UTF-16 tail.
    // Zero initialization leaves ReplaceIfExists false.
    let mut storage = vec![0usize; bytes.div_ceil(size_of::<usize>())];
    let base = storage.as_mut_ptr().cast::<u8>();
    let info = base.cast::<FILE_RENAME_INFORMATION>();
    // SAFETY: both pointers are aligned and the full counted name fits in
    // storage. The synchronous call borrows the buffer and both handles.
    check(unsafe {
        (*info).RootDirectory = dir.as_raw_handle();
        (*info).FileNameLength = len as u32;
        base.add(offset_of!(FILE_RENAME_INFORMATION, FileName))
            .cast::<u16>()
            .copy_from_nonoverlapping(wide.as_ptr(), wide.len());
        NtSetInformationFile(
            prepared.as_raw_handle(),
            &mut IO_STATUS_BLOCK::default(),
            info.cast(),
            bytes as u32,
            FileRenameInformation,
        )
    })?;
    prepared.sync_all()?;
    Ok(())
}
