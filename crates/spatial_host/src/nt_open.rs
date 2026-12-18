//! Handle-relative opens on Windows, the analog of Unix `openat`: an open
//! directory handle, not a path, names where a component is looked up, so
//! nothing renamed or relinked above it can redirect the open.
use std::{
    ffi::{OsStr, OsString},
    fs::{File, OpenOptions},
    io,
    mem::size_of,
    os::windows::{
        ffi::OsStrExt,
        fs::OpenOptionsExt,
        io::{AsRawHandle, FromRawHandle},
    },
    path::{Component, Path, Prefix},
    ptr::{null, null_mut},
};
use windows_sys::{
    Wdk::{
        Foundation::OBJECT_ATTRIBUTES,
        Storage::FileSystem::{
            NtCreateFile, FILE_DIRECTORY_FILE, FILE_NON_DIRECTORY_FILE, FILE_OPEN,
            FILE_OPEN_REPARSE_POINT, FILE_SYNCHRONOUS_IO_NONALERT,
        },
    },
    Win32::{
        Foundation::{RtlNtStatusToDosError, OBJ_CASE_INSENSITIVE, UNICODE_STRING},
        Storage::FileSystem::{
            FILE_ATTRIBUTE_NORMAL, FILE_FLAG_BACKUP_SEMANTICS, FILE_GENERIC_READ,
            FILE_READ_ATTRIBUTES, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE,
            SYNCHRONIZE,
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

/// What the last component of a path opened by [`open_no_follow`] must be.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Leaf {
    Directory,
    File,
}

/// Opens the absolute `path` without following a link at any component,
/// like the Unix `openat(O_NOFOLLOW)` walk: each component is opened inside
/// the handle of the one before with `FILE_OPEN_REPARSE_POINT`, and the
/// handle is refused if it is a symlink, junction or mount point. Those are
/// the reparse points that redirect to another name. Others, such as
/// OneDrive placeholders, are ordinary folders and files and pass.
///
/// Every check runs on a handle, never on the path again, so nothing
/// relinked during or after the walk can redirect it. The path need not be
/// spelled canonically (case, 8.3 names, `\\?\` prefix), since no spelling
/// can lead through a link, but callers that compare path strings must
/// canonicalize first. The handle shares read, write and delete, as the Unix
/// open does: the host only reads, and must not stop the program still
/// writing, moving or deleting the file.
pub(crate) fn open_no_follow(path: &Path, leaf: Leaf) -> io::Result<File> {
    walk(path, leaf, |_| {})
}

/// [`open_no_follow`], calling `opened` with each component's name right
/// after it is opened and before its handle is checked: the seam tests use
/// to relink a component mid-walk.
fn walk(path: &Path, leaf: Leaf, mut opened: impl FnMut(&OsStr)) -> io::Result<File> {
    let (root, names) = split_path(path)?;
    if leaf == Leaf::File && names.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "path names a drive or share root, not a file",
        ));
    }
    let mut handle = OpenOptions::new()
        .read(true)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS)
        .open(root)?;
    for (index, name) in names.iter().enumerate() {
        let (access, kind) = match (index + 1 == names.len(), leaf) {
            // A directory passed through is only looked in: asking for no
            // more than its attributes also passes traverse-only folders.
            (false, _) => (FILE_READ_ATTRIBUTES | SYNCHRONIZE, FILE_DIRECTORY_FILE),
            (true, Leaf::Directory) => (FILE_GENERIC_READ, FILE_DIRECTORY_FILE),
            (true, Leaf::File) => (FILE_GENERIC_READ, FILE_NON_DIRECTORY_FILE),
        };
        handle = open_relative(
            &handle,
            name,
            &Relative {
                attributes: OBJ_CASE_INSENSITIVE,
                access,
                disposition: FILE_OPEN,
                // Synchronous I/O, which std's File expects.
                options: kind | FILE_OPEN_REPARSE_POINT | FILE_SYNCHRONOUS_IO_NONALERT,
            },
        )?;
        opened(name);
        // std reports name-surrogate reparse points as symlinks.
        if handle.metadata()?.file_type().is_symlink() {
            return Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "path goes through a symlink, junction or mount point",
            ));
        }
    }
    Ok(handle)
}

/// Splits `path` into the root of its drive or share and the names below
/// it. Refuses `.` and `..`, device (`\\.\`) and bare verbatim
/// (`\\?\GLOBALROOT`) prefixes, either spelled with forward slashes (see
/// [`names_drive_or_share`]), and names that hold a stream
/// (`dir::$INDEX_ALLOCATION` is `dir` itself, `photo.png:x` a hidden
/// stream) or, in a verbatim path where `/` is no separator, a slash.
pub(crate) fn split_path(path: &Path) -> io::Result<(OsString, Vec<&OsStr>)> {
    let invalid = |message| io::Error::new(io::ErrorKind::InvalidInput, message);
    let mut components = path.components();
    let root = match (components.next(), components.next()) {
        (Some(Component::Prefix(prefix)), Some(Component::RootDir))
            if names_drive_or_share(prefix.kind()) =>
        {
            let mut root = prefix.as_os_str().to_os_string();
            root.push("\\");
            root
        }
        _ => return Err(invalid("path must start at a drive or share root")),
    };
    components
        .map(|component| match component {
            Component::Normal(name)
                if !name
                    .encode_wide()
                    .any(|unit| [0, u16::from(b':'), u16::from(b'/')].contains(&unit)) =>
            {
                Ok(name)
            }
            Component::Normal(_) => Err(invalid("invalid character in path component")),
            _ => Err(invalid("non-canonical path component")),
        })
        .collect::<io::Result<_>>()
        .map(|names| (root, names))
}

/// Whether `prefix` is a drive or a share. `//?/C:/` and `//./C:/` parse as
/// shares on a server named `?` or `.`, but Win32 reads them as the device
/// namespace, which reaches every device and named pipe.
fn names_drive_or_share(prefix: Prefix) -> bool {
    match prefix {
        Prefix::Disk(_) | Prefix::VerbatimDisk(_) | Prefix::VerbatimUNC(..) => true,
        Prefix::UNC(server, _) => server != "?" && server != ".",
        _ => false,
    }
}

/// Makes `link` a junction to the directory `target` with `mklink /J`, which
/// needs no privilege. Drive paths spelled `\\?\C:\` lose the prefix,
/// which cmd does not take.
#[cfg(test)]
pub(crate) fn junction(link: &Path, target: &Path) {
    let plain = |path: &Path| {
        let text = path.to_str().expect("test paths are Unicode");
        text.strip_prefix(r"\\?\").unwrap_or(text).to_owned()
    };
    let made = std::process::Command::new("cmd")
        .arg("/C")
        .arg("mklink")
        .arg("/J")
        .arg(plain(link))
        .arg(plain(target))
        .status()
        .unwrap();
    assert!(made.success(), "mklink /J failed: {made}");
    assert!(
        std::fs::symlink_metadata(link)
            .unwrap()
            .file_type()
            .is_symlink(),
        "mklink /J made no junction"
    );
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{fs, io::Read, path::PathBuf};

    /// `approved\` to read from and `outside\photo.png`, which must never
    /// be read through it.
    fn tree() -> (tempfile::TempDir, PathBuf, PathBuf) {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().canonicalize().unwrap();
        let (approved, outside) = (base.join("approved"), base.join("outside"));
        fs::create_dir(&approved).unwrap();
        fs::create_dir(&outside).unwrap();
        fs::write(outside.join("photo.png"), "outside").unwrap();
        (tmp, approved, outside)
    }

    /// Makes `approved\sub\photo.png` a real file.
    fn real_sub(approved: &Path) {
        fs::create_dir(approved.join("sub")).unwrap();
        fs::write(approved.join("sub").join("photo.png"), "inside").unwrap();
    }

    fn read(file: io::Result<File>) -> io::Result<String> {
        let mut text = String::new();
        file?.read_to_string(&mut text)?;
        Ok(text)
    }

    fn assert_refused(result: io::Result<String>) {
        match result {
            Ok(text) => panic!("opened a file reading {text:?}"),
            Err(error) => assert_eq!(error.kind(), io::ErrorKind::PermissionDenied, "{error}"),
        }
    }

    /// The race in #54: the open goes through a junction, which is put back
    /// as a real directory before it is checked. The walk checks the handle
    /// it opened `sub` with; a check of the path would see the directory.
    #[test]
    fn a_junction_swapped_out_after_the_open_was_never_followed() {
        let (_tmp, approved, outside) = tree();
        junction(&approved.join("sub"), &outside);
        let path = approved.join("sub").join("photo.png");
        let mut swapped = false;
        let opened = walk(&path, Leaf::File, |name| {
            // The first open that went through the junction: `sub` here,
            // the whole path in an open that does not walk.
            if !swapped && (name == "sub" || name == "photo.png") {
                fs::rename(approved.join("sub"), approved.join("old-link")).unwrap();
                real_sub(&approved);
                swapped = true;
            }
        });
        assert!(swapped, "the junction was never opened");
        assert_refused(read(opened));
    }

    #[test]
    fn a_junction_swapped_in_after_its_parent_opened_is_refused() {
        let (_tmp, approved, outside) = tree();
        real_sub(&approved);
        let path = approved.join("sub").join("photo.png");
        let opened = walk(&path, Leaf::File, |name| {
            if name == "approved" {
                fs::rename(approved.join("sub"), approved.join("moved")).unwrap();
                junction(&approved.join("sub"), &outside);
            }
        });
        assert_refused(read(opened));
    }

    #[test]
    fn a_junction_swapped_in_after_its_directory_opened_is_not_followed() {
        let (_tmp, approved, outside) = tree();
        real_sub(&approved);
        let path = approved.join("sub").join("photo.png");
        let opened = walk(&path, Leaf::File, |name| {
            if name == "sub" {
                fs::rename(approved.join("sub"), approved.join("moved")).unwrap();
                junction(&approved.join("sub"), &outside);
            }
        });
        // The walk holds the real directory, wherever it was moved.
        assert_eq!(read(opened).unwrap(), "inside");
    }
}
