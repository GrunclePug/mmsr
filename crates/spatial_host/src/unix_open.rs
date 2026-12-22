//! Handle-relative opens on Unix, the analog of `nt_open` on Windows: each
//! component is opened inside the directory before it, so a component swapped
//! for a link cannot redirect the open.
use std::{
    ffi::{CStr, CString},
    fs::File,
    io,
    mem::MaybeUninit,
    os::{
        fd::{AsRawFd, FromRawFd},
        unix::ffi::OsStrExt,
    },
    path::{Component, Path},
};

/// What the last component of a path must be.
#[derive(Clone, Copy)]
pub(crate) enum Leaf {
    Directory,
    File,
}

fn invalid(message: &'static str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidInput, message)
}

fn open_at(directory: &File, name: &CStr, flags: libc::c_int) -> io::Result<File> {
    // SAFETY: `name` is NUL-terminated and `directory` is open.
    let fd = unsafe {
        libc::openat(
            directory.as_raw_fd(),
            name.as_ptr(),
            flags | libc::O_RDONLY | libc::O_NOFOLLOW | libc::O_CLOEXEC,
        )
    };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: the successful openat returned an fd nothing else owns.
    Ok(unsafe { File::from_raw_fd(fd) })
}

/// Opens the directory that `names` lead to from the root, one inside the
/// other. Stops at the first name that is refused or cannot be opened.
fn walk(names: impl IntoIterator<Item = io::Result<CString>>) -> io::Result<File> {
    let mut directory = File::open("/")?;
    for name in names {
        directory = open_at(&directory, &name?, libc::O_DIRECTORY)?;
    }
    Ok(directory)
}

/// Opens the absolute `path` for reading without following a link at any
/// component. Refuses relative paths and `..` components with `InvalidInput`.
/// A file's path is checked whole before any of it is opened.
pub(crate) fn open_no_follow(path: &Path, leaf: Leaf) -> io::Result<File> {
    let mut components = path.components();
    if components.next() != Some(Component::RootDir) {
        return Err(invalid("path must be absolute"));
    }
    let names = components.map(|component| match component {
        Component::Normal(name) => {
            CString::new(name.as_bytes()).map_err(|_| invalid("NUL byte in path component"))
        }
        _ => Err(invalid("non-canonical path component")),
    });
    match leaf {
        Leaf::Directory => walk(names),
        Leaf::File => {
            let mut parents = names.collect::<io::Result<Vec<_>>>()?;
            let Some(name) = parents.pop() else {
                return Err(invalid("path names the root directory, not a file"));
            };
            open_file_at(&walk(parents.into_iter().map(Ok))?, &name)
        }
    }
}

/// Opens the regular file `name` inside `directory`.
fn open_file_at(directory: &File, name: &CStr) -> io::Result<File> {
    let not_a_file = || {
        io::Error::new(
            io::ErrorKind::PermissionDenied,
            "path is not a regular file",
        )
    };
    // Look before opening: opening a device can itself have effects.
    let mut stat = MaybeUninit::<libc::stat>::uninit();
    // SAFETY: `name` is NUL-terminated and `stat` is written on success.
    if unsafe {
        libc::fstatat(
            directory.as_raw_fd(),
            name.as_ptr(),
            stat.as_mut_ptr(),
            libc::AT_SYMLINK_NOFOLLOW,
        )
    } < 0
    {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: fstatat succeeded.
    match unsafe { stat.assume_init() }.st_mode & libc::S_IFMT {
        libc::S_IFREG => {}
        // The error the O_NOFOLLOW open of a link gives.
        libc::S_IFLNK => return Err(io::Error::from_raw_os_error(libc::ELOOP)),
        _ => return Err(not_a_file()),
    }
    // The leaf can be swapped after that look, so the open handle is
    // checked again. Non-blocking, so that a FIFO swapped in opens at
    // once to be refused; no controlling terminal from a tty.
    let file = open_at(directory, name, libc::O_NONBLOCK | libc::O_NOCTTY)?;
    if !file.metadata()?.file_type().is_file() {
        return Err(not_a_file());
    }
    Ok(file)
}

#[cfg(test)]
mod tests {
    use std::ffi::OsStr;
    use std::fs;
    use std::os::unix::fs::{symlink, MetadataExt};
    use std::path::PathBuf;

    use super::*;
    use crate::{fs_watch::open_approved_dir, transport::open_approved};

    /// What opening `path` came to: "ok" for a close-on-exec handle to what
    /// the path names, or the caller-visible error.
    fn outcome(path: &Path, opened: io::Result<File>) -> String {
        let file = match opened {
            Ok(file) => file,
            Err(error) => {
                return match error.raw_os_error() {
                    Some(errno) => format!("errno {errno}"),
                    None => format!("{:?}: {error}", error.kind()),
                }
            }
        };
        let (named, handle) = (
            fs::symlink_metadata(path).unwrap(),
            file.metadata().unwrap(),
        );
        assert_eq!((named.dev(), named.ino()), (handle.dev(), handle.ino()));
        // SAFETY: `file` owns an open descriptor.
        let flags = unsafe { libc::fcntl(file.as_raw_fd(), libc::F_GETFD) };
        assert_eq!(flags & libc::FD_CLOEXEC, libc::FD_CLOEXEC);
        "ok".into()
    }

    /// Both entry points on the same paths, with the errors their callers see.
    #[test]
    fn approved_opens_keep_their_path_policies() {
        let tmp = tempfile::tempdir().unwrap();
        let base = tmp.path().canonicalize().unwrap();
        let (real, outside) = (base.join("real"), base.join("outside"));
        // None of these is UTF-8, which macOS refuses to create.
        let name = |bytes: &'static [u8], on_macos: &'static str| {
            if cfg!(target_os = "macos") {
                OsStr::new(on_macos)
            } else {
                OsStr::from_bytes(bytes)
            }
        };
        let folder = real.join(name(b"caf\xe9", "cafe"));
        let photo = folder.join(name(b"\xff.png", "y.png"));
        let folder_link = real.join(name(b"\xfe", "folder link"));
        fs::create_dir_all(&folder).unwrap();
        fs::create_dir(&outside).unwrap();
        for file in [&photo, &real.join("photo.png"), &outside.join("photo.png")] {
            fs::write(file, b"image").unwrap();
        }
        symlink(&outside, real.join("link")).unwrap();
        symlink(outside.join("photo.png"), real.join("alias.png")).unwrap();
        symlink(&folder, &folder_link).unwrap();
        let fifo = CString::new(real.join("pipe").as_os_str().as_bytes()).unwrap();
        // SAFETY: `fifo` is NUL-terminated.
        assert_eq!(unsafe { libc::mkfifo(fifo.as_ptr(), 0o600) }, 0);

        let errno = |code: i32| format!("errno {code}");
        let (missing, link, not_a_dir) = (
            errno(libc::ENOENT),
            errno(libc::ELOOP),
            errno(libc::ENOTDIR),
        );
        let ok = "ok".to_owned();
        let parent = "InvalidInput: non-canonical path component".to_owned();
        let not_a_file = "PermissionDenied: path is not a regular file".to_owned();
        let not_a_real_dir = "PermissionDenied: path is not a real directory".to_owned();
        let relative = (
            "InvalidInput: path must be absolute".to_owned(),
            "InvalidInput: directory path must be absolute".to_owned(),
        );
        let nul = (
            "InvalidInput: NUL byte in path component".to_owned(),
            "InvalidInput: file name contained an unexpected NUL byte".to_owned(),
        );
        for (path, (file, dir)) in [
            (
                PathBuf::from("/"),
                (
                    "InvalidInput: path names the root directory, not a file".into(),
                    ok.clone(),
                ),
            ),
            (real.clone(), (not_a_file.clone(), ok.clone())),
            (folder.clone(), (not_a_file.clone(), ok.clone())),
            // `Path::components` drops these.
            (real.join("./"), (not_a_file.clone(), ok.clone())),
            (real.join("photo.png"), (ok.clone(), not_a_real_dir.clone())),
            (photo, (ok.clone(), not_a_real_dir.clone())),
            (real.join("pipe"), (not_a_file, not_a_real_dir.clone())),
            // Links, at the leaf and above it.
            (real.join("link"), (link.clone(), not_a_real_dir.clone())),
            (
                real.join("alias.png"),
                (link.clone(), not_a_real_dir.clone()),
            ),
            (folder_link, (link, not_a_real_dir.clone())),
            (
                real.join("link").join("photo.png"),
                (not_a_dir.clone(), not_a_real_dir),
            ),
            // The folder a link leads through is a real one.
            (
                real.join("link/../real"),
                (parent.clone(), not_a_dir.clone()),
            ),
            (real.join("../real"), (parent.clone(), parent.clone())),
            (real.join(".."), (parent.clone(), parent.clone())),
            (real.join("missing"), (missing.clone(), missing.clone())),
            (real.join("missing/../photo.png"), (parent, missing)),
            (real.join("photo.png/below"), (not_a_dir.clone(), not_a_dir)),
            (PathBuf::new(), relative.clone()),
            (real.strip_prefix("/").unwrap().to_owned(), relative.clone()),
            (PathBuf::from("../real"), relative),
            (real.join("photo\0.png"), nul),
        ] {
            let opened = (
                outcome(&path, open_approved(&path)),
                outcome(&path, open_approved_dir(&path)),
            );
            assert_eq!(opened, (file, dir), "{}", path.display());
        }
    }
}
