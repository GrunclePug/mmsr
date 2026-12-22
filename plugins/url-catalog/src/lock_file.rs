//! Lock files shared by the plugin's workers and by several viewers.

use std::fs::{File, OpenOptions};
use std::io;
use std::ops::Deref;
use std::path::Path;

/// An open lock file whose lock ends when this is dropped.
///
/// Closing the file is not enough: a process that another thread is starting
/// briefly holds a copy of the descriptor, and the lock with it.
pub(crate) struct LockFile(File);

impl LockFile {
    pub(crate) fn open(path: &Path) -> io::Result<Self> {
        OpenOptions::new()
            .create(true)
            .truncate(false)
            .read(true)
            .write(true)
            .open(path)
            .map(Self)
    }
}

impl Deref for LockFile {
    type Target = File;

    fn deref(&self) -> &File {
        &self.0
    }
}

impl Drop for LockFile {
    fn drop(&mut self) {
        let _ = self.0.unlock();
    }
}
