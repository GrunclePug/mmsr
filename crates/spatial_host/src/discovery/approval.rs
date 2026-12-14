use super::*;
use fs_watch::DirIdentity;
#[cfg(unix)]
use std::{
    ffi::CString,
    os::fd::{AsRawFd, FromRawFd},
};

#[cfg(windows)]
mod windows;

pub(super) struct Directory {
    file: File,
    path: PathBuf,
    id: DirIdentity,
}
fn leaf(name: &str) -> Result<()> {
    ensure!(
        !name.is_empty() && !matches!(name, "." | "..") && !name.contains(['/', '\\', ':', '\0']),
        "Invalid artifact name"
    );
    Ok(())
}
impl Directory {
    pub fn open(path: &Path) -> Result<Self> {
        let file = fs_watch::open_approved_dir(path)?;
        let id = fs_watch::file_identity(&file)?;
        Ok(Self {
            file,
            path: path.into(),
            id,
        })
    }
    pub(super) fn check(&self) -> Result<()> {
        ensure!(
            fs_watch::dir_identity(&self.path)? == self.id,
            "Directory identity changed"
        );
        Ok(())
    }
    pub fn file(&self, name: &str, create: bool) -> Result<File> {
        leaf(name)?;
        #[cfg(unix)]
        {
            let name = CString::new(name)?;
            let flags = libc::O_NOFOLLOW
                | libc::O_CLOEXEC
                | libc::O_NONBLOCK
                | if create {
                    libc::O_CREAT | libc::O_EXCL | libc::O_RDWR
                } else {
                    libc::O_RDONLY
                };
            // SAFETY: live directory descriptor and one NUL-terminated component.
            let fd = unsafe {
                libc::openat(
                    self.file.as_raw_fd(),
                    name.as_ptr(),
                    flags,
                    0o666 as libc::c_uint,
                )
            };
            if fd < 0 {
                return Err(std::io::Error::last_os_error().into());
            }
            // SAFETY: openat returned a new owned descriptor.
            Ok(unsafe { File::from_raw_fd(fd) })
        }
        #[cfg(windows)]
        {
            windows::open(&self.file, name, create, create)
        }
    }
    pub fn remove(&self, name: &str) -> Result<()> {
        leaf(name)?;
        #[cfg(unix)]
        {
            let name = CString::new(name)?;
            // SAFETY: unlink only the leaf beneath the pinned directory.
            if unsafe { libc::unlinkat(self.file.as_raw_fd(), name.as_ptr(), 0) } != 0 {
                return Err(std::io::Error::last_os_error().into());
            }
        }
        #[cfg(windows)]
        {
            windows::remove(&self.file, name)?;
        }
        Ok(())
    }
    fn prepare(&self, temp: &str) -> Result<Prepared> {
        #[cfg(target_os = "linux")]
        {
            // SAFETY: "." resolves relative to the pinned root. No directory
            // entry exists until linkat publishes this descriptor.
            let fd = unsafe {
                libc::openat(
                    self.file.as_raw_fd(),
                    c".".as_ptr(),
                    libc::O_TMPFILE | libc::O_RDWR | libc::O_CLOEXEC,
                    0o666 as libc::c_uint,
                )
            };
            if fd >= 0 {
                // SAFETY: openat returned a new owned descriptor.
                return Ok(Prepared {
                    file: unsafe { File::from_raw_fd(fd) },
                    private: None,
                });
            }
            let error = std::io::Error::last_os_error();
            if !matches!(
                error.raw_os_error(),
                Some(libc::EOPNOTSUPP | libc::EINVAL | libc::EISDIR | libc::ENOENT)
            ) {
                return Err(error.into());
            }
        }
        #[cfg(unix)]
        return self.private_file(temp);
        #[cfg(windows)]
        Ok(Prepared {
            file: self.file(temp, true)?,
        })
    }

    #[cfg(unix)]
    fn private_file(&self, temp: &str) -> Result<Prepared> {
        leaf(temp)?;
        let name = CString::new(temp)?;
        // SAFETY: exclusive mkdir in a pinned directory, with a single leaf.
        if unsafe { libc::mkdirat(self.file.as_raw_fd(), name.as_ptr(), 0o700) } != 0 {
            return Err(std::io::Error::last_os_error().into());
        }
        let private = self.private_dir(temp)?;
        let file = private.file("original.part", true)?;
        Ok(Prepared {
            file,
            private: Some(private),
        })
    }

    #[cfg(unix)]
    fn private_dir(&self, temp: &str) -> Result<Self> {
        use std::os::unix::fs::MetadataExt;
        leaf(temp)?;
        self.check()?;
        let dir = Self::open(&self.path.join(temp))?;
        let meta = dir.file.metadata()?;
        // SAFETY: geteuid has no preconditions.
        ensure!(
            meta.uid() == unsafe { libc::geteuid() } && meta.mode() & 0o077 == 0,
            "Temporary directory is not private"
        );
        Ok(dir)
    }

    fn publish(&self, name: &str, prepared: &Prepared) -> Result<()> {
        leaf(name)?;
        self.check()?;
        #[cfg(any(target_os = "linux", target_os = "macos"))]
        {
            let to = CString::new(name)?;
            let fd = self.file.as_raw_fd();
            let result = if let Some(private) = &prepared.private {
                let from = private.file.as_raw_fd();
                ensure!(
                    fs_watch::file_identity(&private.file("original.part", false)?)?
                        == fs_watch::file_identity(&prepared.file)?,
                    "Prepared file replaced"
                );
                // SAFETY: the source directory is private and both fds are pinned.
                #[cfg(target_os = "linux")]
                unsafe {
                    libc::renameat2(
                        from,
                        c"original.part".as_ptr(),
                        fd,
                        to.as_ptr(),
                        libc::RENAME_NOREPLACE,
                    )
                }
                #[cfg(target_os = "macos")]
                unsafe {
                    libc::renameatx_np(
                        from,
                        c"original.part".as_ptr(),
                        fd,
                        to.as_ptr(),
                        libc::RENAME_EXCL,
                    )
                }
            } else {
                #[cfg(target_os = "linux")]
                {
                    let source =
                        CString::new(format!("/proc/self/fd/{}", prepared.file.as_raw_fd()))?;
                    // SAFETY: the prepared descriptor stays open for this call.
                    unsafe {
                        libc::linkat(
                            libc::AT_FDCWD,
                            source.as_ptr(),
                            fd,
                            to.as_ptr(),
                            libc::AT_SYMLINK_FOLLOW,
                        )
                    }
                }
                #[cfg(target_os = "macos")]
                anyhow::bail!("Missing private directory")
            };
            if result != 0 {
                return Err(std::io::Error::last_os_error().into());
            }
            self.file.sync_all()?;
        }
        #[cfg(windows)]
        windows::publish(&self.file, &prepared.file, name)?;
        #[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
        anyhow::bail!("Exclusive rename unsupported");
        self.check()
    }
}
struct Prepared {
    file: File,
    #[cfg(unix)]
    private: Option<Directory>,
}
#[cfg(unix)]
impl Drop for Prepared {
    fn drop(&mut self) {
        if let Some(dir) = &self.private {
            if dir.check().is_ok() {
                let _ = dir.remove("original.part");
                let _ = fs::remove_dir(&dir.path);
            }
        }
    }
}
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
enum ApprovalPhase {
    Reserved,
    Prepared,
    Published,
    Indexed,
}
#[derive(Serialize, Deserialize)]
struct ApprovalIntent {
    phase: ApprovalPhase,
    root: PathBuf,
    root_id: DirIdentity,
    name: String,
    temp: String,
    prepared: Option<DirIdentity>,
    item: ReviewItem,
    request_id: String,
}
impl ApprovalIntent {
    fn matches(&self, dir: &Directory, name: &str) -> Result<bool> {
        dir.check()?;
        if dir.id != self.root_id || self.prepared.is_none() {
            return Ok(false);
        }
        let file = match dir.file(name, false) {
            Ok(f) => f,
            Err(e)
                if e.downcast_ref::<std::io::Error>()
                    .is_some_and(|err| err.kind() == std::io::ErrorKind::NotFound) =>
            {
                return Ok(false)
            }
            #[cfg(unix)]
            Err(e)
                if e.downcast_ref::<std::io::Error>()
                    .is_some_and(|err| err.raw_os_error() == Some(libc::ELOOP)) =>
            {
                return Ok(false)
            }
            Err(e) => return Err(e),
        };
        Ok(Some(fs_watch::file_identity(&file)?) == self.prepared
            && digest(&staging::read_original(file)?) == self.item.digest)
    }
    fn decision(&self) -> ReviewDecision {
        ReviewDecision {
            digest: self.item.digest.clone(),
            path: Some(self.root.join(&self.name).to_string_lossy().into_owned()),
        }
    }
}
/// A failure that trying again cannot change.
#[derive(Debug)]
pub(super) struct Terminal(&'static str);
impl std::fmt::Display for Terminal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.0)
    }
}
impl std::error::Error for Terminal {}

pub(super) struct Approved {
    pub decision: ReviewDecision,
    /// Saved by this request to this destination, not by an earlier one.
    pub fresh: bool,
}
impl Discovery {
    pub(super) fn intent(&self, id: &str) -> PathBuf {
        self.root.join("intents").join(format!("{id}.json"))
    }
    fn finish(
        &self,
        mut intent: ApprovalIntent,
        index: impl FnOnce(&Path, &Path, DirIdentity) -> Result<()>,
    ) -> Result<ReviewDecision> {
        let id = &intent.item.digest;
        let path = self.intent(id);
        let dir = Directory::open(&intent.root)?;
        ensure!(
            intent.matches(&dir, &intent.name)?,
            "Published file changed"
        );
        intent.phase = ApprovalPhase::Published;
        save(&path, &intent)?;
        index(
            &intent.root,
            &intent.root.join(&intent.name),
            intent.root_id,
        )?;
        ensure!(intent.matches(&dir, &intent.name)?, "Indexed file changed");
        intent.phase = ApprovalPhase::Indexed;
        save(&path, &intent)?;
        save(&self.provenance(id), &intent)?;
        self.clear(&mut self.review_index.lock().unwrap(), &intent.item)?;
        fs::remove_file(&path)?;
        sync_dir(path.parent().unwrap())?;
        Ok(intent.decision())
    }
    fn reconcile(
        &self,
        path: &Path,
        roots: &[PathBuf],
        index: impl FnOnce(&Path, &Path, DirIdentity) -> Result<()>,
    ) -> Result<()> {
        let intent: ApprovalIntent = load(path)?;
        ensure!(
            valid_digest(&intent.item.digest)
                && path == self.intent(&intent.item.digest)
                && intent.name == format!("{}.{}", intent.item.digest, intent.item.format),
            "Invalid approval intent"
        );
        if !roots.contains(&intent.root) {
            return Ok(());
        }
        let dir = Directory::open(&intent.root)?;
        if dir.id == intent.root_id {
            if intent.phase != ApprovalPhase::Reserved && intent.matches(&dir, &intent.name)? {
                // A visible link may have survived a failed directory sync.
                // Retry both barriers before indexing or clearing staging.
                #[cfg(unix)]
                {
                    dir.file(&intent.name, false)?.sync_all()?;
                    dir.file.sync_all()?;
                }
                #[cfg(windows)]
                windows::sync(&dir.file, &intent.name)?;
                self.finish(intent, index)?;
                return Ok(());
            }
            #[cfg(unix)]
            if intent.temp.starts_with(".discovery-") {
                if let Ok(private) = dir.private_dir(&intent.temp) {
                    if let Ok(file) = private.file("original.part", false) {
                        if Some(fs_watch::file_identity(&file)?) == intent.prepared {
                            private.remove("original.part")?;
                        }
                    }
                    let _ = fs::remove_dir(private.path);
                }
            }
            if let Ok(temp) = dir.file(&intent.temp, false) {
                if temp.metadata()?.is_file()
                    && Some(fs_watch::file_identity(&temp)?) == intent.prepared
                {
                    dir.remove(&intent.temp)?;
                }
            }
        }
        // The reserved name is absent or foreign. Retain the pending record.
        fs::remove_file(path)?;
        sync_dir(path.parent().unwrap())
    }
    pub fn has_intents(&self) -> bool {
        self.root.join("intents").is_dir()
    }
    pub fn recover(&self, sessions: &Sessions, id: &str) -> Result<()> {
        let folder = self.root.join("intents");
        if !folder.try_exists()? {
            return Ok(());
        }
        let roots = sessions.discovery_context(id)?.roots;
        for entry in folder.read_dir()? {
            let path = entry?.path();
            if path.extension().is_some_and(|s| s == "json") {
                let Some(digest) = path
                    .file_stem()
                    .and_then(|v| v.to_str())
                    .filter(|s| valid_digest(s))
                else {
                    continue;
                };
                let lock = self.candidate_lock(digest);
                let _guard = lock.lock().unwrap();
                if !path.try_exists()? {
                    continue;
                }
                self.reconcile(&path, &roots, |r, p, identity| {
                    sessions.index_discovery(id, r, p, identity, Box::new(|| Ok(())))
                })?;
            }
        }
        Ok(())
    }
    pub(super) fn saved_decision(&self, id: &str) -> Result<Option<ReviewDecision>> {
        let path = self.provenance(id);
        if !path.try_exists()? {
            return Ok(None);
        }
        Ok(Some(load::<ApprovalIntent>(&path)?.decision()))
    }
    pub fn approve(&self, sessions: &Sessions, req: ApproveRequest) -> Result<ReviewDecision> {
        ensure!(!req.request_id.is_empty(), "Invalid approval");
        Ok(self
            .approve_one(
                sessions,
                &req.session_id,
                &req.digest,
                Path::new(&req.destination_id),
                &req.request_id,
            )?
            .decision)
    }
    pub(super) fn approve_one(
        &self,
        sessions: &Sessions,
        session: &str,
        id: &str,
        root: &Path,
        request_id: &str,
    ) -> Result<Approved> {
        if !valid_digest(id) {
            return Err(Terminal("Invalid digest").into());
        }
        let lock = self.candidate_lock(id);
        let _guard = lock.lock().unwrap();
        let ctx = sessions.discovery_context(session)?;
        ensure!(
            ctx.roots.iter().any(|known| known == root),
            "Unknown destination"
        );
        let path = self.intent(id);
        if path.try_exists()? {
            self.reconcile(&path, &ctx.roots, |r, p, identity| {
                sessions.index_discovery(session, r, p, identity, Box::new(|| Ok(())))
            })?;
            ensure!(!path.try_exists()?, "Approval pending for another root");
        }
        self.save_to(id, root, request_id, |r, p, id, publish| {
            sessions.index_discovery(session, r, p, id, publish)
        })
    }
    fn save_to(
        &self,
        id: &str,
        root: &Path,
        request_id: &str,
        index: impl FnOnce(&Path, &Path, DirIdentity, Publish) -> Result<()>,
    ) -> Result<Approved> {
        let provenance = self.provenance(id);
        if provenance.try_exists()? {
            let saved: ApprovalIntent = load(&provenance)?;
            return Ok(Approved {
                fresh: saved.request_id == request_id && saved.root == root,
                decision: saved.decision(),
            });
        }
        let item = self
            .review_index
            .lock()
            .unwrap()
            .pending
            .get(id)
            .cloned()
            .ok_or(Terminal(staging::NOT_STAGED))?;
        let decision = self.promote(item, root.to_owned(), request_id.to_owned(), index)?;
        Ok(Approved {
            decision,
            fresh: true,
        })
    }
    /// Approves without a catalog session.
    #[cfg(test)]
    pub(super) fn approve_into(&self, root: &Path, id: &str, request_id: &str) -> Result<Approved> {
        self.save_to(id, root, request_id, |_, _, _, publish| publish())
    }
    fn promote(
        &self,
        item: ReviewItem,
        root: PathBuf,
        request_id: String,
        index: impl FnOnce(&Path, &Path, DirIdentity, Publish) -> Result<()>,
    ) -> Result<ReviewDecision> {
        let dir = Directory::open(&root)?;
        let path = self.intent(&item.digest);
        let mut intent = ApprovalIntent {
            phase: ApprovalPhase::Reserved,
            root,
            root_id: dir.id,
            name: format!("{}.{}", item.digest, item.format),
            temp: format!(".discovery-{}.part", crate::generate_token()?),
            prepared: None,
            item,
            request_id,
        };
        {
            // A batch discard reads intents under this lock, so an image is
            // either claimed here first or already held.
            let index = self.decide()?;
            if !index.is_visible(&intent.item.digest) {
                return Err(Terminal(staging::NOT_STAGED).into());
            }
            save(&path, &intent)?;
        }
        let prepared = match self.copy_staged(&dir, &path, &mut intent) {
            Ok(prepared) => prepared,
            Err(error) => {
                // Nothing is visible yet. Leave the image free for another
                // decision.
                #[cfg(windows)]
                if intent.prepared.is_some() {
                    let _ = dir.remove(&intent.temp);
                }
                fs::remove_file(&path)?;
                sync_dir(path.parent().unwrap())?;
                return Err(error);
            }
        };
        let name = intent.name.clone();
        if let Err(error) = index(
            &intent.root,
            &intent.root.join(&name),
            dir.id,
            Box::new(move || dir.publish(&name, &prepared)),
        ) {
            // A rejected handoff or collision must leave the original free
            // for another decision. Keep the intent if the link became visible
            // but directory sync or indexing failed.
            if let Ok(root) = Directory::open(&intent.root) {
                if root.id == intent.root_id && !intent.matches(&root, &intent.name)? {
                    #[cfg(windows)]
                    if intent.matches(&root, &intent.temp)? {
                        root.remove(&intent.temp)?;
                    }
                    fs::remove_file(&path)?;
                    sync_dir(path.parent().unwrap())?;
                }
            }
            return Err(error);
        }
        self.finish(intent, |_, _, _| Ok(()))
    }
    /// Copies the staged original to an unpublished file in the destination.
    fn copy_staged(
        &self,
        dir: &Directory,
        path: &Path,
        intent: &mut ApprovalIntent,
    ) -> Result<Prepared> {
        let staged = Directory::open(&self.root.join("pending"))
            .and_then(|dir| dir.file(&intent.name, false))
            .map_err(|error| {
                if staging::is_missing(&error) {
                    Terminal(staging::NOT_STAGED).into()
                } else {
                    error
                }
            })?;
        let bytes = staging::read_original(staged)?;
        if digest(&bytes) != intent.item.digest {
            return Err(Terminal("Staged bytes changed").into());
        }
        let mut prepared = dir.prepare(&intent.temp)?;
        intent.prepared = Some(fs_watch::file_identity(&prepared.file)?);
        save(path, intent)?;
        prepared.file.write_all(&bytes)?;
        prepared.file.sync_all()?;
        drop(bytes);
        use std::io::Seek;
        prepared.file.rewind()?;
        let mut hash = Sha256::new();
        let mut buf = [0; 16384];
        loop {
            let n = prepared.file.read(&mut buf)?;
            if n == 0 {
                break;
            }
            hash.update(&buf[..n]);
        }
        ensure!(
            hex::encode(hash.finalize()) == intent.item.digest,
            "Prepared file changed"
        );
        intent.phase = ApprovalPhase::Prepared;
        save(path, intent)?;
        Ok(prepared)
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    fn fixture() -> (tempfile::TempDir, Arc<Discovery>, ApprovalIntent, Vec<u8>) {
        let scratch = tempfile::tempdir().unwrap();
        let state = scratch.path().join("state");
        fs::create_dir_all(&state).unwrap();
        let service = Discovery::new(
            &state,
            Supervisor::start(&state, None, &[]).unwrap(),
            Scheduler::default(),
        );
        let root = scratch.path().join("out");
        fs::create_dir(&root).unwrap();
        let mut bytes = std::io::Cursor::new(vec![]);
        image::DynamicImage::new_rgb8(9, 10)
            .write_to(&mut bytes, image::ImageFormat::Png)
            .unwrap();
        let bytes = bytes.into_inner();
        let id = digest(&bytes);
        assert!(service
            .stage(&bytes, "https://example.org", "test", || false)
            .unwrap());
        let intent = ApprovalIntent {
            phase: ApprovalPhase::Reserved,
            root_id: fs_watch::dir_identity(&root).unwrap(),
            root,
            name: format!("{id}.png"),
            temp: ".hidden.part".into(),
            prepared: None,
            item: service.item(&id).unwrap(),
            request_id: "req".into(),
        };
        (scratch, service, intent, bytes)
    }
    #[cfg(unix)]
    #[test]
    fn discovery_approval_handle_and_private_fallback_follow_umask() {
        use std::os::unix::fs::PermissionsExt;
        for fallback in [false, true] {
            let (_tmp, _service, intent, bytes) = fixture();
            let dir = Directory::open(&intent.root).unwrap();
            let reference = intent.root.join("reference");
            fs::write(&reference, b"").unwrap();
            let mut prepared = if fallback {
                dir.private_file(&intent.temp)
            } else {
                dir.prepare(&intent.temp)
            }
            .unwrap();
            prepared.file.write_all(&bytes).unwrap();
            prepared.file.sync_all().unwrap();
            if prepared.private.is_none() {
                fs::write(intent.root.join(&intent.temp), b"unrelated").unwrap();
            }
            dir.publish(&intent.name, &prepared).unwrap();
            let path = intent.root.join(&intent.name);
            assert_eq!(fs::read(&path).unwrap(), bytes);
            assert_eq!(
                fs::metadata(path).unwrap().permissions().mode(),
                fs::metadata(reference).unwrap().permissions().mode()
            );
        }
    }
    #[test]
    fn discovery_collision_never_replaces_or_claims_foreign_bytes() {
        let (_tmp, service, intent, _) = fixture();
        let foreign = intent.root.join(&intent.name);
        fs::write(&foreign, b"other").unwrap();
        assert!(service
            .promote(
                intent.item.clone(),
                intent.root,
                "req".into(),
                |_, _, _, publish| publish()
            )
            .is_err());
        assert_eq!(fs::read(foreign).unwrap(), b"other");
        assert!(service.item(&intent.item.digest).is_ok());
        assert!(!service.intent(&intent.item.digest).exists());
    }
    #[test]
    fn discovery_prepared_visible_after_failed_handoff_preserves_original_until_recovered() {
        let (_tmp, service, intent, bytes) = fixture();
        let id = &intent.item.digest;
        let path = service.intent(id);
        let root = &intent.root;
        let destination = root.join(&intent.name);
        let result = service.promote(
            intent.item.clone(),
            root.clone(),
            "request".into(),
            |_, _, _, publish| {
                publish()?;
                anyhow::bail!("Interrupted after publication")
            },
        );
        assert!(result.is_err());
        assert_eq!(
            load::<ApprovalIntent>(&path).unwrap().phase,
            ApprovalPhase::Prepared
        );
        assert_eq!(fs::read(&destination).unwrap(), bytes);
        assert_eq!(fs::read(service.pending(id, "png")).unwrap(), bytes);
        assert!(!service.provenance(id).exists());
        service
            .reconcile(&path, std::slice::from_ref(root), |_, file, identity| {
                assert_eq!(identity, intent.root_id);
                assert_eq!(file, destination);
                assert_eq!(service.pending_count(), 1);
                Ok(())
            })
            .unwrap();
        assert_eq!(service.pending_count(), 0);
        assert!(service.provenance(id).is_file());
        assert!(!path.exists() && !service.pending(id, "png").exists());
    }
    #[test]
    fn discovery_recovery_at_every_phase_and_after_atomic_rename() {
        use ApprovalPhase::*;
        for (phase, renamed, foreign) in [
            (Reserved, false, false),
            (Prepared, false, false),
            (Prepared, true, false),
            (Published, true, false),
            (Indexed, true, false),
            (Published, true, true),
        ] {
            let (_tmp, service, mut intent, bytes) = fixture();
            let id = &intent.item.digest;
            let path = service.intent(id);
            let dir = Directory::open(&intent.root).unwrap();
            if phase != Reserved {
                let mut prepared = dir.prepare(&intent.temp).unwrap();
                let temp = &mut prepared.file;
                temp.write_all(&bytes).unwrap();
                temp.sync_all().unwrap();
                intent.prepared = Some(fs_watch::file_identity(temp).unwrap());
                if renamed {
                    dir.publish(&intent.name, &prepared).unwrap()
                }
                if foreign {
                    fs::remove_file(intent.root.join(&intent.name)).unwrap();
                    fs::write(intent.root.join(&intent.name), &bytes).unwrap();
                }
            }
            intent.phase = phase;
            save(&path, &intent).unwrap();
            let mut indexed = false;
            service
                .reconcile(&path, std::slice::from_ref(&intent.root), |_, _, _| {
                    indexed = true;
                    Ok(())
                })
                .unwrap();
            assert_eq!(indexed, renamed && !foreign);
            assert_eq!(service.provenance(id).exists(), indexed);
            assert_eq!(service.pending(id, "json").exists(), !indexed);
            assert!(!path.exists());
            assert!(!intent.root.join(&intent.temp).exists());
            if renamed {
                assert_eq!(fs::read(intent.root.join(&intent.name)).unwrap(), bytes)
            }
        }
    }
}
