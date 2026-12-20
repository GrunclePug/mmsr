//! Native file and folder chooser backends.

use std::path::{Path, PathBuf};

/// Result of asking the OS for a folder or a file, via [`pick_folder_dialog`]
/// or [`pick_image_dialog`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum FolderPickOutcome {
    Selected(String),
    Cancelled,
    Unavailable(String),
}

/// What a native dialog asks the user to choose.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum DialogKind {
    Folder,
    Image,
    Morph,
}

impl DialogKind {
    #[cfg(unix)]
    fn title(self) -> &'static str {
        match self {
            Self::Folder => "Select media folder",
            Self::Image => "Choose an image",
            Self::Morph => "Choose an image or video",
        }
    }

    /// Choosing folders came to the file chooser portal later than files.
    #[cfg(all(unix, not(target_os = "macos")))]
    fn min_portal_version(self) -> u32 {
        match self {
            Self::Folder => 3,
            Self::Image | Self::Morph => 1,
        }
    }
}

/// Resolves an initial directory hint for the folder picker to an existing
/// absolute directory, falling back to its parent when the hint points to a
/// file or a removed leaf folder.
fn resolve_initial_directory(initial: Option<&str>) -> Option<PathBuf> {
    let raw = initial?;
    if raw.is_empty() {
        return None;
    }
    let path = Path::new(raw);
    let candidate = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    if candidate.is_dir() {
        Some(candidate)
    } else {
        candidate
            .parent()
            .filter(|parent| parent.is_dir())
            .map(Path::to_path_buf)
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
fn hex_nibble(byte: u8) -> Option<u8> {
    match byte {
        b'0'..=b'9' => Some(byte - b'0'),
        b'a'..=b'f' => Some(byte - b'a' + 10),
        b'A'..=b'F' => Some(byte - b'A' + 10),
        _ => None,
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
fn percent_decode_uri_path(encoded: &str) -> Result<Vec<u8>, String> {
    let input = encoded.as_bytes();
    let mut out = Vec::with_capacity(input.len());
    let mut i = 0;
    while i < input.len() {
        if input[i] == b'%' {
            if i + 2 >= input.len() {
                return Err("Selected URI has an incomplete percent-escape.".to_owned());
            }
            let (Some(hi), Some(lo)) = (hex_nibble(input[i + 1]), hex_nibble(input[i + 2])) else {
                return Err("Selected URI has an invalid percent-escape.".to_owned());
            };
            out.push((hi << 4) | lo);
            i += 3;
        } else {
            out.push(input[i]);
            i += 1;
        }
    }
    Ok(out)
}

#[cfg(all(unix, not(target_os = "macos")))]
fn file_uri_to_local_path(uri: &str) -> Result<String, String> {
    let Some((scheme, rest)) = uri.split_once("://") else {
        return Err(format!(
            "Selected location is not on this computer ({uri})."
        ));
    };
    if !scheme.eq_ignore_ascii_case("file") {
        return Err(format!(
            "Selected location is not on this computer ({uri})."
        ));
    }
    let Some(slash) = rest.find('/') else {
        return Err(format!(
            "Selected location is not on this computer ({uri})."
        ));
    };
    let authority = &rest[..slash];
    if !authority.is_empty() && !authority.eq_ignore_ascii_case("localhost") {
        return Err(format!(
            "Selected location is not on this computer ({uri})."
        ));
    }
    let encoded_path = &rest[slash..];
    if encoded_path.contains(['?', '#']) {
        return Err(format!(
            "Selected location is not on this computer ({uri})."
        ));
    }
    let bytes = percent_decode_uri_path(encoded_path)?;
    if bytes.contains(&0) {
        return Err("Selected path contains a NUL byte.".to_owned());
    }
    let decoded =
        String::from_utf8(bytes).map_err(|_| "Selected path is not valid UTF-8.".to_owned())?;
    let trimmed = if decoded.len() > 1 {
        decoded.trim_end_matches('/')
    } else {
        decoded.as_str()
    };
    let normalized = if trimmed.is_empty() { "/" } else { trimmed };
    if !Path::new(normalized).is_absolute() {
        return Err(format!(
            "Selected location is not on this computer ({uri})."
        ));
    }
    Ok(normalized.to_owned())
}

#[cfg(all(unix, not(target_os = "macos")))]
fn portal_uris_to_outcome(uris: &[ashpd::Uri]) -> FolderPickOutcome {
    let Some(first) = uris.first() else {
        return FolderPickOutcome::Cancelled;
    };
    match file_uri_to_local_path(first.as_str()) {
        Ok(path) => FolderPickOutcome::Selected(path),
        Err(message) => FolderPickOutcome::Unavailable(message),
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
const PORTAL_DESTINATION: &str = "org.freedesktop.portal.Desktop";
#[cfg(all(unix, not(target_os = "macos")))]
const PORTAL_PATH: &str = "/org/freedesktop/portal/desktop";
#[cfg(all(unix, not(target_os = "macos")))]
const FILE_CHOOSER_INTERFACE: &str = "org.freedesktop.portal.FileChooser";
#[cfg(all(unix, not(target_os = "macos")))]
const NO_PORTAL_MESSAGE: &str =
    "No desktop file-chooser portal available (install xdg-desktop-portal and a portal backend).";

#[cfg(all(unix, not(target_os = "macos")))]
fn is_missing_portal_dbus_error(error_name: &str, detail: Option<&str>) -> bool {
    matches!(
        error_name,
        "org.freedesktop.DBus.Error.ServiceUnknown"
            | "org.freedesktop.DBus.Error.NameHasNoOwner"
            | "org.freedesktop.DBus.Error.UnknownObject"
            | "org.freedesktop.DBus.Error.UnknownInterface"
            | "org.freedesktop.DBus.Error.UnknownProperty"
    ) || (error_name == "org.freedesktop.DBus.Error.InvalidArgs"
        && detail.is_some_and(|message| message.contains(FILE_CHOOSER_INTERFACE)))
}

#[cfg(all(unix, not(target_os = "macos")))]
fn portal_dbus_error_to_outcome(error: ashpd::zbus::Error) -> FolderPickOutcome {
    let missing_portal = match &error {
        ashpd::zbus::Error::FDO(fdo) => {
            matches!(
                fdo.as_ref(),
                ashpd::zbus::fdo::Error::ServiceUnknown(_)
                    | ashpd::zbus::fdo::Error::NameHasNoOwner(_)
                    | ashpd::zbus::fdo::Error::UnknownObject(_)
                    | ashpd::zbus::fdo::Error::UnknownInterface(_)
                    | ashpd::zbus::fdo::Error::UnknownProperty(_)
            ) || matches!(
                fdo.as_ref(),
                ashpd::zbus::fdo::Error::InvalidArgs(detail)
                    if detail.contains(FILE_CHOOSER_INTERFACE)
            )
        }
        ashpd::zbus::Error::MethodError(name, detail, _) => {
            is_missing_portal_dbus_error(name.as_str(), detail.as_deref())
        }
        _ => false,
    };
    if missing_portal {
        return FolderPickOutcome::Unavailable(NO_PORTAL_MESSAGE.to_owned());
    }
    FolderPickOutcome::Unavailable(format!("File dialog failed ({error})."))
}

#[cfg(all(unix, not(target_os = "macos")))]
fn portal_error_to_outcome(error: ashpd::Error) -> FolderPickOutcome {
    match error {
        ashpd::Error::Response(ashpd::desktop::ResponseError::Cancelled)
        | ashpd::Error::Portal(ashpd::PortalError::Cancelled(_)) => FolderPickOutcome::Cancelled,
        ashpd::Error::PortalNotFound(_) => FolderPickOutcome::Unavailable(NO_PORTAL_MESSAGE.to_owned()),
        ashpd::Error::RequiresVersion(required, current) => FolderPickOutcome::Unavailable(format!(
            "Desktop file-chooser portal is too old for folder selection (v{current}, needs v{required}+)."
        )),
        ashpd::Error::Zbus(zbus_error) => portal_dbus_error_to_outcome(zbus_error),
        other => FolderPickOutcome::Unavailable(format!("File dialog failed ({other}).")),
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
async fn wait_for_portal_owner_change(
    owner_changes: &mut ashpd::zbus::fdo::NameOwnerChangedStream,
    initial_owner: &str,
) {
    use futures_lite::StreamExt;

    while let Some(signal) = owner_changes.next().await {
        let Ok(args) = signal.args() else {
            return;
        };
        if args.name().as_str() != PORTAL_DESTINATION {
            continue;
        }
        let new_owner = args.new_owner().as_ref().map(|owner| owner.as_str());
        if new_owner != Some(initial_owner) {
            return;
        }
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
async fn pick_via_portal_async(
    kind: DialogKind,
    initial_directory: Option<&Path>,
) -> FolderPickOutcome {
    use std::future::Future;

    // Open a dedicated session bus connection inside this runtime: ashpd's
    // default cached connection stops working once the first per-call runtime
    // is dropped.
    let connection = match ashpd::zbus::Connection::session().await {
        Ok(connection) => connection,
        Err(error) => return portal_dbus_error_to_outcome(error),
    };

    // Query `FileChooser.version` directly instead of relying on `ashpd`'s
    // proxy constructor, which falls back to v1 when the service is absent.
    let raw_proxy: ashpd::zbus::Proxy<'_> = match ashpd::zbus::proxy::Builder::new(&connection)
        .destination(PORTAL_DESTINATION)
        .path(PORTAL_PATH)
        .interface(FILE_CHOOSER_INTERFACE)
        .cache_properties(ashpd::zbus::proxy::CacheProperties::No)
        .build()
        .await
    {
        Ok(proxy) => proxy,
        Err(error) => return portal_dbus_error_to_outcome(error),
    };
    let version = match raw_proxy.get_property::<u32>("version").await {
        Ok(version) => version,
        Err(error) => return portal_dbus_error_to_outcome(error),
    };
    if version < kind.min_portal_version() {
        return portal_error_to_outcome(ashpd::Error::RequiresVersion(
            kind.min_portal_version(),
            version,
        ));
    }

    // Watch the portal's bus owner before sending `OpenFile` so a portal crash
    // or restart cannot leave the picker thread waiting forever.
    let dbus_proxy = match ashpd::zbus::fdo::DBusProxy::new(&connection).await {
        Ok(proxy) => proxy,
        Err(error) => return portal_dbus_error_to_outcome(error),
    };
    let mut owner_changes = match dbus_proxy
        .receive_name_owner_changed_with_args(&[(0, PORTAL_DESTINATION)])
        .await
    {
        Ok(stream) => stream,
        Err(error) => return portal_dbus_error_to_outcome(error),
    };
    let portal_bus_name: ashpd::zbus::names::BusName<'_> =
        PORTAL_DESTINATION.try_into().expect("valid D-Bus name");
    let initial_owner = match dbus_proxy.get_name_owner(portal_bus_name).await {
        Ok(owner) => owner.to_string(),
        Err(error) => return portal_dbus_error_to_outcome(error.into()),
    };

    let mut request = ashpd::desktop::file_chooser::SelectedFiles::open_file()
        .title(kind.title())
        .directory(kind == DialogKind::Folder)
        .connection(Some(connection));
    if kind != DialogKind::Folder {
        let filter = if kind == DialogKind::Morph {
            ashpd::desktop::file_chooser::FileFilter::new("Images and videos").mimetype("video/*")
        } else {
            ashpd::desktop::file_chooser::FileFilter::new("Images")
        };
        request = request.filter(
            ["image/png", "image/jpeg", "image/webp", "image/bmp"]
                .into_iter()
                .fold(filter, |filter, mimetype| filter.mimetype(mimetype)),
        );
    }
    if let Some(dir) = initial_directory {
        request = match request.current_folder(dir) {
            Ok(request) => request,
            Err(error) => return portal_error_to_outcome(error),
        };
    }

    let mut response_fut = std::pin::pin!(async { request.send().await?.response() });
    let mut owner_lost_fut = std::pin::pin!(wait_for_portal_owner_change(
        &mut owner_changes,
        &initial_owner
    ));

    match std::future::poll_fn(|cx| {
        if let std::task::Poll::Ready(result) = response_fut.as_mut().poll(cx) {
            return std::task::Poll::Ready(Ok(result));
        }
        if let std::task::Poll::Ready(()) = owner_lost_fut.as_mut().poll(cx) {
            return std::task::Poll::Ready(Err(()));
        }
        std::task::Poll::Pending
    })
    .await
    {
        Ok(Ok(selected)) => portal_uris_to_outcome(selected.uris()),
        Ok(Err(error)) => portal_error_to_outcome(error),
        Err(()) => FolderPickOutcome::Unavailable(
            "Desktop file-chooser portal closed before responding.".to_owned(),
        ),
    }
}

#[cfg(all(unix, not(target_os = "macos")))]
fn pick_via_portal(kind: DialogKind, initial_directory: Option<&Path>) -> FolderPickOutcome {
    let runtime = match tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
    {
        Ok(runtime) => runtime,
        Err(error) => {
            return FolderPickOutcome::Unavailable(format!("File dialog failed ({error})."));
        }
    };
    runtime.block_on(pick_via_portal_async(kind, initial_directory))
}

/// Opens a native folder picker. `initial_directory` re-opens the dialog where
/// the user last picked.
pub(crate) fn pick_folder_dialog(initial_directory: Option<&str>) -> FolderPickOutcome {
    pick_path_dialog(DialogKind::Folder, initial_directory)
}

/// Opens a native dialog to choose one image file.
pub(crate) fn pick_image_dialog(initial_directory: Option<&str>) -> FolderPickOutcome {
    pick_path_dialog(DialogKind::Image, initial_directory)
}

/// The scenery picker remains image-only.
pub(crate) fn pick_morph_dialog(initial_directory: Option<&str>) -> FolderPickOutcome {
    pick_path_dialog(DialogKind::Morph, initial_directory)
}

/// On Windows, prefers `pwsh` (PowerShell 7 / .NET Core), where
/// `FolderBrowserDialog` is the modern Vista-style dialog with an editable
/// path bar, falling back to legacy `powershell -STA`. On Linux and other
/// Unix desktops, calls the Freedesktop XDG Desktop Portal `FileChooser`
/// interface over D-Bus so the user's configured portal backend handles the
/// dialog. On macOS, uses `osascript`.
fn pick_path_dialog(kind: DialogKind, initial_directory: Option<&str>) -> FolderPickOutcome {
    let initial_directory = resolve_initial_directory(initial_directory);

    #[cfg(target_os = "windows")]
    {
        let image_script = r#"
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.OpenFileDialog
if ($env:SPATIAL_VIEWER_PICKER_KIND -eq 'morph') {
    $dialog.Title = 'Choose an image or video'
    $dialog.Filter = 'Images and videos|*.png;*.jpg;*.jpeg;*.webp;*.bmp;*.avi;*.m4v;*.mp4;*.mkv;*.mov;*.ogv;*.webm|All files|*.*'
} else {
    $dialog.Title = 'Choose an image'
    $dialog.Filter = 'Images|*.png;*.jpg;*.jpeg;*.webp;*.bmp|All files|*.*'
}
if ($env:SPATIAL_VIEWER_PICKER_START) {
    $dialog.InitialDirectory = $env:SPATIAL_VIEWER_PICKER_START
}
if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
    [Console]::Out.Write($dialog.FileName)
}
"#;
        let folder_script = r#"
Add-Type -AssemblyName System.Windows.Forms
$dialog = New-Object System.Windows.Forms.FolderBrowserDialog
$dialog.ShowNewFolderButton = $false
try {
    $dialog.Description = 'Select media folder'
    $dialog.UseDescriptionForTitle = $true
} catch {}
if ($env:SPATIAL_VIEWER_PICKER_START) {
    try { $dialog.InitialDirectory = $env:SPATIAL_VIEWER_PICKER_START }
    catch { $dialog.SelectedPath = $env:SPATIAL_VIEWER_PICKER_START }
}
if ($dialog.ShowDialog() -eq [System.Windows.Forms.DialogResult]::OK) {
    [Console]::Out.Write($dialog.SelectedPath)
}
"#;
        let script = match kind {
            DialogKind::Folder => folder_script,
            DialogKind::Image | DialogKind::Morph => image_script,
        };
        for (shell, extra_args) in [("pwsh", [].as_slice()), ("powershell", ["-STA"].as_slice())] {
            let mut command = std::process::Command::new(shell);
            command.arg("-NoProfile");
            command.args(extra_args);
            command.args(["-Command", script]);
            command.env(
                "SPATIAL_VIEWER_PICKER_KIND",
                if kind == DialogKind::Morph {
                    "morph"
                } else {
                    "image"
                },
            );
            if let Some(initial) = initial_directory.as_deref() {
                command.env("SPATIAL_VIEWER_PICKER_START", initial);
            }
            let Ok(output) = command.output() else {
                continue;
            };
            if !output.status.success() {
                continue;
            }
            let selected = String::from_utf8_lossy(&output.stdout)
                .trim_end_matches(['\r', '\n'])
                .to_owned();
            return if selected.is_empty() {
                FolderPickOutcome::Cancelled
            } else {
                FolderPickOutcome::Selected(selected)
            };
        }
        FolderPickOutcome::Unavailable(
            "No file dialog available (PowerShell could not be started).".to_owned(),
        )
    }

    #[cfg(target_os = "macos")]
    {
        let title = kind.title();
        let choose = match kind {
            DialogKind::Folder => format!("choose folder with prompt \"{title}\""),
            DialogKind::Morph => format!("choose file of type {{\"public.image\", \"public.movie\"}} with prompt \"{title}\""),
            DialogKind::Image => {
                format!("choose file of type {{\"public.image\"}} with prompt \"{title}\"")
            }
        };
        let script = format!(
            "on run argv\n\
             if (count of argv) > 0 then\n\
               set chosen to {choose} default location (POSIX file (item 1 of argv))\n\
             else\n\
               set chosen to {choose}\n\
             end if\n\
             return POSIX path of chosen\n\
             end run"
        );
        let mut command = std::process::Command::new("osascript");
        command.args(["-e", &script]);
        if let Some(initial) = initial_directory.as_deref() {
            command.arg(initial);
        }
        let output = match command.output() {
            Ok(output) => output,
            Err(error) => {
                return FolderPickOutcome::Unavailable(format!(
                    "File dialog failed (osascript: {error})."
                ));
            }
        };
        if output.status.success() {
            let trimmed = output.stdout.strip_suffix(b"\n").unwrap_or(&output.stdout);
            if trimmed.is_empty() {
                return FolderPickOutcome::Cancelled;
            }
            let Ok(path_str) = std::str::from_utf8(trimmed) else {
                return FolderPickOutcome::Unavailable(
                    "Selected path is not valid UTF-8.".to_owned(),
                );
            };
            let selected = if path_str.len() > 1 {
                path_str.strip_suffix('/').unwrap_or(path_str)
            } else {
                path_str
            };
            if !Path::new(selected).is_absolute() {
                return FolderPickOutcome::Unavailable(format!(
                    "Selected location is not on this computer ({selected})."
                ));
            }
            return FolderPickOutcome::Selected(selected.to_owned());
        }
        let stderr = String::from_utf8_lossy(&output.stderr);
        if stderr.contains("(-128)") {
            return FolderPickOutcome::Cancelled;
        }
        let detail = stderr
            .lines()
            .rev()
            .find(|line| !line.trim().is_empty())
            .map(str::trim)
            .unwrap_or("unexpected exit");
        FolderPickOutcome::Unavailable(format!("File dialog failed (osascript: {detail})."))
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    {
        pick_via_portal(kind, initial_directory.as_deref())
    }

    #[cfg(not(any(target_os = "windows", unix)))]
    {
        let _ = (kind, initial_directory);
        FolderPickOutcome::Unavailable("File dialog is not supported on this platform.".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use std::sync::atomic::Ordering;

    use super::*;

    struct OwnedEmptyTempDir(PathBuf);

    impl OwnedEmptyTempDir {
        fn new(prefix: &str) -> Self {
            use std::sync::atomic::AtomicU64;
            use std::time::{SystemTime, UNIX_EPOCH};

            static NEXT_ID: AtomicU64 = AtomicU64::new(0);
            let pid = std::process::id();
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map_or(0, |d| d.as_nanos());
            for _ in 0..64 {
                let seq = NEXT_ID.fetch_add(1, Ordering::Relaxed);
                let path = std::env::temp_dir().join(format!("{prefix}_{pid}_{nanos}_{seq}"));
                match std::fs::create_dir(&path) {
                    Ok(()) => return Self(path),
                    Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                    Err(error) => panic!("failed to create temp test directory: {error}"),
                }
            }
            panic!("failed to allocate unique temp test directory");
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for OwnedEmptyTempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir(&self.0);
        }
    }

    #[test]
    fn resolve_initial_directory_handles_existing_dir_missing_leaf_and_empty() {
        let base_dir = OwnedEmptyTempDir::new("spatial_viewer_picker_test");
        let base = base_dir.path();

        assert_eq!(resolve_initial_directory(None), None);
        assert_eq!(resolve_initial_directory(Some("")), None);
        assert_eq!(
            resolve_initial_directory(Some(base.to_str().unwrap())),
            Some(base.to_path_buf())
        );
        let missing_leaf = base.join("deleted_leaf");
        assert_eq!(
            resolve_initial_directory(Some(missing_leaf.to_str().unwrap())),
            Some(base.to_path_buf())
        );
        let missing_tree = base.join("missing_parent").join("missing_leaf");
        assert_eq!(
            resolve_initial_directory(Some(missing_tree.to_str().unwrap())),
            None
        );

        let cwd = std::env::current_dir().unwrap();
        let relative_missing_leaf = format!(
            "__nonexistent_picker_hint_{}_{}",
            std::process::id(),
            base.file_name().unwrap().to_str().unwrap()
        );
        assert_eq!(
            resolve_initial_directory(Some(&relative_missing_leaf)),
            Some(cwd)
        );
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn file_uri_to_local_path_decodes_local_uris_and_rejects_remote_or_invalid() {
        assert_eq!(
            file_uri_to_local_path("file:///tmp/my%20folder%20"),
            Ok("/tmp/my folder ".to_owned())
        );
        assert_eq!(
            file_uri_to_local_path("file:///tmp/media%0A"),
            Ok("/tmp/media\n".to_owned())
        );
        assert_eq!(
            file_uri_to_local_path("file:///tmp/a%3Fb%23c%2520/"),
            Ok("/tmp/a?b#c%20".to_owned())
        );
        assert_eq!(file_uri_to_local_path("file:///"), Ok("/".to_owned()));
        assert_eq!(
            file_uri_to_local_path("file://localhost/tmp/dir"),
            Ok("/tmp/dir".to_owned())
        );
        assert_eq!(
            file_uri_to_local_path("FILE:///tmp/dir"),
            Ok("/tmp/dir".to_owned())
        );

        assert!(file_uri_to_local_path("smb://host/share").is_err());
        assert!(file_uri_to_local_path("file://remote-host/share").is_err());
        assert!(file_uri_to_local_path("file:///tmp/a?query").is_err());
        assert!(file_uri_to_local_path("file:///tmp/a#frag").is_err());
        assert_eq!(
            file_uri_to_local_path("file:///tmp/%FF"),
            Err("Selected path is not valid UTF-8.".to_owned())
        );
        assert_eq!(
            file_uri_to_local_path("file:///tmp/a%00b"),
            Err("Selected path contains a NUL byte.".to_owned())
        );
        assert!(file_uri_to_local_path("file:///tmp/bad%2").is_err());
        assert!(file_uri_to_local_path("file:///tmp/bad%ZZ").is_err());
    }

    #[cfg(all(unix, not(target_os = "macos")))]
    #[test]
    fn portal_outcomes_map_uris_cancellations_and_errors() {
        assert_eq!(portal_uris_to_outcome(&[]), FolderPickOutcome::Cancelled);
        let local = ashpd::Uri::parse("file:///media/my%20catalog").unwrap();
        assert_eq!(
            portal_uris_to_outcome(&[local]),
            FolderPickOutcome::Selected("/media/my catalog".to_owned())
        );
        let remote = ashpd::Uri::parse("smb://host/share").unwrap();
        assert_eq!(
            portal_uris_to_outcome(&[remote]),
            FolderPickOutcome::Unavailable(
                "Selected location is not on this computer (smb://host/share).".to_owned()
            )
        );

        assert_eq!(
            portal_error_to_outcome(ashpd::Error::Response(
                ashpd::desktop::ResponseError::Cancelled
            )),
            FolderPickOutcome::Cancelled
        );
        assert_eq!(
            portal_error_to_outcome(ashpd::Error::Portal(ashpd::PortalError::Cancelled(
                "cancelled".to_owned()
            ))),
            FolderPickOutcome::Cancelled
        );
        match portal_error_to_outcome(ashpd::Error::Response(ashpd::desktop::ResponseError::Other))
        {
            FolderPickOutcome::Unavailable(message) => {
                assert!(message.starts_with("File dialog failed ("));
            }
            other => panic!("expected Unavailable on ResponseError::Other, got {other:?}"),
        }
        assert_eq!(
            portal_error_to_outcome(ashpd::Error::RequiresVersion(3, 2)),
            FolderPickOutcome::Unavailable(
                "Desktop file-chooser portal is too old for folder selection (v2, needs v3+)."
                    .to_owned()
            )
        );
        assert!(is_missing_portal_dbus_error(
            "org.freedesktop.DBus.Error.ServiceUnknown",
            None
        ));
        assert!(is_missing_portal_dbus_error(
            "org.freedesktop.DBus.Error.UnknownInterface",
            None
        ));
        assert!(is_missing_portal_dbus_error(
            "org.freedesktop.DBus.Error.InvalidArgs",
            Some("No such interface 'org.freedesktop.portal.FileChooser'")
        ));
        assert!(!is_missing_portal_dbus_error(
            "org.freedesktop.DBus.Error.AccessDenied",
            None
        ));
        assert_eq!(
            portal_dbus_error_to_outcome(ashpd::zbus::Error::FDO(Box::new(
                ashpd::zbus::fdo::Error::ServiceUnknown(
                    "The name org.freedesktop.portal.Desktop was not provided".to_owned()
                )
            ))),
            FolderPickOutcome::Unavailable(NO_PORTAL_MESSAGE.to_owned())
        );
        assert_eq!(
            portal_dbus_error_to_outcome(ashpd::zbus::Error::FDO(Box::new(
                ashpd::zbus::fdo::Error::InvalidArgs(
                    "No such interface 'org.freedesktop.portal.FileChooser'".to_owned()
                )
            ))),
            FolderPickOutcome::Unavailable(NO_PORTAL_MESSAGE.to_owned())
        );
        match portal_dbus_error_to_outcome(ashpd::zbus::Error::FDO(Box::new(
            ashpd::zbus::fdo::Error::AccessDenied("denied".to_owned()),
        ))) {
            FolderPickOutcome::Unavailable(message) => {
                assert!(message.starts_with("File dialog failed ("));
                assert!(message.contains("denied"));
            }
            other => panic!("expected generic Unavailable for AccessDenied, got {other:?}"),
        }
    }
}
