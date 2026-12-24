"""Build and launch Spatial Host, its plugins, and the spatial viewer."""

from __future__ import annotations

import argparse
import contextlib
import errno
import http.client
import json
import math
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import tomllib
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache, wraps
from pathlib import Path
from tempfile import TemporaryDirectory, mkdtemp
from types import FrameType
from typing import Any

STARTUP_TIMEOUT_SECONDS = 30.0
POLL_INTERVAL_SECONDS = 0.1
REMOTE_POLL_INTERVAL_SECONDS = 5.0
GIT_COMMAND_TIMEOUT_SECONDS = 30.0
SHUTDOWN_GRACE_SECONDS = 5.0
HOST = "127.0.0.1"
PRESET_PORTS = {"host": 8765, "explorer": 8765, "shape": 8766, "embedding": 8767}
EMBEDDINGS_PLUGIN_ID = "builtin:embeddings"
EMBEDDINGS_CONFIG_PATH = "/plugins/builtin%3Aembeddings/config"

SignalHandler = Callable[[int, FrameType | None], Any] | int | signal.Handlers | None


class LaunchError(RuntimeError):
    """Raised when a prerequisite, build, or startup health check fails."""


@dataclass(slots=True)
class ManagedProcess:
    """A child process owned by this launcher that must be stopped on exit."""

    label: str
    process: subprocess.Popen[bytes]


def _log(message: str) -> None:
    print(f"[viewer-launcher] {message}", flush=True)


def _venv_executable(project_dir: Path, name: str, platform: str = sys.platform) -> Path:
    if platform == "win32":
        return project_dir / ".venv" / "Scripts" / f"{name}.exe"
    return project_dir / ".venv" / "bin" / name


def viewer_manifest_dir(workspace_root: Path) -> Path:
    """Return the Cargo workspace directory holding the viewer crates.

    Supports both standalone renderer checkouts (`<root>/Cargo.toml`) and
    enclosing workspaces (`<root>/viewer/Cargo.toml`).
    """
    if (workspace_root / "Cargo.toml").is_file():
        return workspace_root
    return workspace_root / "viewer"


def _is_standalone_viewer_root(candidate: Path) -> bool:
    return (candidate / "Cargo.toml").is_file() and (candidate / "crates" / "spatial_viewer" / "Cargo.toml").is_file()


def resolve_workspace_root(start_dir: Path | None = None) -> Path:
    """Locate the repository or worktree root containing the viewer Cargo workspace."""
    origin = (start_dir or Path.cwd()).resolve()
    # Prefer an enclosing workspace holding `viewer/Cargo.toml` so nested
    # subdirectories resolve to the outer workspace root.
    for candidate in (origin, *origin.parents):
        if (candidate / "viewer" / "Cargo.toml").is_file():
            return candidate
    for candidate in (origin, *origin.parents):
        if _is_standalone_viewer_root(candidate):
            return candidate
    script_root = Path(__file__).resolve().parent.parent
    if script_root.name == "viewer" and (script_root.parent / "viewer" / "Cargo.toml").is_file():
        return script_root.parent
    if (script_root / "viewer" / "Cargo.toml").is_file() or _is_standalone_viewer_root(script_root):
        return script_root
    raise LaunchError(f"Could not find viewer Cargo.toml from {origin}.")


def release_binary_path(
    workspace_root: Path,
    binary_name: str,
    env: Mapping[str, str] | None = None,
    platform: str = sys.platform,
) -> Path:
    """Return the expected `--release` executable path for a viewer workspace crate."""
    cargo_root = viewer_manifest_dir(workspace_root)
    active_env = os.environ if env is None else env
    raw_target = active_env.get("CARGO_TARGET_DIR", "").strip()
    if raw_target:
        target_root = Path(raw_target).expanduser()
        if not target_root.is_absolute():
            target_root = cargo_root / target_root
    else:
        target_root = cargo_root / "target"
    suffix = ".exe" if platform == "win32" else ""
    name = binary_name.removesuffix(suffix) if suffix else binary_name
    return target_root / "release" / f"{name}{suffix}"


def _is_valid_dlss_sdk(root: Path, platform: str = sys.platform) -> bool:
    if not (
        (root / "include" / "nvsdk_ngx_helpers.h").is_file()
        and (root / "include" / "nvsdk_ngx_helpers_dlssd_vk.h").is_file()
    ):
        return False
    if platform == "win32":
        lib_dir = root / "lib" / "Windows_x86_64" / "x64"
        return (lib_dir / "nvsdk_ngx_d.lib").is_file() or (lib_dir / "nvsdk_ngx_s.lib").is_file()
    return (root / "lib" / "Linux_x86_64" / "libnvsdk_ngx.a").is_file()


def _is_valid_vulkan_sdk(root: Path, platform: str = sys.platform) -> bool:
    include_dir = "Include" if platform == "win32" else "include"
    return (root / include_dir / "vulkan" / "vulkan.h").is_file()


def _is_valid_dlss5_dir(root: Path, platform: str = sys.platform) -> bool:
    lib_name = "dlss5_nr.dll" if platform == "win32" else "libdlss5_nr.so"
    runtime_dir = root / "runtime"
    viewer_shaders = runtime_dir / "viewer_shaders"
    return (
        (runtime_dir / lib_name).is_file()
        and (root / "model" / "manifest.json").is_file()
        and (root / "model" / "model" / "weights.bin").is_file()
        and (runtime_dir / "shaders").is_dir()
        and (viewer_shaders / "nr_viewer_composite.comp.spv").is_file()
        and (viewer_shaders / "nr_preprocess.comp.spv").is_file()
    )


def _git_other_worktrees(cargo_root: Path, *, git_bin: str) -> tuple[Path | None, list[Path]]:
    """Return `(current_toplevel, other_worktree_roots)` for the Git repo containing `cargo_root`."""
    try:
        top = _run_git(cargo_root, ("rev-parse", "--show-toplevel"), git_bin=git_bin)
        if top.returncode != 0:
            return None, []
        current_root = Path(top.stdout.rstrip("\r\n")).resolve()

        worktrees: list[Path] = []
        listed = _run_git(cargo_root, ("worktree", "list", "--porcelain", "-z"), git_bin=git_bin)
        if listed.returncode == 0:
            for record in listed.stdout.split("\0"):
                if record.startswith("worktree "):
                    worktrees.append(Path(record[len("worktree ") :]))
        else:
            listed_plain = _run_git(cargo_root, ("worktree", "list", "--porcelain"), git_bin=git_bin)
            if listed_plain.returncode == 0:
                for line in listed_plain.stdout.splitlines():
                    if line.startswith("worktree "):
                        worktrees.append(Path(line[len("worktree ") :]))

        others: list[Path] = []
        for path in worktrees:
            try:
                resolved = path.resolve()
            except OSError:
                continue
            if resolved != current_root:
                others.append(resolved)
        return current_root, others
    except (OSError, subprocess.SubprocessError):
        return None, []


def _fallback_sdk_roots(
    workspace_root: Path,
    cargo_root: Path,
    env: Mapping[str, str],
    *,
    which_fn: Callable[[str], str | None],
) -> list[Path]:
    """Collect `.sdks` roots from other Git worktrees (primary checkout first) and `T3CODE_PROJECT_ROOT`."""
    candidates: list[Path] = []
    seen: set[Path] = set()
    local_sdks = (cargo_root / ".sdks").resolve()

    def _add(sdk_root: Path) -> None:
        try:
            resolved = sdk_root.resolve()
        except OSError:
            return
        if resolved == local_sdks or resolved in seen or not resolved.is_dir():
            return
        seen.add(resolved)
        candidates.append(resolved)

    git_bin = which_fn("git")
    if git_bin is not None:
        current_root, other_worktrees = _git_other_worktrees(cargo_root, git_bin=git_bin)
        if current_root is not None:
            try:
                rel_from_top = cargo_root.resolve().relative_to(current_root)
            except ValueError:
                rel_from_top = Path(".")
            for other in other_worktrees:
                _add(other / rel_from_top / ".sdks")

    raw_project_root = env.get("T3CODE_PROJECT_ROOT", "").strip()
    if raw_project_root:
        try:
            rel_from_workspace = cargo_root.resolve().relative_to(workspace_root.resolve())
        except ValueError:
            rel_from_workspace = Path(".")
        _add(Path(raw_project_root).expanduser() / rel_from_workspace / ".sdks")

    return candidates


def resolve_sdk_env(
    workspace_root: Path,
    base_env: Mapping[str, str] | None = None,
    *,
    platform: str = sys.platform,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> dict[str, str]:
    """Populate `DLSS_SDK`, `VULKAN_SDK`, and `SPATIAL_DLSS5_DIR` for linked worktrees and `SPATIAL_VIEWER_SDK_DIR`.

    Explicit non-empty environment variables always win. When `.sdks/` is installed locally
    in `workspace_root`, `.cargo/config.toml` defaults are left untouched (unless shadowed by
    an empty env var). When a linked Git worktree lacks local `.sdks/`, valid SDKs from the
    primary checkout (or another worktree / `T3CODE_PROJECT_ROOT`) are exposed automatically.
    """
    env = dict(os.environ if base_env is None else base_env)
    cargo_root = viewer_manifest_dir(workspace_root)
    local_sdk_root = cargo_root / ".sdks"
    raw_sdk_dir = env.get("SPATIAL_VIEWER_SDK_DIR", "").strip()
    explicit_sdk_root = Path(raw_sdk_dir).expanduser().resolve() if raw_sdk_dir else None

    specs: tuple[tuple[str, tuple[str, ...], str, Callable[[Path, str], bool]], ...] = (
        ("DLSS_SDK", ("DLSS_SDK",), "dlss", _is_valid_dlss_sdk),
        ("VULKAN_SDK", ("VULKAN_SDK",), "vulkan", _is_valid_vulkan_sdk),
        ("SPATIAL_DLSS5_DIR", ("SPATIAL_DLSS5_DIR", "DLSS5_DIR"), "dlss5", _is_valid_dlss5_dir),
    )

    unresolved: list[tuple[str, str, Callable[[Path, str], bool]]] = []
    for primary_var, env_vars, subdir, validator in specs:
        if any(env.get(var, "").strip() for var in env_vars):
            continue
        if explicit_sdk_root is not None:
            candidate = explicit_sdk_root / subdir
            if validator(candidate, platform):
                env[primary_var] = str(candidate)
                continue
        local_candidate = local_sdk_root / subdir
        if validator(local_candidate, platform):
            if any(var in env for var in env_vars):
                env[primary_var] = str(local_candidate.resolve())
            continue
        unresolved.append((primary_var, subdir, validator))

    if not unresolved:
        return env

    fallback_roots = _fallback_sdk_roots(workspace_root, cargo_root, env, which_fn=which_fn)
    for primary_var, subdir, validator in unresolved:
        for sdk_root in fallback_roots:
            candidate = sdk_root / subdir
            if validator(candidate, platform):
                env[primary_var] = str(candidate)
                break
    return env


def build_cargo_env(
    base_env: Mapping[str, str] | None = None,
    *,
    workspace_root: Path | None = None,
    platform: str = sys.platform,
    which_fn: Callable[[str], str | None] = shutil.which,
    recast: bool = False,
) -> dict[str, str]:
    """Build environment variables for compiling `viewer/` crates.

    Resolves shared SDK paths (`DLSS_SDK`, `VULKAN_SDK`, `SPATIAL_DLSS5_DIR`) from
    `SPATIAL_VIEWER_SDK_DIR` or sibling Git worktrees when `workspace_root` lacks a local
    `.sdks/` directory.

    On Linux, `spatial_viewer` links prebuilt `intel_tex_2` static C++ archives that
    reference `__gxx_personality_v0`, requiring `-C link-arg=-lstdc++`. When setting
    `RUSTFLAGS` from scratch, preserve the machine's `mold` + unpacked split-debuginfo
    flags so incremental release builds reuse existing artifacts cleanly.

    Under `cargo recast`, `spatial_viewer` is linked as a Rust `dylib`, which exports
    unreferenced `dlss_wgpu` D3D11 symbols on Linux; `-C relro-level=partial` keeps lazy
    binding enabled so `dlopen` does not fail on those unused Windows symbols.
    """
    env = dict(os.environ if base_env is None else base_env)
    if workspace_root is not None:
        env = resolve_sdk_env(workspace_root, env, platform=platform, which_fn=which_fn)
    if not platform.startswith("linux"):
        return env

    extra_flags: list[tuple[str, str]] = [("-C", "link-arg=-lstdc++")]
    if recast:
        extra_flags.append(("-C", "relro-level=partial"))

    encoded = env.get("CARGO_ENCODED_RUSTFLAGS", "")
    if encoded:
        for flag, value in extra_flags:
            if value not in encoded:
                encoded = f"{encoded}\x1f{flag}\x1f{value}"
        env["CARGO_ENCODED_RUSTFLAGS"] = encoded
        return env

    rustflags = env.get("RUSTFLAGS", "").strip()
    if rustflags:
        for flag, value in extra_flags:
            if value not in rustflags:
                rustflags = f"{rustflags} {flag} {value}"
        env["RUSTFLAGS"] = rustflags
        return env

    flags: list[str] = []
    if which_fn("mold") is not None:
        flags.extend(("-C", "link-arg=-fuse-ld=mold", "-C", "split-debuginfo=unpacked"))
    for flag, value in extra_flags:
        flags.extend((flag, value))
    env["RUSTFLAGS"] = " ".join(flags)
    return env


def _is_tcp_port_available(port: int, host: str = HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
        return True


def _allocate_ephemeral_port(host: str = HOST) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind((host, 0))
        return int(sock.getsockname()[1])


def choose_port(default_port: int, requested_port: int | None = None) -> int:
    """Validate an explicit port or pick the preset default with an ephemeral fallback."""
    if requested_port is not None:
        if not 1 <= requested_port <= 65535:
            raise LaunchError(f"Invalid port {requested_port}: expected 1..65535.")
        if not _is_tcp_port_available(requested_port):
            raise LaunchError(f"Port {requested_port} is already in use on {HOST}.")
        return requested_port

    if _is_tcp_port_available(default_port):
        return default_port

    fallback = _allocate_ephemeral_port()
    _log(f"Port {default_port} is already in use; using free port {fallback} instead.")
    return fallback


def resolve_media_index_socket(
    explicit_socket: Path | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the `media-index` Unix socket path."""
    if explicit_socket is not None:
        return explicit_socket.expanduser()
    active_env = os.environ if env is None else env
    raw_env_socket = active_env.get("MEDIA_INDEX_SOCKET", "").strip()
    if raw_env_socket:
        return Path(raw_env_socket).expanduser()
    runtime_dir = active_env.get("XDG_RUNTIME_DIR", "").strip()
    if runtime_dir:
        return Path(runtime_dir) / "media-index.sock"
    return Path.home() / ".cache" / "media-index" / "media-index.sock"


def probe_media_index_socket(socket_path: Path, timeout_seconds: float = 1.0) -> bool:
    """Return whether a `media-index` v1 daemon is answering `status` on `socket_path`."""
    af_unix = getattr(socket, "AF_UNIX", None)
    if af_unix is None or not socket_path.exists():
        return False
    try:
        with socket.socket(af_unix, socket.SOCK_STREAM) as sock:
            sock.settimeout(timeout_seconds)
            sock.connect(str(socket_path))
            sock.sendall(b'{"cmd":"status"}\n')
            response = bytearray()
            while not response.endswith(b"\n"):
                chunk = sock.recv(4096)
                if not chunk:
                    break
                response.extend(chunk)
                if len(response) > 1024 * 1024:
                    return False
    except OSError:
        return False
    try:
        payload = json.loads(response.decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        return False
    return isinstance(payload, dict) and payload.get("ok") is True


def resolve_media_index_command(
    workspace_root: Path,
    socket_path: Path,
    *,
    explicit_dir: Path | None = None,
    env: Mapping[str, str] | None = None,
    home_dir: Path | None = None,
    platform: str = sys.platform,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> list[str]:
    """Resolve the command that launches the `media-index` Unix socket daemon."""
    active_env = os.environ if env is None else env

    def project_command(project_dir: Path) -> list[str]:
        # Prefer an existing venv executable directly so `uv run` does not re-sync
        # away optional GPU extras (e.g. custom CUDA PyTorch wheels in media-index/.venv).
        venv_bin = _venv_executable(project_dir, "media-index", platform=platform)
        if venv_bin.is_file():
            return [str(venv_bin), "--socket", str(socket_path), "daemon"]
        uv_bin = which_fn("uv")
        if uv_bin is None:
            raise LaunchError("`uv` is required on PATH to start media-index from its checkout.")
        return [
            uv_bin,
            "--directory",
            str(project_dir),
            "run",
            "--extra",
            "gpu",
            "media-index",
            "--socket",
            str(socket_path),
            "daemon",
        ]

    if explicit_dir is not None:
        resolved = explicit_dir.expanduser().resolve()
        if not (resolved / "pyproject.toml").is_file():
            raise LaunchError(f"--media-index-dir does not contain pyproject.toml: {resolved}")
        return project_command(resolved)

    raw_env_dir = active_env.get("MEDIA_INDEX_DIR", "").strip()
    if raw_env_dir:
        resolved = Path(raw_env_dir).expanduser().resolve()
        if not (resolved / "pyproject.toml").is_file():
            raise LaunchError(f"MEDIA_INDEX_DIR does not contain pyproject.toml: {resolved}")
        return project_command(resolved)

    home = Path.home() if home_dir is None else home_dir
    for candidate in (workspace_root.parent / "media-index", home / "src" / "media-index"):
        if (candidate / "pyproject.toml").is_file():
            return project_command(candidate.resolve())

    installed = which_fn("media-index")
    if installed is not None:
        return [installed, "--socket", str(socket_path), "daemon"]

    raise LaunchError(
        "Could not locate media-index. Clone it beside this repo (or ~/src/media-index), "
        "set MEDIA_INDEX_DIR, pass --media-index-dir, or install `media-index` on PATH."
    )


def discover_path_plugins(workspace_root: Path, explicit: Sequence[Path] = ()) -> list[Path]:
    """Collect explicit `--path-plugin` directories plus any enclosing-workspace plugins."""
    discovered: list[Path] = []
    seen: set[Path] = set()

    def _add(path: Path) -> None:
        resolved = path.expanduser().resolve()
        if resolved not in seen:
            seen.add(resolved)
            discovered.append(resolved)

    for path in explicit:
        resolved = path.expanduser().resolve()
        if not resolved.is_dir():
            raise LaunchError(f"Path plugin directory does not exist: {resolved}")
        _add(resolved)

    cargo_root = viewer_manifest_dir(workspace_root)
    if cargo_root != workspace_root:
        extra_root = workspace_root / "plugins"
        if extra_root.is_dir():
            for manifest in sorted(extra_root.glob("*/spatial-plugin.toml")):
                _add(manifest.parent)
    return discovered


def build_host_command(
    workspace_root: Path,
    port: int,
    plugins_dir: Path,
    state_dir: Path,
    token_file: Path,
    *,
    path_plugins: Sequence[Path] = (),
) -> list[str]:
    """Build the host command with official and local path plugin locations."""
    command = [
        str(release_binary_path(workspace_root, "spatial_host")),
        "--host",
        HOST,
        "--port",
        str(port),
        "--plugins-dir",
        str(plugins_dir),
    ]
    for plugin_dir in path_plugins:
        command.extend(("--path-plugin", str(plugin_dir)))
    command.extend(
        (
            "--state-dir",
            str(state_dir),
            "--write-token-file",
            str(token_file),
        )
    )
    return command


def build_recast_viewer_command(
    viewer_args: Sequence[str],
    api_url: str,
    token_file: Path,
    *,
    follow_branch: str | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> list[str]:
    """Build the `cargo recast` command that launches and hot-reloads `spatial_viewer`."""
    cargo_bin = which_fn("cargo")
    if cargo_bin is None:
        raise LaunchError("`cargo` is required on PATH to launch spatial_viewer with cargo recast.")
    command = [
        cargo_bin,
        "recast",
        "--locked",
        "-p",
        "spatial_viewer",
        "--bin",
        "spatial_viewer",
    ]
    if follow_branch:
        command.extend(("--follow", follow_branch))
    command.extend(("--", *viewer_args, "--api", api_url, "--api-token-file", str(token_file)))
    return command


def _run_git(
    workspace_root: Path,
    args: Sequence[str],
    *,
    git_bin: str,
    env: Mapping[str, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [git_bin, *args],
        cwd=workspace_root,
        env=env,
        capture_output=True,
        encoding="utf-8",
        # rev-parse and worktree supply filesystem paths used for locks, SDK lookup, and operation markers.
        errors="surrogateescape" if args[0] in ("rev-parse", "worktree") else "replace",
        check=False,
        timeout=GIT_COMMAND_TIMEOUT_SECONDS,
    )


def _is_clean_branch_checkout(workspace_root: Path, branch: str, *, git_bin: str) -> bool:
    head_ref = _run_git(workspace_root, ("symbolic-ref", "--quiet", "HEAD"), git_bin=git_bin)
    if head_ref.returncode != 0 or head_ref.stdout.strip() != f"refs/heads/{branch}":
        return False
    status = _run_git(workspace_root, ("status", "--porcelain", "--untracked-files=normal"), git_bin=git_bin)
    if status.returncode != 0 or status.stdout.strip():
        return False
    # A conflict resolved with "ours" can leave an unchanged index while
    # Git is still waiting for the user to continue an operation.
    metadata = _run_git(workspace_root, ("rev-parse", "--absolute-git-dir"), git_bin=git_bin)
    directory = Path(metadata.stdout.rstrip("\r\n"))
    pending = ("MERGE_HEAD", "CHERRY_PICK_HEAD", "REVERT_HEAD", "sequencer", "rebase-apply", "rebase-merge")
    return (
        metadata.returncode == 0
        and directory.is_absolute()
        and not any((directory / name).exists() for name in pending)
    )


@contextlib.contextmanager
def _recast_launch_lock(workspace_root: Path, git_bin: str | None) -> Iterator[bool]:
    """Serialize host setup across worktrees before Recast takes its own session lock."""
    directory = viewer_manifest_dir(workspace_root) / "target"
    if git_bin:
        common = _run_git(workspace_root, ("rev-parse", "--path-format=absolute", "--git-common-dir"), git_bin=git_bin)
        if common.returncode == 0:
            directory = Path(common.stdout.strip())
    directory.mkdir(exist_ok=True)
    # Leave the inode in place. Closing the handle also releases it on a crash.
    with (directory / "viewer-recast.lock").open("a+b") as lock:
        try:
            if sys.platform == "win32":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
                raise
            yield False
        else:
            yield True


def _existing_recast(workspace_root: Path, *, starting: bool = False) -> int | None:
    """Return the live session's result, including failed edits that kept the old app running."""
    result = subprocess.run(
        ["cargo", "recast", "status", "--json"],
        cwd=viewer_manifest_dir(workspace_root),
        capture_output=True,
        encoding="utf-8",
        errors="replace",
        check=False,
        timeout=10,
    )
    try:
        report = json.loads(result.stdout)
    except ValueError as exc:
        detail = result.stderr.strip()[:512] or "Expected JSON from cargo recast status --json."
        raise LaunchError(f"Cannot read Recast status. {detail}") from exc
    if not isinstance(report, dict) or not isinstance(report.get("status"), str):
        raise LaunchError("Invalid response from cargo recast status --json.")
    status = report["status"]
    if status == "unavailable":
        # During a cold launch the owner can hold its lock before status.json exists.
        error = str(report.get("error") or "No details returned.")
        stopped = error.startswith(("no session.", "session stopped."))
        pending = (
            error.startswith("open ") and "status.json:" in error and error.endswith(("(os error 2)", "(os error 3)"))
        )
        if starting and (stopped or pending):
            _log("Another viewer launcher is starting or stopping Recast. Check cargo recast status --json shortly.")
            return 0
        if not stopped:
            raise LaunchError(f"Recast status is unavailable. {error[:512]} Retry cargo recast status --json.")
        return None
    if not {"pid", "running", "attempted"}.issubset(report):
        raise LaunchError("Incomplete session details from cargo recast status --json.")
    _log(
        f"Keeping Recast session in PID {report['pid']} ({status}). "
        f"Running {report['running']}, attempted {report['attempted']}."
    )
    if report.get("error"):
        _log(f"{report['error']} {report.get('suggestion') or ''}".strip())
    return result.returncode


def parse_subtree_spec(spec: str) -> tuple[str, str, str]:
    """Parse a `prefix:remote:branch` subtree sync spec."""
    parts = [part.strip() for part in spec.split(":")]
    if len(parts) != 3 or not all(parts):
        raise LaunchError(f"Invalid --poll-subtree {spec!r}: expected `prefix:remote:branch`.")
    return parts[0], parts[1], parts[2]


def _bounded_poll[**P](poll: Callable[P, bool]) -> Callable[P, bool]:
    """Keep at most eight distinct warnings per poller until its next successful poll."""
    seen: set[str] = set()

    @wraps(poll)
    def run(*args: P.args, **kwargs: P.kwargs) -> bool:
        try:
            updated = poll(*args, **kwargs)
        except (LaunchError, OSError, subprocess.SubprocessError) as error:
            if isinstance(error, subprocess.TimeoutExpired):
                # A timeout's argv can include a unique scratch directory on every attempt.
                line = f"Git poll timed out after {error.timeout}s. Will retry on the next poll."
            else:
                line = " ".join(str(error)[:512].split())
            if line not in seen and len(seen) < 8:
                seen.add(line)
                _log(line)
            return False
        seen.clear()
        return updated

    return run


def _fetch_branch(root: Path, remote: str, branch: str, *, git_bin: str) -> str:
    # FETCH_HEAD is shared with other fetches in this checkout. Pin one commit
    # for the entire poll, including the potentially slow subtree split.
    ref = f"refs/remotes/{remote}/{branch}"
    fetch = _run_git(
        root, ("fetch", "--quiet", "--no-write-fetch-head", remote, f"+refs/heads/{branch}:{ref}"), git_bin=git_bin
    )
    if fetch.returncode != 0:
        raise LaunchError(f"Remote poll fetch failed ({remote}/{branch}): {fetch.stderr.strip() or fetch.returncode}")
    revision = _run_git(root, ("rev-parse", "--verify", ref), git_bin=git_bin)
    revision.check_returncode()
    return revision.stdout.strip()


@_bounded_poll
def poll_remote_branch(
    workspace_root: Path,
    remote: str,
    branch: str,
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> bool:
    """Fetch `remote/branch` and fast-forward local `branch` when checked out and clean.

    Returns True if local `branch` advanced to a new commit, False otherwise.
    """
    git_bin = which_fn("git")
    if git_bin is None:
        raise LaunchError("Skipping remote poll: `git` is not on PATH.")
    if not _is_clean_branch_checkout(workspace_root, branch, git_bin=git_bin):
        return False

    revision = _fetch_branch(workspace_root, remote, branch, git_bin=git_bin)
    ancestor = _run_git(workspace_root, ("merge-base", "--is-ancestor", revision, "HEAD"), git_bin=git_bin)
    if ancestor.returncode != 1:
        return False
    if not _is_clean_branch_checkout(workspace_root, branch, git_bin=git_bin):
        return False

    merge = _run_git(workspace_root, ("merge", "--ff-only", "--quiet", revision), git_bin=git_bin)
    if merge.returncode != 0:
        raise LaunchError(
            f"Cannot fast-forward {branch} to {remote}/{branch}: {merge.stderr.strip() or merge.returncode}"
        )

    _log(f"Fast-forwarded {branch} to {revision[:8]} from {remote}/{branch}.")
    return True


def _head(root: Path, *, git_bin: str) -> str:
    result = _run_git(root, ("rev-parse", "--verify", "HEAD"), git_bin=git_bin)
    result.check_returncode()
    return result.stdout.strip()


@contextlib.contextmanager
def _subtree_checkout(root: Path, base: str, *, git_bin: str) -> Iterator[Path]:
    """Let Git remove its own worktree and registration together, including on conflicts."""
    scratch = Path(mkdtemp(prefix="viewer-sync-"))
    try:
        add = _run_git(root, ("worktree", "add", "--quiet", "--detach", str(scratch), base), git_bin=git_bin)
        if add.returncode:
            raise LaunchError(f"Cannot prepare subtree sync: {add.stderr.strip() or add.returncode}")
        yield scratch
    finally:
        failure = sys.exception()
        try:
            if (scratch / ".git").is_file():
                # An interrupted add leaves this private worktree locked as
                # "initializing". Git requires a second --force for that lock.
                removed = _run_git(root, ("worktree", "remove", "--force", "--force", str(scratch)), git_bin=git_bin)
                if removed.returncode:
                    raise LaunchError(removed.stderr.strip() or str(removed.returncode))
            elif scratch.exists():
                scratch.rmdir()  # Git never populated the empty directory.
        except (LaunchError, OSError, subprocess.SubprocessError) as error:
            original = f"{str(failure)[:220]}. " if failure else ""
            raise LaunchError(f"{original}Cannot remove temporary worktree {scratch}: {error}") from error


@lru_cache(maxsize=1)
def _subtree_tip(root: Path, prefix: str, base: str, revision: str, *, git_bin: str) -> str | None:
    """Prepare both commits off-branch. A conflict must never strand a rejoin on the user's branch."""
    split = _run_git(root, ("subtree", "split", f"--prefix={prefix}", base), git_bin=git_bin)
    if split.returncode != 0 or not (split_sha := split.stdout.strip()):
        raise LaunchError(f"Subtree split failed ({prefix}): {split.stderr.strip() or split.returncode}")
    # A normal subtree push doesn't rejoin. The remote can already be part of
    # the split history even when it isn't an ancestor of the enclosing repo.
    included = _run_git(root, ("merge-base", "--is-ancestor", revision, split_sha), git_bin=git_bin)
    if included.returncode != 1:
        included.check_returncode()
        return None
    joined = _run_git(root, ("merge-base", "--is-ancestor", split_sha, base), git_bin=git_bin)
    if joined.returncode != 1:
        joined.check_returncode()

    env = {**os.environ, "GIT_EDITOR": "true"}
    with _subtree_checkout(root, base, git_bin=git_bin) as scratch:
        if joined.returncode == 1:
            rejoin = _run_git(scratch, ("subtree", "split", f"--prefix={prefix}", "--rejoin"), git_bin=git_bin, env=env)
            if rejoin.returncode != 0:
                raise LaunchError(f"Subtree rejoin failed ({prefix}): {rejoin.stderr.strip() or rejoin.returncode}")
        merge = _run_git(scratch, ("subtree", "merge", f"--prefix={prefix}", revision), git_bin=git_bin, env=env)
        if merge.returncode != 0:
            conflicts = _run_git(scratch, ("diff", "--name-only", "--diff-filter=U"), git_bin=git_bin)
            if conflicts.returncode == 0 and conflicts.stdout:
                path = conflicts.stdout.splitlines()[0][:256]
                _log(f"Subtree merge failed ({prefix}). Conflict in {path}. Retrying when either revision changes.")
                return None
            raise LaunchError(
                f"Subtree merge failed ({prefix}): {merge.stderr.strip() or merge.stdout or merge.returncode}"
            )
        return _head(scratch, git_bin=git_bin)


@_bounded_poll
def poll_subtree_branch(
    workspace_root: Path,
    prefix: str,
    subtree_remote: str,
    subtree_branch: str,
    local_branch: str,
    *,
    push_remote: str | None = None,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> bool:
    """Fetch `subtree_remote/subtree_branch` and merge new commits into `prefix/` on `local_branch`.

    Returns True if a new subtree merge commit landed on `local_branch`, False otherwise.
    """
    git_bin = which_fn("git")
    if git_bin is None:
        raise LaunchError("Skipping subtree poll: `git` is not on PATH.")
    if not _is_clean_branch_checkout(workspace_root, local_branch, git_bin=git_bin):
        return False

    revision = _fetch_branch(workspace_root, subtree_remote, subtree_branch, git_bin=git_bin)

    ancestor_fetch = _run_git(workspace_root, ("merge-base", "--is-ancestor", revision, "HEAD"), git_bin=git_bin)
    if ancestor_fetch.returncode != 1:
        return False

    diff = _run_git(workspace_root, ("diff", "--quiet", f"HEAD:{prefix}", revision), git_bin=git_bin)
    if diff.returncode == 0:
        return False
    if diff.returncode != 1:
        raise LaunchError(f"Subtree poll diff failed ({prefix}): {diff.stderr.strip() or diff.returncode}")

    base = _head(workspace_root, git_bin=git_bin)

    def unchanged() -> bool:
        return (
            _is_clean_branch_checkout(workspace_root, local_branch, git_bin=git_bin)
            and _head(workspace_root, git_bin=git_bin) == base
        )

    if not unchanged():
        return False
    if push_remote:
        upstream = _fetch_branch(workspace_root, push_remote, local_branch, git_bin=git_bin)
        if upstream != base:
            raise LaunchError(f"Paused subtree sync. {local_branch} does not match {push_remote}/{local_branch}.")

    tip = _subtree_tip(workspace_root, prefix, base, revision, git_bin=git_bin)
    if not tip:
        return False
    # Cache only unchanged history and merge conflicts. A prepared commit
    # may be unreachable after a failed push, and transient errors must retry.
    _subtree_tip.cache_clear()
    if not unchanged():
        return False

    # Publish the pinned candidate first. A rejected push leaves the
    # checkout at base so the next poll can fast-forward and try again.
    if push_remote:
        push = _run_git(
            workspace_root, ("push", "--quiet", push_remote, f"{tip}:refs/heads/{local_branch}"), git_bin=git_bin
        )
        if push.returncode != 0:
            raise LaunchError(
                f"Failed to push synced {local_branch} to {push_remote}: {push.stderr.strip() or push.returncode}"
            )
        _log(f"Pushed synced {local_branch} to {push_remote}.")
        if not unchanged():
            return False
    advance = _run_git(workspace_root, ("merge", "--ff-only", "--quiet", tip), git_bin=git_bin)
    if advance.returncode:
        raise LaunchError(f"Cannot fast-forward {local_branch} to {tip[:8]}: {advance.stderr.strip()}")
    _log(f"Synced {prefix}/ to {revision[:8]} from {subtree_remote}/{subtree_branch}.")
    return True


def _poll_once(
    workspace_root: Path,
    remote: str | None,
    branch: str,
    subtree: tuple[str, str, str] | None,
    *,
    push_synced: bool,
    stop_event: threading.Event | None = None,
) -> bool:
    updated = False
    if remote:
        updated = poll_remote_branch(workspace_root, remote, branch) or updated
    if subtree is not None and not (stop_event and stop_event.is_set()):
        prefix, sub_remote, sub_branch = subtree
        updated = (
            poll_subtree_branch(
                workspace_root,
                prefix,
                sub_remote,
                sub_branch,
                branch,
                push_remote=remote if push_synced else None,
            )
            or updated
        )
    return updated


def _start_remote_poller(
    workspace_root: Path,
    remote: str | None,
    branch: str,
    interval_seconds: float,
    stop_event: threading.Event,
    *,
    subtree: tuple[str, str, str] | None = None,
    push_synced: bool = False,
) -> threading.Thread:
    def _loop() -> None:
        while not stop_event.wait(interval_seconds):
            _poll_once(workspace_root, remote, branch, subtree, push_synced=push_synced, stop_event=stop_event)

    thread = threading.Thread(target=_loop, name="viewer-remote-poller")
    thread.start()
    return thread


def probe_http_health(port: int, host: str = HOST, timeout_seconds: float = 1.0) -> bool:
    """Return whether `GET /health` responds with HTTP 200 and `{"status": "ok"}`."""
    conn: http.client.HTTPConnection | None = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout_seconds)
        conn.request("GET", "/health")
        response = conn.getresponse()
        body = response.read()
        if response.status != 200:
            return False
        payload = json.loads(body.decode("utf-8"))
        return isinstance(payload, dict) and payload.get("status") == "ok"
    except (OSError, http.client.HTTPException, UnicodeDecodeError, json.JSONDecodeError):
        return False
    finally:
        if conn is not None:
            conn.close()


def _spawn_managed(
    label: str,
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str] | None = None,
) -> ManagedProcess:
    process_env = dict(os.environ if env is None else env)
    process_env.setdefault("PYTHONUNBUFFERED", "1")
    process = subprocess.Popen(
        list(command),
        cwd=cwd,
        env=process_env,
        start_new_session=(os.name == "posix"),
    )
    return ManagedProcess(label=label, process=process)


def _signal_managed(managed: ManagedProcess, sig: int) -> None:
    if managed.process.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(managed.process.pid, sig)
        elif sig == signal.SIGTERM:
            managed.process.terminate()
        else:
            managed.process.kill()
    except (ProcessLookupError, PermissionError, OSError):
        pass


def terminate_processes(
    processes: Iterable[ManagedProcess],
    *,
    grace_seconds: float = SHUTDOWN_GRACE_SECONDS,
) -> None:
    """Stop every managed process group gracefully, then force-kill stragglers."""
    targets = list(processes)
    if not targets:
        return

    for managed in targets:
        if managed.process.poll() is None:
            _log(f"Stopping {managed.label} (pid {managed.process.pid})...")
            _signal_managed(managed, signal.SIGTERM)

    deadline = time.monotonic() + grace_seconds
    while time.monotonic() < deadline:
        if all(managed.process.poll() is not None for managed in targets):
            return
        time.sleep(POLL_INTERVAL_SECONDS)

    kill_signal = getattr(signal, "SIGKILL", signal.SIGTERM)
    for managed in targets:
        if managed.process.poll() is None:
            _log(f"Force-killing {managed.label} (pid {managed.process.pid})...")
            _signal_managed(managed, kill_signal)
    for managed in targets:
        if managed.process.poll() is None:
            with contextlib.suppress(subprocess.TimeoutExpired):
                managed.process.wait(timeout=2.0)


def wait_until_ready(
    *,
    label: str,
    probe: Callable[[], bool],
    watched: Sequence[ManagedProcess],
    should_stop: Callable[[], bool],
    timeout_seconds: float = STARTUP_TIMEOUT_SECONDS,
) -> None:
    """Poll `probe()` until ready, aborting immediately if a child exits or stop is requested."""
    deadline = time.monotonic() + timeout_seconds
    while True:
        if should_stop():
            raise LaunchError(f"Interrupted while waiting for {label}.")
        for managed in watched:
            exit_code = managed.process.poll()
            if exit_code is not None:
                raise LaunchError(f"{managed.label} exited with status {exit_code} before {label} became ready.")
        if probe():
            return
        if time.monotonic() >= deadline:
            raise LaunchError(f"Timed out after {timeout_seconds:.0f}s waiting for {label}.")
        time.sleep(POLL_INTERVAL_SECONDS)


def _run_foreground_step(
    *,
    label: str,
    command: Sequence[str],
    cwd: Path,
    should_stop: Callable[[], bool],
    managed: list[ManagedProcess],
    env: Mapping[str, str] | None = None,
) -> None:
    step_proc = _spawn_managed(label=label, command=command, cwd=cwd, env=env)
    managed.append(step_proc)
    try:
        while step_proc.process.poll() is None:
            if should_stop():
                raise LaunchError(f"Interrupted during {label}.")
            time.sleep(POLL_INTERVAL_SECONDS)
        if step_proc.process.returncode != 0:
            raise LaunchError(f"{label} failed with exit code {step_proc.process.returncode}.")
    finally:
        if step_proc.process.poll() is not None:
            managed.remove(step_proc)


def _ensure_python_plugin_venv(
    plugin_dir: Path,
    should_stop: Callable[[], bool],
    managed: list[ManagedProcess],
) -> None:
    uv_bin = shutil.which("uv")
    if uv_bin is None:
        if _venv_executable(plugin_dir, "python").is_file():
            return
        raise LaunchError(f"`uv` is required on PATH to sync the {plugin_dir.name} plugin environment.")
    _run_foreground_step(
        label=f"{plugin_dir.name} plugin uv sync",
        command=(uv_bin, "sync", "--locked", "--no-dev"),
        cwd=plugin_dir,
        env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(plugin_dir / ".venv")},
        should_stop=should_stop,
        managed=managed,
    )


def _bundled_plugins(workspace_root: Path) -> list[tuple[Path, Path | None, str | None]]:
    plugins: list[tuple[Path, Path | None, str | None]] = []
    cargo_root = viewer_manifest_dir(workspace_root)
    for manifest in sorted((cargo_root / "plugins").glob("*/spatial-plugin.toml")):
        if manifest.parent.name == "viewer-guest":
            continue
        with manifest.open("rb") as stream:
            config = tomllib.load(stream)
        runtime = config.get("runtime")
        raw_entry = config.get("entry")
        if runtime == "wasm":
            entry = Path(raw_entry) if isinstance(raw_entry, str) and raw_entry.strip() else None
        else:
            if not isinstance(raw_entry, str) or not raw_entry.strip():
                raise LaunchError(f"Plugin manifest {manifest} is missing required `entry` for runtime {runtime!r}.")
            entry = Path(raw_entry)
        package = None
        if runtime == "rust":
            with (manifest.parent / "Cargo.toml").open("rb") as stream:
                package = tomllib.load(stream)["package"]["name"]
        plugins.append((manifest.parent, entry, package))
    return plugins


def _stage_plugins(
    workspace_root: Path,
    destination: Path,
    plugins: Iterable[tuple[Path, Path | None, str | None]],
) -> None:
    destination.mkdir()
    for source, entry, package in plugins:
        target = destination / source.name
        shutil.copytree(
            source,
            target,
            ignore=shutil.ignore_patterns("src", "tests", "Cargo.toml", "target", "viewer-guest"),
        )
        if package is not None and entry is not None:
            binary = release_binary_path(workspace_root, entry.name)
            executable = target / entry
            if binary.suffix == ".exe" and executable.suffix != ".exe":
                # The host resolves the exact filename declared by the manifest.
                executable = executable.with_suffix(".exe")
                manifest = target / "spatial-plugin.toml"
                content = manifest.read_text(encoding="utf-8")
                replacement = json.dumps(executable.relative_to(target).as_posix())
                manifest.write_text(re.sub(r"(?m)^entry\s*=.*$", f"entry = {replacement}", content), encoding="utf-8")
            executable.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(binary, executable)


def _state_directory() -> Path:
    if sys.platform == "win32" and (app_data := os.environ.get("LOCALAPPDATA")):
        return Path(app_data) / "spatial-host"
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "spatial-host"
    return Path(os.environ.get("XDG_DATA_HOME") or Path.home() / ".local" / "share") / "spatial-host"


def _build_workspace_packages(
    workspace_root: Path,
    packages: Sequence[str],
    should_stop: Callable[[], bool],
    managed: list[ManagedProcess],
) -> None:
    cargo_bin = shutil.which("cargo")
    if cargo_bin is None:
        raise LaunchError("`cargo` is required on PATH to build the viewer crates.")
    cargo_env = build_cargo_env(workspace_root=workspace_root)
    if (
        "spatial_viewer" in packages
        and not os.environ.get("DLSS_SDK", "").strip()
        and (resolved_dlss := cargo_env.get("DLSS_SDK"))
    ):
        _log(f"Using DLSS SDK from {resolved_dlss}")
    # Build each crate in its own cargo invocation so workspace feature unification
    # with the host does not invalidate the viewer's Bevy artifacts.
    for package in packages:
        _log(f"Building viewer crate `{package}`...")
        _run_foreground_step(
            label=f"cargo build ({package})",
            command=(cargo_bin, "build", "--locked", "--release", "-p", package),
            cwd=viewer_manifest_dir(workspace_root),
            should_stop=should_stop,
            managed=managed,
            env=cargo_env,
        )


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse launcher command-line arguments."""
    parser = argparse.ArgumentParser(description="Build and launch Spatial Host with the spatial viewer.")
    parser.add_argument("preset", nargs="?", choices=tuple(PRESET_PORTS), default="host", help="Launch Spatial Host.")
    parser.add_argument("--port", type=int, help="Loopback port (defaults to the preset's port with auto-fallback).")
    parser.add_argument("--media-index-dir", type=Path, help="Path to the media-index checkout for embedding.")
    parser.add_argument("--media-index-socket", type=Path, help="Unix socket for the media-index daemon.")
    parser.add_argument("--state-dir", type=Path, default=None, help="Persistent Spatial Host state directory.")
    parser.add_argument("--plugins-dir", type=Path, default=None, help="Use a prepackaged official plugin directory.")
    parser.add_argument(
        "--path-plugin",
        action="append",
        type=Path,
        default=[],
        help="Additional local plugin directory to pass to spatial_host (repeatable).",
    )
    build = parser.add_mutually_exclusive_group()
    build.add_argument("--no-build", action="store_true", help="Reuse built Rust binaries.")
    build.add_argument("--build-only", action="store_true", help="Build the Rust binaries and exit.")
    parser.add_argument(
        "--recast",
        action="store_true",
        help="Launch spatial_viewer via `cargo recast` to hot-reload changes without losing state.",
    )
    parser.add_argument(
        "--follow",
        type=str,
        default=None,
        help="Follow committed changes on this local Git branch with `cargo recast --follow` (implies --recast).",
    )
    parser.add_argument(
        "--poll-remote",
        type=str,
        default=None,
        help="Periodically fetch this Git remote and fast-forward the followed branch (defaults to `main`).",
    )
    parser.add_argument(
        "--poll-subtree",
        type=str,
        default=None,
        help="Periodically subtree-pull `prefix:remote:branch` (e.g. `subdir:upstream:main`) into local branch.",
    )
    parser.add_argument(
        "--push-synced",
        action="store_true",
        help="Push the local branch to --poll-remote after a successful --poll-subtree merge.",
    )
    parser.add_argument(
        "--poll-interval",
        type=float,
        default=REMOTE_POLL_INTERVAL_SECONDS,
        help=f"Seconds between remote/subtree polls (default: {REMOTE_POLL_INTERVAL_SECONDS:g}).",
    )
    raw = list(sys.argv[1:] if argv is None else argv)
    if "--" in raw:
        split_at = raw.index("--")
        launcher_argv = raw[:split_at]
        viewer_args = raw[split_at + 1 :]
    else:
        launcher_argv = raw
        viewer_args = []
    args = parser.parse_args(launcher_argv)
    args.viewer_args = viewer_args
    return args


def _split_forwarded_api(argv: Sequence[str]) -> tuple[str | None, list[str]]:
    """Extract a forwarded API assertion before adding the launcher's managed endpoint."""
    api = None
    remaining: list[str] = []
    args = iter(argv)
    for arg in args:
        flag, equal, value = arg.partition("=")
        if flag != "--api":
            remaining.append(arg)
            continue
        url = (value if equal else next(args, "")).rstrip("/")
        if not url or url.startswith("-"):
            raise LaunchError("Forwarded --api requires a URL.")
        if api is not None and url != api:
            raise LaunchError("Forwarded --api conflicts with another forwarded --api value.")
        api = url
    return api, remaining


def _collect_panel_values(widgets: object) -> dict[str, Any]:
    """Extract control ID -> current value pairs from a host ControlPanel tree."""
    values: dict[str, Any] = {}
    if not isinstance(widgets, list):
        return values
    for widget in widgets:
        if not isinstance(widget, dict):
            continue
        widget_id = widget.get("id")
        if isinstance(widget_id, str) and "value" in widget and widget["value"] is not None:
            values[widget_id] = widget["value"]
        for child_key in ("children", "widgets", "sections"):
            values.update(_collect_panel_values(widget.get(child_key)))
        header = widget.get("header_widget")
        if isinstance(header, dict):
            values.update(_collect_panel_values([header]))
    return values


def _read_saved_plugin_settings(state_dir: Path, plugin_id: str) -> dict[str, Any]:
    """Read any persisted settings (including keys omitted from config_panel) from plugins.toml."""
    config_path = state_dir / "plugins.toml"
    if not config_path.is_file():
        return {}
    try:
        raw = tomllib.loads(config_path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, tomllib.TOMLDecodeError):
        return {}
    plugins = raw.get("plugins")
    if not isinstance(plugins, dict):
        return {}
    entry = plugins.get(plugin_id)
    if not isinstance(entry, dict):
        return {}
    settings = entry.get("settings")
    return dict(settings) if isinstance(settings, dict) else {}


def _host_json_request(
    port: int,
    method: str,
    path: str,
    token: str,
    payload: Mapping[str, Any] | None = None,
    *,
    host: str = HOST,
    timeout_seconds: float = 5.0,
) -> tuple[int, Any]:
    headers = {"X-Spatial-Token": token}
    body: bytes | None = None
    if payload is not None:
        headers["Content-Type"] = "application/json"
        body = json.dumps(payload).encode("utf-8")
    conn: http.client.HTTPConnection | None = None
    try:
        conn = http.client.HTTPConnection(host, port, timeout=timeout_seconds)
        conn.request(method, path, body=body, headers=headers)
        response = conn.getresponse()
        raw = response.read().decode("utf-8", errors="replace")
        try:
            decoded: Any = json.loads(raw) if raw else {}
        except json.JSONDecodeError:
            decoded = raw
        return response.status, decoded
    except (OSError, http.client.HTTPException) as error:
        raise LaunchError(f"Spatial Host {method} {path} failed: {error}") from error
    finally:
        if conn is not None:
            conn.close()


def configure_embeddings_socket(
    port: int,
    token: str,
    socket_path: Path,
    *,
    state_dir: Path,
    host: str = HOST,
) -> bool:
    """Push `socket_path` into `builtin:embeddings` via the host API, preserving other settings.

    `spatial_host` clears environment variables when spawning plugin subprocesses, so
    setting `MEDIA_INDEX_SOCKET` on the host alone does not reach `builtin:embeddings`.
    Returns True if a PUT update was sent, or False if the plugin already used `socket_path`.
    """
    status, listing = _host_json_request(port, "GET", "/plugins", token, host=host)
    if status != 200 or not isinstance(listing, dict) or not isinstance(listing.get("plugins"), list):
        raise LaunchError(f"Failed to read Spatial Host plugin list (HTTP {status}): {listing}")
    target = next(
        (item for item in listing["plugins"] if isinstance(item, dict) and item.get("id") == EMBEDDINGS_PLUGIN_ID),
        None,
    )
    if target is None:
        raise LaunchError(f"Spatial Host did not report {EMBEDDINGS_PLUGIN_ID}; cannot configure media-index socket.")
    merged = _read_saved_plugin_settings(state_dir, EMBEDDINGS_PLUGIN_ID)
    panel = target.get("config_panel")
    if isinstance(panel, dict):
        merged.update(_collect_panel_values(panel.get("widgets")))
    desired = str(socket_path)
    if merged.get("socket_path") == desired:
        return False
    merged["socket_path"] = desired
    put_status, reply = _host_json_request(port, "PUT", EMBEDDINGS_CONFIG_PATH, token, {"values": merged}, host=host)
    if not 200 <= put_status < 300:
        raise LaunchError(f"Failed to configure {EMBEDDINGS_PLUGIN_ID} socket (HTTP {put_status}): {reply}")
    return True


def _ensure_media_index(
    workspace_root: Path,
    socket_path: Path,
    checkout: Path | None,
    should_stop: Callable[[], bool],
    managed: list[ManagedProcess],
) -> None:
    if probe_media_index_socket(socket_path):
        _log(f"Reusing running media-index daemon at {socket_path}.")
        return
    if not hasattr(socket, "AF_UNIX"):
        raise LaunchError("The embedding preset requires Unix sockets for media-index.")
    command = resolve_media_index_command(workspace_root, socket_path, explicit_dir=checkout)
    _log(f"Starting media-index daemon on {socket_path}...")
    daemon = _spawn_managed(label="media-index daemon", command=command, cwd=workspace_root)
    managed.append(daemon)
    wait_until_ready(
        label=f"media-index daemon ({socket_path})",
        probe=lambda: probe_media_index_socket(socket_path),
        watched=(daemon,),
        should_stop=should_stop,
    )


def launch(args: argparse.Namespace) -> int:
    """Build, start the host and viewer, then release their temporary files."""
    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0:
        raise LaunchError(f"Invalid --poll-interval {args.poll_interval}. Use a positive, finite number of seconds.")
    if args.build_only and (args.recast or args.follow):
        raise LaunchError("--build-only can't be used with --recast or --follow.")
    workspace_root = resolve_workspace_root()
    if not (args.recast or args.follow):
        return _launch(args, workspace_root)
    git_bin = shutil.which("git")
    try:
        with _recast_launch_lock(workspace_root, git_bin) as owner:
            existing = _existing_recast(workspace_root, starting=not owner)
            if existing is not None:
                return existing
            if args.follow and (
                not git_bin or not _is_clean_branch_checkout(workspace_root, args.follow, git_bin=git_bin)
            ):
                raise LaunchError(f"Start --follow in a clean checkout of {args.follow}.")
            return _launch(args, workspace_root)
    except (OSError, subprocess.SubprocessError) as exc:
        raise LaunchError(f"Cannot launch Recast. {exc}") from exc


def _launch(args: argparse.Namespace, workspace_root: Path) -> int:
    default_port = PRESET_PORTS[args.preset]
    forwarded_api, viewer_args = _split_forwarded_api(args.viewer_args)
    port = None
    if forwarded_api is not None:
        port = choose_port(default_port, args.port)
        if forwarded_api != f"http://{HOST}:{port}":
            raise LaunchError(f"Forwarded --api conflicts with the launcher's endpoint http://{HOST}:{port}.")
    if args.preset != "host":
        _log(f"The {args.preset!r} preset is deprecated. Launching Spatial Host.")

    subtree_spec = parse_subtree_spec(args.poll_subtree) if args.poll_subtree else None
    use_recast = bool(args.recast or args.follow)
    poll_branch = args.follow or "main"
    if args.poll_remote or subtree_spec is not None:
        _poll_once(workspace_root, args.poll_remote, poll_branch, subtree_spec, push_synced=args.push_synced)

    path_plugins = discover_path_plugins(workspace_root, args.path_plugin)
    state_dir = (args.state_dir or _state_directory()).expanduser().resolve()
    packaged = args.plugins_dir.expanduser().resolve() if args.plugins_dir is not None else None
    if packaged is not None and not packaged.is_dir():
        raise LaunchError(f"Official plugin directory does not exist: {packaged}")

    received_signal: list[int] = []

    def _handle_signal(signum: int, _frame: FrameType | None) -> None:
        if not received_signal:
            received_signal.append(signum)

    def should_stop() -> bool:
        return bool(received_signal)

    previous_handlers: dict[signal.Signals, SignalHandler] = {}
    handled_signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGHUP"):
        handled_signals.append(signal.SIGHUP)
    for sig in handled_signals:
        previous_handlers[sig] = signal.getsignal(sig)
        signal.signal(sig, _handle_signal)

    managed: list[ManagedProcess] = []
    stop_poller = threading.Event()
    poller_thread: threading.Thread | None = None

    try:
        with TemporaryDirectory(prefix="spatial-viewer-") as scratch:
            try:
                for plugin_dir in path_plugins:
                    if (plugin_dir / "pyproject.toml").is_file():
                        _ensure_python_plugin_venv(plugin_dir, should_stop, managed)
                bundled = _bundled_plugins(workspace_root) if packaged is None else []
                viewer_pkg = () if use_recast else ("spatial_viewer",)
                packages = ("spatial_host", *viewer_pkg, *(pkg for _, _, pkg in bundled if pkg is not None))
                if args.no_build:
                    binaries = (
                        "spatial_host",
                        *viewer_pkg,
                        *(entry.name for _, entry, pkg in bundled if pkg and entry is not None),
                    )
                    for name in binaries:
                        binary = release_binary_path(workspace_root, name)
                        if not binary.is_file():
                            raise LaunchError(f"Missing release binary {binary}. Run without --no-build.")
                else:
                    _build_workspace_packages(workspace_root, packages, should_stop, managed)
                if args.build_only:
                    return 0

                plugins_dir = packaged or Path(scratch) / "plugins"
                if packaged is None:
                    _stage_plugins(workspace_root, plugins_dir, bundled)
                token_file = Path(scratch) / "host.token"
                if port is None:
                    port = choose_port(default_port, args.port)
                api_url = f"http://{HOST}:{port}"
                host_env = None
                embeddings_socket: Path | None = None
                if args.preset == "embedding" or args.media_index_socket is not None:
                    embeddings_socket = resolve_media_index_socket(args.media_index_socket).absolute()
                    if args.preset == "embedding":
                        _ensure_media_index(
                            workspace_root, embeddings_socket, args.media_index_dir, should_stop, managed
                        )
                    host_env = dict(os.environ, MEDIA_INDEX_SOCKET=str(embeddings_socket))
                host_proc = _spawn_managed(
                    label="spatial_host",
                    command=build_host_command(
                        workspace_root,
                        port,
                        plugins_dir,
                        state_dir,
                        token_file,
                        path_plugins=path_plugins,
                    ),
                    cwd=workspace_root,
                    env=host_env,
                )
                managed.append(host_proc)
                wait_until_ready(
                    label=f"spatial_host ({api_url}/health)",
                    probe=lambda: token_file.is_file() and probe_http_health(port),
                    watched=(host_proc,),
                    should_stop=should_stop,
                )
                if os.name == "posix" and token_file.stat().st_mode & 0o777 != 0o600:
                    raise LaunchError("Spatial Host token file must have permissions 0600.")
                if embeddings_socket is not None:
                    token = token_file.read_text(encoding="utf-8").strip()
                    if not token:
                        raise LaunchError("Spatial Host token file is empty.")
                    configure_embeddings_socket(port, token, embeddings_socket, state_dir=state_dir)

                if use_recast:
                    viewer_cmd = build_recast_viewer_command(
                        viewer_args,
                        api_url,
                        token_file,
                        follow_branch=args.follow,
                    )
                    viewer_cwd = viewer_manifest_dir(workspace_root)
                    viewer_env: Mapping[str, str] | None = build_cargo_env(recast=True, workspace_root=workspace_root)
                    if not os.environ.get("DLSS_SDK", "").strip() and (resolved_dlss := viewer_env.get("DLSS_SDK")):
                        _log(f"Using DLSS SDK from {resolved_dlss}")
                    _log(
                        f"Launching spatial_viewer via cargo recast -> {api_url} "
                        "(building & indexing quietly; wait for `recast:` ready line)..."
                    )
                else:
                    viewer_binary = release_binary_path(workspace_root, "spatial_viewer")
                    viewer_cmd = [
                        str(viewer_binary),
                        *viewer_args,
                        "--api",
                        api_url,
                        "--api-token-file",
                        str(token_file),
                    ]
                    viewer_cwd = workspace_root
                    viewer_env = resolve_sdk_env(workspace_root)
                    _log(f"Launching spatial_viewer -> {api_url}")
                viewer_proc = _spawn_managed(
                    label="spatial_viewer",
                    command=viewer_cmd,
                    cwd=viewer_cwd,
                    env=viewer_env,
                )
                managed.append(viewer_proc)
                if args.poll_remote or subtree_spec is not None:
                    targets = []
                    if args.poll_remote:
                        targets.append(f"{args.poll_remote}/{poll_branch}")
                    if subtree_spec is not None:
                        targets.append(f"{subtree_spec[1]}/{subtree_spec[2]} -> {subtree_spec[0]}/")
                    _log(f"Polling {', '.join(targets)} every {args.poll_interval:g}s...")
                    poller_thread = _start_remote_poller(
                        workspace_root,
                        args.poll_remote,
                        poll_branch,
                        args.poll_interval,
                        stop_poller,
                        subtree=subtree_spec,
                        push_synced=args.push_synced,
                    )
                while viewer_proc.process.poll() is None and not should_stop():
                    if (code := host_proc.process.poll()) is not None:
                        raise LaunchError(f"spatial_host exited unexpectedly with status {code}.")
                    time.sleep(POLL_INTERVAL_SECONDS)

                if received_signal:
                    return 128 + received_signal[0]
                return int(viewer_proc.process.returncode or 0)
            finally:
                stop_poller.set()
                try:
                    terminate_processes(reversed(managed))
                finally:
                    # Finish the in-flight Git transaction and its temporary checkout
                    # before releasing the launcher lock. Each Git command has a timeout.
                    if poller_thread is not None:
                        poller_thread.join()
    except (OSError, ValueError) as error:
        raise LaunchError(str(error)) from error
    finally:
        for sig, handler in previous_handlers.items():
            if handler is not None:
                signal.signal(sig, handler)


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entry point."""
    args = parse_args(argv)
    try:
        return launch(args)
    except LaunchError as exc:
        print(f"[viewer-launcher] Error: {exc}", file=sys.stderr, flush=True)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
