"""Tests for git worktree SDK resolution in scripts/launch_viewer.py."""

from __future__ import annotations

import importlib.util
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
LAUNCHER_PATH = REPO_ROOT / "scripts" / "launch_viewer.py"


def _load_launcher():
    spec = importlib.util.spec_from_file_location("launch_viewer", LAUNCHER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


launch_viewer = _load_launcher()


def _touch(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("stub\n", encoding="utf-8")


def _populate_sdks(sdk_root: Path, *, platform: str = "linux") -> None:
    _touch(sdk_root / "dlss" / "include" / "nvsdk_ngx_helpers.h")
    _touch(sdk_root / "dlss" / "include" / "nvsdk_ngx_helpers_dlssd_vk.h")
    if platform == "win32":
        _touch(sdk_root / "dlss" / "lib" / "Windows_x86_64" / "x64" / "nvsdk_ngx_d.lib")
        _touch(sdk_root / "vulkan" / "Include" / "vulkan" / "vulkan.h")
        dlss5_lib = "dlss5_nr.dll"
    else:
        _touch(sdk_root / "dlss" / "lib" / "Linux_x86_64" / "libnvsdk_ngx.a")
        _touch(sdk_root / "vulkan" / "include" / "vulkan" / "vulkan.h")
        dlss5_lib = "libdlss5_nr.so"
    _touch(sdk_root / "dlss5" / "runtime" / dlss5_lib)
    (sdk_root / "dlss5" / "runtime" / "shaders").mkdir(parents=True, exist_ok=True)
    _touch(sdk_root / "dlss5" / "runtime" / "viewer_shaders" / "nr_viewer_composite.comp.spv")
    _touch(sdk_root / "dlss5" / "runtime" / "viewer_shaders" / "nr_preprocess.comp.spv")
    _touch(sdk_root / "dlss5" / "model" / "manifest.json")
    _touch(sdk_root / "dlss5" / "model" / "model" / "weights.bin")


def _git(cwd: Path, *args: str) -> subprocess.CompletedProcess[str]:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    return subprocess.run(
        ["git", *args],
        cwd=cwd,
        env=env,
        capture_output=True,
        text=True,
        check=True,
    )


def _init_repo_with_worktree(tmp: Path, *, enclosing: bool = False) -> tuple[Path, Path]:
    main_root = tmp / "main"
    main_root.mkdir()
    _git(main_root, "init", "-b", "main")
    cargo_root = main_root / "viewer" if enclosing else main_root
    _touch(cargo_root / "Cargo.toml")
    _touch(cargo_root / "crates" / "spatial_viewer" / "Cargo.toml")
    _git(main_root, "add", ".")
    _git(main_root, "commit", "-m", "init")
    wt_root = tmp / "wt"
    _git(main_root, "worktree", "add", "-b", "feature", str(wt_root))
    return main_root, wt_root


class WorktreeSdkResolutionTests(unittest.TestCase):
    def test_worktree_inherits_sdks_from_primary_checkout_linux_and_windows(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw).resolve()
            main_root, wt_root = _init_repo_with_worktree(tmp)
            _populate_sdks(main_root / ".sdks", platform="linux")
            _populate_sdks(main_root / ".sdks", platform="win32")

            for platform in ("linux", "win32"):
                env = launch_viewer.build_cargo_env(
                    base_env={},
                    workspace_root=wt_root,
                    platform=platform,
                    which_fn=lambda name: "/usr/bin/git" if name == "git" else None,
                )
                self.assertEqual(env.get("DLSS_SDK"), str(main_root / ".sdks" / "dlss"))
                self.assertEqual(env.get("VULKAN_SDK"), str(main_root / ".sdks" / "vulkan"))
                self.assertEqual(env.get("SPATIAL_DLSS5_DIR"), str(main_root / ".sdks" / "dlss5"))

    def test_enclosing_workspace_worktree_resolves_viewer_sdks(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw).resolve()
            main_root, wt_root = _init_repo_with_worktree(tmp, enclosing=True)
            _populate_sdks(main_root / "viewer" / ".sdks", platform="linux")

            env = launch_viewer.resolve_sdk_env(wt_root, base_env={}, platform="linux")
            self.assertEqual(env.get("DLSS_SDK"), str(main_root / "viewer" / ".sdks" / "dlss"))
            self.assertEqual(env.get("VULKAN_SDK"), str(main_root / "viewer" / ".sdks" / "vulkan"))
            self.assertEqual(env.get("SPATIAL_DLSS5_DIR"), str(main_root / "viewer" / ".sdks" / "dlss5"))

    def test_explicit_env_and_sdk_dir_precedence(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw).resolve()
            main_root, wt_root = _init_repo_with_worktree(tmp)
            _populate_sdks(main_root / ".sdks", platform="linux")
            custom_sdks = tmp / "custom_sdks"
            _populate_sdks(custom_sdks, platform="linux")

            # Explicit individual env vars are preserved; empty strings are replaced.
            env = launch_viewer.resolve_sdk_env(
                wt_root,
                base_env={
                    "DLSS_SDK": "/explicit/dlss",
                    "VULKAN_SDK": "   ",
                    "DLSS5_DIR": "/explicit/dlss5",
                },
                platform="linux",
            )
            self.assertEqual(env.get("DLSS_SDK"), "/explicit/dlss")
            self.assertEqual(env.get("VULKAN_SDK"), str(main_root / ".sdks" / "vulkan"))
            self.assertNotIn("SPATIAL_DLSS5_DIR", env)
            self.assertEqual(env.get("DLSS5_DIR"), "/explicit/dlss5")

            # SPATIAL_VIEWER_SDK_DIR wins over local and worktree .sdks.
            _populate_sdks(wt_root / ".sdks", platform="linux")
            env_custom = launch_viewer.resolve_sdk_env(
                wt_root,
                base_env={"SPATIAL_VIEWER_SDK_DIR": str(custom_sdks)},
                platform="linux",
            )
            self.assertEqual(env_custom.get("DLSS_SDK"), str(custom_sdks / "dlss"))
            self.assertEqual(env_custom.get("VULKAN_SDK"), str(custom_sdks / "vulkan"))
            self.assertEqual(env_custom.get("SPATIAL_DLSS5_DIR"), str(custom_sdks / "dlss5"))

    def test_local_sdks_stay_untouched_without_git_lookup(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw).resolve()
            main_root, wt_root = _init_repo_with_worktree(tmp)
            _populate_sdks(main_root / ".sdks", platform="linux")
            _populate_sdks(wt_root / ".sdks", platform="linux")

            git_called = False

            def _fail_if_git(name: str) -> str | None:
                nonlocal git_called
                if name == "git":
                    git_called = True
                return None

            env = launch_viewer.resolve_sdk_env(wt_root, base_env={}, platform="linux", which_fn=_fail_if_git)
            self.assertFalse(git_called)
            self.assertNotIn("DLSS_SDK", env)
            self.assertNotIn("VULKAN_SDK", env)
            self.assertNotIn("SPATIAL_DLSS5_DIR", env)

    def test_invalid_sdk_directory_is_ignored(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw).resolve()
            main_root, wt_root = _init_repo_with_worktree(tmp)
            # Empty directories missing required headers/libs must not be selected.
            (main_root / ".sdks" / "dlss").mkdir(parents=True)
            (main_root / ".sdks" / "vulkan").mkdir(parents=True)
            (main_root / ".sdks" / "dlss5").mkdir(parents=True)

            env = launch_viewer.resolve_sdk_env(wt_root, base_env={}, platform="linux")
            self.assertNotIn("DLSS_SDK", env)
            self.assertNotIn("VULKAN_SDK", env)
            self.assertNotIn("SPATIAL_DLSS5_DIR", env)

    def test_t3code_project_root_fallback_without_git(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw).resolve()
            main_root, wt_root = _init_repo_with_worktree(tmp)
            _populate_sdks(main_root / ".sdks", platform="linux")

            env = launch_viewer.resolve_sdk_env(
                wt_root,
                base_env={"T3CODE_PROJECT_ROOT": str(main_root)},
                platform="linux",
                which_fn=lambda _: None,
            )
            self.assertEqual(env.get("DLSS_SDK"), str(main_root / ".sdks" / "dlss"))
            self.assertEqual(env.get("VULKAN_SDK"), str(main_root / ".sdks" / "vulkan"))
            self.assertEqual(env.get("SPATIAL_DLSS5_DIR"), str(main_root / ".sdks" / "dlss5"))

    def test_gitignore_ignores_sdks_symlink(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw).resolve()
            main_root, wt_root = _init_repo_with_worktree(tmp)
            (main_root / ".gitignore").write_text(
                (REPO_ROOT / ".gitignore").read_text(encoding="utf-8"),
                encoding="utf-8",
            )
            _git(main_root, "add", ".gitignore")
            _git(main_root, "commit", "-m", "add gitignore")
            _git(wt_root, "merge", "--ff-only", "main")
            _populate_sdks(main_root / ".sdks", platform="linux")
            try:
                os.symlink(main_root / ".sdks", wt_root / ".sdks")
            except OSError as exc:
                self.skipTest(f"symlinks unavailable in this environment: {exc}")

            status = _git(wt_root, "status", "--porcelain")
            self.assertEqual(status.stdout.strip(), "")


class BuildOnlyTests(unittest.TestCase):
    def test_builds_what_a_launch_does_and_starts_nothing(self) -> None:
        with (
            mock.patch.object(launch_viewer, "resolve_workspace_root", return_value=REPO_ROOT),
            mock.patch.object(launch_viewer, "_build_workspace_packages") as build,
            mock.patch.object(launch_viewer, "_spawn_managed") as spawn,
        ):
            self.assertEqual(launch_viewer.main(["host", "--build-only"]), 0)
        packages = build.call_args.args[1]
        self.assertEqual(packages[:2], ("spatial_host", "spatial_viewer"))
        self.assertIn("spatial-plugin-shapes", packages)
        spawn.assert_not_called()

    def test_refuses_recast(self) -> None:
        for option in (["--recast"], ["--follow", "main"]):
            with (
                self.subTest(option),
                mock.patch.object(launch_viewer, "resolve_workspace_root", side_effect=AssertionError("launched")),
                self.assertRaisesRegex(launch_viewer.LaunchError, "--build-only"),
            ):
                launch_viewer.launch(launch_viewer.parse_args(["--build-only", *option]))


if __name__ == "__main__":
    unittest.main()
