"""Tests for scripts/link_worktree_sdks.py, run as T3 Code runs it."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import setup_sdks  # noqa: E402


def _setup_command() -> str:
    scripts = json.loads((REPO_ROOT / "t3.json").read_text(encoding="utf-8"))["scripts"]
    (command,) = [script["command"] for script in scripts if script["runOnWorktreeCreate"]]
    return command


def _git(cwd: Path, *args: str) -> None:
    identity = ["-c", "user.name=Test", "-c", "user.email=test@example.com"]
    subprocess.run(["git", *identity, *args], cwd=cwd, check=True, capture_output=True)


@unittest.skipIf(os.name == "nt", "t3.json commands are written for a POSIX shell")
class LinkWorktreeSdksTests(unittest.TestCase):
    def setUp(self) -> None:
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        tmp = Path(scratch.name).resolve()
        self.main, self.worktree = tmp / "main", tmp / "worktree"
        (self.main / "scripts").mkdir(parents=True)
        for name in ("link_worktree_sdks.py", "launch_viewer.py"):
            shutil.copy(REPO_ROOT / "scripts" / name, self.main / "scripts" / name)
        shutil.copy(REPO_ROOT / ".gitignore", self.main)
        _git(self.main, "init", "-b", "main")
        _git(self.main, "add", ".")
        _git(self.main, "commit", "-m", "init")
        _git(self.main, "worktree", "add", "-b", "older", str(tmp / "older"))
        _git(self.main, "worktree", "add", "-b", "feature", str(self.worktree))

    def run_setup(self, checkout: Path) -> None:
        result = subprocess.run(["sh", "-c", _setup_command()], cwd=checkout, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(result.stderr, "")
        status = subprocess.run(
            ["git", "status", "--porcelain"], cwd=checkout, check=True, capture_output=True, text=True
        )
        self.assertEqual(status.stdout, "")

    def test_a_new_worktree_links_the_main_checkouts_sdks(self) -> None:
        (self.main / ".sdks" / "dlss").mkdir(parents=True)
        self.run_setup(self.worktree)
        self.assertEqual((self.worktree / ".sdks").readlink(), self.main / ".sdks")
        self.run_setup(self.worktree)

    def test_the_main_checkout_is_left_alone(self) -> None:
        (self.main.parent / "older" / ".sdks").mkdir()
        self.run_setup(self.main)
        self.assertFalse(os.path.lexists(self.main / ".sdks"))

    def test_existing_sdks_are_kept(self) -> None:
        (self.main / ".sdks").mkdir()
        (self.worktree / ".sdks").mkdir()
        self.run_setup(self.worktree)
        self.assertFalse((self.worktree / ".sdks").is_symlink())

    def test_a_link_to_a_moved_main_checkout_is_replaced(self) -> None:
        (self.main / ".sdks").mkdir()
        (self.worktree / ".sdks").symlink_to(self.main.parent / "moved" / ".sdks")
        self.run_setup(self.worktree)
        self.assertEqual((self.worktree / ".sdks").readlink(), self.main / ".sdks")

    def test_setup_never_installs_through_the_link(self) -> None:
        shared = self.main / ".sdks"
        (shared / "dlss").mkdir(parents=True)
        self.run_setup(self.worktree)
        with (
            mock.patch.object(setup_sdks, "__file__", str(self.worktree / "scripts" / "setup_sdks.py")),
            mock.patch.object(setup_sdks, "install_dlss_sdk") as dlss,
            mock.patch.object(setup_sdks, "install_vulkan_headers", return_value=(Path(), Path())),
            mock.patch.object(sys, "argv", ["setup_sdks.py", "--ci", "--force"]),
            mock.patch.dict(os.environ),
        ):
            os.environ.pop("SPATIAL_VIEWER_SDK_DIR", None)
            setup_sdks.main()
        own = self.worktree / ".sdks"
        self.assertEqual(dlss.call_args.args[1], own)
        self.assertFalse(own.is_symlink())
        self.assertTrue((shared / "dlss").is_dir())

    def test_nothing_is_linked_when_the_main_checkout_has_no_sdks(self) -> None:
        (self.main.parent / "older" / ".sdks").mkdir()
        self.run_setup(self.worktree)
        self.assertFalse(os.path.lexists(self.worktree / ".sdks"))

    @unittest.skipIf(hasattr(os, "geteuid") and os.geteuid() == 0, "root ignores directory permissions")
    def test_a_failed_link_does_not_fail_worktree_creation(self) -> None:
        (self.main / ".sdks").mkdir()
        self.worktree.chmod(0o500)
        self.addCleanup(self.worktree.chmod, 0o700)
        self.run_setup(self.worktree)
        self.assertFalse(os.path.lexists(self.worktree / ".sdks"))


if __name__ == "__main__":
    unittest.main()
