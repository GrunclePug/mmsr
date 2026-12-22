#!/usr/bin/env python3
"""Link the main checkout's `.sdks` into the linked worktree holding this script.

T3 Code runs this when it creates a worktree, once the "Link SDKs" action from
`t3.json` is imported into the project. Plain `cargo` then finds the SDKs
`.cargo/config.toml` points at. It leaves the main checkout, a working `.sdks`,
and a main checkout without SDKs alone.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from launch_viewer import _git_other_worktrees


def link_sdks(worktree: Path) -> Path | None:
    """Link `worktree/.sdks` to the main checkout's and return the link's target.

    Returns `None` when there is nothing to do.
    """
    link = worktree / ".sdks"
    git_bin = shutil.which("git")
    # A linked worktree has a `.git` file; the main checkout has a directory.
    if git_bin is None or not (worktree / ".git").is_file() or link.exists():
        return None
    # Git lists the main checkout first.
    _, others = _git_other_worktrees(worktree, git_bin=git_bin)
    if not others or not (others[0] / ".sdks").is_dir():
        return None
    target = others[0] / ".sdks"
    # The main checkout has moved since this worktree was linked.
    link.unlink(missing_ok=True)
    link.symlink_to(target, target_is_directory=True)
    return target


if __name__ == "__main__":
    try:
        linked = link_sdks(Path(__file__).resolve().parent.parent)
    except OSError as error:
        # A missing link only means running setup_sdks.py, so never fail setup.
        print(f"[link-sdks] Could not link .sdks: {error}")
    else:
        if linked:
            print(f"[link-sdks] Linked .sdks to {linked}")
