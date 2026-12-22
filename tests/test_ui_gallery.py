"""Tests for the resource limits scripts/ui_gallery.sh puts on the viewer."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

GALLERY_SCRIPT = Path(__file__).resolve().parent.parent / "scripts" / "ui_gallery.sh"

# Creates the socket the script waits for, then idles like a compositor.
FAKE_SWAY = """#!/bin/sh
: > "$XDG_RUNTIME_DIR/wayland-1"
exec sleep 60
"""

# Allocates the buffer llvmpipe asked for in #93, then logs past the cap.
FAKE_VIEWER = """#!{python}
import os
import pathlib
import sys

LOG_CAP = 200 * 1024 * 1024
MIB = b"x" * (1024 * 1024)

os.ftruncate(os.memfd_create("allocation fd"), 265326592)
for _ in range(LOG_CAP // len(MIB) + 8):
    sys.stdout.buffer.write(MIB)
sys.stdout.flush()
size = (pathlib.Path(os.environ["XDG_RUNTIME_DIR"]) / "app.log").stat().st_size
pathlib.Path(sys.argv[-1], "log-size").write_text(str(size))
"""


def _write_program(path: Path, source: str) -> None:
    path.write_text(source, encoding="utf-8")
    path.chmod(0o755)


@unittest.skipUnless(sys.platform == "linux", "the gallery script needs Linux")
class UiGalleryLimitsTest(unittest.TestCase):
    def test_the_viewer_can_allocate_while_its_log_stays_capped(self) -> None:
        with tempfile.TemporaryDirectory() as raw:
            tmp = Path(raw)
            (tmp / "bin").mkdir()
            _write_program(tmp / "bin" / "sway", FAKE_SWAY)
            _write_program(tmp / "viewer", FAKE_VIEWER.format(python=sys.executable))
            result = subprocess.run(
                ["bash", str(GALLERY_SCRIPT), "--bin", str(tmp / "viewer"), "--out", str(tmp / "out")],
                env={**os.environ, "PATH": f"{tmp / 'bin'}{os.pathsep}{os.environ['PATH']}"},
                capture_output=True,
                text=True,
                timeout=60,
            )
            self.assertEqual(result.returncode, 0, result.stderr[-2000:])
            size = int((tmp / "out" / "log-size").read_text(encoding="utf-8"))
            self.assertLessEqual(size, 200 * 1024 * 1024)
            self.assertGreater(size, 190 * 1024 * 1024)


if __name__ == "__main__":
    unittest.main()
