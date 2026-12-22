#!/usr/bin/env python3
"""Run the Rust checks CI runs, stopping at the first failure.

CI calls this script for each step, so a check that passes here runs the same
command there.

Usage:
  python3 scripts/check.py              every check, in the order below
  python3 scripts/check.py clippy test  only these
  python3 scripts/check.py --no-run test
                                        build the tests without running them
"""

from __future__ import annotations

import argparse
import shlex
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLIPPY = ["--locked", "--workspace", "--all-targets"]
SANDBOX = ["cargo", "test", "--locked", "--release", "-p", "spatial_viewer_sandbox", "-p", "spatial_thread_time"]


def test_commands(no_run: bool) -> list[list[str]]:
    cargo_test = ["cargo", "test", "--locked", "--workspace"]
    if no_run:
        return [[*cargo_test, "--no-run"]]
    return [[*cargo_test, "--no-fail-fast"]]


CHECKS = {
    "fmt": ("formatting", lambda _: [["cargo", "fmt", "--all", "--", "--check"]]),
    "plugins": (
        "the bundled Wasm viewer plugins match a fresh build",
        lambda _: [
            ["cargo", "run", "--locked", "-p", "spatial_viewer_pack", "--"]
            + ["check-bundled", "--viewer-root", ".", "--rebuild"]
        ],
    ),
    "clippy": ("lints for this system", lambda _: [["cargo", "clippy", *CLIPPY, "--", "-D", "warnings"]]),
    "windows-clippy": (
        "lints for Windows, through cargo-xwin",
        lambda _: [
            ["cargo", "xwin", "clippy", *CLIPPY]
            + ["--target", "x86_64-pc-windows-msvc", "--", "-D", "warnings"]
        ],
    ),
    "test": ("the workspace's tests", test_commands),
    # The other tests build for debug. The plugin sandbox's time budget is a
    # security limit, so also test it, and the clock it counts in, as they ship.
    "test-release": (
        "the plugin sandbox's tests, as it ships",
        lambda no_run: [[*SANDBOX, "--no-run"] if no_run else SANDBOX],
    ),
}


def skip_reason(name: str) -> str | None:
    if name == "windows-clippy":
        if sys.platform == "win32":
            return "`clippy` already checks Windows here"
        if not shutil.which("cargo-xwin"):
            return "cargo-xwin is not installed (cargo install --locked cargo-xwin)"
    return None


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="checks:\n" + "\n".join(f"  {name:<15} {about}" for name, (about, _) in CHECKS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("checks", nargs="*", metavar="CHECK", help="checks to run (default: all)")
    parser.add_argument("--no-run", action="store_true", help="build the tests without running them")
    args = parser.parse_args()
    if unknown := [name for name in args.checks if name not in CHECKS]:
        parser.error(f"unknown check {', '.join(unknown)} (choose from {', '.join(CHECKS)})")
    names = [name for name in CHECKS if not args.checks or name in args.checks]

    summary = {name: "not run" for name in names}
    failed = None
    for name in names:
        if reason := skip_reason(name):
            summary[name] = f"SKIPPED: {reason}"
            continue
        started = time.monotonic()
        for command in CHECKS[name][1](args.no_run):
            print(f"[check] {name}: {shlex.join(command)}", flush=True)
            if subprocess.run(command, cwd=ROOT).returncode:
                failed = name
                break
        summary[name] = f"{'FAILED' if failed else 'passed'} in {time.monotonic() - started:.0f} s"
        if failed:
            break

    print("\n[check] summary")
    for name, result in summary.items():
        print(f"  {name:<15} {result}")
    if failed:
        print(f"[check] {failed} failed; run it alone with: python3 scripts/check.py {failed}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
