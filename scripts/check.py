#!/usr/bin/env python3
"""Run the Rust and script checks CI runs, stopping at the first failure.

CI calls this script for each step, so both run the same commands, with two
exceptions. Here, `test` uses nextest when it is installed; CI passes
--cargo-test. And `windows-clippy` checks Windows from another system, which CI
does not need, as it runs `clippy` on Windows.

Usage:
  python3 scripts/check.py              every check, in the order below
  python3 scripts/check.py clippy test  only these
  python3 scripts/check.py --no-run test
                                        build the tests without running them
  python3 scripts/check.py --cargo-test test
                                        run the tests as CI does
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


def use_nextest(args: argparse.Namespace) -> bool:
    # On Windows, the fixture-window tests share the desktop and take turns with
    # a lock that only works within one process.
    return not args.cargo_test and sys.platform != "win32" and shutil.which("cargo-nextest") is not None


def test_commands(args: argparse.Namespace) -> list[list[str]]:
    cargo_test = ["cargo", "test", "--locked", "--workspace"]
    if args.no_run:
        return [[*cargo_test, "--no-run"]]
    # nextest is faster and gives every test its own process, so it cannot show
    # tests disturbing each other. It skips doctests.
    if use_nextest(args):
        return [
            ["cargo", "nextest", "run", "--locked", "--workspace", "--no-fail-fast", "--status-level", "fail"],
            [*cargo_test, "--no-fail-fast", "--doc"],
        ]
    return [[*cargo_test, "--no-fail-fast"]]


CHECKS = {
    "fmt": ("formatting", lambda _: [["cargo", "fmt", "--all", "--", "--check"]]),
    "scripts": (
        "the Python tests of the scripts and the performance harness",
        lambda _: [[sys.executable, "-m", "unittest", "discover", "-s", "tests"]],
    ),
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
        lambda args: [[*SANDBOX, "--no-run"] if args.no_run else SANDBOX],
    ),
}


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0],
        epilog="checks:\n" + "\n".join(f"  {name:<15} {about}" for name, (about, _) in CHECKS.items()),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("checks", nargs="*", metavar="CHECK", help="checks to run (default: all)")
    parser.add_argument("--no-run", action="store_true", help="build the tests without running them")
    parser.add_argument(
        "--cargo-test", action="store_true", help="run the tests as CI does, sharing a process, even with nextest here"
    )
    args = parser.parse_args()
    if unknown := [name for name in args.checks if name not in CHECKS]:
        parser.error(f"unknown check {', '.join(unknown)} (choose from {', '.join(CHECKS)})")
    names = [name for name in CHECKS if not args.checks or name in args.checks]

    summary = {name: "not run" for name in names}
    failed = None
    for name in names:
        if name == "windows-clippy" and sys.platform == "win32":
            summary[name] = "skipped: `clippy` already checks Windows here"
            continue
        if name == "windows-clippy" and not shutil.which("cargo-xwin"):
            # Not a skip: Windows would go unchecked while the exit code says it passed.
            summary[name] = "FAILED: cargo-xwin is missing (cargo install --locked cargo-xwin)"
            failed = name
            break
        started = time.monotonic()
        for command in CHECKS[name][1](args):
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
        if failed == "test" and use_nextest(args):
            print("[check] CI runs these with --cargo-test, which can fail differently")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
