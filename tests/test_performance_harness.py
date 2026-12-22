"""Tests for the performance harness that need neither a GPU nor a viewer build."""

from __future__ import annotations

import errno
import importlib.util
import json
import os
import shlex
import socketserver
import sys
import tempfile
import tomllib
import types
import unittest
import urllib.request
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parent.parent
HARNESS_PATH = REPO_ROOT / "tests" / "performance" / "run.py"
README_PATH = HARNESS_PATH.with_name("README.md")


def _load_harness():
    spec = importlib.util.spec_from_file_location("performance_harness", HARNESS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    # The harness only needs psutil to watch a running viewer.
    with mock.patch.dict(sys.modules, {"psutil": types.ModuleType("psutil")}):
        spec.loader.exec_module(module)
    return module


harness = _load_harness()


def _readme_commands() -> list[list[str]]:
    """Return the words of every command in the README's code blocks."""
    commands = []
    for block in README_PATH.read_text(encoding="utf-8").split("```")[1::2]:
        _language, _, body = block.partition("\n")
        commands += [shlex.split(line) for line in body.splitlines() if line.strip()]
    return commands


class PathTests(unittest.TestCase):
    def test_the_harness_builds_and_runs_the_viewer_of_this_checkout(self) -> None:
        for target_dir, expected in {
            "": REPO_ROOT / "target",
            "elsewhere": REPO_ROOT / "elsewhere",
            str(REPO_ROOT / "absolute"): REPO_ROOT / "absolute",
        }.items():
            with (
                self.subTest(target_dir=target_dir),
                mock.patch.dict(os.environ, {"CARGO_TARGET_DIR": target_dir}),
                mock.patch.object(harness.subprocess, "run") as build,
                mock.patch.object(Path, "is_file", return_value=True),
            ):
                viewer = harness.resolve_viewer(harness.parse_args([]))
                self.assertEqual(viewer, expected / "release" / harness.executable_name())

        command, workspace = build.call_args.args[0], build.call_args.kwargs["cwd"]
        members = tomllib.loads((workspace / "Cargo.toml").read_text(encoding="utf-8"))["workspace"]["members"]
        package = command[command.index("-p") + 1]
        self.assertIn(f"crates/{package}", members)
        self.assertTrue((workspace / "crates" / package / "Cargo.toml").is_file())

    def test_the_default_artifacts_go_to_an_ignored_folder(self) -> None:
        self.assertEqual(harness.DEFAULT_ARTIFACT_ROOT, REPO_ROOT / "target" / "performance")

    def test_every_documented_command_runs_from_the_repository_root(self) -> None:
        commands = _readme_commands()
        self.assertTrue(commands)
        for words in commands:
            with self.subTest(command=shlex.join(words)):
                script = next(index for index, word in enumerate(words) if word.endswith(".py"))
                self.assertEqual(words[:script], ["uv", "run", "--with", "psutil"])
                self.assertEqual(REPO_ROOT / words[script], HARNESS_PATH)
                args = harness.parse_args(words[script + 1 :])
                for path in filter(None, (args.baseline, args.write_baseline)):
                    self.assertTrue((REPO_ROOT / path).parent.is_dir(), path)

    def test_the_missing_psutil_message_names_a_command_that_exists(self) -> None:
        with (
            mock.patch.dict(sys.modules, {"psutil": None}),
            self.assertRaises(SystemExit) as raised,
        ):
            spec = importlib.util.spec_from_file_location("harness_without_psutil", HARNESS_PATH)
            spec.loader.exec_module(importlib.util.module_from_spec(spec))
        words = shlex.split(str(raised.exception).split("`")[1])
        self.assertEqual(REPO_ROOT / words[-1], HARNESS_PATH)


class FixtureServerTests(unittest.TestCase):
    def test_a_persistent_accept_error_backs_off_and_recovers(self) -> None:
        """A failed accept leaves the connection waiting, so the server's loop is called again at once."""
        errors_before_recovery = 5
        accepts: list[str] = []
        pauses: list[float] = []
        accept = socketserver.TCPServer.get_request

        def failing_accept(server):
            if accepts.count("failed") < errors_before_recovery:
                accepts.append("failed")
                raise OSError(errno.EMFILE, "Too many open files")
            accepts.append("accepted")
            return accept(server)

        scenario = harness.Scenario("one-image", 1, ("image",), False)
        fixture = harness.CatalogFixture(scenario, REPO_ROOT, {1024: README_PATH}, README_PATH)
        with (
            mock.patch.object(socketserver.TCPServer, "get_request", failing_accept),
            mock.patch.object(harness.time, "sleep", pauses.append),
        ):
            server = harness.FixtureServer(fixture)
            server.start()
            try:
                with urllib.request.urlopen(f"{server.url}/health", timeout=30) as response:
                    self.assertEqual(json.load(response), {"status": "ok"})
            finally:
                server.close()
        self.assertEqual(accepts, ["failed"] * errors_before_recovery + ["accepted"])
        self.assertEqual(pauses, [harness.ACCEPT_RETRY_SECONDS] * errors_before_recovery)
        self.assertGreaterEqual(harness.ACCEPT_RETRY_SECONDS, 0.05)


def _action(action: str, due: float, phase: str, **details: object) -> dict:
    return {"type": "action", "action": action, "scheduled_at_seconds": due, "phase": phase, "details": details}


def _summarize(events: list[dict], exit_code: int = 1, forced_stop: bool = False) -> dict:
    """Summarize a run whose viewer wrote these events."""
    with tempfile.TemporaryDirectory() as raw:
        viewer_metrics = Path(raw) / "viewer.jsonl"
        viewer_metrics.write_text("".join(json.dumps(event) + "\n" for event in events), encoding="utf-8")
        return harness.summarize(
            types.SimpleNamespace(
                scenario=harness.Scenario("one-image", 1, ("image",), False),
                process=types.SimpleNamespace(returncode=exit_code),
                viewer_metrics_path=viewer_metrics,
                process_metrics_path=Path(raw) / "process.jsonl",
                frozen=False,
                forced_stop=forced_stop,
            )
        )


class FailureListTests(unittest.TestCase):
    TIMELINE = [
        {"action": "pause", "scheduled_at_seconds": 5.0},
        {"action": "resume", "scheduled_at_seconds": 6.0},
        {"action": "pause", "scheduled_at_seconds": 20.0},
    ]

    def test_each_failed_action_is_named_with_its_reason(self) -> None:
        summary = _summarize(
            [
                {"type": "start", "timeline": self.TIMELINE},
                _action("pause", 5.0, "passed"),
                _action("resume", 6.0, "failed", expected_paused=False, paused=True),
                _action(
                    "pause", 20.0, "failed", reason="its check had not passed yet", last_checked={"paused": False}
                ),
                {"type": "complete"},
            ]
        )
        self.assertEqual(
            harness.scenario_failures(summary),
            [
                "one-image: viewer exit code 1",
                'one-image: resume, due at 6.0 s, failed its check: {"expected_paused": false, "paused": true}',
                "one-image: pause, due at 20.0 s, did not finish: its check had not passed yet; "
                'last checked: {"paused": false}',
            ],
        )

    def test_a_viewer_that_stops_early_leaves_its_other_actions_named(self) -> None:
        summary = _summarize(
            [{"type": "start", "timeline": self.TIMELINE}, _action("pause", 5.0, "passed")], exit_code=-9
        )
        self.assertEqual(
            harness.scenario_failures(summary),
            [
                "one-image: viewer exit code -9",
                "one-image: missing completion event",
                "one-image: resume, due at 6.0 s, did not finish: the viewer stopped first",
                "one-image: pause, due at 20.0 s, did not finish: the viewer stopped first",
            ],
        )

    def test_a_viewer_stopped_at_the_deadline_says_so(self) -> None:
        summary = _summarize([{"type": "start", "timeline": []}], exit_code=-15, forced_stop=True)
        self.assertIn("one-image: stopped by the harness at its deadline", harness.scenario_failures(summary))

    def test_a_complete_run_has_no_failures(self) -> None:
        events = [{"type": "start", "timeline": self.TIMELINE}]
        events += [_action(entry["action"], entry["scheduled_at_seconds"], "passed") for entry in self.TIMELINE]
        summary = _summarize([*events, {"type": "complete"}], exit_code=0)
        self.assertEqual(harness.scenario_failures(summary), [])


class EnvironmentTests(unittest.TestCase):
    BUILD = {"commit": "a" * 40, "dirty": False, "profile": "release"}

    @staticmethod
    def _display(scale: float) -> dict:
        return {"window": {"scale_factor": scale}, "monitor": {"refresh_rate_hz": 60.0}}

    def test_a_report_and_its_baseline_say_what_the_run_used(self) -> None:
        summary = _summarize(
            [
                {"type": "start", "timeline": [], "build": self.BUILD},
                # A Wayland window learns its scale after its first frame.
                {"type": "heartbeat", "display": self._display(1.0)},
                {"type": "heartbeat", "display": self._display(1.25)},
                {"type": "complete"},
            ],
            exit_code=0,
        )
        expected = {"build": self.BUILD, "display": self._display(1.25)}
        self.assertEqual(summary["environment"], expected)
        self.assertEqual(harness.baseline_payload([summary])["scenarios"]["one-image"]["environment"], expected)

    def test_a_viewer_that_reports_no_environment_leaves_it_unknown(self) -> None:
        summary = _summarize([{"type": "start", "timeline": []}, {"type": "complete"}], exit_code=0)
        self.assertEqual(summary["environment"], {"build": None, "display": None})

    def test_a_baseline_from_before_environments_still_compares(self) -> None:
        summary = _summarize([{"type": "start", "timeline": []}, {"type": "complete"}], exit_code=0)
        baseline = harness.baseline_payload([summary])
        del baseline["scenarios"]["one-image"]["environment"]
        with tempfile.TemporaryDirectory() as raw:
            path = Path(raw) / "baseline.json"
            path.write_text(json.dumps(baseline), encoding="utf-8")
            self.assertEqual(harness.compare_baseline([summary], path), [])


if __name__ == "__main__":
    unittest.main()
