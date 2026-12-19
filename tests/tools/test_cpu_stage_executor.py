#!/usr/bin/env python3
"""Focused tests for the closed CPU stage executor."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import benchmark_dress_rehearsal as rehearsal  # noqa: E402
import cpu_stage_executor as executor  # noqa: E402


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


class CpuExecutorTests(unittest.TestCase):
    def make(self, variant: str = "pass", fail: str = "", sleep_ms: int = 0):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-cpu-exec-"))
        self.addCleanup(shutil.rmtree, root, True)
        fixture = rehearsal.build_fixture(root)
        profile = rehearsal.profile_document(fixture, variant)
        for command in profile["stages"]["cpu_align"]["commands"] + \
                profile["stages"]["cpu_dense"]["commands"]:
            if fail:
                command.extend(["--fixture-fail", fail])
            if sleep_ms:
                command.extend(["--fixture-sleep-ms", str(sleep_ms)])
        profile_path = root / "profile.json"
        write_json(profile_path, profile)
        return root, fixture, profile_path

    def executor_run(self, root: Path, fixture: dict, profile: Path,
                     stage: str = "cpu_align", timeout: int = 30,
                     extra: tuple[str, ...] = ()) -> subprocess.CompletedProcess:
        return subprocess.run([
            sys.executable, str(TOOLS / "cpu_stage_executor.py"), "run",
            "--profile", str(profile), "--stage", stage,
            "--input-root", str(fixture["input"]),
            "--align", str(root / "align"), "--dense", str(root / "dense"),
            "--frames", str(fixture["frames"]),
            "--receipt-dir", str(root / "receipts"),
            "--timeout-seconds", str(timeout), "--json", *extra,
        ], capture_output=True, text=True, timeout=120)

    def test_execute_align_stage_and_preserve_receipts(self):
        root, fixture, profile = self.make()
        completed = self.executor_run(root, fixture, profile)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        result = json.loads(completed.stdout)
        self.assertEqual(result["decision"], "complete")
        self.assertEqual(result["requested_stage"], "cpu_align")
        self.assertEqual(len(result["stages"]), 1)
        align = result["stages"][0]
        self.assertEqual(len(align["commands"]), 5)
        selection = json.loads((root / "receipts" / "cpu_align-selection.receipt.json")
                               .read_text(encoding="utf-8"))
        self.assertEqual(selection["selected"]["images"], 24)
        self.assertTrue((root / "align" / "colmap" / "sparse-txt-1" / "points3D.txt").is_file())
        self.assertFalse((root / "dense").exists())
        for receipt in align["commands"]:
            self.assertTrue(Path(receipt["receipt"]).is_file())
            self.assertEqual(receipt["exit_code"], 0)
        self.assertEqual(result["input_identity"]["count"], 24)

    def test_shared_runner_executes_dense_construction(self):
        root, fixture, profile_path = self.make()
        completed = self.executor_run(root, fixture, profile_path)
        self.assertEqual(completed.returncode, 0, completed.stdout)
        profile, base = executor.load_profile(profile_path.resolve())
        context = {
            "python": sys.executable,
            "input": fixture["input"].resolve().as_posix(),
            "align": (root / "align").resolve().as_posix(),
            "dense": (root / "dense").resolve().as_posix(),
            "run": (root / "dense-receipts").resolve().parent.as_posix(),
        }
        for name in (profile.get("tools") or {}):
            context[f"tool.{name}"] = executor.tool_path(profile, base, name).as_posix()
        summary = executor.run_stage(profile, "cpu_dense", context,
                                     root / "dense-receipts", 30, root / "dense")
        self.assertEqual(len(summary["commands"]), 3)
        self.assertTrue((root / "dense" / "mesh.ply").is_file())
        for receipt in summary["commands"]:
            self.assertEqual(receipt["exit_code"], 0)

    def test_default_and_all_stage_entries_refused(self):
        root, fixture, profile = self.make()
        base = [sys.executable, str(TOOLS / "cpu_stage_executor.py"), "run",
                "--profile", str(profile), "--input-root", str(fixture["input"]),
                "--align", str(root / "align"), "--dense", str(root / "dense"),
                "--frames", str(fixture["frames"]),
                "--receipt-dir", str(root / "receipts")]
        missing = subprocess.run(base, capture_output=True, text=True, timeout=60)
        self.assertEqual(missing.returncode, 2)
        combined = subprocess.run(base + ["--stage", "all"], capture_output=True,
                                  text=True, timeout=60)
        self.assertEqual(combined.returncode, 2)
        self.assertFalse((root / "align").exists())
        self.assertFalse((root / "receipts").exists())

    def test_dense_without_gate_refused(self):
        root, fixture, profile = self.make()
        align = self.executor_run(root, fixture, profile)
        self.assertEqual(align.returncode, 0, align.stdout)
        before = sorted((root / "receipts").glob("*"))
        completed = self.executor_run(root, fixture, profile, stage="cpu_dense")
        self.assertEqual(completed.returncode, 2, completed.stdout)
        self.assertEqual(json.loads(completed.stdout)["code"], "dense_gate_required")
        self.assertEqual(sorted((root / "receipts").glob("*")), before)
        self.assertFalse((root / "dense").exists())

    def test_input_frame_mismatch_refused_before_child(self):
        root, fixture, profile = self.make()
        (fixture["images"] / "view-001.png").unlink()
        completed = self.executor_run(root, fixture, profile)
        self.assertEqual(completed.returncode, 2, completed.stdout)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["code"], "input_frame_mismatch")
        self.assertFalse((root / "receipts" / "run.json").exists())
        self.assertFalse((root / "align" / "colmap").exists())

    def test_tool_hash_mismatch_refused(self):
        root, fixture, profile = self.make()
        document = json.loads(profile.read_text(encoding="utf-8"))
        document["tools"]["fake_cpu"]["sha256"] = "0" * 64
        write_json(profile, document)
        completed = self.executor_run(root, fixture, profile)
        self.assertEqual(completed.returncode, 2, completed.stdout)
        self.assertEqual(json.loads(completed.stdout)["code"], "profile_tool_mismatch")
        self.assertFalse((root / "receipts" / "run.json").exists())

    def test_stage_failure_stops_later_commands(self):
        root, fixture, profile = self.make(fail="mapper")
        completed = self.executor_run(root, fixture, profile)
        self.assertEqual(completed.returncode, 1, completed.stdout)
        failure = json.loads(completed.stdout)
        self.assertEqual(failure["code"], "stage_failed")
        self.assertEqual(failure["stage"], "cpu_align")
        receipts = sorted((root / "receipts").glob("cpu_align-*.receipt.json"))
        self.assertEqual(len(receipts), 3)
        self.assertFalse(list((root / "receipts").glob("cpu_align-03-*.receipt.json")))
        self.assertFalse((root / "dense").exists())
        self.assertTrue((root / "receipts" / "failure.json").is_file())

    def test_timeout_is_recorded_and_stops(self):
        root, fixture, profile = self.make(sleep_ms=5000)
        completed = self.executor_run(root, fixture, profile, timeout=1)
        self.assertEqual(completed.returncode, 1, completed.stdout)
        failure = json.loads(completed.stdout)
        self.assertEqual(failure["code"], "stage_timeout")
        receipt = json.loads((root / "receipts" / "cpu_align-00-fake_cpu_stage_tool.receipt.json")
                             .read_text(encoding="utf-8"))
        self.assertTrue(receipt["timed_out"])
        self.assertFalse((root / "dense").exists())

    def test_stage_root_not_fresh_refused(self):
        root, fixture, profile = self.make()
        (root / "align").mkdir()
        (root / "align" / "stale.txt").write_text("stale\n", encoding="utf-8")
        completed = self.executor_run(root, fixture, profile)
        self.assertEqual(completed.returncode, 2, completed.stdout)
        self.assertEqual(json.loads(completed.stdout)["code"], "stage_root_not_fresh")

    def test_selection_prefers_largest_component(self):
        root, _, _ = self.make()
        sparse = root / "sparse"
        for name, count in (("0", 5), ("1", 12), ("2", 12)):
            directory = sparse / name
            directory.mkdir(parents=True)
            lines = []
            for index in range(count):
                lines.append(f"{index + 1} 1 0 0 0 0 0 0 1 view-{index:03d}.png")
                lines.append("0 0 -1")
            (directory / "images.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
            (directory / "points3D.txt").write_text(
                "".join(f"{index} 0 0 0 0 0 0 0\n" for index in range(count)),
                encoding="utf-8")
        candidates = executor.selection_scan(sparse)
        chosen = executor.choose_component(candidates)
        self.assertEqual(chosen["name"], "1")
        self.assertEqual(chosen["images"], 12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
