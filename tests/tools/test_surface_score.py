#!/usr/bin/env python3
"""Known-surface verification for the independent physical-truth scorer."""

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

import surface_score  # noqa: E402
from score_w2_mesh import write_ply  # noqa: E402


class SurfaceScoreTests(unittest.TestCase):
    def test_known_physical_surfaces(self):
        report = surface_score.surface_self_check()
        self.assertTrue(report["all_checks_pass"], report)
        checks = report["checks"]
        for name in ("identical_f1", "camera_only_fit_recovers_translation",
                     "bad_camera_frame_refused", "comparator_independence",
                     "incomplete_recall_low", "gate_native_loss_refused"):
            self.assertTrue(checks[name], name)

    def test_cli_score_and_gate(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-surface-"))
        self.addCleanup(shutil.rmtree, root, True)
        vertices, triangles = surface_score._uv_sphere(10.0, 12, 24)
        truth = root / "truth.ply"
        write_ply(str(truth), vertices, triangles)
        half = []
        for a, b, c in triangles:
            if (vertices[a][1] + vertices[b][1] + vertices[c][1]) / 3.0 >= 0.0:
                half.append((a, b, c))
        incomplete = root / "incomplete.ply"
        write_ply(str(incomplete), vertices, half)
        native = root / "native.json"
        reference = root / "reference.json"
        commands = [
            ["score", "--mesh", str(truth), "--truth", str(truth),
             "--tau-mm", "5", "--accuracy-samples", "300", "--completeness-samples",
             "300", "--out", str(native)],
            ["score", "--mesh", str(incomplete), "--truth", str(truth),
             "--tau-mm", "5", "--accuracy-samples", "300", "--completeness-samples",
             "300", "--out", str(reference)],
        ]
        for command in commands:
            completed = subprocess.run([sys.executable, str(TOOLS / "surface_score.py"),
                                        *command], capture_output=True, text=True, timeout=120)
            self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        gate_path = root / "gate.json"
        completed = subprocess.run([
            sys.executable, str(TOOLS / "surface_score.py"), "gate",
            "--native", str(native), "--reference", str(reference), "--out", str(gate_path),
        ], capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        gate = json.loads(gate_path.read_text(encoding="utf-8"))
        self.assertEqual(gate["decision"], "pass")
        completed = subprocess.run([
            sys.executable, str(TOOLS / "surface_score.py"), "gate",
            "--native", str(reference), "--reference", str(native),
        ], capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 2)
        refused = json.loads(completed.stdout)
        self.assertIn("native_fscore_below_reference", refused["reasons"])
        self.assertIn("native_recall_below_min", refused["reasons"])

    def test_gate_without_reference_refused(self):
        native = {"schema": surface_score.SCHEMA_SCORE, "decision": "scored",
                  "tau_mm": 5.0, "mesh_sha256": "a" * 64,
                  "fscore": {"f": 1.0, "recall_all_samples": 1.0},
                  "accuracy": {"p90": 0.0}}
        result = surface_score.gate(native, None)
        self.assertEqual(result["decision"], "refuse")
        self.assertIn("reference_missing", result["reasons"])

    def test_bad_camera_frame_raises(self):
        report = surface_score.surface_self_check()
        self.assertTrue(report["checks"]["bad_camera_frame_refused"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
