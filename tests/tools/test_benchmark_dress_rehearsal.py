#!/usr/bin/env python3
"""End-to-end inert dress rehearsal acceptance."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import benchmark_dress_rehearsal as rehearsal  # noqa: E402


@unittest.skipUnless(rehearsal.SUPERVISOR.is_file() and rehearsal.FIXTURE.is_file(),
                     "verified supervisor executables are not built")
class DressRehearsalTests(unittest.TestCase):
    def test_full_inert_rehearsal(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-dress-")) / "rehearsal"
        self.addCleanup(lambda: shutil.rmtree(root.parent, ignore_errors=True))
        result = rehearsal.Rehearsal(root).run()
        self.assertEqual(result["decision"], "pass", result["failed_checks"])
        self.assertGreaterEqual(result["check_count"], 100)
        self.assertEqual(result["failed_checks"], [])
        self.assertFalse(result["real_execution_enabled"])
        self.assertEqual(result["gpu_workloads"], 0)
        saved = json.loads((root / "rehearsal-results.json").read_text(encoding="utf-8"))
        self.assertEqual(saved["decision"], "pass")
        self.assertTrue((root / "REPORT.md").is_file())
        self.assertTrue((root / "SHA256SUMS.txt").is_file())
        names = {item["name"] for item in result["checks"]}
        for required in ("happy_run", "happy_dense_gate", "happy_dense_gate_consumed",
                         "dense_gate_tampered_refused", "dense_gate_replayed_refused",
                         "dense_gate_tamper_preserved_calls",
                         "restart_same_out_refused",
                         "concurrent_one_winner", "camera-cpu-lowreg_zero_dense_calls",
                         "camera-native-lowreg_zero_dense_calls",
                         "camera-cpu-permute_zero_dense_calls",
                         "admission_denied_scene",
                         "supervisor_assignment_validator_refused",
                         "recorded_monitor_receipt_valid",
                         "surface_known_physical_surfaces"):
            self.assertIn(required, names)


if __name__ == "__main__":
    unittest.main(verbosity=2)
