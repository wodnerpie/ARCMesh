#!/usr/bin/env python3
"""Focused tests for the W27 frozen closed-path same-photo runner gates."""

from __future__ import annotations

import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import w27_closed_path_runner as runner  # noqa: E402


def report(**overrides):
    value = {
        "registered_images": 32,
        "reference_images": 32,
        "focal_error_pct": 2.5,
        "principal_point_error_px": 0.0,
        "center_rms_mm": 1.6,
        "rotation_p90_deg": 0.45,
    }
    value.update(overrides)
    return value


class CameraGateTests(unittest.TestCase):
    def test_camera_gate_passes_at_frozen_limits(self):
        gate = runner.camera_gate(report(), 32)
        self.assertTrue(gate["pass"])
        self.assertEqual(gate["failed_gates"], [])

    def test_camera_gate_fails_partial_registration(self):
        gate = runner.camera_gate(report(registered_images=31), 32)
        self.assertFalse(gate["pass"])
        self.assertIn("registered_images", gate["failed_gates"])

    def test_camera_gate_fails_each_metric_above_limit(self):
        cases = {
            "focal_error_pct": 10.0001,
            "principal_point_error_px": 80.0001,
            "center_rms_mm": 5.0001,
            "rotation_p90_deg": 2.0001,
        }
        for name, value in cases.items():
            with self.subTest(name=name):
                gate = runner.camera_gate(report(**{name: value}), 32)
                self.assertFalse(gate["pass"])
                self.assertIn(name, gate["failed_gates"])

    def test_camera_gate_fails_missing_metric(self):
        value = report()
        del value["center_rms_mm"]
        gate = runner.camera_gate(value, 32)
        self.assertFalse(gate["pass"])
        self.assertIn("center_rms_mm", gate["failed_gates"])

    def test_camera_gate_uses_control_view_count(self):
        gate = runner.camera_gate(report(registered_images=24,
                                         reference_images=24), 24)
        self.assertTrue(gate["pass"])


class JsonStdoutTests(unittest.TestCase):
    def test_last_json_object_is_read(self):
        with tempfile.TemporaryDirectory(prefix="arcmesh-w27-json-") as directory:
            path = Path(directory) / "stdout.txt"
            path.write_text("$ arcmesh align\nprogress\n{\"images_registered\": 32}\n",
                            encoding="utf-8")
            self.assertEqual(runner._parse_json_stdout(path, "align"),
                             {"images_registered": 32})


class PolicyTests(unittest.TestCase):
    def test_frozen_policy_flags_are_exact(self):
        self.assertEqual(runner.NATIVE_ALIGN_FLAGS, [
            "--device", "cpu",
            "--extractor", "opencv",
            "--verifier", "native",
            "--native-pose-refine",
            "--pnp-local",
            "--calibrated-essential-refit",
            "--rank-common",
            "--camera-qualification-guard",
            "--island-bridge",
        ])
        self.assertEqual(runner.ALLOWED_VIEW_COUNTS, (24, 32))
        self.assertIn("arcmesh-w27-closed-path-control-v1",
                      runner.ALLOWED_CONTROL_SCHEMAS)


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))
