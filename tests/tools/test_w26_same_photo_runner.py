#!/usr/bin/env python3
"""Focused tests for the W26 frozen same-photo runner gates."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))

import w26_same_photo_runner as runner  # noqa: E402


def report(**overrides):
    value = {
        "registered_images": 24,
        "reference_images": 24,
        "focal_error_pct": 2.5,
        "principal_point_error_px": 0.0,
        "center_rms_mm": 1.6,
        "rotation_p90_deg": 0.45,
    }
    value.update(overrides)
    return value


class CameraGateTests(unittest.TestCase):
    def test_camera_gate_passes_at_frozen_limits(self):
        gate = runner.camera_gate(report(), 24)
        self.assertTrue(gate["pass"])
        self.assertEqual(gate["failed_gates"], [])

    def test_camera_gate_fails_partial_registration(self):
        gate = runner.camera_gate(report(registered_images=23), 24)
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
                gate = runner.camera_gate(report(**{name: value}), 24)
                self.assertFalse(gate["pass"])
                self.assertIn(name, gate["failed_gates"])

    def test_camera_gate_fails_missing_metric(self):
        value = report()
        del value["center_rms_mm"]
        gate = runner.camera_gate(value, 24)
        self.assertFalse(gate["pass"])
        self.assertIn("center_rms_mm", gate["failed_gates"])


class JsonStdoutTests(unittest.TestCase):
    def test_last_json_object_is_read(self):
        with tempfile.TemporaryDirectory(prefix="arcmesh-w26-json-") as directory:
            path = Path(directory) / "stdout.txt"
            path.write_text("$ arcmesh align\nprogress\n{\"images_registered\": 24}\n",
                            encoding="utf-8")
            self.assertEqual(runner._parse_json_stdout(path, "align"),
                             {"images_registered": 24})


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))
