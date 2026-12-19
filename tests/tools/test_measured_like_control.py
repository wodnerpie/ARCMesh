#!/usr/bin/env python3
"""Focused tests for the deterministic measured-like control generator."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import cpu_measured_control as runner  # noqa: E402
import measured_like_control as controls  # noqa: E402

PROFILE = TOOLS / "benchmark_profiles" / \
    "cpu-rgb-init-staged-24-real-release-v1.json"


def _tiny_control(texture: str = "rich", support: str = "none") -> dict:
    geometry = {
        "views": 6, "arc_degrees": 360.0, "elevations_deg": [10.0],
        "elevation_jitter_deg": 5.0, "distance_mm": 330.0,
        "radius_mm": 75.0, "hull_points": 10, "yscale": 1.0,
        "xzscale": 1.0, "seed": 424242,
    }
    return {
        "control_id": f"tiny-{texture}-{support}",
        "group": "tiny",
        "expected": "positive",
        "geometry": geometry,
        "texture": texture,
        "support": support,
        "focal_px": 420.0,
    }


class MeasuredLikeControlTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="arcmesh-measured-control-"))
        self.addCleanup(shutil.rmtree, self.root, True)

    def _generate(self, name: str, control: dict | None = None) -> dict:
        with mock.patch.object(controls, "WIDTH", 128), \
                mock.patch.object(controls, "HEIGHT", 128):
            return controls.generate_control(
                self.root / name, control or _tiny_control(),
                profile=PROFILE, seed_set="development")

    def test_generated_control_is_deterministic_and_split_clean(self):
        first = self._generate("first")
        second = self._generate("second")
        self.assertEqual(first["input"]["tree_sha256"],
                         second["input"]["tree_sha256"])
        self.assertEqual(first["evaluation"]["reference_sha256"],
                         second["evaluation"]["reference_sha256"])
        self.assertEqual(first["evaluation"]["truth_sha256"],
                         second["evaluation"]["truth_sha256"])
        input_root = Path(first["input"]["root"])
        self.assertEqual({entry.name for entry in input_root.iterdir()},
                         {"images", "frames.json", "align.json"})
        self.assertEqual(len(first["geometry"]["elevations_deg"]), 1)
        frames = json.loads((input_root / "frames.json").read_text())
        self.assertEqual(len(frames), 6)
        self.assertFalse(any("reference" in name or "truth" in name
                             for name in (entry.name for entry in input_root.iterdir())))

    def test_pair_members_share_camera_geometry(self):
        specs = controls._control_specs("development")
        measured = [spec for spec in specs if spec["group"] == "measured"]
        self.assertEqual(len(measured), 2)
        identities = {
            spec["control_id"]: controls._camera_identity(
                controls._camera_path(spec["geometry"]))
            for spec in measured
        }
        self.assertEqual(len(set(identities.values())), 1, identities)
        ordinary = [spec for spec in specs if spec["group"] == "ordinary"]
        self.assertEqual(len(ordinary), 1)
        self.assertEqual(ordinary[0]["expected"], "positive")

    def test_tampered_control_is_refused(self):
        first = self._generate("tampered")
        path = Path(first["input"]["root"]).parent / "control.json"
        document = json.loads(path.read_text(encoding="utf-8"))
        document["expected"] = "negative"
        path.write_text(json.dumps(document, indent=2, sort_keys=True) + "\n",
                        encoding="utf-8")
        with self.assertRaises(runner.RunRefusal) as caught:
            runner.load_control(path)
        self.assertEqual(caught.exception.code, "control_tampered")

    def test_refuses_existing_root(self):
        existing = self.root / "existing"
        existing.mkdir()
        with self.assertRaises(RuntimeError):
            controls.generate_suite(existing, seed_set="development",
                                    profile=PROFILE)


class CameraGateTests(unittest.TestCase):
    def report(self, **overrides):
        value = {
            "registered_images": 24,
            "reference_images": 24,
            "focal_error_pct": 9.9,
            "principal_point_error_px": 79.0,
            "center_rms_mm": 4.9,
            "rotation_p90_deg": 1.9,
        }
        value.update(overrides)
        return value

    def test_accepts_the_fixed_positive(self):
        self.assertEqual(runner.camera_gate(self.report(), runner.CAMERA_GATES, 24), [])

    def test_rejects_each_metric_and_registration(self):
        for field, value in (
            ("registered_images", 23),
            ("focal_error_pct", 10.01),
            ("principal_point_error_px", 80.1),
            ("center_rms_mm", 5.01),
            ("rotation_p90_deg", 2.01),
        ):
            failed = runner.camera_gate(self.report(**{field: value}),
                                        runner.CAMERA_GATES, 24)
            self.assertIn(field, failed, field)


if __name__ == "__main__":
    unittest.main()
