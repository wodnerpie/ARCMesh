#!/usr/bin/env python3
"""Focused tests for the W18 full-surface control generator and runner wiring."""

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
import full_surface_control as controls  # noqa: E402

PROFILE = TOOLS / "benchmark_profiles" / \
    "cpu-rgb-init-staged-24-real-release-smooth0-v1.json"


class FullSurfaceControlTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="arcmesh-full-surface-"))
        self.addCleanup(shutil.rmtree, self.root, True)

    def _generate(self, name: str, *, expected: str, rig: str,
                  object_seed: int, support: str, truth_mode: str,
                  texture_mode: str = "fine") -> dict:
        spec = {
            "control_id": f"{expected}-test",
            "control_role": "full_surface_positive" if expected == "positive"
            else "support_occlusion_negative",
            "group": "full",
            "expected": expected,
            "rig": rig,
            "object_seed": object_seed,
            "texture_seed": object_seed + 104729,
            "support": support,
            "truth_mode": truth_mode,
            "focal_px": 480.0,
            "distance_mm": 330.0,
            "texture_mode": texture_mode,
            "suite_id": "test-full-surface-v1",
        }
        with mock.patch.object(controls, "WIDTH", 128), \
                mock.patch.object(controls, "HEIGHT", 128), \
                mock.patch.object(controls, "OBSERVATION_SAMPLES", 600):
            return controls.generate_control(self.root / name, spec,
                                             profile=PROFILE)

    def test_positive_is_deterministic_split_clean_and_runner_accepts(self):
        first = self._generate("positive-a", expected="positive",
                               rig=controls.POSITIVE_RIG_RING_24_40,
                               object_seed=20270110, support="none",
                               truth_mode="measured_surface")
        second = self._generate("positive-b", expected="positive",
                                rig=controls.POSITIVE_RIG_RING_24_40,
                                object_seed=20270110, support="none",
                                truth_mode="measured_surface")
        self.assertEqual(first["input"]["tree_sha256"],
                         second["input"]["tree_sha256"])
        self.assertEqual(first["evaluation"]["reference_sha256"],
                         second["evaluation"]["reference_sha256"])
        self.assertEqual(first["evaluation"]["truth_sha256"],
                         second["evaluation"]["truth_sha256"])
        self.assertEqual(first["generator"], "tools/full_surface_control.py")
        self.assertEqual(first["truth"]["truth_mode"], "measured_surface")
        self.assertGreater(first["truth"]["removed_area_fraction"], 0.0)
        self.assertGreaterEqual(
            first["observation"]["strict_full_surface_fraction"], 0.95)
        input_root = Path(first["input"]["root"])
        self.assertEqual({entry.name for entry in input_root.iterdir()},
                         {"images", "frames.json", "align.json"})
        loaded = runner.load_control(
            Path(first["input"]["root"]).parent / "control.json")
        self.assertEqual(loaded["document"]["control_id"], "positive-test")

    def test_support_occlusion_negative_is_sealed_below_floor(self):
        negative = self._generate(
            "negative", expected="negative",
            rig=controls.POSITIVE_RIG_TABLETOP_20_4,
            object_seed=20270113, support="smooth", truth_mode="closed")
        self.assertEqual(negative["expected"], "negative")
        self.assertEqual(negative["truth"]["truth_mode"], "closed")
        self.assertLess(negative["observation"]["strict_full_surface_fraction"],
                        0.85)
        loaded = runner.load_control(
            Path(negative["input"]["root"]).parent / "control.json")
        self.assertEqual(loaded["document"]["expected"], "negative")


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))
