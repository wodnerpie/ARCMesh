#!/usr/bin/env python3
"""Focused tests for the W25 clustered near-duplicate control generator."""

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

import w25_grouped_fold_control as control  # noqa: E402

PROFILE = TOOLS / "benchmark_profiles" / \
    "cpu-rgb-init-staged-24-real-release-smooth0-v1.json"


class GroupedFoldControlTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="arcmesh-w25-grouped-"))
        self.addCleanup(shutil.rmtree, self.root, True)

    def _generate(self, name: str, seed: int) -> dict:
        with mock.patch.object(control, "WIDTH", 96), \
                mock.patch.object(control, "HEIGHT", 96), \
                mock.patch.object(control.hull, "measure_observation",
                                  return_value={"strict_full_surface_fraction": 1.0,
                                                "visible_any_fraction": 1.0}), \
                mock.patch.object(
                    control.hull, "_truth_for_mode",
                    return_value=(None, None, {"truth_mode": "test", "cut_y_mm": None,
                                               "removed_area_fraction": 0.0})):
            return control.generate(self.root / name, PROFILE,
                                    "clustered-test", seed, seed + 104729,
                                    clusters=6, members=2)

    def test_clustered_control_is_deterministic_and_split_clean(self):
        first = self._generate("first", 20279901)
        second = self._generate("second", 20279901)
        self.assertEqual(first["input"]["tree_sha256"], second["input"]["tree_sha256"])
        self.assertEqual(first["evaluation"]["reference_sha256"],
                         second["evaluation"]["reference_sha256"])
        self.assertEqual(first["evaluation"]["truth_sha256"],
                         second["evaluation"]["truth_sha256"])
        self.assertEqual(first["expected"], "positive")
        self.assertEqual(first["rig"]["clusters_count"], 6)
        self.assertEqual(first["rig"]["cluster_members"], 2)
        self.assertEqual(first["rig"]["views_count"], 12)
        self.assertEqual(len(first["rig"]["views"]), 12)
        self.assertEqual(len(first["rig"]["clusters"]), 6)
        for cluster in first["rig"]["clusters"]:
            self.assertEqual(len(cluster["member_frames"]), 2)
            self.assertAlmostEqual(cluster["span_deg"], 0.4, places=9)
        input_root = Path(first["input"]["root"])
        self.assertEqual({entry.name for entry in input_root.iterdir()},
                         {"images", "frames.json", "align.json"})
        frames = json.loads((input_root / "frames.json").read_text(encoding="utf-8"))
        self.assertEqual(len(frames), 12)
        reference = json.loads(
            Path(first["evaluation"]["reference"]).read_text(encoding="utf-8"))
        self.assertEqual(len(reference["camera_centers_mm"]), 12)
        self.assertEqual(len(reference["camera_rotation_camera_to_world"]), 12)
        self.assertNotIn("truth", (input_root / "frames.json").read_text(
            encoding="utf-8"))

    def test_cluster_count_validation_fails_closed(self):
        with self.assertRaises(ValueError):
            control.generate(self.root / "bad", PROFILE, "bad-control",
                             20279902, 20279902 + 104729, clusters=2, members=2)


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))
