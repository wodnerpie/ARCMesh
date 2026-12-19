#!/usr/bin/env python3
"""Focused tests for the W27 closed continuous-path control generator."""

from __future__ import annotations

import hashlib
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

import w27_closed_path_control as control  # noqa: E402
from artifact_identity import canonical_json  # noqa: E402

PROFILE = TOOLS / "benchmark_profiles" / \
    "cpu-rgb-init-staged-24-real-release-smooth0-v1.json"
OBJECT_SEED = 20279931
TEXTURE_SEED = 20579931


class ClosedPathControlTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="arcmesh-w27-closed-"))
        self.addCleanup(shutil.rmtree, self.root, True)

    def _generate(self, name: str) -> dict:
        with mock.patch.object(control, "WIDTH", 96), \
                mock.patch.object(control, "HEIGHT", 96), \
                mock.patch.object(control, "OBSERVATION_SAMPLES", 1200):
            return control.generate_control(
                self.root / name,
                {"control_id": "closed-test", "group": "w27-test",
                 "object_seed": OBJECT_SEED, "texture_seed": TEXTURE_SEED},
                profile=PROFILE)

    def test_closed_path_control_is_deterministic_and_split_clean(self):
        first = self._generate("first")
        second = self._generate("second")
        self.assertEqual(first["input"]["tree_sha256"], second["input"]["tree_sha256"])
        self.assertEqual(first["evaluation"]["reference_sha256"],
                         second["evaluation"]["reference_sha256"])
        self.assertEqual(first["evaluation"]["truth_sha256"],
                         second["evaluation"]["truth_sha256"])
        self.assertEqual(first["expected"], "positive")
        self.assertEqual(first["rig"]["views_count"], 32)
        self.assertEqual(len(first["rig"]["views"]), 32)
        self.assertEqual(first["rig"]["turns"], 2.0)
        closure = first["design"]["path_closure"]
        self.assertTrue(closure["closed"])
        self.assertEqual(closure["path_neighbours_per_view"], 2)
        self.assertEqual(closure["terminal_frame"], 31)
        self.assertEqual(closure["first_frame"], 0)
        self.assertGreaterEqual(
            closure["terminal_to_first_shared_fraction"], 0.15)
        self.assertLessEqual(
            closure["terminal_to_first_angle_deg"], 30.0)
        design = first["design"]
        self.assertGreaterEqual(
            design["surface_visibility"]["strict_full_surface_fraction"], 0.95)
        bridge = design["bridge_observability"]
        self.assertEqual(bridge["consecutive_path_pairs"], 32)
        self.assertEqual(bridge["consecutive_shared_fraction"]["count_ge_0_15"],
                         bridge["consecutive_path_pairs"])
        self.assertLessEqual(bridge["consecutive_angle_deg"]["max"], 30.0)
        self.assertTrue(bridge["visible_graph_connected_at_0_15"])
        self.assertTrue(bridge["visible_graph_connected_at_0_25"])
        for band in bridge["elevation_band_edges"]:
            self.assertGreaterEqual(band["edges_ge_0_15"], 4)
        input_root = Path(first["input"]["root"])
        self.assertEqual({entry.name for entry in input_root.iterdir()},
                         {"images", "frames.json", "align.json"})
        frames = json.loads((input_root / "frames.json").read_text(encoding="utf-8"))
        self.assertEqual(len(frames), 32)
        align = json.loads((input_root / "align.json").read_text(encoding="utf-8"))
        self.assertEqual(set(align), {"schema", "control_id", "units", "note"})
        self.assertFalse((input_root / "evaluation").exists())
        reference = json.loads(
            Path(first["evaluation"]["reference"]).read_text(encoding="utf-8"))
        self.assertEqual(len(reference["camera_centers_mm"]), 32)
        self.assertEqual(len(reference["camera_rotation_camera_to_world"]), 32)

    def test_control_seal_verifies(self):
        document = self._generate("sealed")
        body = {key: value for key, value in document.items()
                if key != "control_sha256"}
        expected = hashlib.sha256(
            canonical_json(body).encode("utf-8")).hexdigest()
        self.assertEqual(document["control_sha256"], expected)

    def test_design_floor_fails_closed(self):
        with mock.patch.object(control, "BAND_MIN_EDGES_GE_0_15", 999):
            with self.assertRaises(RuntimeError):
                self._generate("refused")
        self.assertFalse((self.root / "refused").exists())


if __name__ == "__main__":
    raise SystemExit(unittest.main(verbosity=2))
