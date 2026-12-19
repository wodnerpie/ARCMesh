#!/usr/bin/env python3
"""Focused tests for the capture-independent 64-view subset contract."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import release_subset as subset  # noqa: E402


class SubsetTests(unittest.TestCase):
    def test_selection_uses_only_ordered_frames(self):
        frames = [f"{index:03d}.png" for index in range(84)]
        selected, indices = subset.select_frames(frames)
        self.assertEqual(len(selected), 64)
        self.assertEqual(selected[0], "000.png")
        self.assertEqual(selected[-1], "083.png")
        self.assertEqual(indices, [index for index in range(84) if index % 4 != 3] + [83])
        self.assertEqual(len(set(selected)), 64)

    def test_selection_refuses_a_non_84_frame_package(self):
        with self.assertRaises(subset.ReleaseError) as caught:
            subset.select_frames([f"{index:03d}.png" for index in range(83)])
        self.assertEqual(caught.exception.code, "source_frame_count")

    def test_assessment_criteria_refuse_missing_evidence(self):
        coverage = {
            "azimuth_bins_10deg": 35,
            "azimuth_max_gap_deg": 16.0,
            "triangulation_at_object_deg": {"median": 70.0},
            "near_rotation_risk": False,
        }
        visibility = {
            "mask_containment": 1.0,
            "selected_lower": {"area_fraction_lower_ge3": 0.90},
            "selected_upper": {"area_fraction_upper_ge3": 0.98},
            "interval_width_ge3": 0.08,
        }
        uncertainty = {
            "image_to_gt_mm_estimate": 0.63,
            "publisher_scanner_accuracy_mm": 0.05,
            "five_mm_gate_margin_factor": 7.9,
        }
        decision, failed, _ = subset._criteria_result(coverage, visibility, uncertainty, 64)
        self.assertEqual(decision, "pass")
        self.assertEqual(failed, [])

        bad_coverage = dict(coverage)
        bad_coverage["azimuth_bins_10deg"] = 20
        decision, failed, _ = subset._criteria_result(
            bad_coverage, visibility, uncertainty, 64)
        self.assertEqual(decision, "refuse")
        self.assertIn("azimuth_bins_10deg", failed)

        bad_visibility = {
            **visibility,
            "selected_lower": {"area_fraction_lower_ge3": 0.50},
        }
        decision, failed, _ = subset._criteria_result(
            coverage, bad_visibility, uncertainty, 64)
        self.assertEqual(decision, "refuse")
        self.assertIn("visibility_lower_ge3", failed)

    def test_subset_reference_filters_in_order(self):
        frames = [f"view-{index:03d}.png" for index in range(4)]
        reference = {
            "selected_frames": frames,
            "reference_focal_px": 100.0,
            "camera_centers_mm": [[float(index), 0.0, 0.0] for index in range(4)],
            "camera_rotation_camera_to_world": [
                [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
                for _ in frames
            ],
        }
        filtered = subset.subset_reference(reference, ["view-003.png", "view-001.png"])
        self.assertEqual(filtered["selected_frames"], ["view-003.png", "view-001.png"])
        self.assertEqual(filtered["camera_centers_mm"], [[3.0, 0.0, 0.0],
                                                         [1.0, 0.0, 0.0]])
        self.assertEqual(filtered["reference_focal_px"], 100.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
