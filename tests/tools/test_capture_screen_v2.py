#!/usr/bin/env python3
"""Measured tests for the source-scale/multiscale screen policy v2."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import capture_screen as screen  # noqa: E402
import capture_screen_source_fixtures as fixtures  # noqa: E402


class SourceScaleScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="arcmesh-capture-screen-v2-test-"))
        cls.cases: dict[str, dict] = {}

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def case(self, kind: str, resolution: int, views: int = 12) -> dict:
        key = f"{kind}-{resolution}-{views}"
        if key not in self.cases:
            root = self.tmp / key
            manifest = fixtures.generate(root, kind, views=views,
                                         resolution=resolution)
            report = screen.screen_capture_v2(root / "images", manifest["frames"])
            self.cases[key] = {"root": root, "manifest": manifest,
                               "report": report}
        return self.cases[key]

    def test_v1_default_remains_the_frozen_report_schema(self) -> None:
        case = self.case("clean", 480)
        report = screen.screen_capture(case["root"] / "images",
                                       case["manifest"]["frames"])
        self.assertEqual(report["schema"], screen.SCHEMA)
        self.assertEqual(report["decision"], "matchable")
        self.assertNotIn("policy_version", report)

    def test_v2_report_binds_the_full_source_frame(self) -> None:
        case = self.case("clean", 480)
        report = case["report"]
        self.assertEqual(report["schema"], screen.SCHEMA_V2)
        self.assertEqual(report["policy_version"], screen.POLICY_V2)
        self.assertEqual(report["decision"], "matchable")
        self.assertIsNone(report["reason"])
        self.assertEqual(len(report["measurement_sha256"]), 64)
        self.assertEqual(report["scope"], screen.SCOPE)
        self.assertTrue(report["not_dense_readiness"])
        self.assertEqual(report["camera_solve"], "none")
        self.assertEqual(report["geometry"], "none")
        self.assertEqual(report["evaluation_inputs"], "none")
        self.assertEqual(report["algorithm_feedback"], "none")
        for image in report["images"]:
            self.assertEqual(image["original_size"], image["screened_size"])
        self.assertEqual(report["bounds"]["max_long_side"],
                         screen.V2_MAX_LONG_SIDE)
        self.assertEqual(report["bounds"]["canonical_long_side"],
                         screen.V2_CANONICAL_LONG_SIDE)
        self.assertIn("full source frame", " ".join(report["limits"]))
        self.assertEqual(len(report["gates"]), len(screen.V2_GATES))

    def test_clean_positive_passes_at_two_source_scales(self) -> None:
        for resolution in (480, 960):
            report = self.case("clean", resolution)["report"]
            self.assertEqual(report["decision"], "matchable",
                             msg=f"{resolution}: {report['decision_basis']}")
            self.assertEqual(report["metrics"]["fundamental_fraction"], 1.0)
            self.assertEqual(
                report["metrics"]["strong_largest_component_fraction"], 1.0)

    def test_projected_small_object_tracks_source_scale(self) -> None:
        low = self.case("small", 480)["report"]
        middle = self.case("small", 960)["report"]
        high = self.case("small", 1920)["report"]
        self.assertEqual(low["decision"], "refuse")
        self.assertEqual(low["reason"], "texture_poor")
        self.assertLess(low["metrics"]["keypoints_median"], 180.0)
        self.assertNotEqual(middle["decision"], "matchable")
        self.assertEqual(high["decision"], "matchable")
        self.assertGreaterEqual(high["metrics"]["keypoints_median"], 180.0)
        self.assertEqual(high["metrics"]["fundamental_fraction"], 1.0)

    def test_tiny_occupancy_is_refused_until_source_scale_resolves_it(self) -> None:
        low = self.case("tiny", 480)["report"]
        middle = self.case("tiny", 960)["report"]
        self.assertEqual(low["decision"], "refuse")
        self.assertEqual(low["reason"], "texture_poor")
        self.assertEqual(middle["decision"], "refuse")
        self.assertEqual(middle["reason"], "texture_poor")
        high = self.case("tiny", 1920, views=24)["report"]
        self.assertEqual(high["decision"], "matchable",
                         msg=str(high["decision_basis"]))

    def test_repetitive_pattern_is_ambiguous_at_every_scale(self) -> None:
        for resolution in (480, 960, 1920):
            report = self.case("repetitive", resolution)["report"]
            self.assertEqual(report["decision"], "refuse",
                             msg=f"{resolution}: {report['decision_basis']}")
            self.assertEqual(report["reason"], "ambiguous")
            self.assertGreaterEqual(
                report["metrics"]["second_support_median"],
                screen.DEFAULT_GATES["ambiguity.second_support_median"]["threshold"])

    def test_background_takeover_is_refused_by_fundamental_support(self) -> None:
        report = self.case("background_takeover", 480)["report"]
        self.assertEqual(report["decision"], "refuse")
        self.assertEqual(report["reason"], "insufficient_overlap")
        self.assertLess(report["metrics"]["fundamental_fraction"],
                        screen.V2_ADDED_GATES[
                            "support.fundamental_fraction"]["threshold"])
        self.assertEqual(report["decision_basis"]["name"],
                         "support.fundamental_fraction")

    def test_disjoint_overlap_is_refused_by_strong_connectivity(self) -> None:
        report = self.case("disjoint_overlap", 960)["report"]
        self.assertEqual(report["decision"], "refuse")
        self.assertEqual(report["reason"], "insufficient_overlap")
        self.assertEqual(report["metrics"]["largest_component_fraction"], 1.0)
        self.assertEqual(report["metrics"]["strong_largest_component_fraction"], 0.5)
        self.assertEqual(report["decision_basis"]["name"],
                         "support.strong_largest_component_fraction")

    def test_source_bound_and_budget_are_fail_closed(self) -> None:
        case = self.case("clean", 480)
        with self.assertRaises(screen.ScreenBudgetExceeded) as budget:
            screen.screen_capture_v2(case["root"] / "images",
                                     case["manifest"]["frames"],
                                     budget_seconds=0.001)
        self.assertEqual(budget.exception.code, "budget_exceeded")
        big = self.tmp / "oversized"
        big.mkdir()
        image = np.zeros((2400, 3300), dtype=np.uint8)
        image[:] = 127
        cv2.imwrite(str(big / "a.png"), image)
        cv2.imwrite(str(big / "b.png"), image)
        with self.assertRaises(screen.ScreenError) as bound:
            screen.screen_capture_v2(big, ["a.png", "b.png"])
        self.assertEqual(bound.exception.code, "source_exceeds_bound")
        mismatch = self.tmp / "mismatch-size"
        mismatch.mkdir()
        image = np.zeros((360, 480), dtype=np.uint8)
        cv2.imwrite(str(mismatch / "a.png"), image)
        cv2.imwrite(str(mismatch / "b.png"), cv2.resize(image, (481, 360)))
        with self.assertRaises(screen.ScreenError) as mixed:
            screen.screen_capture_v2(mismatch, ["a.png", "b.png"])
        self.assertEqual(mixed.exception.code, "source_size_mismatch")

    def test_v2_is_deterministic(self) -> None:
        case = self.case("clean", 480)
        again = screen.screen_capture_v2(case["root"] / "images",
                                         case["manifest"]["frames"])
        self.assertEqual(case["report"]["measurement_sha256"],
                         again["measurement_sha256"])
        self.assertEqual(case["report"]["metrics"], again["metrics"])
        self.assertEqual(case["report"]["edges"], again["edges"])

    def test_v2_cli_writes_a_v2_report(self) -> None:
        case = self.case("clean", 480)
        out = self.tmp / "cli-v2.json"
        completed = subprocess.run(
            [sys.executable, str(TOOLS / "capture_screen.py"),
             "--images", str(case["root"] / "images"),
             "--frames", str(case["root"] / "frames.json"),
             "--out", str(out), "--policy", "v2", "--json"],
            capture_output=True, text=True, timeout=240)
        self.assertEqual(completed.returncode, 0, msg=completed.stderr)
        document = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(document["schema"], screen.SCHEMA_V2)
        self.assertEqual(document["policy_version"], screen.POLICY_V2)
        self.assertEqual(document["decision"], "matchable")

    def test_v2_policy_values_are_frozen(self) -> None:
        self.assertEqual(screen.V2_MAX_LONG_SIDE, 3200)
        self.assertEqual(screen.V2_MAX_PIXELS, 6_000_000)
        self.assertEqual(screen.V2_HARD_MAX_FEATURES, 4000)
        self.assertEqual(screen.V2_WORK_BUDGET, 8_000_000_000)
        self.assertEqual(screen.V2_CANONICAL_LONG_SIDE, 640)
        self.assertEqual(screen.V2_STRONG_PAIR_MIN_INLIERS, 25)
        self.assertEqual(
            screen.V2_ADDED_GATES["support.strong_largest_component_fraction"][
                "threshold"], 0.79)
        self.assertEqual(
            screen.V2_ADDED_GATES["support.fundamental_fraction"]["threshold"],
            0.70)
        self.assertEqual(screen.V2_GATES["texture.keypoints_median"]["threshold"],
                         180.0)
        self.assertEqual(
            screen.V2_GATES["ambiguity.second_support_median"]["threshold"],
                         0.25)


if __name__ == "__main__":
    unittest.main()
