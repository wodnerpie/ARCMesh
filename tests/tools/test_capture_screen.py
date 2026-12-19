#!/usr/bin/env python3
"""Measured tests for the bounded CPU RGB-only capture matchability screen."""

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

import capture_screen as screen  # noqa: E402
import capture_screen_fixtures as fixtures  # noqa: E402


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n",
                    encoding="utf-8")


class CaptureScreenTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.tmp = Path(tempfile.mkdtemp(prefix="arcmesh-capture-screen-test-"))
        cls.fixtures: dict[str, dict] = {}
        for kind in fixtures.KINDS:
            root = cls.tmp / kind
            manifest = fixtures.generate(root, kind, views=12)
            write_json(root / "frames.json", manifest["frames"])
            cls.fixtures[kind] = {
                "root": root,
                "manifest": manifest,
                "report": screen.screen_capture(root / "images", manifest["frames"]),
            }

    @classmethod
    def tearDownClass(cls) -> None:
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def report(self, kind: str) -> dict:
        return self.fixtures[kind]["report"]

    def test_clearly_matchable_positive(self) -> None:
        report = self.report("positive")
        metrics = report["metrics"]
        self.assertEqual(report["decision"], "matchable")
        self.assertIsNone(report["reason"])
        self.assertGreaterEqual(report["confidence"], screen.MARGIN_BAND)
        self.assertEqual(metrics["image_count"], 12)
        self.assertEqual(metrics["largest_component"], 12)
        self.assertEqual(metrics["largest_component_fraction"], 1.0)
        self.assertGreaterEqual(metrics["verified_pairs"], 12)
        self.assertGreaterEqual(metrics["keypoints_median"], 180.0)
        self.assertGreaterEqual(metrics["inliers_median"], 25.0)
        self.assertGreaterEqual(metrics["inlier_fraction_median"], 0.35)
        self.assertGreaterEqual(metrics["matched_coverage_median"], 0.10)
        self.assertEqual(metrics["second_support_median"], 0.0)
        self.assertEqual(report["scope"], screen.SCOPE)
        self.assertTrue(report["not_dense_readiness"])
        self.assertEqual(report["camera_solve"], "none")
        self.assertEqual(report["geometry"], "none")
        self.assertEqual(report["evaluation_inputs"], "none")
        self.assertEqual(report["algorithm_feedback"], "none")
        self.assertEqual(len(report["measurement_sha256"]), 64)

    def test_appearance_poor_is_texture_refusal(self) -> None:
        report = self.report("appearance_poor")
        self.assertEqual(report["decision"], "refuse")
        self.assertEqual(report["reason"], "texture_poor")
        self.assertGreaterEqual(report["confidence"], screen.MARGIN_BAND)
        self.assertEqual(report["metrics"]["keypoints_median"], 0.0)
        self.assertEqual(report["metrics"]["verified_pairs"], 0)
        self.assertEqual(report["decision_basis"]["name"],
                         "texture.keypoints_median")

    def test_repetitive_is_ambiguity_refusal(self) -> None:
        report = self.report("repetitive")
        metrics = report["metrics"]
        self.assertEqual(report["decision"], "refuse")
        self.assertEqual(report["reason"], "ambiguous")
        self.assertGreaterEqual(report["confidence"], screen.MARGIN_BAND)
        self.assertEqual(metrics["largest_component"], 12)
        self.assertGreaterEqual(metrics["verified_pairs"], 12)
        self.assertGreaterEqual(metrics["second_support_median"],
                                screen.DEFAULT_GATES[
                                    "ambiguity.second_support_median"]["threshold"])
        self.assertEqual(report["decision_basis"]["name"],
                         "ambiguity.second_support_median")

    def test_complete_coverage_without_visual_overlap_is_refused(self) -> None:
        report = self.report("coverage_without_overlap")
        metrics = report["metrics"]
        manifest = self.fixtures["coverage_without_overlap"]["manifest"]
        self.assertEqual(manifest["angular_step_deg"], 30.0)
        self.assertEqual(len(manifest["camera_azimuth_deg"]), 12)
        self.assertEqual(report["decision"], "refuse")
        self.assertEqual(report["reason"], "insufficient_overlap")
        self.assertGreaterEqual(report["confidence"], screen.MARGIN_BAND)
        self.assertGreaterEqual(metrics["keypoints_median"], 180.0)
        self.assertEqual(metrics["verified_pairs"], 0)
        self.assertEqual(metrics["largest_component"], 1)
        self.assertEqual(metrics["degree_min"], 0)
        self.assertEqual(report["decision_basis"]["name"], "support.degree_min")

    def test_borderline_is_a_meaningful_abstention(self) -> None:
        report = self.report("borderline")
        self.assertEqual(report["decision"], "abstain")
        self.assertEqual(report["reason"], "inconclusive")
        self.assertEqual(report["decision_basis"]["state"], "near")
        self.assertIn(report["decision_basis"]["name"],
                      {"texture.keypoints_median", "support.degree_min",
                       "overlap.inliers_median"})
        self.assertLess(abs(report["decision_basis"]["margin"]),
                        screen.MARGIN_BAND)
        keypoints = report["metrics"]["keypoints_median"]
        self.assertGreaterEqual(keypoints, 150.0)
        self.assertLess(keypoints, 180.0)
        self.assertGreaterEqual(report["confidence"], 0.0)
        self.assertLessEqual(report["confidence"], 1.0)

    def test_report_is_deterministic(self) -> None:
        positive = self.fixtures["positive"]
        first = positive["report"]
        second = screen.screen_capture(positive["root"] / "images",
                                       positive["manifest"]["frames"])
        self.assertEqual(first["measurement_sha256"],
                         second["measurement_sha256"])
        self.assertEqual(first["metrics"], second["metrics"])
        self.assertEqual(first["edges"], second["edges"])

    def test_budget_and_bounds_are_fail_closed(self) -> None:
        positive = self.fixtures["positive"]
        with self.assertRaises(screen.ScreenBudgetExceeded) as caught:
            screen.screen_capture(positive["root"] / "images",
                                  positive["manifest"]["frames"],
                                  budget_seconds=0.001)
        self.assertEqual(caught.exception.code, "budget_exceeded")
        with self.assertRaises(screen.ScreenError) as too_many:
            screen.screen_capture(self.tmp / "does-not-exist",
                                  [f"frame-{index}.png"
                                   for index in range(screen.MAX_IMAGES + 1)])
        self.assertEqual(too_many.exception.code, "too_many_images")
        mismatch_root = self.tmp / "mismatch"
        shutil.copytree(positive["root"] / "images", mismatch_root)
        (mismatch_root / "extra.png").write_bytes(b"not an image")
        with self.assertRaises(screen.ScreenError) as mismatch:
            screen.screen_capture(mismatch_root, positive["manifest"]["frames"])
        self.assertEqual(mismatch.exception.code, "image_set_mismatch")

    def test_cli_exit_codes_and_report(self) -> None:
        for kind, expected in (("positive", 0), ("appearance_poor", 1),
                               ("borderline", 2)):
            fixture = self.fixtures[kind]
            out = self.tmp / f"{kind}-cli.json"
            completed = subprocess.run(
                [sys.executable, str(TOOLS / "capture_screen.py"),
                 "--images", str(fixture["root"] / "images"),
                 "--frames", str(fixture["root"] / "frames.json"),
                 "--out", str(out), "--json"],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(completed.returncode, expected,
                             msg=f"{kind}: {completed.stderr}")
            document = json.loads(out.read_text(encoding="utf-8"))
            self.assertEqual(document["schema"], screen.SCHEMA)
            self.assertEqual(document["decision"], fixture["report"]["decision"])

    def test_report_declares_scope_and_limits(self) -> None:
        report = self.report("positive")
        text = " ".join(report["limits"])
        self.assertIn("No COLMAP", text)
        self.assertIn("dense readiness", text)
        self.assertIn("Angular camera coverage is not inferred", text)
        self.assertIn("adds no gate relaxation", text)
        self.assertEqual(report["bounds"]["max_images"], screen.MAX_IMAGES)
        self.assertEqual(report["bounds"]["max_pairs"], screen.MAX_PAIRS)
        self.assertEqual(report["bounds"]["budget_seconds"],
                         screen.DEFAULT_BUDGET_SECONDS)


if __name__ == "__main__":
    unittest.main()
