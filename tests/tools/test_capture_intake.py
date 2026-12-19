#!/usr/bin/env python3
"""Inert fixture tests for the reusable measured-capture intake validator."""

from __future__ import annotations

import json
import math
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import capture_intake  # noqa: E402
import surface_score  # noqa: E402
from score_w2_mesh import write_ply  # noqa: E402


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def look_at(center: np.ndarray) -> np.ndarray:
    forward = -center / np.linalg.norm(center)
    up = np.array([0.0, 0.0, 1.0])
    if abs(float(np.dot(up, forward))) > 0.999:
        up = np.array([0.0, 1.0, 0.0])
    right = np.cross(up, forward)
    right = right / np.linalg.norm(right)
    down = np.cross(forward, right)
    return np.column_stack([right, down, forward])


def make_fixture(root: Path, views: int = 24) -> dict:
    input_dir = root / "input"
    images = input_dir / "images"
    images.mkdir(parents=True)
    frames = [f"view-{index:03d}.png" for index in range(views)]
    for index, name in enumerate(frames):
        image = np.zeros((64, 64, 3), dtype=np.uint8)
        image[:, :, index % 3] = 64 + (index * 7) % 192
        cv2.imwrite(str(images / name), image)
    write_json(input_dir / "frames.json", frames)
    vertices, triangles = surface_score._uv_sphere(20.0, 8, 12)
    evaluation = root / "evaluation"
    evaluation.mkdir()
    write_ply(str(evaluation / "truth.ply"), vertices, triangles)
    centers = []
    rotations = []
    for index in range(views):
        angle = 2.0 * math.pi * index / views
        center = np.array([120.0 * math.cos(angle), 120.0 * math.sin(angle), 50.0])
        centers.append([float(value) for value in center])
        rotations.append(look_at(center).tolist())
    reference = {
        "schema": "arcmesh-reference-cameras-v1",
        "selected_frames": frames,
        "reference_focal_px": 100.0,
        "reference_principal_point_px": [32.0, 32.0],
        "camera_centers_mm": centers,
        "camera_rotation_camera_to_world": rotations,
        "image_size": [64, 64],
    }
    write_json(evaluation / "reference-cameras.json", reference)
    masks = evaluation / "masks"
    masks.mkdir()
    for name in frames:
        cv2.imwrite(str(masks / f"{Path(name).stem}.png"),
                    np.full((64, 64), 255, dtype=np.uint8))
    spec = {
        "schema": "arcmesh-local-capture-spec-v1",
        "dataset": "synthetic",
        "scene": "dev-object-001",
        "license": "CC0-1.0",
        "license_evidence": "inert test fixture",
        "provenance": "inert synthetic fixture; not real measured evidence",
        "truth": {
            "kind": "fixture",
            "method": "synthetic analytic sphere",
            "accuracy_mm": 0.05,
            "not_sfm_mvs": True,
        },
        "pose": {"uncertainty_mm": 0.5, "source": "inert"},
        "surface": {"uncertainty_mm": 0.05, "source": "inert"},
        "frame": {"uncertainty_mm": 0.5, "source": "inert"},
        "views": {"count": views, "ordinary_rgb": True, "masks_in_inference": False},
    }
    write_json(root / "capture-spec.json", spec)
    return {
        "root": root,
        "input": input_dir,
        "evaluation": evaluation,
        "images": images,
        "frames": frames,
        "reference": evaluation / "reference-cameras.json",
        "truth": evaluation / "truth.ply",
        "masks": masks,
        "spec": root / "capture-spec.json",
    }


def run(root: Path, extra: list[str], out: Path | None = None) -> tuple[int, dict]:
    args = [
        "--root", str(root), "--allow-inert", "--masks", str(root / "evaluation" / "masks"),
        "--out", str(out or (root / "report.json")),
    ] + extra
    import contextlib
    import io
    buffer = io.StringIO()
    with contextlib.redirect_stdout(buffer):
        code = capture_intake.main(args)
    return code, json.loads(buffer.getvalue())


class CaptureIntakeTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="arcmesh-intake-"))
        self.addCleanup(shutil.rmtree, self.root, True)
        self.fixture = make_fixture(self.root)

    def test_inert_fixture_passes_and_reports_guard(self):
        code, report = run(self.root, [])
        self.assertEqual(code, 0, report)
        self.assertEqual(report["decision"], "pass")
        self.assertTrue(report["camera_qualification_guard_required"])
        self.assertEqual(report["camera_qualification_guard"],
                         "--camera-qualification-guard")
        self.assertFalse(report["metrics"]["near_rotation_risk"])

    def test_too_few_views_refused(self):
        code, report = run(self.root, ["--min-views", "30"])
        self.assertEqual(code, 2)
        self.assertIn("too_few_views", [item["code"] for item in report["blockers"]])

    def test_duplicate_images_refused(self):
        shutil.copyfile(self.fixture["images"] / "view-000.png",
                        self.fixture["images"] / "view-001.png")
        code, report = run(self.root, [])
        self.assertEqual(code, 2)
        self.assertIn("duplicate_images", [item["code"] for item in report["blockers"]])

    def test_frames_mismatch_refused(self):
        frames = list(self.fixture["frames"])
        frames[0], frames[1] = frames[1], frames[0]
        write_json(self.fixture["input"] / "frames.json", frames)
        code, report = run(self.root, [])
        self.assertEqual(code, 2)
        self.assertIn("reference_frames_mismatch",
                      [item["code"] for item in report["blockers"]])

    def test_non_so3_reference_refused(self):
        reference = json.loads(self.fixture["reference"].read_text())
        reference["camera_rotation_camera_to_world"][0] = [
            [2.0 * value for value in row]
            for row in reference["camera_rotation_camera_to_world"][0]
        ]
        write_json(self.fixture["reference"], reference)
        code, report = run(self.root, [])
        self.assertEqual(code, 2)
        self.assertIn("reference_rotation_not_so3",
                      [item["code"] for item in report["blockers"]])

    def test_high_pose_uncertainty_refused(self):
        spec = json.loads(self.fixture["spec"].read_text())
        spec["pose"]["uncertainty_mm"] = 5.0
        write_json(self.fixture["spec"], spec)
        code, report = run(self.root, [])
        self.assertEqual(code, 2)
        self.assertIn("pose_uncertainty_too_high",
                      [item["code"] for item in report["blockers"]])

    def test_evaluation_leak_refused(self):
        shutil.copyfile(self.fixture["truth"], self.fixture["input"] / "truth-copy.ply")
        code, report = run(self.root, [])
        self.assertEqual(code, 2)
        self.assertIn("evaluation_leak", [item["code"] for item in report["blockers"]])

    def test_black_masks_refused(self):
        for path in self.fixture["masks"].glob("*.png"):
            cv2.imwrite(str(path), np.zeros((64, 64), dtype=np.uint8))
        code, report = run(self.root, [])
        self.assertEqual(code, 2)
        self.assertIn("frame_mask_mismatch", [item["code"] for item in report["blockers"]])

    def test_missing_spec_license_refused(self):
        spec = json.loads(self.fixture["spec"].read_text())
        spec.pop("license")
        write_json(self.fixture["spec"], spec)
        code, report = run(self.root, [])
        self.assertEqual(code, 2)
        self.assertIn("spec_license", [item["code"] for item in report["blockers"]])

    def test_near_rotation_refused(self):
        reference = json.loads(self.fixture["reference"].read_text())
        # Collapse the camera centres to a tiny arc while keeping the rotations.
        centers = reference["camera_centers_mm"]
        for index, center in enumerate(centers):
            angle = math.radians(0.5) * index
            centers[index] = [120.0 * math.cos(angle), 120.0 * math.sin(angle), 0.0]
        write_json(self.fixture["reference"], reference)
        code, report = run(self.root, [
            "--min-azimuth-bins", "1", "--max-azimuth-gap", "360",
        ])
        self.assertEqual(code, 2)
        self.assertIn("near_rotation", [item["code"] for item in report["blockers"]])


if __name__ == "__main__":
    unittest.main(verbosity=2)
