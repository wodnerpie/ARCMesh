#!/usr/bin/env python3
"""Targeted independent fixtures for the camera admission evaluator.

Only inert text models are written.  No image, truth mesh or frozen W5/W6
artifact is read or changed.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import native_qualification  # noqa: E402

FRAMES = [f"view-{index:03d}.png" for index in range(1, 5)]
# Non-degenerate square/offset control rig in millimetres.
CENTERS = [
    [1000.0, 500.0, 0.0],
    [0.0, 500.0, 1000.0],
    [-1000.0, 500.0, 0.0],
    [0.0, 500.0, -1000.0],
]
IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def reference(focal: float = 674.2089409077872, principal: list[float] | None = None) -> dict:
    return {
        "schema": "arcmesh-control-reference-frame-v1",
        "selected_frames": list(FRAMES),
        "reference_focal_px": focal,
        "reference_principal_point_px": principal or [256.0, 256.0],
        "camera_centers_mm": [list(row) for row in CENTERS],
        "camera_rotation_camera_to_world": [list(row) for row in [IDENTITY] * 4],
    }


def image_record(image_id: int, name: str, camera_id: int, center: list[float],
                 observations: str = "0 0 -1") -> str:
    q = "1 0 0 0"
    t = " ".join(str(-value) for value in center)
    return f"{image_id} {q} {t} {camera_id} {name}\n{observations}\n"


def write_model(root: Path, cameras: list[str], records: list[str]) -> Path:
    model = root / "model"
    write_text(model / "cameras.txt", "# cameras\n" + "\n".join(cameras) + "\n")
    write_text(model / "images.txt", "# images\n" + "".join(records))
    write_text(model / "points3D.txt", "# points\n")
    return model


def run_report(model: Path, reference_path: Path, out: Path, receipt: Path,
               arm: str = "native") -> subprocess.CompletedProcess:
    return subprocess.run(
        [
            sys.executable,
            str(TOOLS / "camera_report.py"),
            "--model", str(model),
            "--reference", str(reference_path),
            "--out", str(out),
            "--arm", arm,
            "--receipt", str(receipt),
        ],
        capture_output=True,
        text=True,
        timeout=120,
    )


def standard_model(root: Path, camera_line: str, observations: list[str] | None = None) -> Path:
    rows = observations or ["0 0 -1"] * len(FRAMES)
    return write_model(
        root,
        [camera_line],
        [
            image_record(index + 1, name, 1, CENTERS[index], rows[index])
            for index, name in enumerate(FRAMES)
        ],
    )


class CameraReportFixtureTests(unittest.TestCase):
    def make(self, prefix: str) -> Path:
        root = Path(tempfile.mkdtemp(prefix=prefix))
        self.addCleanup(shutil.rmtree, root, True)
        return root

    def prepare(self, root: Path) -> tuple[Path, Path, Path]:
        ref = root / "reference.json"
        ref.write_text(json.dumps(reference()), encoding="utf-8")
        receipt = root / "receipt.txt"
        receipt.write_text("align receipt\n", encoding="utf-8")
        return ref, receipt, root / "report.json"

    def test_radial_blank_observation_row(self):
        root = self.make("arcmesh-radial-")
        ref, receipt, out = self.prepare(root)
        # RADIAL is (f, cx, cy, k1, k2); the blank POINTS2D row of view-002 must
        # not shift the next image header into an observation row.
        model = standard_model(
            root,
            "1 RADIAL 512 512 674.2089409077872 256 256 0.0005 0.0",
            ["0 0 -1", "", "0 0 -1", "0 0 -1"],
        )
        completed = run_report(model, ref, out, receipt)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["registered_images"], 4)
        self.assertEqual(report["align_image_count"], 4)
        self.assertEqual(report["camera_model"], "RADIAL")
        self.assertAlmostEqual(report["focal_error_pct"], 0.0)
        self.assertAlmostEqual(report["principal_point_error_px"], 0.0)
        self.assertAlmostEqual(report["center_rms_mm"], 0.0, places=6)
        self.assertAlmostEqual(report["rotation_p90_deg"], 0.0, places=6)

    def test_pinned_cpu_pinhole_and_opencv_layouts(self):
        for model_name, camera_line in (
            ("SIMPLE_PINHOLE", "1 SIMPLE_PINHOLE 512 512 674.2089409077872 256 256"),
            ("PINHOLE", "1 PINHOLE 512 512 674.2089409077872 674.2089409077872 256 256"),
            ("SIMPLE_RADIAL", "1 SIMPLE_RADIAL 512 512 674.2089409077872 256 256 0.001"),
            ("OPENCV", "1 OPENCV 512 512 674.2089409077872 674.2089409077872 256 256 0.01 -0.001 0.0002 -0.0001"),
        ):
            with self.subTest(model=model_name):
                root = self.make("arcmesh-layout-")
                ref, receipt, out = self.prepare(root)
                model = standard_model(root, camera_line)
                completed = run_report(model, ref, out, receipt)
                self.assertEqual(completed.returncode, 0, completed.stderr)
                report = json.loads(out.read_text(encoding="utf-8"))
                self.assertEqual(report["camera_model"], model_name)
                self.assertAlmostEqual(report["focal_error_pct"], 0.0)
                self.assertAlmostEqual(report["principal_point_error_px"], 0.0)
                self.assertAlmostEqual(report["center_rms_mm"], 0.0, places=6)

    def test_mixed_cameras_bind_per_registered_image(self):
        root = self.make("arcmesh-mixed-")
        ref, receipt, out = self.prepare(root)
        model = write_model(
            root,
            [
                "1 PINHOLE 512 512 674.2089409077872 674.2089409077872 256 256",
                "2 RADIAL 512 512 800.0 240.0 260.0 0.001 0.0",
            ],
            [
                image_record(1, FRAMES[0], 1, CENTERS[0]),
                image_record(2, FRAMES[1], 1, CENTERS[1]),
                image_record(3, FRAMES[2], 2, CENTERS[2]),
                image_record(4, FRAMES[3], 2, CENTERS[3]),
            ],
        )
        completed = run_report(model, ref, out, receipt)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["registered_images"], 4)
        self.assertEqual(report["camera_model"], "MIXED")
        self.assertAlmostEqual(report["focal_error_pct"], 100.0 * (800.0 - 674.2089409077872) / 674.2089409077872)
        self.assertAlmostEqual(report["principal_point_error_px"], math.hypot(240.0 - 256.0, 260.0 - 256.0))

    def test_malformed_and_degenerate_data_refused(self):
        cases: list[tuple[str, list[str], list[str], dict | None]] = []

        def add(name, cameras, records, reference_value=None):
            cases.append((name, cameras, records, reference_value))

        good_camera = "1 PINHOLE 512 512 674.2089409077872 674.2089409077872 256 256"
        good_records = [
            image_record(index + 1, name, 1, CENTERS[index])
            for index, name in enumerate(FRAMES)
        ]
        add("radial-wrong-count", ["1 RADIAL 512 512 674 256 256 0.001"],
            good_records)
        add("unknown-model", ["1 FISHEYE 512 512 674 674 256 256"], good_records)
        add("unknown-camera-id", [good_camera],
            [good_records[0].replace(" 1 view-001.png", " 9 view-001.png")] + good_records[1:])
        add("duplicate-image-id", [good_camera],
            [good_records[0]] + [good_records[1].replace("2 ", "1 ", 1)] + good_records[2:])
        add("duplicate-name", [good_camera],
            good_records[:1] + [good_records[1].replace("view-002.png", "view-001.png")] + good_records[2:])
        add("truncated-record", [good_camera],
            good_records + [good_records[-1].splitlines()[0] + "\n"])
        add("zero-quaternion", [good_camera],
            [good_records[0].replace("1 0 0 0 -", "0 0 0 0 -", 1)] + good_records[1:])
        add("blank-header", [good_camera], [good_records[0], "\n0 0 -1\n"] + good_records[2:])
        add("bad-points-row", [good_camera],
            [good_records[0].replace("0 0 -1", "0 0")] + good_records[1:])
        add("extra-image", [good_camera],
            good_records + [image_record(9, "view-999.png", 1, [0.0, 0.0, 0.0])])
        bad_ref = reference()
        bad_ref["camera_centers_mm"] = bad_ref["camera_centers_mm"][:3]
        add("reference-length", [good_camera], good_records, bad_ref)
        bad_ref = reference()
        bad_ref["reference_focal_px"] = 0.0
        add("reference-focal", [good_camera], good_records, bad_ref)
        bad_ref = reference()
        bad_ref["camera_rotation_camera_to_world"][0] = [[1.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        add("reference-rotation", [good_camera], good_records, bad_ref)
        bad_ref = reference()
        bad_ref["selected_frames"] = [FRAMES[0], FRAMES[0], FRAMES[1], FRAMES[2]]
        add("reference-duplicate-frame", [good_camera], good_records, bad_ref)

        for name, cameras, records, reference_value in cases:
            with self.subTest(case=name):
                root = self.make("arcmesh-refusal-")
                model = write_model(root, cameras, records)
                ref = root / "reference.json"
                ref.write_text(json.dumps(reference_value or reference()), encoding="utf-8")
                receipt = root / "receipt.txt"
                receipt.write_text("align receipt\n", encoding="utf-8")
                out = root / "report.json"
                completed = run_report(model, ref, out, receipt)
                self.assertEqual(completed.returncode, 2, (name, completed.stdout, completed.stderr))
                self.assertIn("camera_report refused", completed.stderr)
                self.assertFalse(out.exists(), name)

    def test_alignment_to_dense_admission(self):
        root = self.make("arcmesh-admission-")
        ref, receipt, out = self.prepare(root)
        model = standard_model(
            root,
            "1 RADIAL 512 512 674.2089409077872 256 256 0.0005 0.0",
        )
        completed = run_report(model, ref, out, receipt)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        gates = {
            "registered_images_min": 4,
            "focal_error_pct_max": 10.0,
            "principal_point_error_px_max": 80.0,
            "center_rms_mm_max": 5.0,
            "rotation_p90_deg_max": 2.0,
        }
        frames = list(FRAMES)
        reference_value = reference()
        gate = native_qualification.camera_gate(
            report, gates, frames, reference_value,
            hashlib.sha256((root / "reference.json").read_bytes()).hexdigest(),
            hashlib.sha256(receipt.read_bytes()).hexdigest(),
        )
        self.assertEqual(gate["decision"], "pass", gate)

        # A wrong focal is refused by the same gate, so dense admission is not
        # reached for this alignment output.
        bad = dict(report)
        bad["focal_error_pct"] = 54.4334
        bad_gate = native_qualification.camera_gate(
            bad, gates, frames, reference_value,
            hashlib.sha256((root / "reference.json").read_bytes()).hexdigest(),
            hashlib.sha256(receipt.read_bytes()).hexdigest(),
        )
        self.assertEqual(bad_gate["decision"], "fail")
        self.assertIn("focal_error_pct", bad_gate["failed_gates"])

    def test_radial_aware_metrics_differ_from_pinhole_unpack(self):
        # Regression for the frozen W6 report mismatch: a RADIAL record read as
        # (fx, fy, cx, cy) would use fy=cx=256 and cy=k1=0.000658.  The fixed
        # evaluator must report the true RADIAL focal and principal metrics.
        root = self.make("arcmesh-radial-aware-")
        ref, receipt, out = self.prepare(root)
        model = standard_model(
            root,
            "1 RADIAL 512 512 307.2141008461665 256 256 0.00065782084245307381 0",
        )
        completed = run_report(model, ref, out, receipt)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertAlmostEqual(
            report["focal_error_pct"],
            100.0 * abs(307.2141008461665 - 674.2089409077872) / 674.2089409077872,
        )
        self.assertAlmostEqual(report["principal_point_error_px"], 0.0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
