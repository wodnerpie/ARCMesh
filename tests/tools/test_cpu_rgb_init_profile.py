#!/usr/bin/env python3
"""Tests for the CPU RGB-only camera-model staging profile.

The historical W16 profile is asserted byte-identical and is never rewritten.
The successor profile must pass the fixed project contract, keep the camera
model auto-derived (no fixed focal/principal), and preserve the GPU/native
command construction and camera/surface gates.
"""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import benchmark_profile as profiles  # noqa: E402
import next_capture_release as successor  # noqa: E402

HISTORICAL = TOOLS / "benchmark_profiles" / \
    "skoltech3d-green-carved-pot-24-real-release-v1.json"
HISTORICAL_SHA256 = "8fb385b0a513d4d87efe37c3613cabbae5f750a986e90b5ff7dc69452fdd2c68"
STAGED = TOOLS / "benchmark_profiles" / \
    "cpu-rgb-init-staged-24-real-release-v1.json"
FIXED_GATES = {
    "center_rms_mm_max": 5.0,
    "focal_error_pct_max": 10.0,
    "principal_point_error_px_max": 80.0,
    "registered_images_min": 24,
    "rotation_p90_deg_max": 2.0,
}


def _option(command: list[str], name: str) -> list[str]:
    return [command[index + 1] for index, item in enumerate(command[:-1])
            if item == name]


class StagedProfileTests(unittest.TestCase):
    def test_historical_profile_is_unchanged_and_still_opencv(self):
        import hashlib
        actual = hashlib.sha256(HISTORICAL.read_bytes()).hexdigest()
        self.assertEqual(actual, HISTORICAL_SHA256)
        profile, _ = profiles.load_profile(HISTORICAL)
        self.assertEqual(profile["profile_id"],
                         "skoltech3d-green-carved-pot-24-real-release-v1")
        command = profile["stages"]["cpu_align"]["commands"][0]
        self.assertEqual(_option(command, "--ImageReader.camera_model"), ["OPENCV"])
        mapper = profile["stages"]["cpu_align"]["commands"][2]
        self.assertEqual(_option(mapper, "--Mapper.ba_refine_extra_params"), [])

    def test_staged_profile_is_a_valid_plan_only_real_profile(self):
        profile, base = profiles.load_profile(STAGED)
        self.assertEqual(profile["kind"], "real")
        self.assertEqual(profile["execution"], "plan-only")
        self.assertEqual(profile["camera_admission"]["gates"], FIXED_GATES)
        status = profiles.check_tools(profile, base)
        self.assertTrue(all(item["ok"] for item in status), status)

    def test_cpu_align_stages_the_camera_model_without_fixing_intrinsics(self):
        profile, _ = profiles.load_profile(STAGED)
        commands = profile["stages"]["cpu_align"]["commands"]
        self.assertEqual(len(commands), 5)
        feature, matcher, mapper, undistort, convert = commands
        self.assertEqual(_option(feature, "--ImageReader.camera_model"),
                         ["SIMPLE_PINHOLE"])
        self.assertEqual(_option(feature, "--ImageReader.single_camera"), ["1"])
        # No fixed focal/principal/camera parameters and no EXIF prior switch.
        for forbidden in (
            "--ImageReader.camera_params",
            "--ImageReader.default_focal_length_factor",
            "--ImageReader.existing_camera_id",
            "--Mapper.init_image_id1",
            "--Mapper.init_image_id2",
            "--Mapper.min_focal_length_ratio",
            "--Mapper.max_focal_length_ratio",
        ):
            self.assertEqual(_option(feature + mapper, forbidden), [], forbidden)
        self.assertEqual(_option(mapper, "--Mapper.ba_refine_focal_length"), ["1"])
        self.assertEqual(_option(mapper, "--Mapper.ba_refine_principal_point"), ["0"])
        self.assertEqual(_option(mapper, "--Mapper.ba_refine_extra_params"), ["0"])
        self.assertEqual(matcher[1], "exhaustive_matcher")
        self.assertEqual(undistort[1], "image_undistorter")
        self.assertEqual(convert[1], "model_converter")

    def test_native_and_dense_construction_is_unchanged(self):
        historical, _ = profiles.load_profile(HISTORICAL)
        staged, _ = profiles.load_profile(STAGED)
        for stage in ("cpu_dense", "native_align", "native_dense",
                      "camera_cpu", "camera_native", "comparison"):
            self.assertEqual(historical["stages"][stage], staged["stages"][stage],
                             stage)
        self.assertEqual(historical["physical_scoring"], staged["physical_scoring"])
        self.assertEqual(historical["supervisor"], staged["supervisor"])
        self.assertEqual(historical["receipt"], staged["receipt"])

    def test_successor_profile_contract_accepts_the_staged_profile(self):
        profile, base = profiles.load_profile(STAGED)
        intake = {
            "purpose": "capture",
            "input": {"images": "images", "config": "align.json"},
            "evaluation": {"reference": "reference-cameras.json",
                           "truth": "truth.ply"},
            "camera_gates": dict(FIXED_GATES),
            "supervisor": {
                "lease": "Global\\ARCMeshW4MonitoredJobLease",
                "receipt_schema": "arcmesh-supervisor-launch-v1",
                "timeout_seconds": 1800,
            },
        }
        # No exception means the successor freeze/profile contract accepts the
        # staged CPU construction.  The executable order itself is exercised by
        # the existing dress rehearsal and next-capture rehearsal.
        successor._verify_profile_contract(profile, intake, 24, base)


if __name__ == "__main__":
    unittest.main()
