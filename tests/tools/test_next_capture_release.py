#!/usr/bin/env python3
"""Tests for the reusable next-capture path and its non-injected rehearsal."""

from __future__ import annotations

import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
import sys  # noqa: E402

sys.path.insert(0, str(TOOLS))

import next_capture_release as successor  # noqa: E402
import benchmark_profile as profiles  # noqa: E402
import real_benchmark_release as release  # noqa: E402
import rehearse_next_capture as rehearsal  # noqa: E402

PROFILE_PATH = ROOT / "tools" / "benchmark_profiles" / \
    "martine-scissors-64-real-release-v2.json"


@unittest.skipUnless(os.name == "nt", "the rehearsal uses the verified Windows Job adapter")
class NextCaptureRehearsalTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="arcmesh-next-capture-test-",
                                         dir=os.environ.get("ARCMESH_REHEARSAL_TEST_ROOT")))
        self.addCleanup(lambda: shutil.rmtree(self.tmp, ignore_errors=True))

    def test_full_24_view_rehearsal_uses_production_dispatch_and_negatives(self) -> None:
        report = rehearsal.rehearse(self.tmp / "evidence", views=24)
        self.assertEqual(report["decision"], "pass")
        full = report["full_run"]
        self.assertEqual(full["stage_order"], [
            "cpu_align", "camera_cpu", "native_align", "camera_native",
            "cpu_dense", "native_dense", "comparison", "preserve", "blender"])
        self.assertEqual(full["camera_metrics"]["cpu"]["registered_images"], 24)
        self.assertEqual(full["camera_metrics"]["native"]["registered_images"], 24)
        self.assertEqual(full["surface_gate"]["decision"], "pass")
        self.assertEqual(full["surface_gate"]["native"]["recall_at_tau"], 1.0)
        self.assertEqual(full["claim_count"], 1)
        self.assertTrue(full["verify"]["verified"])
        self.assertTrue(all(item["owned_zero"] for item in full["phase_receipts"].values()))
        self.assertTrue(all(item["launch_ok"] for item in full["phase_receipts"].values()))
        codes = {item["case"]: item for item in report["negative_cases"]}
        self.assertEqual(codes["denied_identity"]["code"], "admission_stale")
        self.assertEqual(codes["scope_mismatch"]["code"], "admission_scope_mismatch")
        self.assertIn(codes["tampered_intake"]["code"], {"intake_tampered"})
        self.assertEqual(codes["stale_profile"]["code"], "profile_hash_mismatch")
        self.assertEqual(codes["stale_tool"]["code"], "profile_tool_mismatch")
        self.assertEqual(codes["stale_runner_pin"]["code"], "runner_identity_mismatch")
        self.assertEqual(codes["stale_frame"]["code"], "frame_hash_mismatch")
        self.assertEqual(codes["relaxed_camera_gates"]["code"],
                         "camera_gate_policy_changed")
        self.assertEqual(codes["cpu_calibration_option"]["code"],
                         "rgb_calibration_option")
        self.assertEqual(codes["changed_launcher"]["code"],
                         "launcher_identity_mismatch")
        self.assertEqual(codes["changed_cpu_executor"]["code"],
                         "cpu_executor_identity_mismatch")
        self.assertEqual(codes["missing_native_guard"]["code"],
                         "profile_native_guard_missing")
        self.assertIn(codes["stale_plan_read_only"]["code"],
                      {"plan_invalid", "plan_invalid_tampered"})
        self.assertIn(codes["stale_input_preflight"]["code"],
                      {"preflight_failed", "frame_hash_mismatch"})
        self.assertEqual(codes["capture_screen_refused"]["code"], "preflight_failed")
        self.assertEqual(codes["capture_screen_abstained"]["code"], "preflight_failed")
        self.assertEqual(codes["capture_screen_tamper"]["code"], "preflight_failed")
        self.assertEqual(codes["camera_failure_no_dense"]["code"],
                         "camera_admission_failed")
        self.assertEqual(codes["terminal_cpu_failure"]["code"], "stage_failed")
        self.assertEqual(codes["supervisor_owned_nonzero"]["code"],
                         "supervisor_owned_nonzero")

    def test_old_schema_reader_refuses_the_new_plan(self) -> None:
        bundle = rehearsal.build_bundle(self.tmp / "bundle")
        release_root = self.tmp / "release"
        successor.prepare(release_root, Path(bundle["intake_path"]),
                          Path(bundle["registry_path"]), Path(bundle["claim_store"]),
                          rehearsal=True)
        with self.assertRaises(release.ReleaseRefusal) as caught:
            release._load_plan(release_root)
        self.assertEqual(caught.exception.code, "plan_invalid")
        with self.assertRaises(release.ReleaseRefusal) as caught:
            release.verify(release_root)
        self.assertEqual(caught.exception.code, "plan_invalid")

    def test_v2_screen_policy_is_sealed_and_versioned(self) -> None:
        policy = successor.capture_screen_policy(ROOT, "capture", "v2")
        self.assertEqual(policy["schema"], successor.SCHEMA_SCREEN_POLICY_V2)
        self.assertEqual(policy["policy_version"], "source-multiscale-v2")
        self.assertEqual(policy["bounds"]["max_long_side"], 3200)
        self.assertEqual(policy["bounds"]["max_pixels"], 6000000)
        self.assertEqual(policy["bounds"]["max_features"], 4000)
        self.assertIn("support.strong_largest_component_fraction",
                      policy["gates"])
        self.assertIn("support.fundamental_fraction", policy["gates"])
        plan = {
            "purpose": "capture",
            "capture_screen": policy,
            "release_order": [],
            "timeouts": {"timeouts": {}},
        }
        resolved, problems = successor._screen_policy_problems(plan)
        self.assertEqual(problems, [])
        self.assertEqual(resolved["schema"], successor.SCHEMA_SCREEN_POLICY_V2)
        v1 = successor.capture_screen_policy(ROOT, "capture", "v1")
        plan_v1 = {
            "purpose": "capture",
            "capture_screen": v1,
            "release_order": [],
            "timeouts": {"timeouts": {}},
        }
        resolved_v1, problems_v1 = successor._screen_policy_problems(plan_v1)
        self.assertEqual(problems_v1, [])
        self.assertEqual(resolved_v1["schema"], successor.SCHEMA_SCREEN_POLICY)
        self.assertNotIn("policy_version", resolved_v1)

    def test_32_view_intake_is_not_hardcoded_to_24(self) -> None:
        bundle = rehearsal.build_bundle(self.tmp / "bundle32", views=32)
        release_root = self.tmp / "release32"
        prepared = successor.prepare(
            release_root, Path(bundle["intake_path"]), Path(bundle["registry_path"]),
            Path(bundle["claim_store"]), rehearsal=True)
        self.assertEqual(prepared["frame_count"], 32)
        pre = successor.preflight(release_root, Path(bundle["registry_path"]),
                                  Path(bundle["claim_store"]))
        self.assertEqual(pre.get("decision"), "pass", pre.get("failed"))
        plan, _, _ = successor._load_plan(release_root)
        self.assertEqual(plan["input"]["image_count"], 32)
        self.assertEqual(plan["gates"]["camera"]["registered_images_min"], 32)
        self.assertEqual(plan["native_argv"]["max_images"], 32)

    def test_rehearsal_identity_cannot_be_prepared_as_capture(self) -> None:
        bundle = rehearsal.build_bundle(self.tmp / "bundle")
        intake_path = Path(bundle["intake_path"])
        intake = json.loads(intake_path.read_text(encoding="utf-8"))
        intake["purpose"] = "capture"
        intake.pop("intake_sha256", None)
        import release_subset as subset
        intake = subset.seal(intake, "intake_sha256")
        intake_path.write_text(json.dumps(intake, indent=2, sort_keys=True) + "\n",
                               encoding="utf-8")
        with self.assertRaises(release.ReleaseRefusal) as caught:
            successor.prepare(self.tmp / "release", intake_path,
                              Path(bundle["registry_path"]),
                              Path(bundle["claim_store"]), rehearsal=False)
        self.assertEqual(caught.exception.code, "intake_kind_mismatch")
        self.assertFalse(any(Path(bundle["claim_store"]).glob("claim-*.json")))
        self.assertFalse(list(Path(bundle["marker_dir"]).glob("*.json")))

    def test_existing_real_profile_satisfies_the_fixed_contract(self) -> None:
        profile, base = profiles.load_profile(PROFILE_PATH)
        intake = {
            "purpose": "capture",
            "input": dict(profile["input"]),
            "evaluation": dict(profile["evaluation"]),
            "camera_gates": dict(profile["camera_admission"]["gates"]),
            "surface_gates": dict(profile["physical_scoring"]["gates"]),
            "supervisor": {
                "lease": profile["supervisor"]["lease"],
                "receipt_schema": profile["receipt"]["schema"],
                "timeout_seconds": profile["supervisor"]["timeout_seconds"],
            },
        }
        successor._verify_profile_contract(profile, intake, 64, base)

    def test_supervisor_policy_accepts_v2_and_refuses_relaxation(self) -> None:
        profile, base = profiles.load_profile(PROFILE_PATH)
        intake = {
            "purpose": "capture",
            "supervisor": {
                "lease": profile["supervisor"]["lease"],
                "receipt_schema": profile["receipt"]["schema"],
                "timeout_seconds": profile["supervisor"]["timeout_seconds"],
            },
        }
        document = successor._verify_supervisor_policy(profile, intake, base)
        self.assertEqual(document["lease"], successor.CANONICAL_LEASE)
        broken = json.loads(json.dumps(profile))
        broken["supervisor"]["lease"] = "Global\\RelaxedLease"
        broken["receipt"]["lease"] = "Global\\RelaxedLease"
        bad_intake = json.loads(json.dumps(intake))
        bad_intake["supervisor"]["lease"] = "Global\\RelaxedLease"
        with self.assertRaises(release.ReleaseRefusal) as caught:
            successor._verify_supervisor_policy(broken, bad_intake, base)
        self.assertEqual(caught.exception.code, "lease_policy_mismatch")

        broken = json.loads(json.dumps(profile))
        broken["supervisor"]["timeout_seconds"] = 3600
        broken["receipt"]["timeout_seconds"] = 3600
        broken["timeouts"]["native_worker_seconds"] = 3600
        broken["timeouts"]["native_outer_seconds"] = 4320
        bad_intake = json.loads(json.dumps(intake))
        bad_intake["supervisor"]["timeout_seconds"] = 3600
        with self.assertRaises(release.ReleaseRefusal) as caught:
            successor._verify_supervisor_policy(broken, bad_intake, base)
        self.assertEqual(caught.exception.code, "gpu_timeout_policy_changed")

        broken = json.loads(json.dumps(profile))
        broken["receipt"]["max_errors"] = 1
        with self.assertRaises(release.ReleaseRefusal) as caught:
            successor._verify_supervisor_policy(broken, intake, base)
        self.assertEqual(caught.exception.code, "supervisor_health_policy_changed")

    def test_ordinary_auto_derived_intrinsics_are_allowed_and_fixed_focal_is_not(self) -> None:
        allowed = {
            "stages": [
                {"name": "cpu_align", "commands": [[
                    "colmap", "feature_extractor",
                    "--ImageReader.camera_model", "OPENCV",
                    "--ImageReader.single_camera", "1",
                ]]},
                {"name": "cpu_dense", "commands": []},
            ]
        }
        document = successor._validate_rgb_only_cpu_commands(
            allowed, self.tmp / "input", self.tmp / "evaluation")
        self.assertTrue(document["clean"])
        forbidden = {
            "stages": [
                {"name": "cpu_align", "commands": [["colmap", "--focal", "200"]]},
                {"name": "cpu_dense", "commands": []},
            ]
        }
        with self.assertRaises(release.ReleaseRefusal) as caught:
            successor._validate_rgb_only_cpu_commands(
                forbidden, self.tmp / "input", self.tmp / "evaluation")
        self.assertEqual(caught.exception.code, "rgb_calibration_option")

    def test_enable_requires_the_reviewed_intake_hash_and_creates_no_claim(self) -> None:
        bundle = rehearsal.build_bundle(self.tmp / "bundle")
        release_root = self.tmp / "release"
        successor.prepare(release_root, Path(bundle["intake_path"]),
                          Path(bundle["registry_path"]), Path(bundle["claim_store"]),
                          rehearsal=True)
        with self.assertRaises(release.ReleaseRefusal) as caught:
            successor.enable(release_root, enabled=True,
                             reviewed_intake_sha256="0" * 64,
                             registry_path=Path(bundle["registry_path"]),
                             claim_store=Path(bundle["claim_store"]))
        self.assertEqual(caught.exception.code, "reviewed_intake_mismatch")
        self.assertFalse(any(Path(bundle["claim_store"]).glob("claim-*.json")))
        with self.assertRaises(release.ReleaseRefusal) as caught:
            successor.enable(release_root, enabled=False,
                             reviewed_intake_sha256=bundle["intake_sha256"],
                             registry_path=Path(bundle["registry_path"]),
                             claim_store=Path(bundle["claim_store"]))
        self.assertEqual(caught.exception.code, "real_execution_disabled")


if __name__ == "__main__":
    unittest.main(verbosity=2)
