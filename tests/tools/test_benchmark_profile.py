#!/usr/bin/env python3
"""Tests for the closed fixed-stage profile adapter and camera/receipt adapters.

Only inert synthetic files and the fake tool are used.  The real profile is
validated/planned offline; it is never executed and no real data is read.
"""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
FAKE = ROOT / "tests" / "tools" / "fake_benchmark_tool.py"
REAL_PROFILE = TOOLS / "benchmark_profiles" / "cpu-native-monitored-v1.json"
sys.path.insert(0, str(TOOLS))

import benchmark_profile as profiles  # noqa: E402
import benchmark_workflow as workflow  # noqa: E402


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def disposable_registry(root: Path) -> Path:
    """A genuine temporary registry, not a spent real cohort entry.

    The plan/receipt contract tests need an eligible real_measured canonical
    scene only to exercise the adapter.  They must not depend on a historical
    dataset entry being unspent, so this fixture supplies a fresh registry with
    its own eligible scene and a balanced disposable budget.
    """
    registry = {
        "schema": "arcmesh-dataset-exclusion-registry-v1",
        "registry_id": "disposable-fixture-registry-v1",
        "budget": {"cap_bytes": 1000000, "spent_bytes": 0,
                   "remaining_bytes": 1000000},
        "datasets": {
            "fixture": {
                "aliases": ["fixture", "disposable fixture"],
                "default_scene_status": "unknown",
                "display_name": "Disposable fixture dataset",
                "scenes": {
                    "object": {
                        "canonical_id": "object",
                        "kind": "real_measured",
                        "license": "CC0-1.0",
                        "license_evidence": "Test-only disposable fixture; no data.",
                        "provenance": "Disposable test registry created by this test.",
                        "source": {"provider": "test-fixture"},
                        "requested_bytes_max": 0,
                        "status": "eligible",
                    },
                },
            },
        },
    }
    path = root / "disposable-registry.json"
    write_json(path, registry)
    return path


def synthetic_fixture(root: Path) -> dict:
    input_root = root / "input"
    evaluation = root / "evaluation"
    images = input_root / "images"
    frames = [f"frame-{index:03d}.png" for index in range(1, 25)]
    for index, name in enumerate(frames):
        write_text(images / name, f"synthetic frame {index + 1}\n")
    write_json(input_root / "align.json", {"schema": "synthetic-align-config-v1", "planes": 8})
    reference = {
        "schema": "synthetic-reference-frame-v1",
        "selected_frames": frames,
        "reference_focal_px": 1000.0,
        "reference_principal_point_px": [400.0, 400.0],
        "camera_centers_mm": [[1000.0 + index, 500.0, 0.0] for index in range(24)],
        "camera_rotation_camera_to_world": [
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]] for _ in range(24)
        ],
    }
    write_json(evaluation / "reference-cameras.json", reference)
    write_text(evaluation / "truth.ply", "ply\nformat ascii 1.0\nend_header\n")
    write_json(evaluation / "frames.json", frames)
    return {
        "root": root,
        "input": input_root,
        "evaluation": evaluation,
        "frames": frames,
        "frames_path": evaluation / "frames.json",
        "reference": evaluation / "reference-cameras.json",
        "truth": evaluation / "truth.ply",
    }


def synthetic_profile(root: Path) -> dict:
    fake_hash = hashlib.sha256(FAKE.read_bytes()).hexdigest()
    return {
        "schema": profiles.SCHEMA_PROFILE,
        "profile_id": "synthetic-inert-v1",
        "kind": "synthetic",
        "execution": "synthetic",
        "input": {"images": "images", "config": "align.json"},
        "evaluation": {"reference": "reference-cameras.json", "truth": "truth.ply"},
        "camera_admission": {"gates": {
            "registered_images_min": 24, "focal_error_pct_max": 10.0,
            "principal_point_error_px_max": 80.0, "center_rms_mm_max": 5.0,
            "rotation_p90_deg_max": 2.0,
        }},
        "tools": {"fake": {"path": str(FAKE), "sha256": fake_hash}},
        "workflow": {
            "camera_evaluator_tool": "fake",
            "comparison_evaluator_tool": "fake",
            "arms": {
                "cpu": {
                    "device": "synthetic", "align_receipt": "receipt.json",
                    "dense_artifact": "mesh.ply",
                    "align": ["{python}", "{tool.fake}", "align", "--inference", "{input}",
                              "--config", "{config}", "--out", "{align}", "--arm", "{arm.name}",
                              "--scenario", "pass"],
                    "dense": ["{python}", "{tool.fake}", "dense", "--align", "{align}",
                              "--out", "{dense}", "--arm", "{arm.name}", "--scenario", "pass",
                              "--run", "{run}"],
                    "camera": ["{python}", "{tool.fake}", "camera", "--align", "{align}",
                               "--reference", "{reference}", "--out", "{camera_report}",
                               "--arm", "{arm.name}", "--scenario", "pass"],
                },
                "native": {
                    "device": "synthetic", "align_receipt": "receipt.json",
                    "dense_artifact": "mesh.ply",
                    "align": ["{python}", "{tool.fake}", "align", "--inference", "{input}",
                              "--config", "{config}", "--out", "{align}", "--arm", "{arm.name}",
                              "--scenario", "pass"],
                    "dense": ["{python}", "{tool.fake}", "dense", "--align", "{align}",
                              "--out", "{dense}", "--arm", "{arm.name}", "--scenario", "pass",
                              "--run", "{run}"],
                    "camera": ["{python}", "{tool.fake}", "camera", "--align", "{align}",
                               "--reference", "{reference}", "--out", "{camera_report}",
                               "--arm", "{arm.name}", "--scenario", "pass"],
                },
            },
            "comparison": ["{python}", "{tool.fake}", "compare", "--input", "{comparison_input}",
                           "--out", "{comparison_output}"],
        },
    }


class ProfileTests(unittest.TestCase):
    def make(self) -> tuple[Path, dict, dict]:
        root = Path(tempfile.mkdtemp(prefix="arcmesh-profile-"))
        self.addCleanup(shutil.rmtree, root, True)
        fixture = synthetic_fixture(root)
        profile = synthetic_profile(root)
        write_json(root / "profile.json", profile)
        return root, fixture, profile

    def test_synthetic_profile_derives_and_runs(self):
        root, fixture, _ = self.make()
        spec = profiles.derive_spec(
            profiles.load_profile(root / "profile.json")[0],
            root,
            "synthetic", "dev-object-001",
            fixture["input"], fixture["evaluation"], fixture["frames_path"],
            fixture["reference"], fixture["truth"])
        spec_path = root / "spec.json"
        write_json(spec_path, spec)
        claim_store = root / "claim-store"
        claim_store.mkdir()
        lock = root / "benchmark.lock.json"
        out = root / "run"
        workflow.freeze(spec_path, lock, workflow.DEFAULT_REGISTRY)
        code, payload = self.cli([
            "plan", "--spec", str(spec_path), "--lock", str(lock), "--out", str(out),
            "--claim-store", str(claim_store), "--registry", str(workflow.DEFAULT_REGISTRY)])
        self.assertEqual(code, 0, payload)
        code, result = self.cli([
            "run", "--spec", str(spec_path), "--lock", str(lock), "--out", str(out),
            "--claim-store", str(claim_store), "--registry", str(workflow.DEFAULT_REGISTRY)])
        self.assertEqual(code, 0, result)
        self.assertEqual(result["decision"], "complete")
        self.assertEqual(len(list(claim_store.glob("claim-*.json"))), 1)
        code, verified = self.cli([
            "verify", "--spec", str(spec_path), "--lock", str(lock), "--out", str(out),
            "--claim-store", str(claim_store), "--registry", str(workflow.DEFAULT_REGISTRY)])
        self.assertEqual(code, 0, verified)
        self.assertTrue(verified["verified"])

    def test_frames_order_mismatch_refused(self):
        root, fixture, _ = self.make()
        frames = list(fixture["frames"])
        frames[0], frames[1] = frames[1], frames[0]
        write_json(fixture["frames_path"], frames)
        with self.assertRaises(profiles.Refusal) as caught:
            profiles.derive_spec(
                profiles.load_profile(root / "profile.json")[0], root,
                "synthetic", "dev-object-001", fixture["input"], fixture["evaluation"],
                fixture["frames_path"], fixture["reference"], fixture["truth"])
        self.assertEqual(caught.exception.code, "frames_order_mismatch")

    def test_input_frame_mismatch_refused(self):
        root, fixture, _ = self.make()
        (fixture["input"] / "images" / "frame-001.png").unlink()
        with self.assertRaises(profiles.Refusal) as caught:
            profiles.derive_spec(
                profiles.load_profile(root / "profile.json")[0], root,
                "synthetic", "dev-object-001", fixture["input"], fixture["evaluation"],
                fixture["frames_path"], fixture["reference"], fixture["truth"])
        self.assertEqual(caught.exception.code, "input_frame_mismatch")

    def test_split_violation_refused(self):
        root, fixture, profile = self.make()
        profile["workflow"]["arms"]["cpu"]["align"].extend(["--reference", "{reference}"])
        write_json(root / "profile.json", profile)
        with self.assertRaises(profiles.Refusal) as caught:
            profiles.load_profile(root / "profile.json")
        self.assertEqual(caught.exception.code, "profile_split_violation")

    def test_pinned_tool_mismatch_refused(self):
        root, fixture, profile = self.make()
        profile["tools"]["fake"]["sha256"] = "0" * 64
        write_json(root / "profile.json", profile)
        with self.assertRaises(profiles.Refusal) as caught:
            profiles.derive_spec(
                profiles.load_profile(root / "profile.json")[0], root,
                "synthetic", "dev-object-001", fixture["input"], fixture["evaluation"],
                fixture["frames_path"], fixture["reference"], fixture["truth"])
        self.assertEqual(caught.exception.code, "profile_tool_mismatch")

    def test_monitor_roots_cannot_precreate_align(self):
        profile, base = profiles.load_profile(REAL_PROFILE)
        cases = [
            ("native_align", "--run-root", "{align}/monitor"),
            ("native_align", "--log", "{align}/native-align-monitor.log"),
            ("native_align", "--run-root", "{dense}/monitor"),
            ("native_dense", "--run-root", "{dense}/monitor"),
            ("native_dense", "--log", "{align}/native-dense-monitor.log"),
        ]
        for stage_name, field, value in cases:
            mutated = json.loads(json.dumps(profile))
            command = mutated["stages"][stage_name]["command"]
            command[command.index(field) + 1] = value
            with self.assertRaises(profiles.Refusal) as caught:
                profiles.validate_profile(mutated, base)
            self.assertEqual(caught.exception.code, "monitor_root_inside_output")

    def test_duplicate_critical_options_refused(self):
        profile, base = profiles.load_profile(REAL_PROFILE)
        cases = []
        duplicated_log = json.loads(json.dumps(profile))
        duplicated_log["stages"]["native_align"]["command"].extend(
            ["--log", "{align}/second.log"])
        cases.append(duplicated_log)
        duplicated_output = json.loads(json.dumps(profile))
        duplicated_output["stages"]["native_align"]["args"].extend(
            ["--output", "{run}/elsewhere"])
        cases.append(duplicated_output)
        duplicated_camera = json.loads(json.dumps(profile))
        duplicated_camera["stages"]["camera_native"]["command"].extend(
            ["--receipt", "{run}/other.receipt.json"])
        cases.append(duplicated_camera)
        for mutated in cases:
            with self.assertRaises(profiles.Refusal) as caught:
                profiles.validate_profile(mutated, base)
            self.assertIn(caught.exception.code, ("profile_invalid", "monitor_root_inside_output"))

    def test_receipt_producer_consumer_agree(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-contract-"))
        self.addCleanup(shutil.rmtree, root, True)
        profile, base = profiles.load_profile(REAL_PROFILE)
        registry = disposable_registry(root)
        plan = profiles.derive_plan(
            profile, base, "fixture", "object", registry,
            root / "run", root / "input", root / "evaluation", None, None,
            root / "plan.json")
        native = next(item for item in plan["stages"] if item["name"] == "native_align")
        for workload, stage_name in (("align", "native_align"), ("reconstruct", "native_dense")):
            stage = next(item for item in plan["stages"] if item["name"] == stage_name)
            command = stage["commands"][0]
            log = command[command.index("--log") + 1]
            run_root = command[command.index("--run-root") + 1]
            self.assertEqual(stage["arguments"],
                             profiles.receipt_expected_args(
                                 profile, base, workload, root / "input", root / "run"))
            self.assertEqual(stage["receipt"], log[:-4] + ".receipt.json")
            self.assertEqual(stage["publication"], log)
            self.assertEqual(command[command.index("--args") + 1], stage["arguments"])
            self.assertNotIn(run_root.replace("\\", "/"),
                             stage["artifact"].replace("\\", "/"))
            self.assertNotIn(log.replace("\\", "/"),
                             stage["artifact"].replace("\\", "/"))
        self.assertEqual(native["publication_format"], "align-json-stdout")
        self.assertEqual(native["output_must_not_exist"], native["artifact"])
        camera = next(item for item in plan["stages"] if item["name"] == "camera_native")
        camera_command = camera["commands"][0]
        self.assertEqual(camera_command[camera_command.index("--model") + 1],
                         native["artifact"])
        self.assertEqual(camera_command[camera_command.index("--receipt") + 1],
                         native["evaluation_receipt"])
        self.assertTrue(native["evaluation_receipt"].endswith("/points3D.txt"))
        comparison = next(item for item in plan["stages"] if item["name"] == "comparison")
        self.assertEqual(comparison["role"], "optional_comparator_agreement")
        self.assertEqual(comparison["truth"], "none")
        self.assertTrue(comparison["scoring"].startswith("blocked"))
        self.assertEqual(plan["physical_scoring"]["status"],
                         "blocked_no_independent_truth_scorer")
        self.assertEqual(plan["release_status"], "blocked_no_independent_truth_scorer")
        self.assertTrue(plan["camera_qualification"]["required"])
        self.assertEqual(plan["camera_qualification"]["guard"],
                         "--camera-qualification-guard")
        baseline_admission = plan["camera_qualification"]["baseline_admission"]
        self.assertTrue(baseline_admission["required"])
        self.assertEqual(baseline_admission["baseline_ratio_floor"], 0.02)
        self.assertEqual(baseline_admission["parallax_floor_deg"], 1.0)
        held_out = plan["camera_qualification"]["held_out_policy"]
        self.assertTrue(held_out["grouped_folds"])
        self.assertEqual(held_out["near_duplicate_direction_separation_deg"], 0.5)
        self.assertEqual(held_out["pose_refit"], "lo-ransac")
        self.assertEqual(held_out["maximum_ambiguous_pose_fraction"], 0.25)

    def test_receipt_contract_refuses_incomplete_and_malformed(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-receipt-contract-"))
        self.addCleanup(shutil.rmtree, root, True)
        profile, _ = profiles.load_profile(REAL_PROFILE)
        expected = ("align --images \"E:/input dir/images\" --output "
                    "\"E:/run dir/native/align\" --device gpu --dense-pacing --json")
        fixture = json.loads((Path(__file__).resolve().parent / "fixtures" /
                              "monitor-receipt-good.json").read_text(encoding="utf-8"))
        good = json.loads(json.dumps(fixture))
        good["arguments"] = expected
        good["worker"]["arguments"] = expected
        self.assertTrue(profiles.validate_monitor_receipt(good, profile, expected)["valid"])

        def mutate(code, change):
            bad = json.loads(json.dumps(good))
            change(bad)
            with self.assertRaises(profiles.Refusal) as caught:
                profiles.validate_monitor_receipt(bad, profile, expected,
                                                  expected_workload="align")
            self.assertEqual(caught.exception.code, code)

        mutate("monitor_exit_missing", lambda item: item.pop("monitor_exit_code"))
        mutate("monitor_exit_invalid", lambda item: item.__setitem__("monitor_exit_code", True))
        mutate("monitor_exit_failed", lambda item: item.__setitem__("monitor_exit_code", 1))
        mutate("monitor_receipt_invalid", lambda item: item.pop("schema"))
        mutate("monitor_receipt_invalid", lambda item: item.__setitem__("decision", "refuse"))
        mutate("monitor_lease_failed", lambda item: item.pop("lease"))
        mutate("monitor_worker_missing", lambda item: item.pop("worker"))
        mutate("monitor_timeout_state_missing", lambda item: item.pop("timed_out"))
        mutate("monitor_timeout", lambda item: item.__setitem__("timed_out", True))
        mutate("monitor_owned_missing", lambda item: item.pop("owned_zero"))
        mutate("monitor_owned_nonzero", lambda item: item.__setitem__("owned_zero", 0))
        mutate("monitor_owned_nonzero", lambda item: item.__setitem__(
            "owned_job_active_processes_after", 1))
        mutate("monitor_owned_nonzero", lambda item: item.pop(
            "owned_job_active_processes_after"))
        mutate("monitor_timeout_mismatch", lambda item: item.__setitem__(
            "timeout_seconds", 1))
        mutate("monitor_worker_exit_missing",
               lambda item: item["worker"].pop("exit_code"))
        mutate("monitor_worker_exit_invalid",
               lambda item: item["worker"].__setitem__("exit_code", False))
        mutate("monitor_worker_failed",
               lambda item: item["worker"].__setitem__("exit_code", 1))
        mutate("monitor_worker_timeout_missing",
               lambda item: item["worker"].pop("timed_out"))
        mutate("monitor_worker_timeout",
               lambda item: item["worker"].__setitem__("timed_out", True))
        mutate("monitor_worker_timeout",
               lambda item: item["worker"].__setitem__("timeout_seconds", 1))
        mutate("monitor_workload_missing", lambda item: item.pop("workload"))
        mutate("monitor_workload_mismatch",
               lambda item: item["worker"].__setitem__("workload", "Reconstruct"))

        def remove_arguments(item):
            item["worker"].pop("arguments", None)
            item.pop("arguments", None)

        mutate("monitor_arguments_missing", remove_arguments)
        mutate("monitor_arguments_mismatch",
               lambda item: item["worker"].__setitem__(
                   "arguments", expected.replace(" --device", "  --device")))
        mutate("monitor_arguments_mismatch",
               lambda item: item["worker"].__setitem__(
                   "arguments", expected.replace("input dir", "input  dir")))
        mutate("monitor_arguments_mismatch",
               lambda item: item.__setitem__("arguments", expected + " "))
        mutate("monitor_phase_missing", lambda item: item["probe_phases"].pop())
        mutate("monitor_phase_missing", lambda item: item.pop("probe_phases"))
        mutate("monitor_lane_missing", lambda item: item.__setitem__("probe_stats", []))
        mutate("monitor_lane_invalid", lambda item: item["probe_stats"][0].pop("samples"))
        mutate("monitor_lane_invalid", lambda item: item["probe_stats"][0].__setitem__(
            "samples", 0))
        mutate("monitor_lane_invalid", lambda item: item["probe_stats"][0].__setitem__(
            "lane", "cpu"))
        mutate("monitor_lane_invalid", lambda item: item["probe_stats"][0].pop(
            "sampled_span_fraction"))
        mutate("monitor_lane_invalid", lambda item: item["probe_stats"][0].__setitem__(
            "sampled_span_fraction", "0.99"))
        mutate("monitor_lane_invalid", lambda item: item["probe_stats"][0].__setitem__(
            "sampled_span_fraction", float("nan")))
        mutate("monitor_lane_invalid", lambda item: item["probe_stats"][0].__setitem__(
            "sampled_span_fraction", 1.1))
        mutate("monitor_lane_unhealthy", lambda item: item["probe_stats"][0].__setitem__(
            "sufficient_coverage", False))
        mutate("monitor_lane_unhealthy", lambda item: item["probe_stats"][0].pop(
            "sufficient_coverage"))
        mutate("monitor_lane_unhealthy", lambda item: item["probe_stats"][0].__setitem__(
            "errors", 1))
        mutate("monitor_dual_lane_missing", lambda item: item.__setitem__(
            "probe_stats", [row for row in item["probe_stats"]
                            if not (row["phase"] == "load" and row["lane"] == "graphics")]))
        duplicate = json.loads(json.dumps(good))
        duplicate["probe_stats"].append(json.loads(json.dumps(duplicate["probe_stats"][0])))
        with self.assertRaises(profiles.Refusal) as caught:
            profiles.validate_monitor_receipt(duplicate, profile, expected)
        self.assertEqual(caught.exception.code, "monitor_lane_invalid")

        for variant in (expected.replace(" --device", "  --device"),
                        expected.replace("input dir", "input  dir")):
            whitespace = json.loads(json.dumps(good))
            whitespace["arguments"] = variant
            whitespace["worker"]["arguments"] = variant
            with self.assertRaises(profiles.Refusal) as caught:
                profiles.validate_monitor_receipt(whitespace, profile, expected)
            self.assertEqual(caught.exception.code, "monitor_arguments_mismatch")

    def test_reconstructed_receipt_is_diagnostic_only(self):
        profile, _ = profiles.load_profile(REAL_PROFILE)
        reconstructed = {
            "schema": profiles.SCHEMA_RECEIPT_RECONSTRUCTED,
            "lease": {"name": profile["receipt"]["lease"], "acquired_during_run": True,
                      "released_after_run": True, "free_after_run": True},
            "owned_zero": True,
            "monitor": {"worker_exit_code": 0, "worker_timed_out": False,
                        "phases": ["idle", "load", "recovery"],
                        "probe_lanes": {"ui": {}, "graphics": {}}},
        }
        with self.assertRaises(profiles.Refusal) as caught:
            profiles.validate_monitor_receipt(reconstructed, profile)
        self.assertEqual(caught.exception.code, "monitor_receipt_diagnostic_only")
        report = profiles.validate_monitor_receipt(reconstructed, profile, diagnostic=True)
        self.assertTrue(report["valid"])
        self.assertFalse(report["qualified"])
        self.assertFalse(report["live_qualification"])
        self.assertTrue(report["diagnostic"])

    def test_real_profile_plan_is_plan_only(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-real-plan-"))
        self.addCleanup(shutil.rmtree, root, True)
        profile, base = profiles.load_profile(REAL_PROFILE)
        registry = disposable_registry(root)
        plan_path = root / "plan.json"
        plan = profiles.derive_plan(
            profile, base, "fixture", "object", registry,
            root / "run", root / "input", root / "evaluation", None, None, plan_path)
        self.assertEqual(plan["execution"], "plan-only")
        self.assertEqual(plan["canonical"]["kind"], "real_measured")
        self.assertTrue(all(item["ok"] for item in plan["pinned_tools"]))
        self.assertIn("live monitored supervisor verification", " ".join(plan["missing_live_prerequisites"]))
        native = next(item for item in plan["stages"] if item["name"] == "native_align")
        self.assertTrue(native["supervised"])
        rendered = " ".join(" ".join(command) for command in native["commands"])
        self.assertIn("monitored_a770.py", rendered)
        self.assertIn("--device gpu", rendered)
        self.assertFalse((root / "run" / "run_state.json").exists())
        self.assertFalse((root / "claim-store").exists())
        self.assertEqual(len(list(root.glob("claim-*.json"))), 0)

    def test_real_profile_cannot_produce_executable_spec(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-real-spec-"))
        self.addCleanup(shutil.rmtree, root, True)
        profile, base = profiles.load_profile(REAL_PROFILE)
        fixture = synthetic_fixture(root)
        with self.assertRaises(profiles.Refusal) as caught:
            profiles.derive_spec(profile, base, "martine", "surgery_scissors",
                                 fixture["input"], fixture["evaluation"], fixture["frames_path"],
                                 fixture["reference"], fixture["truth"])
        self.assertEqual(caught.exception.code, "profile_not_executable")

    def test_monitor_receipt_good_and_bad(self):
        profile, base = profiles.load_profile(REAL_PROFILE)
        root = Path(tempfile.mkdtemp(prefix="arcmesh-receipt-"))
        self.addCleanup(shutil.rmtree, root, True)
        expected = profiles.receipt_expected_args(profile, base, "align", root / "input", root / "run")
        fixture = json.loads((Path(__file__).resolve().parent / "fixtures" /
                              "monitor-receipt-good.json").read_text(encoding="utf-8"))
        good = json.loads(json.dumps(fixture))
        good["arguments"] = expected
        good["worker"]["arguments"] = expected
        report = profiles.validate_monitor_receipt(good, profile, expected)
        self.assertTrue(report["valid"])
        self.assertTrue(report["live_qualification"])
        self.assertTrue(report["arguments_checked"])
        self.assertEqual(report["worker_exit_code"], 0)

        bad_cases = []
        lease = json.loads(json.dumps(good))
        lease["lease"]["released"] = False
        bad_cases.append((lease, "monitor_lease_failed"))
        owned = json.loads(json.dumps(good))
        owned["owned_zero"] = False
        bad_cases.append((owned, "monitor_owned_nonzero"))
        lanes = json.loads(json.dumps(good))
        lanes["probe_stats"] = [item for item in lanes["probe_stats"]
                                if not (item["phase"] == "load" and item["lane"] == "graphics")]
        bad_cases.append((lanes, "monitor_dual_lane_missing"))
        unhealthy = json.loads(json.dumps(good))
        unhealthy["probe_stats"][0]["timeouts"] = 1
        bad_cases.append((unhealthy, "monitor_lane_unhealthy"))
        phases_bad = json.loads(json.dumps(good))
        phases_bad["probe_phases"] = phases_bad["probe_phases"][:2]
        bad_cases.append((phases_bad, "monitor_phase_missing"))
        args_bad = json.loads(json.dumps(good))
        args_bad["worker"]["arguments"] = "align --different"
        bad_cases.append((args_bad, "monitor_arguments_mismatch"))
        for bad, code in bad_cases:
            with self.assertRaises(profiles.Refusal) as caught:
                profiles.validate_monitor_receipt(bad, profile, expected)
            self.assertEqual(caught.exception.code, code)

    def test_camera_report_synthetic_model(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-camera-"))
        self.addCleanup(shutil.rmtree, root, True)
        fixture = synthetic_fixture(root)
        model = root / "model"
        model.mkdir()
        write_text(model / "cameras.txt", "1 OPENCV 64 64 1000 1000 400 400 0 0 0 0\n")
        lines = []
        for index, name in enumerate(fixture["frames"], start=1):
            center = [1000.0 + index - 1, 500.0, 0.0]
            lines.append(f"{index} 1 0 0 0 {-center[0]} {-center[1]} {-center[2]} 1 {name}")
            lines.append("0 0 -1")
        write_text(model / "images.txt", "\n".join(lines) + "\n")
        write_text(model / "points3D.txt", "# empty\n")
        receipt = root / "receipt.txt"
        write_text(receipt, "receipt\n")
        out = root / "report.json"
        completed = subprocess.run([
            sys.executable, str(TOOLS / "camera_report.py"), "--model", str(model),
            "--reference", str(fixture["reference"]), "--out", str(out),
            "--arm", "cpu", "--receipt", str(receipt),
        ], capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stderr)
        report = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual(report["registered_images"], 24)
        self.assertAlmostEqual(report["focal_error_pct"], 0.0)
        self.assertAlmostEqual(report["principal_point_error_px"], 0.0)
        self.assertAlmostEqual(report["center_rms_mm"], 0.0, places=6)
        self.assertAlmostEqual(report["rotation_p90_deg"], 0.0, places=6)

    def cli(self, args: list[str]) -> tuple[int, dict]:
        import contextlib
        import io
        buffer = io.StringIO()
        with contextlib.redirect_stdout(buffer):
            code = workflow.main(args)
        text = buffer.getvalue().strip()
        return code, json.loads(text) if text else {}


if __name__ == "__main__":
    unittest.main(verbosity=2)
