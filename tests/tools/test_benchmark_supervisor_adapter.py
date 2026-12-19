#!/usr/bin/env python3
"""Supervisor profile and receipt-format tests for the native plan."""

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

import benchmark_profile as profiles  # noqa: E402
import benchmark_workflow as workflow  # noqa: E402
import surface_score  # noqa: E402

PROFILE = TOOLS / "benchmark_profiles" / "cpu-native-supervisor-v1.json"
SUPERVISOR = ROOT / "build" / "windows-relwithdebinfo-opt" / "arcmesh_supervisor_launch.exe"
FIXTURE = ROOT / "build" / "windows-relwithdebinfo-opt" / "arcmesh_supervisor_fixture.exe"
ADAPTER = TOOLS / "native_supervisor_adapter.py"


class SupervisorAdapterTests(unittest.TestCase):
    def test_native_plan_binds_supervisor_and_receipt(self):
        profile, base = profiles.load_profile(PROFILE)
        root = Path(tempfile.mkdtemp(prefix="arcmesh-supervisor-plan-"))
        self.addCleanup(shutil.rmtree, root, True)
        plan = profiles.derive_plan(
            profile, base, "martine", "surgery_scissors", workflow.DEFAULT_REGISTRY,
            root / "run", root / "input", root / "evaluation", None, None,
            root / "plan.json")
        self.assertEqual(plan["execution"], "plan-only")
        self.assertEqual(plan["release_status"], "independent_truth_scorer_bound")
        self.assertEqual(plan["supervisor"]["receipt_schema"],
                         profiles.SCHEMA_SUPERVISOR_RECEIPT)
        native = next(item for item in plan["stages"] if item["name"] == "native_align")
        command = native["commands"][0]
        self.assertEqual(Path(command[0]).name, "arcmesh_supervisor_launch.exe")
        self.assertEqual(command[command.index("--mode") + 1], "monitor")
        self.assertEqual(command[command.index("--workload") + 1], "Align")
        self.assertEqual(command[command.index("--workload-args") + 1], native["arguments"])
        self.assertEqual(native["receipt"], command[command.index("--receipt") + 1])
        self.assertEqual(native["publication"], command[command.index("--run-root") + 1])
        self.assertEqual(native["publication_format"], "monitor-run-root")
        self.assertEqual(native["launch_log"], command[command.index("--log") + 1])
        comparison = next(item for item in plan["stages"] if item["name"] == "comparison")
        self.assertEqual(comparison["role"], "independent_truth_gate")
        self.assertEqual(plan["physical_scoring"]["status"],
                         "independent_truth_scorer_bound")
        self.assertEqual(plan["physical_scoring"]["gates"]["native_recall_min"], 0.95)
        self.assertTrue(plan["camera_qualification"]["required"])
        self.assertEqual(plan["camera_qualification"]["guard"],
                         "--camera-qualification-guard")
        self.assertFalse((root / "run" / "run_state.json").exists())

    def test_real_and_synthetic_cpu_profiles_share_stage_construction(self):
        real, _ = profiles.load_profile(
            TOOLS / "benchmark_profiles" / "cpu-native-supervisor-v1.json")
        synthetic, _ = profiles.load_profile(
            TOOLS / "benchmark_profiles" / "cpu-synthetic-qualification-v1.json")
        for stage in ("cpu_align", "cpu_dense"):
            real_commands = real["stages"][stage]["commands"]
            synthetic_commands = synthetic["stages"][stage]["commands"]
            self.assertEqual(len(real_commands), len(synthetic_commands))
            for left, right in zip(real_commands, synthetic_commands):
                self.assertEqual(Path(left[0]).name, Path(right[0]).name)
                self.assertEqual(left[1] if len(left) > 1 else "", right[1] if len(right) > 1 else "")

    def test_old_monitored_profile_is_still_plan_only(self):
        profile, _ = profiles.load_profile(
            TOOLS / "benchmark_profiles" / "cpu-native-monitored-v1.json")
        self.assertEqual(profile["physical_scoring"]["status"],
                         "blocked_no_independent_truth_scorer")
        report = profiles.check_tools(
            profile, (TOOLS / "benchmark_profiles").resolve())
        self.assertTrue(all(item["ok"] for item in report))

    def make_model(self, root: Path) -> Path:
        model = root / "model"
        surface_score._write_model(
            model,
            [[10.0 * index, 5.0, 20.0] for index in range(1, 13)],
            [f"view-{index:03d}.png" for index in range(1, 13)])
        return model

    @unittest.skipUnless(SUPERVISOR.is_file() and FIXTURE.is_file(),
                         "verified supervisor executables are not built")
    def test_fixture_receipt_positive_and_published(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-supervisor-fixture-"))
        self.addCleanup(shutil.rmtree, root, True)
        model = self.make_model(root)
        completed = subprocess.run([
            sys.executable, str(ADAPTER), "fixture-align",
            "--supervisor", str(SUPERVISOR), "--fixture-exe", str(FIXTURE),
            "--inert-model", str(model), "--align", str(root / "align"),
            "--receipt", str(root / "receipt.json"), "--log", str(root / "launch.log"),
            "--evidence", str(root / "evidence.json"), "--timeout-seconds", "30",
        ], capture_output=True, text=True, timeout=120)
        self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
        payload = json.loads(completed.stdout)
        self.assertEqual(payload["decision"], "complete")
        self.assertTrue((root / "align" / "points3D.txt").is_file())
        receipt = json.loads((root / "receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["schema"], profiles.SCHEMA_SUPERVISOR_RECEIPT)
        self.assertEqual(receipt["decision"], "pass")
        self.assertTrue(receipt["job"]["assigned_before_resume"])
        self.assertTrue(receipt["job"]["owned_zero"])
        self.assertFalse(receipt["benchmark"]["real_execution_enabled"])
        report = profiles.validate_supervisor_receipt(
            receipt, mode="fixture", require_nested=True,
            expected_arguments=payload["publication"]["probe_arg"])
        self.assertTrue(report["valid"])
        self.assertFalse(report["live_qualification"])
        with self.assertRaises(profiles.Refusal) as caught:
            profiles.validate_supervisor_receipt(receipt, mode="monitor")
        self.assertEqual(caught.exception.code, "supervisor_monitor_failed")

    @unittest.skipUnless(SUPERVISOR.is_file() and FIXTURE.is_file(),
                         "verified supervisor executables are not built")
    def test_real_negative_receipt_refused(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-supervisor-negative-"))
        self.addCleanup(shutil.rmtree, root, True)
        completed = subprocess.run([
            str(SUPERVISOR), "--mode", "fixture", "--fixture-exe", str(FIXTURE),
            "--test-inject-assignment-failure",
            "--timeout-seconds", "30", "--receipt", str(root / "receipt.json"),
            "--log", str(root / "launch.log"),
            "--fixture-evidence", str(root / "evidence.json"),
        ], capture_output=True, text=True, timeout=120)
        self.assertNotEqual(completed.returncode, 0)
        receipt = json.loads((root / "receipt.json").read_text(encoding="utf-8"))
        self.assertEqual(receipt["decision"], "refuse")
        self.assertEqual(receipt["failure_code"], "assignment_failure_injected")
        self.assertTrue(receipt["test_seam"])
        with self.assertRaises(profiles.Refusal) as caught:
            profiles.validate_supervisor_receipt(receipt, mode="fixture")
        self.assertEqual(caught.exception.code, "supervisor_refused")

    def test_tampered_positive_receipt_refused(self):
        receipt = {
            "schema": profiles.SCHEMA_SUPERVISOR_RECEIPT,
            "decision": "pass", "test_seam": False,
            "benchmark": {"real_execution_enabled": False},
            "lease": {"name": "X", "acquired": True, "released": True,
                      "released_after_owned_zero": True, "recovered_abandoned": False,
                      "error": ""},
            "job": {"created": True, "assigned_before_resume": True,
                    "is_process_in_job_before_resume": True, "resume_thread_ok": True,
                    "active_processes_peak": 1, "total_processes": 1,
                    "active_processes_after": 0, "owned_zero": True,
                    "pid_query_ok": True, "observed_pids": [1]},
            "launch": {"executable": "x", "args": ["--probe"], "command_line": "x --probe",
                       "pid": 1, "exit_code": 0, "timed_out": False, "started": True},
            "monitor": {"present": False, "parsed": False, "ok": False, "summary": "",
                        "worker_exit": "", "worker_timed_out": "",
                        "sampler_exit": "", "sampler_timed_out": "", "phases": [],
                        "lanes": [], "reasons": []},
            "fixture": {"first_action_present": True, "first_action_in_job": True,
                        "nested_first_action_present": True, "nested_in_job": True,
                        "full_evidence_present": True, "args_roundtrip": True,
                        "reasons": []},
        }
        self.assertTrue(profiles.validate_supervisor_receipt(
            receipt, mode="fixture", require_nested=True)["valid"])
        cases = [
            ("job", "assigned_before_resume", False, "supervisor_ownership_failed"),
            ("job", "owned_zero", False, "supervisor_owned_nonzero"),
            ("launch", "timed_out", True, "supervisor_launch_failed"),
            ("lease", "released_after_owned_zero", False, "supervisor_lease_failed"),
            ("fixture", "nested_in_job", False, "supervisor_fixture_failed"),
        ]
        for section, field, value, code in cases:
            bad = json.loads(json.dumps(receipt))
            bad[section][field] = value
            with self.assertRaises(profiles.Refusal) as caught:
                profiles.validate_supervisor_receipt(bad, mode="fixture", require_nested=True)
            self.assertEqual(caught.exception.code, code)
        enabled = json.loads(json.dumps(receipt))
        enabled["benchmark"]["real_execution_enabled"] = True
        with self.assertRaises(profiles.Refusal) as caught:
            profiles.validate_supervisor_receipt(enabled, mode="fixture")
        self.assertEqual(caught.exception.code, "supervisor_benchmark_enabled")
        seam = json.loads(json.dumps(receipt))
        seam["test_seam"] = True
        with self.assertRaises(profiles.Refusal) as caught:
            profiles.validate_supervisor_receipt(seam, mode="fixture")
        self.assertEqual(caught.exception.code, "supervisor_test_seam")

    def test_injected_seam_receipt_is_not_admissible(self):
        receipt = json.loads((Path(__file__).resolve().parent / "fixtures" /
                              "monitor-receipt-good.json").read_text(encoding="utf-8"))
        receipt["schema"] = profiles.SCHEMA_SUPERVISOR_RECEIPT
        receipt["failure_code"] = "assignment_failure_injected"
        receipt["decision"] = "refuse"
        with self.assertRaises(profiles.Refusal) as caught:
            profiles.validate_supervisor_receipt(receipt, mode="fixture")
        self.assertEqual(caught.exception.code, "supervisor_refused")


if __name__ == "__main__":
    unittest.main(verbosity=2)
