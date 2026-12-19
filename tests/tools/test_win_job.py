#!/usr/bin/env python3
"""Harmless process-tree timeout and no-orphan tests for the release runner."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "tools"
sys.path.insert(0, str(TOOLS))

import real_benchmark_release as release  # noqa: E402
import win_job  # noqa: E402

PROFILE_PATH = ROOT / "tools" / "benchmark_profiles" / \
    "martine-scissors-64-real-release-v2.json"


class WinJobTests(unittest.TestCase):
    def test_normal_child_exit(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-winjob-"))
        self.addCleanup(shutil.rmtree, root, True)
        receipt = win_job.run_bounded(
            [sys.executable, "-c", "print('ok')"], root / "normal.log", 30,
            grace_seconds=5)
        self.assertEqual(receipt["exit"], 0)
        self.assertFalse(receipt["timed_out"])
        self.assertTrue(receipt["launch_ok"])
        self.assertTrue(receipt["job_assigned"])
        self.assertTrue(receipt["membership_verified"])
        self.assertTrue(receipt["resume_ok"])
        self.assertFalse(receipt["job_terminated"])
        self.assertTrue(receipt["owned_zero"])
        self.assertEqual(receipt["active_processes_after"], 0)
        self.assertIn("ok", (root / "normal.log").read_text(encoding="utf-8"))

    def test_timeout_kills_the_whole_process_tree(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-winjob-tree-"))
        self.addCleanup(shutil.rmtree, root, True)
        child_pid_file = root / "child.pid"
        grandchild_pid_file = root / "grandchild.pid"
        child_code = (
            "import pathlib,subprocess,sys,time;"
            "g=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']);"
            "pathlib.Path(sys.argv[1]).write_text(str(g.pid));"
            "time.sleep(120)"
        )
        parent_code = (
            "import pathlib,subprocess,sys,time;"
            "c=subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]);"
            "pathlib.Path(sys.argv[3]).write_text(str(c.pid));"
            "time.sleep(120)"
        )
        receipt = win_job.run_bounded(
            [sys.executable, "-c", parent_code, child_code,
             str(grandchild_pid_file), str(child_pid_file)],
            root / "tree.log", 3, grace_seconds=10)
        self.assertTrue(receipt["timed_out"])
        self.assertIn(receipt["exit"], (124, -9))
        self.assertTrue(receipt["launch_ok"])
        self.assertTrue(receipt["job_assigned"])
        self.assertTrue(receipt["membership_verified"])
        self.assertTrue(receipt["owned_zero"])
        self.assertEqual(receipt["active_processes_after"], 0)
        deadline = time.time() + 5
        child_pid = int(child_pid_file.read_text(encoding="utf-8"))
        while not grandchild_pid_file.is_file() and time.time() < deadline:
            time.sleep(0.05)
        grandchild_pid = int(grandchild_pid_file.read_text(encoding="utf-8"))
        try:
            self.assertFalse(win_job.pid_alive(child_pid),
                             f"child {child_pid} survived the timeout")
            self.assertFalse(win_job.pid_alive(grandchild_pid),
                             f"grandchild {grandchild_pid} survived the timeout")
        finally:
            for pid in (child_pid, grandchild_pid):
                if win_job.pid_alive(pid):
                    win_job.taskkill_tree(pid)

    def test_cancel_kills_the_whole_process_tree_and_proves_zero(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-winjob-cancel-"))
        self.addCleanup(shutil.rmtree, root, True)
        child_pid_file = root / "child.pid"
        grandchild_pid_file = root / "grandchild.pid"
        child_code = (
            "import pathlib,subprocess,sys,time;"
            "g=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']);"
            "pathlib.Path(sys.argv[1]).write_text(str(g.pid));"
            "time.sleep(120)"
        )
        parent_code = (
            "import pathlib,subprocess,sys,time;"
            "c=subprocess.Popen([sys.executable,'-c',sys.argv[1],sys.argv[2]]);"
            "pathlib.Path(sys.argv[3]).write_text(str(c.pid));"
            "time.sleep(120)"
        )
        receipt = win_job.run_bounded(
            [sys.executable, "-c", parent_code, child_code,
             str(grandchild_pid_file), str(child_pid_file)],
            root / "cancel.log", 30, grace_seconds=10,
            cancel=lambda: child_pid_file.is_file() and grandchild_pid_file.is_file())
        self.assertTrue(receipt["cancelled"])
        self.assertFalse(receipt["timed_out"])
        self.assertTrue(receipt["launch_ok"])
        self.assertTrue(receipt["membership_verified"])
        self.assertTrue(receipt["owned_zero"])
        self.assertEqual(receipt["active_processes_after"], 0)
        child_pid = int(child_pid_file.read_text(encoding="utf-8"))
        grandchild_pid = int(grandchild_pid_file.read_text(encoding="utf-8"))
        try:
            self.assertFalse(win_job.pid_alive(child_pid),
                             f"child {child_pid} survived cancellation")
            self.assertFalse(win_job.pid_alive(grandchild_pid),
                             f"grandchild {grandchild_pid} survived cancellation")
        finally:
            for pid in (child_pid, grandchild_pid):
                if win_job.pid_alive(pid):
                    win_job.taskkill_tree(pid)

    def test_assignment_failure_refuses_before_first_action(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-winjob-assign-"))
        self.addCleanup(shutil.rmtree, root, True)
        marker = root / "first-action.txt"
        code = "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('ran')"
        with mock.patch.object(win_job.Job, "assign", return_value=False):
            receipt = win_job.run_bounded(
                [sys.executable, "-c", code, str(marker)],
                root / "assign.log", 30, grace_seconds=5)
        self.assertFalse(marker.exists(), "user code ran before Job assignment")
        self.assertTrue(receipt["refused"])
        self.assertEqual(receipt["refusal_code"], "job_assignment_failed")
        self.assertFalse(receipt["job_assigned"])
        self.assertFalse(receipt["membership_verified"])
        self.assertFalse(receipt["launch_ok"])
        self.assertFalse(receipt["resume_ok"])
        self.assertFalse(receipt["owned_zero"])
        self.assertTrue(receipt["suspended_child_terminated"])

    def test_missing_job_refuses_before_first_action(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-winjob-nojob-"))
        self.addCleanup(shutil.rmtree, root, True)
        marker = root / "first-action.txt"
        code = "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('ran')"
        with mock.patch.object(win_job, "Job",
                               side_effect=win_job.WindowsJobError("injected")):
            receipt = win_job.run_bounded(
                [sys.executable, "-c", code, str(marker)],
                root / "nojob.log", 30, grace_seconds=5)
        self.assertFalse(marker.exists(), "user code ran without a Job Object")
        self.assertTrue(receipt["refused"])
        self.assertEqual(receipt["refusal_code"], "job_unavailable")
        self.assertFalse(receipt["job_created"])
        self.assertFalse(receipt["launch_ok"])
        self.assertFalse(receipt["owned_zero"])

    def test_membership_check_failure_refuses_before_first_action(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-winjob-membership-"))
        self.addCleanup(shutil.rmtree, root, True)
        marker = root / "first-action.txt"
        code = "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('ran')"
        with mock.patch.object(win_job.Job, "contains", return_value=False):
            receipt = win_job.run_bounded(
                [sys.executable, "-c", code, str(marker)],
                root / "membership.log", 30, grace_seconds=5)
        self.assertFalse(marker.exists(), "user code ran before membership was verified")
        self.assertTrue(receipt["refused"])
        self.assertEqual(receipt["refusal_code"], "job_membership_unverified")
        self.assertTrue(receipt["job_assigned"])
        self.assertFalse(receipt["membership_verified"])
        self.assertFalse(receipt["launch_ok"])
        self.assertFalse(receipt["owned_zero"])

    def test_successful_immediate_first_action_has_verified_ownership(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-winjob-first-"))
        self.addCleanup(shutil.rmtree, root, True)
        marker = root / "first-action.txt"
        code = "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('ran')"
        receipt = win_job.run_bounded(
            [sys.executable, "-c", code, str(marker)],
            root / "first.log", 30, grace_seconds=5)
        self.assertEqual(marker.read_text(encoding="utf-8"), "ran")
        self.assertEqual(receipt["exit"], 0)
        self.assertTrue(receipt["launch_ok"])
        self.assertTrue(receipt["membership_verified"])
        self.assertTrue(receipt["owned_zero"])
        self.assertEqual(receipt["active_processes_after"], 0)

    def test_normal_exit_cleans_up_nested_descendants(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-winjob-descendant-"))
        self.addCleanup(shutil.rmtree, root, True)
        pid_file = root / "grandchild.pid"
        parent_code = (
            "import pathlib,subprocess,sys;"
            "g=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']);"
            "pathlib.Path(sys.argv[1]).write_text(str(g.pid))"
        )
        receipt = win_job.run_bounded(
            [sys.executable, "-c", parent_code, str(pid_file)],
            root / "descendant.log", 30, grace_seconds=10)
        self.assertEqual(receipt["exit"], 0)
        self.assertTrue(receipt["launch_ok"])
        self.assertTrue(receipt["membership_verified"])
        self.assertTrue(receipt["owned_zero"])
        self.assertEqual(receipt["active_processes_after"], 0)
        pid = int(pid_file.read_text(encoding="utf-8"))
        try:
            self.assertFalse(win_job.pid_alive(pid),
                             f"descendant {pid} survived a normal parent exit")
        finally:
            if win_job.pid_alive(pid):
                win_job.taskkill_tree(pid)

    def test_failed_child_exit_still_accounts_ownership(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-winjob-failed-"))
        self.addCleanup(shutil.rmtree, root, True)
        receipt = win_job.run_bounded(
            [sys.executable, "-c", "import sys; sys.exit(7)"],
            root / "failed.log", 30, grace_seconds=5)
        self.assertEqual(receipt["exit"], 7)
        self.assertFalse(receipt["refused"])
        self.assertTrue(receipt["launch_ok"])
        self.assertTrue(receipt["membership_verified"])
        self.assertTrue(receipt["owned_zero"])
        self.assertEqual(receipt["active_processes_after"], 0)

    def test_keyboard_interrupt_cleans_the_owned_tree(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-winjob-interrupt-"))
        self.addCleanup(shutil.rmtree, root, True)
        parent_pid_file = root / "parent.pid"
        child_pid_file = root / "child.pid"
        parent_code = (
            "import os,pathlib,subprocess,sys,time;"
            "c=subprocess.Popen([sys.executable,'-c','import time; time.sleep(120)']);"
            "pathlib.Path(sys.argv[1]).write_text(str(os.getpid()));"
            "pathlib.Path(sys.argv[2]).write_text(str(c.pid));"
            "time.sleep(120)"
        )

        def interrupt_after_launch():
            if parent_pid_file.is_file() and child_pid_file.is_file():
                raise KeyboardInterrupt
            return False

        with self.assertRaises(KeyboardInterrupt) as caught:
            win_job.run_bounded(
                [sys.executable, "-c", parent_code, str(parent_pid_file),
                 str(child_pid_file)],
                root / "interrupt.log", 30, grace_seconds=10,
                cancel=interrupt_after_launch)
        result = caught.exception.win_job_result
        self.assertTrue(result["interrupted"])
        self.assertTrue(result["launch_ok"])
        self.assertTrue(result["owned_zero"])
        parent_pid = int(parent_pid_file.read_text(encoding="utf-8"))
        child_pid = int(child_pid_file.read_text(encoding="utf-8"))
        try:
            self.assertFalse(win_job.pid_alive(parent_pid),
                             f"parent {parent_pid} survived interruption")
            self.assertFalse(win_job.pid_alive(child_pid),
                             f"child {child_pid} survived interruption")
        finally:
            for pid in (parent_pid, child_pid):
                if win_job.pid_alive(pid):
                    win_job.taskkill_tree(pid)

    def test_outer_timeout_allows_inner_cleanup_before_termination(self):
        root = Path(tempfile.mkdtemp(prefix="arcmesh-winjob-grace-"))
        self.addCleanup(shutil.rmtree, root, True)
        receipt = win_job.run_bounded(
            [sys.executable, "-c", "import time; time.sleep(2.0)"],
            root / "grace.log", 1, grace_seconds=10)
        self.assertTrue(receipt["timed_out"])
        self.assertTrue(receipt["exited_during_grace"])
        self.assertFalse(receipt["job_terminated"])
        self.assertEqual(receipt["exit"], 124)
        self.assertTrue(receipt["owned_zero"])
        self.assertEqual(receipt["active_processes_after"], 0)

    def test_actual_pinned_native_cli_accepts_the_release_options(self):
        from benchmark_profile import load_profile
        profile, base = load_profile(PROFILE_PATH)
        root = Path(tempfile.mkdtemp(prefix="arcmesh-cli-help-"))
        self.addCleanup(shutil.rmtree, root, True)
        document = release.probe_native_cli(
            profile, base, root, profile["runtime"]["path_prefix"])
        self.assertTrue(document["pass"])
        self.assertIn("--camera-qualification-guard",
                      document["results"]["align_help"]["found_options"])
        self.assertIn("--geometry-only",
                      document["results"]["reconstruct_usage"]["found_options"])
        self.assertIn("--adopt-geometry",
                      document["results"]["reconstruct_usage"]["found_options"])
        self.assertIn("ARC Mesh",
                      document["results"]["native_version"]["found_options"])
        desktop = document["results"]["desktop_probe_self_test"]
        self.assertEqual(desktop["command"][1], "--self-test")
        self.assertIn("control", desktop["found_options"])
        self.assertTrue(all(item["owned_zero"] is True
                            for item in document["results"].values()))

    def test_timeout_hierarchy_matches_the_profile(self):
        from benchmark_profile import load_profile
        profile, _ = load_profile(PROFILE_PATH)
        document = release.validate_timeout_hierarchy(profile)
        self.assertTrue(all(document["checks"].values()))
        broken = json.loads(json.dumps(profile))
        broken["timeouts"]["native_outer_seconds"] = 1800
        with self.assertRaises(release.ReleaseRefusal) as caught:
            release.validate_timeout_hierarchy(broken)
        self.assertEqual(caught.exception.code, "timeout_hierarchy_invalid")

    def test_release_runner_refuses_real_assignment_failure_before_marker(self):
        from tests.tools.test_real_benchmark_release import Fixture

        fixture = Fixture()
        self.addCleanup(fixture.cleanup)
        marker = fixture.tmp / "assignment-marker.txt"
        command = [sys.executable, "-c",
                   "import pathlib,sys; pathlib.Path(sys.argv[1]).write_text('ran')",
                   str(marker), "--timeout-seconds", "1800",
                   "--input-root", str(fixture.input_root),
                   "--receipt-dir",
                   str(fixture.run_root / "cpu" / "receipts" / "align")]
        fixture.update_plan(lambda plan: (
            plan["commands"].__setitem__("cpu_align", command),
            plan["release_order"][0].__setitem__("command", command),
        ))
        runner = release.ReleaseRunner(
            fixture.root, claim_store=fixture.claim_store)
        fake_verified = {
            "canonical": {"dataset": "martine", "scene": "surgery_scissors",
                          "kind": "real_measured", "license": "CC-BY-4.0"},
            "record": {"record_sha256": "a" * 64},
        }
        with mock.patch.object(release, "preflight",
                               return_value={"decision": "pass", "failed": [],
                                             "preflight_sha256": "d" * 64}), \
                mock.patch.object(release.admission, "verify_record",
                                  return_value=fake_verified), \
                mock.patch.object(release.workflow, "check_real_claim_store",
                                  side_effect=lambda store: store), \
                mock.patch.object(release.win_job.Job, "assign",
                                  return_value=False):
            with self.assertRaises(release.StageFailure) as caught:
                runner.execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "job_assignment_failed")
        self.assertFalse(marker.exists(), "user code ran before Job assignment")
        self.assertTrue((fixture.run_root / "failure.json").is_file())
        failure = json.loads((fixture.run_root / "failure.json").read_text(
            encoding="utf-8"))
        self.assertEqual(failure["code"], "job_assignment_failed")
        self.assertTrue(any(fixture.claim_store.glob("claim-*.json")))

    def test_release_runner_refuses_unproven_zero_receipt(self):
        from tests.tools.test_real_benchmark_release import Fixture

        fixture = Fixture()
        self.addCleanup(fixture.cleanup)
        fixture.write_plan_files()
        receipt = {
            "exit": 0, "timed_out": False, "cancelled": False, "refused": False,
            "launch_ok": True, "membership_verified": True, "resume_ok": True,
            "job_assigned": True, "owned_zero": False,
            "active_processes_after": 1, "seconds": 0.1,
            "log": str(fixture.tmp / "fake.log"),
        }
        runner = release.ReleaseRunner(
            fixture.root, claim_store=fixture.claim_store)
        fake_verified = {
            "canonical": {"dataset": "martine", "scene": "surgery_scissors",
                          "kind": "real_measured", "license": "CC-BY-4.0"},
            "record": {"record_sha256": "a" * 64},
        }
        with mock.patch.object(release, "preflight",
                               return_value={"decision": "pass", "failed": [],
                                             "preflight_sha256": "d" * 64}), \
                mock.patch.object(release.admission, "verify_record",
                                  return_value=fake_verified), \
                mock.patch.object(release.workflow, "check_real_claim_store",
                                  side_effect=lambda store: store), \
                mock.patch.object(release.win_job, "run_bounded",
                                  return_value=receipt):
            with self.assertRaises(release.StageFailure) as caught:
                runner.execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "child_tree_not_owned_zero")
        self.assertTrue((fixture.run_root / "failure.json").is_file())

    def test_release_runner_refuses_unverified_membership_receipt(self):
        from tests.tools.test_real_benchmark_release import Fixture

        fixture = Fixture()
        self.addCleanup(fixture.cleanup)
        fixture.write_plan_files()
        receipt = {
            "exit": 0, "timed_out": False, "cancelled": False, "refused": False,
            "launch_ok": False, "membership_verified": False, "resume_ok": False,
            "job_assigned": True, "owned_zero": False,
            "active_processes_after": None, "seconds": 0.1,
            "log": str(fixture.tmp / "fake.log"),
        }
        runner = release.ReleaseRunner(
            fixture.root, claim_store=fixture.claim_store)
        fake_verified = {
            "canonical": {"dataset": "martine", "scene": "surgery_scissors",
                          "kind": "real_measured", "license": "CC-BY-4.0"},
            "record": {"record_sha256": "a" * 64},
        }
        with mock.patch.object(release, "preflight",
                               return_value={"decision": "pass", "failed": [],
                                             "preflight_sha256": "d" * 64}), \
                mock.patch.object(release.admission, "verify_record",
                                  return_value=fake_verified), \
                mock.patch.object(release.workflow, "check_real_claim_store",
                                  side_effect=lambda store: store), \
                mock.patch.object(release.win_job, "run_bounded",
                                  return_value=receipt):
            with self.assertRaises(release.StageFailure) as caught:
                runner.execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "child_ownership_unverified")
        self.assertTrue((fixture.run_root / "failure.json").is_file())

    def test_release_runner_interrupt_writes_fail_closed_failure(self):
        from tests.tools.test_real_benchmark_release import Fixture

        fixture = Fixture()
        self.addCleanup(fixture.cleanup)
        fixture.write_plan_files()
        runner = release.ReleaseRunner(
            fixture.root, claim_store=fixture.claim_store)
        interrupt = KeyboardInterrupt()
        interrupt.win_job_result = {
            "interrupted": True, "owned_zero": True,
            "active_processes_after": 0, "launch_ok": True,
            "membership_verified": True,
        }
        fake_verified = {
            "canonical": {"dataset": "martine", "scene": "surgery_scissors",
                          "kind": "real_measured", "license": "CC-BY-4.0"},
            "record": {"record_sha256": "a" * 64},
        }
        with mock.patch.object(release, "preflight",
                               return_value={"decision": "pass", "failed": [],
                                             "preflight_sha256": "d" * 64}), \
                mock.patch.object(release.admission, "verify_record",
                                  return_value=fake_verified), \
                mock.patch.object(release.workflow, "check_real_claim_store",
                                  side_effect=lambda store: store), \
                mock.patch.object(release.win_job, "run_bounded",
                                  side_effect=interrupt):
            with self.assertRaises(KeyboardInterrupt):
                runner.execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        failure = json.loads((fixture.run_root / "failure.json").read_text(
            encoding="utf-8"))
        self.assertEqual(failure["code"], "stage_interrupted")
        self.assertTrue(failure["details"]["no_orphan"]["owned_zero"])
        self.assertTrue(any(fixture.claim_store.glob("claim-*.json")))

    def test_release_runner_cancel_writes_failure_and_keeps_claim(self):
        from tests.tools.test_real_benchmark_release import Fixture

        fixture = Fixture()
        self.addCleanup(fixture.cleanup)
        fixture.write_plan_files()
        receipt = {
            "exit": 124, "timed_out": False, "cancelled": True, "refused": False,
            "launch_ok": True, "membership_verified": True, "resume_ok": True,
            "job_assigned": True, "owned_zero": True,
            "active_processes_after": 0, "seconds": 0.1,
            "log": str(fixture.tmp / "fake.log"),
        }
        runner = release.ReleaseRunner(
            fixture.root, claim_store=fixture.claim_store)
        fake_verified = {
            "canonical": {"dataset": "martine", "scene": "surgery_scissors",
                          "kind": "real_measured", "license": "CC-BY-4.0"},
            "record": {"record_sha256": "a" * 64},
        }
        with mock.patch.object(release, "preflight",
                               return_value={"decision": "pass", "failed": [],
                                             "preflight_sha256": "d" * 64}), \
                mock.patch.object(release.admission, "verify_record",
                                  return_value=fake_verified), \
                mock.patch.object(release.workflow, "check_real_claim_store",
                                  side_effect=lambda store: store), \
                mock.patch.object(release.win_job, "run_bounded",
                                  return_value=receipt):
            with self.assertRaises(release.StageFailure) as caught:
                runner.execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "stage_cancelled")
        failure = json.loads((fixture.run_root / "failure.json").read_text(
            encoding="utf-8"))
        self.assertEqual(failure["code"], "stage_cancelled")
        self.assertTrue(any(fixture.claim_store.glob("claim-*.json")))

    def test_release_runner_timeout_writes_failure_and_keeps_claim(self):
        from tests.tools.test_real_benchmark_release import Fixture

        fixture = Fixture()
        self.addCleanup(fixture.cleanup)
        fixture.write_plan_files()
        calls = []

        def timed_out(command, log, phase):
            calls.append(phase)
            return {"exit": 124, "timed_out": True, "seconds": 1.0}

        runner = release.ReleaseRunner(
            fixture.root, claim_store=fixture.claim_store, command_runner=timed_out)
        fake_verified = {
            "canonical": {"dataset": "martine", "scene": "surgery_scissors",
                          "kind": "real_measured", "license": "CC-BY-4.0"},
            "record": {"record_sha256": "a" * 64},
        }
        with mock.patch.object(release, "preflight",
                               return_value={"decision": "pass", "failed": [],
                                             "preflight_sha256": "d" * 64}), \
                mock.patch.object(release.admission, "verify_record",
                                  return_value=fake_verified), \
                mock.patch.object(release.workflow, "check_real_claim_store",
                                  side_effect=lambda store: store):
            with self.assertRaises(release.StageFailure) as caught:
                runner.execute(
                    enabled=True,
                    enablement_path=fixture.root / "plan" / "release-enablement.json")
        self.assertEqual(caught.exception.code, "stage_timeout")
        self.assertEqual(calls, ["cpu_align"])
        self.assertTrue((fixture.run_root / "failure.json").is_file())
        failure = json.loads((fixture.run_root / "failure.json").read_text(encoding="utf-8"))
        self.assertEqual(failure["code"], "stage_timeout")
        self.assertTrue(any(fixture.claim_store.glob("claim-*.json")))


if __name__ == "__main__":
    unittest.main(verbosity=2)
