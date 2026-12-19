#!/usr/bin/env python3
"""Self-tests for tools/test_speed.py (stdlib unittest; ctest is stubbed).

The stub answers the three native-ctest shapes the tool uses:
--show-only=json-v1 (inventory), -N (listing), and the verified run.
No native test, build or device workload executes here; actual-ctest
proof lives in the mission evidence (harmless script fixture).

Run:  python tests/tool/test_speed_tests.py
"""

from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import sys
import tempfile
import types
import unittest
from pathlib import Path
from unittest import mock

REPO = Path(__file__).resolve().parents[2]
_spec = importlib.util.spec_from_file_location("test_speed", REPO / "tools" / "test_speed.py")
ts = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ts
_spec.loader.exec_module(ts)

# (name, labels) — mirrors the real inventory shapes that matter here.
FIXTURE = [
    ("arcmesh_smoke", []),
    ("arcmesh_gpu_conversion", ["app"]),       # host-only despite the name
    ("arcmesh_sweep", ["geometry"]),
    ("arcmesh_atlas", ["texture"]),
    ("arcmesh_bake", ["texture"]),
    ("arcmesh_sfm", ["sfm"]),                  # recorded-slow trio:
    ("arcmesh_camera_recovery_acceptance", ["app"]),
    ("arcmesh_photos_workflow_acceptance", ["app"]),
    ("arcmesh_fail", ["geometry"]),
    ("arcmesh_skip", ["geometry"]),
    ("arcmesh_gpu_runtime", ["gpu"]),          # GPU-labelled: never runs here
]
CPU_NAMES = [n for n, lab in FIXTURE if "gpu" not in lab]
SLOW = ["arcmesh_camera_recovery_acceptance", "arcmesh_photos_workflow_acceptance", "arcmesh_sfm"]


def json_text(entries):
    return json.dumps({"tests": [
        {"name": n, "properties": [{"name": "LABELS", "value": lab}] if lab else []}
        for n, lab in entries]})


def listing(names):
    lines = ["Test project x"]
    lines += ["  Test #%d: %s" % (i, n) for i, n in enumerate(names, 1)]
    lines.append("Total Tests: %d" % len(names))
    return "\n".join(lines) + "\n"


def pattern_names(cmd):
    pat = cmd[cmd.index("-R") + 1]
    return pat[2:-2].split("|") if pat.startswith("^(") else []


class FixtureCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.build = Path(self._tmp.name) / "build"
        self.build.mkdir()

    def make_fake(self, *, run_rc=0, statuses=None, summary_out=None,
                  filtered_listing=None, full_listing=None, json_entries=None,
                  json_rc=0):
        """Returns (fake, calls). statuses: name->status for the run call."""
        calls = []

        def fake(cmd, **kw):
            calls.append(list(cmd))
            if "--show-only=json-v1" in cmd:
                body = json.dumps({"tests": []}) if json_rc else json_text(
                    FIXTURE if json_entries is None else json_entries)
                return types.SimpleNamespace(
                    returncode=json_rc, stdout=body, stderr="boom" if json_rc else "")
            if "-N" in cmd:
                if "-R" in cmd:
                    names = pattern_names(cmd) if filtered_listing is None else filtered_listing
                else:
                    names = [n for n, _ in FIXTURE] if full_listing is None else full_listing
                return types.SimpleNamespace(returncode=0, stdout=listing(names), stderr="")
            intended = pattern_names(cmd)
            st_map = statuses or {}
            lines = []
            for i, n in enumerate(intended, 1):
                st = st_map.get(n, "Passed")
                lines.append("%d/%d Test #%d: %s .... %s 0.01 sec"
                             % (i, len(intended), i, n, st))
            total = len(intended) if summary_out is None else summary_out
            failed = sum(1 for n in intended if st_map.get(n, "Passed") != "Passed")
            passed_pct = 100 if failed == 0 else int(100 * (len(intended) - failed) / max(len(intended), 1))
            lines.append("%d%% tests passed, %d tests failed out of %d"
                         % (passed_pct, failed, total))
            return types.SimpleNamespace(returncode=run_rc, stdout="\n".join(lines) + "\n", stderr="")

        return fake, calls

    def run_tool(self, *extra, fake=None, calls_box=None):
        argv = ["--build-dir", str(self.build), "--json", *extra]
        fake, calls = fake, []
        if fake is None:
            fake, calls = self.make_fake()
        out = io.StringIO()
        with mock.patch.object(ts.subprocess, "run", fake):
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
                code = ts.main(argv)
        if calls_box is not None:
            calls_box.extend(calls if fake is not None and calls_box is not None else [])
        raw = out.getvalue()
        data = json.loads(raw) if raw.lstrip().startswith("{") else {}
        return code, data, calls

    def run_calls(self, calls):
        return [c for c in calls if "-N" not in c and "--show-only=json-v1" not in c]


class TestSelection(FixtureCase):
    def test_focused_excludes_gpu_and_slow_keeps_host_only(self):
        code, d, _ = self.run_tool()
        self.assertEqual(code, 0, d)
        self.assertEqual(d["gpu_labelled_not_run"], ["arcmesh_gpu_runtime"])
        self.assertEqual(sorted(d["excluded_recorded_slow"]), sorted(SLOW))
        self.assertIn("arcmesh_gpu_conversion", d["selected"])
        self.assertNotIn("arcmesh_sfm", d["selected"])
        self.assertFalse(d["coverage"]["full_cpu_suite"])

    def test_integration_is_full_cpu_suite(self):
        code, d, _ = self.run_tool("--profile", "integration")
        self.assertEqual(code, 0, d)
        self.assertEqual(sorted(d["selected"]), sorted(CPU_NAMES))
        self.assertTrue(d["coverage"]["full_cpu_suite"], d["coverage"])

    def test_filtered_integration_is_truthfully_not_full(self):
        code, d, _ = self.run_tool("--profile", "integration", "--labels", "texture")
        self.assertEqual(code, 0, d)
        self.assertFalse(d["coverage"]["full_cpu_suite"])
        self.assertIn("NOT the full CPU suite", d["coverage"]["note"])

    def test_explicit_slow_name_and_include_slow(self):
        code, d, _ = self.run_tool("--name", "arcmesh_sfm")
        self.assertEqual(d["selected"], ["arcmesh_sfm"])
        code, d, _ = self.run_tool("--include-slow")
        self.assertIn("arcmesh_sfm", d["selected"])

    def test_gpu_name_refused_in_run_no_execution(self):
        fake, calls = self.make_fake()
        code, _, _ = self.run_tool("--run", "--name", "arcmesh_gpu_runtime", fake=fake)
        self.assertEqual(code, ts.EXIT_EMPTY)
        self.assertEqual(self.run_calls(calls), [])

    def test_mixed_explicit_request_refused_whole(self):
        # Parent repro: GPU + valid-slow + unknown in one request must
        # refuse everything (exit 2), in dry-run and run modes alike.
        for extra in ([], ["--run"]):
            with self.subTest(extra=extra):
                fake, calls = self.make_fake()
                code, d, _ = self.run_tool(
                    *extra, "--name", "arcmesh_gpu_runtime",
                    "--name", "arcmesh_sfm", "--name", "unknown_missing", fake=fake)
                self.assertEqual(code, ts.EXIT_EMPTY)
                self.assertTrue(d["request_refused"])
                reasons = {u["name"]: u["reason"] for u in d["explicit_unfulfilled"]}
                self.assertIn("GPU-labelled", reasons["arcmesh_gpu_runtime"])
                self.assertIn("not in this build dir's inventory", reasons["unknown_missing"])
                self.assertNotIn("arcmesh_sfm", reasons)  # itself fulfillable
                self.assertEqual(self.run_calls(calls), [])

    def test_explicit_name_filtered_out_refuses(self):
        code, d, _ = self.run_tool("--name", "arcmesh_sweep", "--labels", "texture")
        self.assertEqual(code, ts.EXIT_EMPTY)
        self.assertEqual(d["explicit_unfulfilled"][0]["name"], "arcmesh_sweep")
        self.assertIn("--labels", d["explicit_unfulfilled"][0]["reason"])

    def test_run_mode_does_not_drop_warnings(self):
        # Timing-incomplete note must reach stderr in run mode too.
        log = Path(self._tmp.name) / "partial.log"
        log.write_text(" 1/1 Test #4: arcmesh_atlas .... Passed 1.00 sec\n", encoding="utf-8")
        fake, _ = self.make_fake()
        err = io.StringIO()
        with mock.patch.object(ts.subprocess, "run", fake):
            with contextlib.redirect_stdout(io.StringIO()), \
                    contextlib.redirect_stderr(err):
                code = ts.main(["--build-dir", str(self.build), "--run",
                                "--labels", "texture", "--timing-log", str(log)])
        self.assertEqual(code, 0)
        self.assertIn("timing log incomplete", err.getvalue())

    def test_no_gpu_or_stale_bypass_or_quick_flags_exist(self):
        for bad in (["--include-gpu"], ["--allow-stale"], ["--profile", "quick"]):
            with self.subTest(bad=bad), self.assertRaises(SystemExit) as cm:
                with contextlib.redirect_stderr(io.StringIO()):
                    ts.main(["--build-dir", str(self.build), *bad])
            self.assertEqual(cm.exception.code, ts.EXIT_CONFIG)


class TestVerifiedRun(FixtureCase):
    def test_success_and_ctest_enforced_label_exclusion(self):
        fake, calls = self.make_fake()
        code, _, _ = self.run_tool("--run", "--labels", "texture", fake=fake)
        self.assertEqual(code, 0)
        runs = self.run_calls(calls)
        self.assertEqual(len(runs), 1)
        for cmd in calls:
            if "-N" in cmd and "-R" in cmd or "--output-on-failure" in cmd:
                self.assertIn("-LE", cmd)
                self.assertEqual(cmd[cmd.index("-LE") + 1], "^(gpu)$")
        self.assertIn("^(" , runs[0][runs[0].index("-R") + 1])

    def test_failure_propagates(self):
        fake, _ = self.make_fake(run_rc=8, statuses={"arcmesh_fail": "***Failed"})
        code, _, _ = self.run_tool("--run", "--name", "arcmesh_fail", fake=fake)
        self.assertEqual(code, 8)

    def test_skipped_is_failure_despite_ctest_exit_0(self):
        # Real ctest: Skipped tests still exit 0 with "100% passed" summary.
        fake, _ = self.make_fake(run_rc=0, statuses={"arcmesh_skip": "***Skipped"})
        code, _, _ = self.run_tool("--run", "--name", "arcmesh_skip", fake=fake)
        self.assertEqual(code, ts.EXIT_STALE)

    def test_not_run_is_failure(self):
        fake, _ = self.make_fake(run_rc=0, statuses={"arcmesh_sweep": "***Not Run"})
        code, _, _ = self.run_tool("--run", "--name", "arcmesh_sweep", fake=fake)
        self.assertEqual(code, ts.EXIT_STALE)

    def test_summary_total_mismatch_fails_closed(self):
        fake, _ = self.make_fake(run_rc=0, summary_out=1)
        code, _, _ = self.run_tool("--run", "--labels", "texture", fake=fake)
        self.assertEqual(code, ts.EXIT_STALE)

    def test_prelist_mismatch_never_runs(self):
        fake, calls = self.make_fake(filtered_listing=["arcmesh_atlas"])
        code, _, _ = self.run_tool("--run", "--labels", "texture", fake=fake)
        self.assertEqual(code, ts.EXIT_STALE)
        self.assertEqual(self.run_calls(calls), [])

    def test_prelist_empty_exit2_never_runs(self):
        fake, calls = self.make_fake(filtered_listing=[])
        code, _, _ = self.run_tool("--run", "--labels", "texture", fake=fake)
        self.assertEqual(code, ts.EXIT_EMPTY)
        self.assertEqual(self.run_calls(calls), [])

    def test_inventory_mismatch_refuses_run(self):
        fake, calls = self.make_fake(full_listing=[n for n, _ in FIXTURE if n != "arcmesh_bake"])
        code, _, _ = self.run_tool("--run", "--labels", "texture", fake=fake)
        self.assertEqual(code, ts.EXIT_STALE)
        self.assertEqual(self.run_calls(calls), [])

    def test_empty_selection_never_runs(self):
        fake, calls = self.make_fake()
        code, _, _ = self.run_tool("--run", "--match", "nomatch_xyz", fake=fake)
        self.assertEqual(code, ts.EXIT_EMPTY)
        self.assertEqual(self.run_calls(calls), [])


class TestInputs(FixtureCase):
    def timing_file(self, text):
        p = Path(self._tmp.name) / "timing.log"
        p.write_text(text, encoding="utf-8")
        return p

    def test_timing_extra_names_refuse_run_warn_dry(self):
        log = self.timing_file(
            " 1/2 Test #1: arcmesh_atlas .... Passed 1.00 sec\n"
            " 2/2 Test #2: arcmesh_ghost .... Passed 1.00 sec\n")
        fake, calls = self.make_fake()
        code, _, _ = self.run_tool("--run", "--timing-log", str(log), fake=fake)
        self.assertEqual(code, ts.EXIT_STALE)
        self.assertEqual(self.run_calls(calls), [])
        code, d, _ = self.run_tool("--timing-log", str(log))
        self.assertEqual(code, 0, d)
        self.assertTrue(any("arcmesh_ghost" in p for p in d["problems"]))

    def test_timing_incomplete_is_estimate_flag_not_coverage(self):
        log = self.timing_file(" 1/1 Test #4: arcmesh_atlas .... Passed 1.50 sec\n")
        code, d, _ = self.run_tool("--profile", "integration", "--timing-log", str(log))
        self.assertEqual(code, 0, d)
        self.assertFalse(d["estimate"]["estimate_complete"])
        self.assertEqual(d["estimate"]["selected_unknown_time"], len(CPU_NAMES) - 1)
        self.assertTrue(d["coverage"]["full_cpu_suite"])  # separate axis

    def test_timing_complete_math(self):
        lines = []
        for i, n in enumerate(CPU_NAMES, 1):
            lines.append(" %d/%d Test #%d: %s .... Passed 2.00 sec" % (i, len(CPU_NAMES), i, n))
        log = self.timing_file("\n".join(lines) + "\n")
        code, d, _ = self.run_tool("--timing-log", str(log))
        self.assertEqual(code, 0, d)
        self.assertTrue(d["estimate"]["estimate_complete"])
        full = 2.0 * len(CPU_NAMES)
        self.assertAlmostEqual(d["estimate"]["full_cpu_seconds_known"], full)
        self.assertAlmostEqual(d["estimate"]["saving_seconds"], 2.0 * len(SLOW))

    def test_duplicate_inventory_names_refuse_run(self):
        dup = FIXTURE + [FIXTURE[3]]
        fake, calls = self.make_fake(json_entries=dup)
        code, _, _ = self.run_tool("--run", "--labels", "texture", fake=fake)
        self.assertEqual(code, ts.EXIT_STALE)
        self.assertEqual(self.run_calls(calls), [])

    def test_unreadable_inventory_exit3(self):
        fake, _ = self.make_fake(json_rc=1)
        code, _, _ = self.run_tool(fake=fake)
        self.assertEqual(code, ts.EXIT_STALE)

    def test_bad_regex_and_missing_build_dir(self):
        code, _, _ = self.run_tool("--match", "([bad")
        self.assertEqual(code, ts.EXIT_CONFIG)
        with self.assertRaises(SystemExit) as cm:
            with contextlib.redirect_stderr(io.StringIO()):
                ts.main([])
        self.assertEqual(cm.exception.code, ts.EXIT_CONFIG)


class TestLanes(FixtureCase):
    def test_lpt_plan_longest_first_deterministic(self):
        code, d, _ = self.run_tool("--profile", "integration", "--lanes", "3")
        self.assertEqual(code, 0, d)
        plan = d["lane_plan"]
        self.assertEqual(plan[0]["tests"][0], "arcmesh_photos_workflow_acceptance")
        self.assertEqual(plan[1]["tests"][0], "arcmesh_camera_recovery_acceptance")
        self.assertEqual(plan[2]["tests"][0], "arcmesh_sfm")
        flat = [n for lane in plan for n in lane["tests"]] + d["barrier_serial"]
        self.assertEqual(sorted(flat), sorted(CPU_NAMES))
        self.assertEqual(len(flat), len(set(flat)))  # partition, no duplicates
        code2, d2, _ = self.run_tool("--profile", "integration", "--lanes", "3")
        self.assertEqual(d["lane_plan"], d2["lane_plan"])  # deterministic

    def test_lane_run_verified_and_wall_manifest(self):
        manifest = Path(self._tmp.name) / "wall.json"
        fake, calls = self.make_fake()
        code, _, _ = self.run_tool("--run", "--lanes", "2", "--labels", "texture",
                                   "--wall-manifest", str(manifest), fake=fake)
        self.assertEqual(code, 0)
        self.assertTrue(manifest.is_file())
        m = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertTrue(m["verified"])
        self.assertEqual(m["exit_code"], 0)
        self.assertEqual(sorted(m["per_test"]), ["arcmesh_atlas", "arcmesh_bake"])
        self.assertEqual(m["per_test"]["arcmesh_atlas"]["status"], "Passed")
        self.assertAlmostEqual(m["per_test"]["arcmesh_atlas"]["seconds"], 0.01)
        self.assertTrue(all(g["kind"] == "lane" for g in m["groups"]))
        self.assertGreaterEqual(m["wall_s"], 0.0)

    def test_lane_failure_propagates_and_manifest_records(self):
        manifest = Path(self._tmp.name) / "wall-fail.json"
        fake, _ = self.make_fake(run_rc=8, statuses={"arcmesh_atlas": "***Failed"})
        code, _, _ = self.run_tool("--run", "--lanes", "2", "--labels", "texture",
                                   "--wall-manifest", str(manifest), fake=fake)
        self.assertEqual(code, 8)
        m = json.loads(manifest.read_text(encoding="utf-8"))
        self.assertFalse(m["verified"])
        self.assertEqual(m["exit_code"], 8)

    def test_manifest_refuses_overwrite_before_running(self):
        manifest = Path(self._tmp.name) / "wall.json"
        manifest.write_text("previous evidence\n", encoding="utf-8")
        fake, calls = self.make_fake()
        code, _, _ = self.run_tool("--run", "--lanes", "2", "--labels", "texture",
                                   "--wall-manifest", str(manifest), fake=fake)
        self.assertEqual(code, ts.EXIT_CONFIG)
        self.assertEqual(manifest.read_text(encoding="utf-8"), "previous evidence\n")
        self.assertEqual(self.run_calls(calls), [])

    def test_lanes_and_jobs_conflict_refused(self):
        code, _, _ = self.run_tool("--run", "--lanes", "2", "--jobs", "2")
        self.assertEqual(code, ts.EXIT_CONFIG)

    def test_parse_cores(self):
        self.assertEqual(ts.parse_cores("8-11"), [8, 9, 10, 11])
        self.assertEqual(ts.parse_cores("8,10"), [8, 10])
        self.assertEqual(ts.parse_cores(" 3 "), [3])
        for bad in ("", "banana", "8-", "8-999", "-1"):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                ts.parse_cores(bad)
        code, _, _ = self.run_tool("--cores", "banana")
        self.assertEqual(code, ts.EXIT_CONFIG)

    def test_plan_lanes_lock_and_run_serial(self):
        entries = [
            ts.Entry("a_lock1", resource_lock="shared"),
            ts.Entry("heavy", ),
            ts.Entry("b_lock2", resource_lock="shared"),
            ts.Entry("alone", run_serial=True),
            ts.Entry("light"),
        ]
        timings = {"heavy": 100.0, "a_lock1": 10.0, "b_lock2": 10.0,
                   "alone": 5.0, "light": 1.0}
        lanes, barrier, loads = ts.plan_lanes(entries, 2, "lpt", timings)
        self.assertEqual([e.name for e in barrier], ["alone"])
        lane_of = {e.name: i for i, lane in enumerate(lanes) for e in lane}
        self.assertEqual(lane_of["a_lock1"], lane_of["b_lock2"])  # lock co-located
        self.assertNotIn("alone", lane_of)
        self.assertEqual(lane_of["heavy"], 0)  # longest first on lane 0


if __name__ == "__main__":
    unittest.main(verbosity=2)
