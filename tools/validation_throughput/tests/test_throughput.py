#!/usr/bin/env python3
"""Synthetic scheduling tests for tools/validation_throughput/throughput.py.

These prove scheduling, evidence and refusal semantics on tiny CPU-only
sleep jobs.  They are NOT a production-speed claim for any real run.
Run:  python -m unittest discover -s tools/validation_throughput/tests -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import throughput as vt  # noqa: E402

SLEEP_CODE = (
    "import json,sys,time,pathlib;"
    "p=pathlib.Path(sys.argv[1]);t0=time.time();time.sleep(float(sys.argv[2]));"
    "p.write_text(json.dumps({'start':t0,'end':time.time()}));"
    "sys.exit(int(sys.argv[3]) if len(sys.argv)>3 else 0)"
)
COUNT_CODE = (
    "import sys,pathlib;"
    "p=pathlib.Path(sys.argv[1]);"
    "n=int(p.read_text()) if p.exists() else 0;"
    "p.write_text(str(n+1))"
)
PRINT_LINES_CODE = "import sys;[print(a) for a in sys.argv[2:]];sys.exit(int(sys.argv[1]))"
PRINT_ENV_CODE = (
    "import json,os,sys;"
    "print(json.dumps({k:os.environ.get(k) for k in sys.argv[1:]}))"
)
TOKEN_CODE = "import sys,time;time.sleep(0.15);print(sys.argv[1])"
AFFINITY_CODE = (
    "import ctypes,json;"
    "k=ctypes.windll.kernel32;pm=ctypes.c_size_t();sm=ctypes.c_size_t();"
    "k.GetProcessAffinityMask(ctypes.c_void_p(-1),ctypes.byref(pm),ctypes.byref(sm));"
    "print(json.dumps({'mask':pm.value,"
    "'priority':k.GetPriorityClass(ctypes.c_void_p(-1))}))"
)


def current_affinity_cpus() -> list[int]:
    """Logical CPUs in this test process's affinity mask (Windows)."""
    import ctypes
    pm, sm = ctypes.c_size_t(), ctypes.c_size_t()
    ok = ctypes.windll.kernel32.GetProcessAffinityMask(
        ctypes.c_void_p(-1), ctypes.byref(pm), ctypes.byref(sm))
    if not ok:
        raise unittest.SkipTest("GetProcessAffinityMask unavailable")
    return [i for i in range(sm.value.bit_length()) if pm.value & (1 << i)]


def sleep_job(jid: str, times: Path, secs: float, exit_code: int = 0, **kw) -> vt.Job:
    return vt.Job(id=jid, argv=[sys.executable, "-c", SLEEP_CODE, str(times), str(secs),
                                str(exit_code)], **kw)


def max_overlap(intervals: list[tuple[float, float]]) -> int:
    events = []
    for s, e in intervals:
        events.append((s, 1))
        events.append((e, -1))
    cur = best = 0
    for _, d in sorted(events, key=lambda x: (x[0], x[1])):  # ends (-1) before starts (+1)
        cur += d
        best = max(best, cur)
    return best


def read_times(path: Path) -> tuple[float, float]:
    d = json.loads(path.read_text())
    return float(d["start"]), float(d["end"])


class ThroughputTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory(prefix="arcmesh-vt-test-")
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def evidence(self, name: str) -> Path:
        return self.root / name

    def test_parallel_speedup_and_cpu_budget(self) -> None:
        times = [self.root / f"t{i}.json" for i in range(4)]
        jobs = [sleep_job(f"j{i}", times[i], 0.8) for i in range(4)]
        t0 = time.monotonic()
        summary = vt.run_jobs(jobs, self.evidence("ev-par"), max_cpu=2, stream=False)
        wall = time.monotonic() - t0
        self.assertEqual(summary["verdict"], "pass", summary)
        # Serial would be 4*0.8=3.2s of sleep alone; 2 lanes need ~1.6s + overhead.
        self.assertLess(wall, 3.0, f"expected parallel speedup, wall={wall:.2f}s")
        intervals = [read_times(p) for p in times]
        self.assertLessEqual(max_overlap(intervals), 2)
        self.assertGreaterEqual(max_overlap(intervals), 2)
        # Evidence: summary hash verifies, each receipt log hash verifies.
        ev = self.evidence("ev-par")
        expect = vt.sha256_bytes((ev / "summary.json").read_bytes())
        self.assertEqual((ev / "summary.sha256").read_text().split()[0], expect)
        for i in range(4):
            receipt = json.loads((ev / "jobs" / f"j{i}" / "receipt.json").read_text())
            self.assertEqual(receipt["status"], "passed")
            self.assertEqual(receipt["log_sha256"],
                             vt.sha256_file(ev / "jobs" / f"j{i}" / "log.txt"))

    def test_dependency_failure_keeps_independent_lane(self) -> None:
        jobs = [
            sleep_job("dep", self.root / "dep.json", 0.2, exit_code=3),
            sleep_job("child", self.root / "child.json", 0.1, deps=["dep"]),
            sleep_job("indep", self.root / "indep.json", 0.5),
        ]
        summary = vt.run_jobs(jobs, self.evidence("ev-dep"), max_cpu=2, stream=False)
        self.assertEqual(summary["verdict"], "fail")
        by_id = {j["id"]: j["status"] for j in summary["jobs"]}
        self.assertEqual(by_id["dep"], "failed")
        self.assertEqual(by_id["child"], "skipped_dependency_failed")
        self.assertEqual(by_id["indep"], "passed")
        self.assertFalse((self.root / "child.json").exists(), "dependent must not run")
        self.assertTrue((self.root / "indep.json").exists())

    def test_one_attempt_per_evidence_dir(self) -> None:
        counter = self.root / "counter.txt"
        job = vt.Job(id="once", argv=[sys.executable, "-c", COUNT_CODE, str(counter)])
        ev = self.evidence("ev-once")
        vt.run_jobs([job], ev, max_cpu=1, stream=False)
        with self.assertRaises(vt.Refusal) as ctx:
            vt.run_jobs([job], ev, max_cpu=1, stream=False)
        self.assertEqual(ctx.exception.code, "attempt_exists")
        self.assertEqual(counter.read_text(), "1", "job must execute exactly once")

    def test_gpu_resource_serializes_despite_cpu_budget(self) -> None:
        times = [self.root / f"g{i}.json" for i in range(2)]
        jobs = [sleep_job(f"g{i}", times[i], 0.6, resources=["gpu"]) for i in range(2)]
        summary = vt.run_jobs(jobs, self.evidence("ev-gpu"), max_cpu=2,
                              allow_gpu=True, stream=False)
        self.assertEqual(summary["verdict"], "pass")
        self.assertEqual(max_overlap([read_times(p) for p in times]), 1)
        leases = list((self.root / "vt-leases").glob("*.lease.json")) if (self.root / "vt-leases").exists() else []
        self.assertEqual(leases, [], "leases must be released after the run")

    def test_exclusive_job_runs_alone(self) -> None:
        jobs = [
            sleep_job("excl", self.root / "excl.json", 0.5, exclusive=True),
            sleep_job("norm", self.root / "norm.json", 0.5),
        ]
        vt.run_jobs(jobs, self.evidence("ev-excl"), max_cpu=2, stream=False)
        a, b = read_times(self.root / "excl.json"), read_times(self.root / "norm.json")
        self.assertTrue(a[1] <= b[0] + 1e-6 or b[1] <= a[0] + 1e-6,
                        f"exclusive job overlapped: {a} vs {b}")

    def test_fail_fast_cancels_pending(self) -> None:
        jobs = [
            sleep_job("boom", self.root / "boom.json", 0.2, exit_code=1),
            sleep_job("long", self.root / "long.json", 5.0),
        ]
        t0 = time.monotonic()
        summary = vt.run_jobs(jobs, self.evidence("ev-ff"), max_cpu=1,
                              fail_fast=True, stream=False)
        self.assertLess(time.monotonic() - t0, 3.0)
        by_id = {j["id"]: j["status"] for j in summary["jobs"]}
        self.assertEqual(by_id["boom"], "failed")
        self.assertEqual(by_id["long"], "cancelled_not_started")

    def test_preflight_refusals(self) -> None:
        with self.assertRaises(vt.Refusal) as ctx:
            vt.run_jobs([sleep_job("heavy", self.root / "h.json", 0.1, weight=3)],
                        self.evidence("ev-heavy"), max_cpu=2, stream=False)
        self.assertEqual(ctx.exception.code, "weight_over_budget")
        with self.assertRaises(vt.Refusal) as ctx:
            vt.run_jobs([sleep_job("gpuw", self.root / "g.json", 0.1, resources=["gpu"])],
                        self.evidence("ev-gpurefuse"), max_cpu=2, stream=False)
        self.assertEqual(ctx.exception.code, "gpu_not_allowed")

    def test_ctest_sharding_balances_without_durations(self) -> None:
        # Regression: unknown durations must round-robin across shards, and
        # known durations must LPT-balance the long tests onto different shards.
        names = ["arcmesh_image", "arcmesh_geometry", "arcmesh_sweep", "arcmesh_patchmatch"]
        props = {n: {"labels": ["geometry"], "run_serial": False, "timeout": 60} for n in names}
        jobs = vt.ctest_jobs(self.root, names, props, {}, max_cpu=2, allow_gpu=False)
        self.assertEqual(len(jobs), 2)
        self.assertTrue(all(j.argv[4].startswith("^(") for j in jobs))
        durations = {"arcmesh_patchmatch": 51.0, "arcmesh_sweep": 50.0,
                     "arcmesh_image": 0.1, "arcmesh_geometry": 0.1}
        jobs = vt.ctest_jobs(self.root, names, props, durations, max_cpu=2, allow_gpu=False)
        self.assertEqual(len(jobs), 2)
        self.assertIn("arcmesh_patchmatch", jobs[0].argv[4])
        self.assertIn("arcmesh_sweep", jobs[1].argv[4])

    def test_parse_ctest_artifacts_and_simulate(self) -> None:
        build = self.root / "build"
        build.mkdir()
        (build / "CTestTestfile.cmake").write_text(
            'set_tests_properties([=[arcmesh_a]=] PROPERTIES LABELS "geometry" TIMEOUT "60")\n'
            'set_tests_properties([=[arcmesh_gpu_x]=] PROPERTIES LABELS "gpu" RUN_SERIAL "TRUE" TIMEOUT "300")\n',
            encoding="utf-8")
        log = self.root / "LastTest.log"
        log.write_text(
            "1/2 Test: arcmesh_a\n"
            "Test time =   10.00 sec\n"
            "Test Passed.\n"
            "2/2 Test: arcmesh_gpu_x\n"
            "Test time =   99.00 sec\n"
            "Test Failed.\n", encoding="utf-8")
        props = vt.parse_test_properties(build)
        self.assertEqual(props["arcmesh_a"]["labels"], ["geometry"])
        self.assertEqual(props["arcmesh_a"]["timeout"], 60)
        self.assertTrue(props["arcmesh_gpu_x"]["run_serial"])
        rows = vt.parse_ctest_log(log)
        self.assertEqual([(r["name"], r["seconds"], r["status"]) for r in rows],
                         [("arcmesh_a", 10.0, "passed"), ("arcmesh_gpu_x", 99.0, "failed")])
        sim = vt.simulate([("a", 10.0), ("b", 10.0), ("c", 10.0), ("d", 10.0)], {}, max_cpu=2)
        self.assertEqual(sim["serial_seconds"], 40.0)
        self.assertEqual(sim["estimated_makespan_seconds"], 20.0)
        self.assertEqual(sim["theoretical_floor_seconds"], 20.0)

    # ---- hardening: timeouts, selection integrity, env, evidence ----

    def test_shard_outer_timeout_is_sum_not_max(self) -> None:
        # Regression: max+300 could kill a shard of individually-valid tests.
        # Property-less member contributes the assumed default (600 here).
        names = ["t_a", "t_b", "t_c"]
        props = {"t_a": {"labels": [], "run_serial": False, "timeout": 100},
                 "t_b": {"labels": [], "run_serial": False, "timeout": 200},
                 "t_c": {"labels": [], "run_serial": False, "timeout": None}}
        jobs = vt.ctest_jobs(self.root, names, props, {}, max_cpu=1, allow_gpu=False,
                             known_tests=set(names))
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0].timeout_s, 100 + 200 + 600 + vt.SHARD_GRACE_S)
        self.assertEqual(jobs[0].member_timeouts, {"t_a": 100, "t_b": 200, "t_c": 600})
        self.assertNotIn("--timeout", jobs[0].argv)  # property semantics untouched
        jobs = vt.ctest_jobs(self.root, names, props, {}, max_cpu=1, allow_gpu=False,
                             known_tests=set(names), default_test_timeout=10)
        self.assertEqual(jobs[0].timeout_s, 100 + 200 + 10 + vt.SHARD_GRACE_S)
        self.assertEqual(sorted(jobs[0].members), names)

    def test_ctest_jobs_refusals(self) -> None:
        base = {"labels": [], "run_serial": False, "timeout": 60}
        for bad_timeout, code in [(0, "timeout_property_invalid"),
                                  (-5, "timeout_property_invalid"),
                                  ("invalid:abc", "timeout_property_invalid")]:
            props = {"t": {**base, "timeout": bad_timeout}}
            with self.assertRaises(vt.Refusal) as ctx:
                vt.ctest_jobs(self.root, ["t"], props, {}, max_cpu=1, allow_gpu=False)
            self.assertEqual(ctx.exception.code, code)
        with self.assertRaises(vt.Refusal) as ctx:
            vt.ctest_jobs(self.root, [], {}, {}, max_cpu=1, allow_gpu=False)
        self.assertEqual(ctx.exception.code, "ctest_selection_empty")
        with self.assertRaises(vt.Refusal) as ctx:
            vt.ctest_jobs(self.root, ["t", "t"], {"t": base}, {}, max_cpu=1, allow_gpu=False)
        self.assertEqual(ctx.exception.code, "ctest_selection_duplicate")
        with self.assertRaises(vt.Refusal) as ctx:
            vt.ctest_jobs(self.root, ["ghost"], {"t": base}, {}, max_cpu=1,
                          allow_gpu=False, known_tests={"t"})
        self.assertEqual(ctx.exception.code, "test_unparsed")

    def test_parse_discovery_names_integrity(self) -> None:
        text = ("Test project x\n"
                "  Test  #1: alpha\n"
                "  Test  #2: my test\n"
                "Total Tests: 2\n")
        self.assertEqual(vt.parse_discovery_names(text), ["alpha", "my test"])
        with self.assertRaises(vt.Refusal) as ctx:
            vt.parse_discovery_names(text.replace("2\n", "3\n", 1).replace("Total Tests: 2", "Total Tests: 3"))
        self.assertEqual(ctx.exception.code, "ctest_discovery_truncated")
        with self.assertRaises(vt.Refusal) as ctx:
            vt.parse_discovery_names("Test #1: a\nTest #2: a\nTotal Tests: 2\n")
        self.assertEqual(ctx.exception.code, "ctest_discovery_duplicate")

    def test_parse_ctest_run_log_and_verify(self) -> None:
        text = "\n".join([
            "1/6 Test #1: ok_test .........   Passed    0.01 sec",
            "2/6 Test #2: fail_test .......***Failed    0.02 sec",
            "3/6 Test #3: slow_test .......***Timeout  65.00 sec",
            "4/6 Test #4: boom_test .......Exit code 0xc0000135",
            "5/6 Test #5: skip_test .......***Skipped   0.00 sec",
            "6/6 Test #6: gone_test .......***Not Run   0.00 sec",
        ])
        rows = vt.parse_ctest_run_log(text)
        self.assertEqual([(r["name"], r["status"]) for r in rows], [
            ("ok_test", "passed"), ("fail_test", "failed"), ("slow_test", "timeout"),
            ("boom_test", "exception"), ("skip_test", "skipped"), ("gone_test", "not_run")])
        ok_text = "\n".join([
            "1/2 Test #1: ok_test .........   Passed    0.01 sec",
            "2/2 Test #2: skip_test .......***Skipped   0.00 sec",
        ])
        ver = vt.verify_ctest_log(ok_text, ["ok_test", "skip_test"])
        self.assertTrue(ver["ok"])  # pass/skipped members, exact set
        ver = vt.verify_ctest_log(text, ["ok_test", "missing_test"])
        self.assertFalse(ver["ok"])
        self.assertEqual(ver["missing"], ["missing_test"])
        self.assertIn("fail_test", ver["unexpected"])
        self.assertEqual(ver["bad_status"], [])  # bad statuses of unexpected tests don't leak in
        ver_all = vt.verify_ctest_log(text, ["ok_test", "fail_test", "slow_test",
                                             "boom_test", "skip_test", "gone_test"])
        self.assertFalse(ver_all["ok"])
        self.assertEqual({b["name"] for b in ver_all["bad_status"]},
                         {"fail_test", "slow_test", "boom_test", "gone_test"})
        dup = vt.verify_ctest_log(text + "\n1/6 Test #1: ok_test .......   Passed    0.01 sec",
                                  ["ok_test", "fail_test", "slow_test", "boom_test",
                                   "skip_test", "gone_test"])
        self.assertEqual(dup["duplicates"], ["ok_test"])
        self.assertFalse(dup["ok"])

    def test_decide_status_fail_closed(self) -> None:
        self.assertEqual(vt.decide_status({"exit": 0, "owned_zero": True}, False), "passed")
        self.assertEqual(vt.decide_status({"exit": 0, "owned_zero": None}, False), "passed")
        self.assertEqual(vt.decide_status({"exit": 0, "owned_zero": False}, False), "refused")
        self.assertEqual(vt.decide_status({"exit": 0, "launch_ok": False}, False), "refused")
        self.assertEqual(vt.decide_status({"exit": 0, "timed_out": True}, False), "timed_out")
        self.assertEqual(vt.decide_status({"exit": 3}, False), "failed")
        self.assertEqual(vt.decide_status({"exit": 124, "cancelled": True}, True), "cancelled")

    def fake_ctest_job(self, jid: str, lines: list[str], exit_code: int = 0) -> vt.Job:
        return vt.Job(id=jid, argv=[sys.executable, "-c", PRINT_LINES_CODE,
                                    str(exit_code), *lines],
                      kind="ctest", members=["alpha", "beta"],
                      member_timeouts={"alpha": 60, "beta": 60})

    def test_ctest_kind_blocks_false_success(self) -> None:
        # Exit 0 but beta never ran: must fail, not pass.
        job = self.fake_ctest_job("shard", ["1/2 Test #1: alpha .........   Passed    0.01 sec"])
        summary = vt.run_jobs([job], self.evidence("ev-false-ok"), max_cpu=1, stream=False)
        self.assertEqual(summary["verdict"], "fail")
        receipt = json.loads((self.evidence("ev-false-ok") / "jobs/shard/receipt.json").read_text())
        self.assertEqual(receipt["status"], "failed")
        self.assertTrue(receipt["verification_failed"])
        self.assertEqual(receipt["ctest_verification"]["missing"], ["beta"])
        # Complete, all-pass shard still passes.
        job2 = self.fake_ctest_job("shard", [
            "1/2 Test #1: alpha ...........   Passed    0.01 sec",
            "2/2 Test #2: beta ............   Passed    0.02 sec"])
        summary2 = vt.run_jobs([job2], self.evidence("ev-true-ok"), max_cpu=1, stream=False)
        self.assertEqual(summary2["verdict"], "pass")
        receipt2 = json.loads((self.evidence("ev-true-ok") / "jobs/shard/receipt.json").read_text())
        self.assertTrue(receipt2["ctest_verification"]["ok"])

    def test_inherited_env_capped_and_gpu_scrubbed(self) -> None:
        keys = ["OMP_NUM_THREADS", "CTEST_PARALLEL_LEVEL", "MAKEFLAGS", "ONEAPI_DEVICE_SELECTOR"]
        job = vt.Job(id="envprobe", argv=[sys.executable, "-c", PRINT_ENV_CODE, *keys],
                     weight=1)
        with mock.patch.dict(os.environ, {"OMP_NUM_THREADS": "32",
                                          "CTEST_PARALLEL_LEVEL": "16",
                                          "MAKEFLAGS": "-j8",
                                          "ONEAPI_DEVICE_SELECTOR": "level_zero:*"}):
            summary = vt.run_jobs([job], self.evidence("ev-env"), max_cpu=1, stream=False)
        self.assertEqual(summary["verdict"], "pass")
        ev = self.evidence("ev-env")
        seen = json.loads((ev / "jobs/envprobe/log.txt").read_text().strip().splitlines()[-1])
        self.assertEqual(seen["OMP_NUM_THREADS"], "1")
        self.assertEqual(seen["CTEST_PARALLEL_LEVEL"], "1")
        self.assertIsNone(seen["ONEAPI_DEVICE_SELECTOR"])
        self.assertIn("-j1", seen["MAKEFLAGS"])
        self.assertNotIn("-j8", seen["MAKEFLAGS"])
        receipt = json.loads((ev / "jobs/envprobe/receipt.json").read_text())
        self.assertEqual(receipt["env_caps"]["OMP_NUM_THREADS"], "1")
        self.assertIn("ONEAPI_DEVICE_SELECTOR", receipt["env_scrubbed"])
        self.assertTrue(receipt["makeflags_clamped"])

    def test_explicit_overbooking_refused(self) -> None:
        def code_of(job: vt.Job) -> str:
            with self.assertRaises(vt.Refusal) as ctx:
                vt.validate_jobs([job], max_cpu=2, allow_gpu=False)
            return ctx.exception.code
        self.assertEqual(code_of(sleep_job("j", self.root / "x.json", 0.1,
                                           env={"OMP_NUM_THREADS": "8"})), "env_thread_overbooked")
        self.assertEqual(code_of(sleep_job("j", self.root / "x.json", 0.1,
                                           env={"ONEAPI_DEVICE_SELECTOR": "level_zero:*"})),
                         "gpu_env_forbidden")
        self.assertEqual(code_of(vt.Job(id="j", argv=["cmake", "--build", ".", "--parallel", "8"])),
                         "parallel_overbooked")
        self.assertEqual(code_of(vt.Job(id="j", argv=["cmake", "--build", ".", "--parallel"])),
                         "parallel_unbounded")
        self.assertEqual(code_of(vt.Job(id="j", argv=["arcmesh", "reconstruct", "--device", "gpu"])),
                         "gpu_undeclared")
        self.assertEqual(code_of(vt.Job(id="j", argv=["ctest", "-j"])), "parallel_unbounded")

    def test_concurrent_evidence_integrity(self) -> None:
        jobs = [vt.Job(id=f"c{i}", argv=[sys.executable, "-c", TOKEN_CODE, f"tok{i}"])
                for i in range(6)]
        ev = self.evidence("ev-conc")
        summary = vt.run_jobs(jobs, ev, max_cpu=2, stream=False)
        self.assertEqual(summary["verdict"], "pass")
        self.assertEqual(sum(summary["counts"].values()), 6)
        self.assertEqual(sorted(j["id"] for j in summary["jobs"]), [f"c{i}" for i in range(6)])
        for i in range(6):
            log = ev / "jobs" / f"c{i}" / "log.txt"
            receipt = json.loads((ev / "jobs" / f"c{i}" / "receipt.json").read_text())
            self.assertEqual(receipt["log_sha256"], vt.sha256_file(log))
            lines = log.read_text(errors="replace").splitlines()
            self.assertEqual(sum(1 for ln in lines if ln.strip() == f"tok{i}"), 1)

    def test_priority_and_cpus_refusals(self) -> None:
        if os.name != "nt":
            self.skipTest("priority/cpus are Windows Job runner features")
        cpus = current_affinity_cpus()
        cpu = cpus[0]

        def code_of(job: vt.Job) -> str:
            try:
                vt.validate_jobs([job], max_cpu=2, allow_gpu=False)
            except vt.Refusal as exc:
                return exc.code
            return ""

        for bad_priority in ("high", "realtime", "above_normal", "urgent"):
            self.assertEqual(
                code_of(sleep_job("j", self.root / "x.json", 0.1, priority=bad_priority)),
                "priority_invalid", bad_priority)
        self.assertEqual(code_of(sleep_job("j", self.root / "x.json", 0.1, weight=2,
                                           cpus=[cpu])),
                         "cpu_weight_mismatch")
        self.assertEqual(code_of(sleep_job("j", self.root / "x.json", 0.1, weight=2,
                                           cpus=[cpu, cpu])),
                         "cpus_duplicate")
        self.assertEqual(code_of(sleep_job("j", self.root / "x.json", 0.1,
                                           cpus=[os.cpu_count()])),
                         "cpus_invalid")
        self.assertEqual(code_of(sleep_job("j", self.root / "x.json", 0.1, cpus=["0"])),
                         "cpus_invalid")
        # Declared reservations matching the weight validate clean; empty
        # priority (inherit) is the default everywhere.
        vt.validate_jobs([sleep_job("j", self.root / "x.json", 0.1, priority="normal",
                                    cpus=[cpu])], max_cpu=2, allow_gpu=False)
        vt.validate_jobs([sleep_job("j", self.root / "x.json", 0.1,
                                    priority="below_normal", cpus=[cpu])],
                         max_cpu=2, allow_gpu=False)
        vt.validate_jobs([sleep_job("j", self.root / "x.json", 0.1)],
                         max_cpu=2, allow_gpu=False)

    def test_cpu_reservation_serializes_and_applies(self) -> None:
        if os.name != "nt":
            self.skipTest("priority/cpus are Windows Job runner features")
        cpu = current_affinity_cpus()[0]
        probe = vt.Job(id="probe", argv=[sys.executable, "-c", AFFINITY_CODE],
                       weight=1, cpus=[cpu], priority="below_normal")
        summary = vt.run_jobs([probe], self.evidence("ev-cpuprobe"), max_cpu=1,
                              stream=False)
        self.assertEqual(summary["verdict"], "pass", summary)
        ev = self.evidence("ev-cpuprobe")
        seen = json.loads((ev / "jobs/probe/log.txt").read_text().strip().splitlines()[-1])
        self.assertEqual(seen["mask"], 1 << cpu)
        self.assertEqual(seen["priority"], vt.PRIORITY_CLASSES["below_normal"])
        receipt = json.loads((ev / "jobs/probe/receipt.json").read_text())
        self.assertEqual(receipt["declared_cpus"], [cpu])
        self.assertEqual(receipt["declared_priority"], "below_normal")
        self.assertEqual(receipt["affinity_mask"], 1 << cpu)
        self.assertEqual(receipt["priority_class"], vt.PRIORITY_CLASSES["below_normal"])
        # Two jobs reserving the same CPU serialize despite a 2-CPU budget.
        times = [self.root / f"c{i}.json" for i in range(2)]
        jobs = [sleep_job(f"c{i}", times[i], 0.6, cpus=[cpu]) for i in range(2)]
        summary = vt.run_jobs(jobs, self.evidence("ev-cpuser"), max_cpu=2, stream=False)
        self.assertEqual(summary["verdict"], "pass", summary)
        self.assertEqual(max_overlap([read_times(p) for p in times]), 1)

    def test_affinity_broadening_refused_before_first_action(self) -> None:
        if os.name != "nt":
            self.skipTest("priority/cpus are Windows Job runner features")
        import ctypes
        pm, sm = ctypes.c_size_t(), ctypes.c_size_t()
        ok = ctypes.windll.kernel32.GetProcessAffinityMask(
            ctypes.c_void_p(-1), ctypes.byref(pm), ctypes.byref(sm))
        if not ok:
            self.skipTest("GetProcessAffinityMask unavailable")
        outside = [i for i in range(sm.value.bit_length())
                   if not (pm.value & (1 << i)) and i < (os.cpu_count() or 0)]
        if not outside:
            self.skipTest("process affinity already covers every logical processor")
        marker = self.root / "broadened-marker.txt"
        job = vt.Job(id="broaden",
                     argv=[sys.executable, "-c",
                           "import pathlib,sys;pathlib.Path(sys.argv[1]).write_text('ran')",
                           str(marker)],
                     weight=1, cpus=[outside[0]])
        summary = vt.run_jobs([job], self.evidence("ev-broaden"), max_cpu=1,
                              stream=False)
        self.assertEqual(summary["verdict"], "fail", summary)
        self.assertFalse(marker.exists(),
                         "user code ran on affinity the launcher never granted")
        receipt = json.loads(
            (self.evidence("ev-broaden") / "jobs/broaden/receipt.json").read_text())
        self.assertEqual(receipt["status"], "refused")
        self.assertEqual(receipt["refusal_code"], "affinity_broadening_refused")

    def test_ctest_supervisor_label_is_serial_with_reserve(self) -> None:
        names = ["arcmesh_supervisor", "t_normal"]
        props = {
            "arcmesh_supervisor": {"labels": ["supervisor"], "run_serial": False,
                                   "timeout": 180},
            "t_normal": {"labels": ["sfm"], "run_serial": False, "timeout": 60},
        }
        jobs = vt.ctest_jobs(self.root, names, props, {}, max_cpu=2, allow_gpu=False,
                             known_tests=set(names))
        serial = next(j for j in jobs if "arcmesh_supervisor" in j.members)
        self.assertTrue(serial.exclusive, "supervisor-labelled test must run exclusive")
        self.assertEqual(serial.id, "ctest-serial")
        self.assertEqual(serial.cpus, [])
        # Default preserves the launcher's scheduling: priority inherited
        # (empty), never silently raised to normal.
        self.assertTrue(all(j.priority == "" for j in jobs),
                        "ctest shards inherit launcher priority by default")
        # Explicit opt-in is declared on every shard and receipted.
        jobs = vt.ctest_jobs(self.root, names, props, {}, max_cpu=2, allow_gpu=False,
                             known_tests=set(names), priority="normal")
        self.assertTrue(all(j.priority == "normal" for j in jobs))
        with self.assertRaises(vt.Refusal) as ctx:
            vt.ctest_jobs(self.root, names, props, {}, max_cpu=2, allow_gpu=False,
                          known_tests=set(names), priority="high")
        self.assertEqual(ctx.exception.code, "priority_invalid")
        if os.name == "nt":
            cpu = current_affinity_cpus()[0]
            jobs = vt.ctest_jobs(self.root, names, props, {}, max_cpu=2, allow_gpu=False,
                                 known_tests=set(names), reserve_cpus=[cpu])
            serial = next(j for j in jobs if "arcmesh_supervisor" in j.members)
            self.assertEqual(serial.cpus, [cpu])
            self.assertEqual(serial.weight, 1)
            with self.assertRaises(vt.Refusal) as ctx:
                vt.ctest_jobs(self.root, ["t_normal"], props, {}, max_cpu=2,
                              allow_gpu=False, known_tests=set(names),
                              reserve_cpus=[cpu])
            self.assertEqual(ctx.exception.code, "reserve_cpus_unused")
            with self.assertRaises(vt.Refusal) as ctx:
                vt.ctest_jobs(self.root, names, props, {}, max_cpu=1, allow_gpu=False,
                              known_tests=set(names),
                              reserve_cpus=current_affinity_cpus()[:2]
                              if len(current_affinity_cpus()) >= 2 else [cpu, cpu])
            self.assertIn(ctx.exception.code,
                          ("reserve_cpus_over_budget", "reserve_cpus_invalid"))

    def test_property_parsing_extensions(self) -> None:
        build = self.root / "build2"
        build.mkdir()
        (build / "CTestTestfile.cmake").write_text(
            'add_test([=[plain]=] "x")\n'
            'add_test(NAME named COMMAND "x")\n'
            'set_property(TEST plain PROPERTY LABELS "geometry;fast")\n'
            'set_tests_properties([=[named]=] PROPERTIES TIMEOUT "abc")\n',
            encoding="utf-8")
        self.assertEqual(vt.parse_test_universe(build), {"plain", "named"})
        props = vt.parse_test_properties(build)
        self.assertEqual(props["plain"]["labels"], ["geometry", "fast"])
        self.assertEqual(props["named"]["timeout"], "invalid:abc")


if __name__ == "__main__":
    unittest.main()
