#!/usr/bin/env python3
"""CPU-only focused CTest runner for ARC Mesh developers (lean, native-ctest).

Everything inventory-shaped is asked from CTest itself
(`ctest --show-only=json-v1`, `ctest -N`); this tool adds only selection,
verified execution and truthful reporting on top. There is deliberately:

* no GPU path — no option includes GPU-labelled tests, every ctest
  invocation that could run tests carries `-LE gpu`, and a GPU-labelled
  test named by the user is refused before anything executes;
* no `--allow-stale` — `--run` refuses (exit 3) on any known inventory or
  timing mismatch; execution is verified twice (exact `ctest -N` set
  before, per-test Passed status + summary total after), so a zero-test
  or skipped-test ctest "success" can never pass;
* no quick profile — it silently equalled `focused` without a timing log.
  Use `--labels`/`--name` for a tighter loop.
* no partial explicit requests — every `--name` must be fulfilled
  (GPU-labelled, unknown, or filtered-out names refuse the whole request
  with per-name reasons, exit 2, in dry-run and run modes alike; warnings
  are printed in run mode too, never dropped).

Profiles: `focused` (default) = all CPU tests except the recorded-slow
trio below; `integration` = every CPU test in this build dir (the
`ctest -LE gpu` set). Coverage claims are relative to this build dir's
CTest inventory, which is the execution truth; keeping the build
configured is the build system's job, not re-derived here.

Dry-run (list + estimate) is the default; nothing runs without --run.
Exit codes: 0 ok, 2 empty selection (ctest never runs tests),
3 stale/malformed/incomplete input or unverifiable execution,
4 usage/configuration error, otherwise ctest's exit code under --run.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

EXIT_OK = 0
EXIT_EMPTY = 2
EXIT_STALE = 3
EXIT_CONFIG = 4

# Recorded 2026-12-18 (full CPU suite ~2088 s serial on the final build):
# photos_workflow 1517 s, camera_recovery 291 s, sfm 156 s; the remaining
# 42 tests summed ~114 s (Docs/07_validation/cpu-acceleration/RESULT.md
# per-test table for the same shapes). Dated recorded data, used only for
# scheduling/estimates when no --timing-log is supplied; refresh by
# recording a fresh log (see Docs/09_roadmap/developer-fast-loop.md).
# The split names (photos positive/negative, sfm shards) are the same work
# re-registered by CMake; their estimates sum to the recorded totals and
# are scheduling estimates only, never coverage claims.
SLOW_RECORDED = {
    "arcmesh_photos_workflow_acceptance": 1517.0,
    "arcmesh_photos_positive_acceptance": 1253.0,
    "arcmesh_photos_negative_acceptance": 264.0,
    "arcmesh_camera_recovery_acceptance": 291.0,
    "arcmesh_sfm": 156.0,
    "arcmesh_sfm_endtoend": 91.0,
    "arcmesh_sfm_graph_growth": 71.0,
}
# Mid-size recorded times (same source), for lane balancing only.
RECORDED_MID = {
    "arcmesh_supervisor": 2.8,
    "arcmesh_albedo_recovery": 17.3,
    "arcmesh_sweep": 24.6,
    "arcmesh_patchmatch": 29.0,
    "arcmesh_exact_consensus": 24.5,
    "arcmesh_reconstruct_budget": 6.8,
    "arcmesh_reconstruct_reuse": 11.5,
    "arcmesh_sfm_fast_rest": 7.0,
}
RECORDED_TIMES = {**SLOW_RECORDED, **RECORDED_MID}
UNKNOWN_TIME_ESTIMATE_S = 1.0


@dataclass
class Entry:
    name: str
    labels: list[str] = field(default_factory=list)
    processors: int = 1
    resource_lock: str = ""
    run_serial: bool = False

    @property
    def is_gpu(self) -> bool:
        return "gpu" in self.labels


def _ctest_cmd(args, *extra):
    cmd = [shutil.which("ctest"), "--test-dir", str(args.build_dir)]
    if args.config:
        cmd += ["-C", args.config]
    return cmd + list(extra)


def load_inventory(args) -> tuple[dict[str, Entry], list[str]]:
    """Native inventory: ctest --show-only=json-v1 cross-checked with ctest -N."""
    problems: list[str] = []
    proc = subprocess.run(_ctest_cmd(args, "--show-only=json-v1"),
                          capture_output=True, text=True, timeout=300)
    if proc.returncode != 0:
        return {}, ["ctest --show-only=json-v1 failed (exit %s): %s"
                    % (proc.returncode, (proc.stderr or proc.stdout).strip()[:300])]
    try:
        data = json.loads(proc.stdout[proc.stdout.index("{"):])
        tests = data["tests"]
    except Exception as exc:  # malformed native output: fail closed
        return {}, ["cannot parse ctest --show-only=json-v1 output: %s" % exc]
    entries: dict[str, Entry] = {}
    for t in tests:
        name = t["name"]
        if name in entries:
            problems.append("duplicate test %s in ctest inventory" % name)
            continue
        labels: list[str] = []
        processors = 1
        resource_lock = ""
        run_serial = False
        for prop in t.get("properties", []):
            pname, pvalue = prop.get("name"), prop.get("value")
            if pname == "LABELS":
                labels = [str(x) for x in pvalue] if isinstance(pvalue, list) else [str(pvalue)]
            elif pname == "PROCESSORS":
                try:
                    processors = max(1, int(pvalue))
                except (TypeError, ValueError):
                    problems.append("test %s has unparsable PROCESSORS %r" % (name, pvalue))
            elif pname == "RESOURCE_LOCK":
                resource_lock = ";".join(str(x) for x in pvalue) if isinstance(pvalue, list) else str(pvalue)
            elif pname == "RUN_SERIAL":
                run_serial = pvalue is True or str(pvalue).upper() == "TRUE"
        entries[name] = Entry(name=name, labels=labels, processors=processors,
                              resource_lock=resource_lock, run_serial=run_serial)
    if not entries:
        problems.append("ctest inventory is empty (wrong or unconfigured build dir?)")
        return entries, problems
    listed_proc = subprocess.run(_ctest_cmd(args, "-N"),
                                 capture_output=True, text=True, timeout=300)
    if listed_proc.returncode != 0:
        problems.append("ctest -N cross-check failed (exit %s)" % listed_proc.returncode)
    else:
        listed = parse_listing(listed_proc.stdout + listed_proc.stderr)
        if set(listed) != set(entries):
            problems.append(
                "ctest inventory mismatch: json-v1 vs `ctest -N` differ "
                "(only json: %s; only -N: %s)"
                % (sorted(set(entries) - set(listed)) or "-",
                   sorted(set(listed) - set(entries)) or "-"))
    return entries, problems


def parse_listing(text: str) -> list[str]:
    names = re.findall(r"Test\s+#\d+:\s+(\S+)", text)
    out: list[str] = []
    for n in names:
        if n not in out:
            out.append(n)
    return out


_TIMING_RE = re.compile(
    r"Test\s+#\d+:\s+(\S+).*?"
    r"(\*\*\*Failed|\*\*\*Timeout|\*\*\*Not Run|\*\*\*Skipped|Passed|Failed|Timeout|Not Run|Skipped)"
    r".*?(\d+(?:\.\d+)?)\s*sec\b")


def parse_timing_log(path: Path) -> dict[str, float]:
    times: dict[str, float] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = _TIMING_RE.search(line)
        if m:
            times[m.group(1)] = float(m.group(3))
    return times


def select(entries: dict[str, Entry], args):
    """Returns (selected, gpu_names, excluded_slow, notes, unfulfilled). CPU only."""
    notes: list[str] = []
    gpu_names = sorted(n for n, e in entries.items() if e.is_gpu)
    cpu = [e for e in entries.values() if not e.is_gpu]
    explicit = set(args.name or [])
    want_labels = set(args.labels or [])
    drop_labels = set(args.exclude_labels or [])
    match_res = [re.compile(p) for p in (args.match or [])]
    exclude_res = [re.compile(p) for p in (args.exclude_match or [])]
    selected, excluded_slow = [], []
    for e in cpu:
        if explicit and e.name not in explicit:
            continue
        if want_labels and not (set(e.labels) & want_labels):
            continue
        if set(e.labels) & drop_labels:
            continue
        if match_res and not any(r.search(e.name) for r in match_res):
            continue
        if exclude_res and any(r.search(e.name) for r in exclude_res):
            continue
        if (args.profile == "focused" and not args.include_slow
                and e.name in SLOW_RECORDED and e.name not in explicit):
            excluded_slow.append(e.name)
            continue
        selected.append(e)
    # Explicit requests are all-or-nothing: every --name must be fulfilled,
    # otherwise the whole request is refused (mixed requests never run a
    # silent subset). Reasons are per-name, never dropped.
    selected_names = {e.name for e in selected}
    unfulfilled = []
    for name in dict.fromkeys(args.name or []):
        if name in selected_names:
            continue
        entry = entries.get(name)
        if entry is not None and entry.is_gpu:
            reason = ("GPU-labelled; this CPU-only tool cannot run it "
                      "(use native ctest under A770 authorization)")
        elif entry is None:
            reason = "not in this build dir's inventory"
        elif want_labels and not (set(entry.labels) & want_labels):
            reason = "excluded by --labels %s" % ",".join(sorted(want_labels))
        elif set(entry.labels) & drop_labels:
            reason = "excluded by --exclude-labels %s" % ",".join(sorted(set(entry.labels) & drop_labels))
        elif match_res and not any(r.search(name) for r in match_res):
            reason = "excluded by --match"
        elif exclude_res and any(r.search(name) for r in exclude_res):
            reason = "excluded by --exclude-match"
        else:
            reason = "not selected"
        unfulfilled.append({"name": name, "reason": reason})
    return selected, gpu_names, excluded_slow, notes, unfulfilled


def estimate(selected, cpu_names, timings):
    if timings is None:
        return {"basis": "no --timing-log supplied; no estimate",
                "estimate_complete": False, "selected_seconds_known": None,
                "full_cpu_seconds_known": None, "saving_seconds": None,
                "selected_unknown_time": len(selected),
                "full_cpu_unknown_time": len(cpu_names)}
    sel_known = sum(timings[e.name] for e in selected if e.name in timings)
    full_known = sum(timings[n] for n in cpu_names if n in timings)
    complete = (all(e.name in timings for e in selected)
                and all(n in timings for n in cpu_names))
    return {"basis": "serial sum of recorded times; build/overhead excluded; "
                     "-j>1 changes wall clock",
            "estimate_complete": complete,
            "selected_seconds_known": round(sel_known, 2),
            "full_cpu_seconds_known": round(full_known, 2),
            "saving_seconds": round(full_known - sel_known, 2),
            "selected_unknown_time": sum(1 for e in selected if e.name not in timings),
            "full_cpu_unknown_time": sum(1 for n in cpu_names if n not in timings)}


def coverage(selected_names, cpu_names):
    full = set(selected_names) == set(cpu_names)
    return {"full_cpu_suite": full,
            "basis": "ctest inventory of this build dir (native --show-only=json-v1)",
            "cpu_test_count": len(cpu_names),
            "selected_count": len(selected_names),
            "note": ("FULL CPU suite as configured in this build dir (%d tests)"
                     % len(cpu_names) if full else
                     "NOT the full CPU suite: selected %d of %d CPU tests as configured"
                     % (len(selected_names), len(cpu_names)))}


def recorded_time(name, timings):
    """Scheduling/estimate seconds for one test, or None if wholly unknown."""
    if timings and name in timings:
        return float(timings[name])
    return RECORDED_TIMES.get(name)


def plan_lanes(selected, lanes, schedule, timings):
    """Deterministic lane plan. Returns (lanes_entries, barrier_entries, loads).

    - RUN_SERIAL tests form a serial barrier phase (each runs alone, after
      the lanes), mirroring ctest semantics.
    - Tests sharing a RESOURCE_LOCK are fused into one item on one lane,
      so they can never overlap.
    - PROCESSORS>1 multiplies the item's load weight (slot occupancy).
    - `lpt` considers items longest-first; `inventory` in inventory order.
      Ties break by item name, placements by (load, lane index): the plan
      is a pure function of (selection, lanes, schedule, timings).
    """
    if lanes < 1:
        raise ValueError("lanes must be >= 1")
    barrier = [e for e in selected if e.run_serial]
    normal = [e for e in selected if not e.run_serial]
    items = []  # (sort_name, weight_s, [entries])
    lock_groups = {}
    for e in normal:
        if e.resource_lock:
            lock_groups.setdefault(e.resource_lock, []).append(e)
        else:
            t = recorded_time(e.name, timings) or UNKNOWN_TIME_ESTIMATE_S
            items.append((e.name, t * e.processors, [e]))
    for lock, group in lock_groups.items():
        weight = sum((recorded_time(e.name, timings) or UNKNOWN_TIME_ESTIMATE_S)
                     * e.processors for e in group)
        items.append((sorted(e.name for e in group)[0], weight, list(group)))
    if schedule == "lpt":
        items.sort(key=lambda it: (-it[1], it[0]))
    lane_entries = [[] for _ in range(lanes)]
    lane_loads = [0.0] * lanes
    for _name, weight, group in items:
        idx = min(range(lanes), key=lambda i: (lane_loads[i], i))
        if group and group[0].resource_lock:
            present = {e.name for e in lane_entries[idx]}
            lane_entries[idx].extend(e for e in group if e.name not in present)
        else:
            lane_entries[idx].extend(group)
        lane_loads[idx] += weight
    return lane_entries, barrier, lane_loads


def parse_cores(spec):
    """Parse '8-11' / '8,9,10,11' / '8' into a sorted unique core list."""
    cores = set()
    for part in str(spec).split(","):
        part = part.strip()
        if not part:
            raise ValueError("empty core item in %r" % spec)
        if "-" in part:
            lo, hi = part.split("-", 1)
            cores.update(range(int(lo), int(hi) + 1))
        else:
            cores.add(int(part))
    if not cores or min(cores) < 0 or max(cores) > 255:
        raise ValueError("cores out of range in %r" % spec)
    return sorted(cores)


def apply_process_pin(cores=None, priority=None):
    """Pin this process (children inherit on Windows); fail closed on error."""
    if sys.platform != "win32":
        raise RuntimeError("--cores/--priority are Windows-only")
    k = ctypes.windll.kernel32
    k.GetCurrentProcess.restype = ctypes.c_void_p
    k.SetProcessAffinityMask.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    k.SetProcessAffinityMask.restype = ctypes.c_bool
    k.SetPriorityClass.argtypes = [ctypes.c_void_p, ctypes.c_ulong]
    k.SetPriorityClass.restype = ctypes.c_bool
    h = k.GetCurrentProcess()
    info = {}
    if cores:
        mask = sum(1 << c for c in cores)
        if not k.SetProcessAffinityMask(h, mask):
            raise RuntimeError("SetProcessAffinityMask failed for cores %s" % cores)
        info["cores"] = list(cores)
    if priority:
        cls = {"normal": 0x20, "below-normal": 0x4000}[priority]
        if not k.SetPriorityClass(h, cls):
            raise RuntimeError("SetPriorityClass failed for %s" % priority)
        info["priority"] = priority
    return info


class _Parser(argparse.ArgumentParser):
    def error(self, message):
        self.print_usage(sys.stderr)
        print("error: %s" % message, file=sys.stderr)
        raise SystemExit(EXIT_CONFIG)


def build_parser():
    p = _Parser(description="CPU-only focused CTest runner (native ctest inventory)")
    p.add_argument("--build-dir", type=Path, required=True,
                   help="configured build dir containing the tests to run")
    p.add_argument("--config", help="ctest -C configuration (multi-config builds)")
    p.add_argument("--profile", choices=["focused", "integration"], default="focused")
    p.add_argument("--timing-log", type=Path, help="recorded ctest log for time estimates")
    p.add_argument("--name", action="append",
                   help="exact test name (repeatable; all-or-nothing)")
    p.add_argument("--match", action="append", help="name regex, repeatable (OR)")
    p.add_argument("--exclude-match", action="append", help="name regex to exclude, repeatable")
    p.add_argument("--labels", action="append", help="only this label, repeatable (OR)")
    p.add_argument("--exclude-labels", action="append", help="exclude this label, repeatable")
    p.add_argument("--include-slow", action="store_true",
                   help="keep the recorded-slow trio in the focused profile")
    p.add_argument("--jobs", type=int, default=1, help="ctest -j under --run (default serial)")
    p.add_argument("--lanes", type=int, default=0,
                   help="lane-parallel mode: partition the selection into N "
                        "deterministic lanes, each a serial ctest -j1 invocation "
                        "run concurrently (0=legacy single invocation, default)")
    p.add_argument("--schedule", choices=["lpt", "inventory"], default="lpt",
                   help="lane assignment order (default lpt: longest recorded first)")
    p.add_argument("--wall-manifest", type=Path,
                   help="write a complete-gate wall manifest JSON after a --run "
                        "(refuses to overwrite an existing file)")
    p.add_argument("--cores", help="pin this process tree to logical cores, e.g. 8-11 (Windows)")
    p.add_argument("--priority", choices=["normal", "below-normal"],
                   help="set this process tree's priority class (Windows; children inherit)")
    p.add_argument("--run", action="store_true", help="execute ctest (default: list only)")
    p.add_argument("--json", action="store_true", help="one JSON object instead of text")
    return p


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    if args.jobs < 1 or args.lanes < 0:
        print("error: --jobs must be >= 1 and --lanes >= 0", file=sys.stderr)
        return EXIT_CONFIG
    if args.lanes > 1 and args.jobs > 1:
        print("error: --lanes and --jobs>1 are alternative parallel modes; "
              "refusing to compose them", file=sys.stderr)
        return EXIT_CONFIG
    pin_info = {}
    if args.cores or args.priority:
        try:
            cores = parse_cores(args.cores) if args.cores else None
            pin_info = apply_process_pin(cores, args.priority)
        except Exception as exc:
            print("error: cannot apply --cores/--priority: %s" % exc, file=sys.stderr)
            return EXIT_CONFIG
    if args.wall_manifest and args.wall_manifest.exists():
        print("error: --wall-manifest already exists (refusing to overwrite): %s"
              % args.wall_manifest, file=sys.stderr)
        return EXIT_CONFIG
    if shutil.which("ctest") is None:
        print("error: ctest not found on PATH", file=sys.stderr)
        return EXIT_CONFIG
    try:
        for pat in (args.match or []) + (args.exclude_match or []):
            re.compile(pat)
    except re.error as exc:
        print("error: bad regex: %s" % exc, file=sys.stderr)
        return EXIT_CONFIG

    timings = None
    if args.timing_log:
        if not args.timing_log.is_file():
            print("error: --timing-log not found: %s" % args.timing_log, file=sys.stderr)
            return EXIT_CONFIG
        timings = parse_timing_log(args.timing_log)
        if not timings:
            print("error: no per-test times parsed from --timing-log %s" % args.timing_log,
                  file=sys.stderr)
            return EXIT_CONFIG

    entries, problems = load_inventory(args)
    if timings:
        extra = sorted(set(timings) - set(entries))
        if extra:
            problems.append("timing log names tests not in this inventory "
                            "(stale timings): %s" % ", ".join(extra))
    selected, gpu_names, excluded_slow, notes, unfulfilled = select(entries, args)
    cpu_names = [n for n, e in entries.items() if not e.is_gpu]
    est = estimate(selected, cpu_names, timings)
    cov = coverage([e.name for e in selected], cpu_names)
    if timings and not est["estimate_complete"]:
        notes.append("timing log incomplete for estimate: %d selected / %d CPU "
                     "tests have no recorded time (coverage claim unaffected)"
                     % (est["selected_unknown_time"], est["full_cpu_unknown_time"]))

    lane_entries, barrier_entries, lane_loads = ([], [], [])
    if args.lanes > 0:
        lane_entries, barrier_entries, lane_loads = plan_lanes(
            selected, args.lanes, args.schedule, timings)
        est = dict(est)
        est["lane_wall_estimate_s"] = round(max(lane_loads), 2) if lane_loads else None
        est["lane_estimate_basis"] = ("max lane load of recorded/estimated times; "
                                     "barrier phase and contention excluded")
    result = {"build_dir": str(args.build_dir), "profile": args.profile,
              "mode": "run" if args.run else "dry-run",
              "selected": [e.name for e in selected],
              "gpu_labelled_not_run": gpu_names,
              "excluded_recorded_slow": excluded_slow,
              "coverage": cov, "estimate": est,
              "lanes": args.lanes, "schedule": args.schedule if args.lanes > 0 else None,
              "lane_plan": [{"lane": i, "tests": [e.name for e in lane],
                             "estimated_load_s": round(lane_loads[i], 2)}
                            for i, lane in enumerate(lane_entries)],
              "barrier_serial": [e.name for e in barrier_entries],
              "pin": pin_info,
              "explicit_unfulfilled": unfulfilled,
              "request_refused": bool(unfulfilled),
              "problems": problems, "warnings": notes}

    def emit():
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print("coverage: %s" % cov["note"])
            for w in notes:
                print("warning: %s" % w)
            if gpu_names:
                print("GPU-labelled (never run by this CPU-only tool): %s"
                      % ", ".join(gpu_names))
            if excluded_slow:
                print("excluded recorded-slow: %s" % ", ".join(excluded_slow))
            print("selected %d: %s" % (len(selected), ", ".join(e.name for e in selected)))
            if args.lanes > 0:
                for i, lane in enumerate(lane_entries):
                    print("lane %d (%d tests, est %.2fs): %s"
                          % (i, len(lane), lane_loads[i], ", ".join(e.name for e in lane)))
                if barrier_entries:
                    print("barrier serial (%d): %s"
                          % (len(barrier_entries), ", ".join(e.name for e in barrier_entries)))
            if est["selected_seconds_known"] is not None:
                print("estimate (serial, recorded): selected %.2fs of %.2fs CPU; "
                      "saving %.2fs; complete=%s unknown selected=%d cpu=%d"
                      % (est["selected_seconds_known"], est["full_cpu_seconds_known"],
                         est["saving_seconds"], est["estimate_complete"],
                         est["selected_unknown_time"], est["full_cpu_unknown_time"]))

    # Fail closed: no execution (or claim) on known-bad input. Dry-run still
    # lists what was parsed, with problems as warnings; an empty/absent
    # inventory is always exit 3.
    if problems and (args.run or not entries):
        for prob in problems:
            print("INVENTORY: %s" % prob, file=sys.stderr)
        print("refusing: fix the inventory/timing inputs above (exit %d)" % EXIT_STALE,
              file=sys.stderr)
        return EXIT_STALE
    if not entries:
        return EXIT_STALE
    if unfulfilled:
        for u in unfulfilled:
            print("error: explicit --name request not fulfilled: %s (%s)"
                  % (u["name"], u["reason"]), file=sys.stderr)
        print("error: refusing the whole request (exit %d): explicit names are "
              "all-or-nothing; nothing was run" % EXIT_EMPTY, file=sys.stderr)
        if args.json:
            print(json.dumps(result, indent=2))
        else:
            print("request REFUSED (%d unfulfilled explicit name(s)); "
                  "no partial fulfilment" % len(unfulfilled))
            print("coverage: %s" % cov["note"])
        return EXIT_EMPTY
    if not selected:
        print("empty selection: filters matched no CPU tests; no test was run")
        print("coverage: %s" % cov["note"])
        for w in notes:
            print("warning: %s" % w)
        return EXIT_EMPTY
    if not args.run:
        for prob in problems:
            print("warning: inventory problem (dry-run only): %s" % prob, file=sys.stderr)
        emit()
        return EXIT_OK

    # Verified execution. Filters: anchored names AND label exclusion are
    # both handed to ctest; the set ctest will run is checked for every
    # group BEFORE anything executes.
    intended = [e.name for e in selected]
    if any(entries[n].is_gpu for n in intended):  # defensive; select() excludes
        print("error: GPU-labelled test in CPU selection; refusing", file=sys.stderr)
        return EXIT_STALE
    exclude_labels = ["gpu"] + [x for x in (args.exclude_labels or []) if x != "gpu"]
    print("coverage: %s" % cov["note"])
    for w in notes:  # warnings are never dropped in run mode
        print("warning: %s" % w, file=sys.stderr)

    def filters_for(names):
        return ["-R", "^(" + "|".join(re.escape(n) for n in names) + ")$",
                "-LE", "^(" + "|".join(re.escape(x) for x in exclude_labels) + ")$"]

    # Groups: legacy = one group of everything; lanes = one group per
    # nonempty lane, plus the RUN_SERIAL barrier group run last, alone.
    groups = []
    if args.lanes > 0:
        for i, lane in enumerate(lane_entries):
            if lane:
                groups.append({"kind": "lane", "index": i,
                               "names": [e.name for e in lane]})
        if barrier_entries:
            groups.append({"kind": "barrier", "index": None,
                           "names": [e.name for e in barrier_entries]})
    else:
        groups.append({"kind": "all", "index": None, "names": list(intended)})

    for g in groups:
        g["filters"] = filters_for(g["names"])
        listed_proc = subprocess.run(_ctest_cmd(args, "-N", *g["filters"]),
                                     capture_output=True, text=True, timeout=300)
        listed = parse_listing(listed_proc.stdout + listed_proc.stderr)
        g["prelist_error"] = None
        if listed_proc.returncode != 0 or not listed:
            g["prelist_error"] = (EXIT_EMPTY if listed_proc.returncode == 0
                                  else EXIT_STALE)
        elif set(listed) != set(g["names"]) or len(listed) != len(g["names"]):
            g["prelist_error"] = EXIT_STALE
            g["prelist_listed"] = sorted(listed)
    for g in groups:
        if g["prelist_error"] is not None:
            if g["prelist_error"] == EXIT_EMPTY and "prelist_listed" not in g:
                print("error: ctest -N verification shows zero/unreadable tests; "
                      "refusing to run (exit %d)" % g["prelist_error"], file=sys.stderr)
            else:
                print("error: ctest -N set %s != intended %s; refusing to run"
                      % (g.get("prelist_listed", []), sorted(g["names"])), file=sys.stderr)
            return g["prelist_error"]

    def run_group(g):
        jobs = args.jobs if g["kind"] == "all" else 1
        cmd = _ctest_cmd(args, "--output-on-failure",
                         *(["-j", str(jobs)] if jobs > 1 else []), *g["filters"])
        g["cmd"] = cmd
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        g["wall_s"] = time.perf_counter() - t0
        g["rc"] = proc.returncode
        g["stdout"] = proc.stdout or ""
        g["stderr"] = proc.stderr or ""
        text = g["stdout"] + g["stderr"]
        g["status"] = {}
        g["seconds"] = {}
        for line in text.splitlines():
            m = re.search(r"Test\s+#\d+:\s+(\S+)\s+\.+\s*(\*\*\*)?(Passed|Failed|Not Run|Skipped|Timeout)", line)
            if m:
                g["status"][m.group(1)] = m.group(3)
            tm = _TIMING_RE.search(line)
            if tm:
                g["seconds"][tm.group(1)] = float(tm.group(3))
        summary = re.search(r"(\d+)% tests passed, (\d+) tests failed out of (\d+)", text)
        g["summary_total"] = int(summary.group(3)) if summary else None
        return g

    started = datetime.now(timezone.utc)
    wall0 = time.perf_counter()
    lane_groups = [g for g in groups if g["kind"] != "barrier"]
    barrier_groups = [g for g in groups if g["kind"] == "barrier"]
    if len(lane_groups) > 1:
        with ThreadPoolExecutor(max_workers=len(lane_groups)) as pool:
            list(pool.map(run_group, lane_groups))
    else:
        for g in lane_groups:
            run_group(g)
    for g in barrier_groups:  # RUN_SERIAL: alone, after every lane finished
        run_group(g)
    wall_s = time.perf_counter() - wall0
    finished = datetime.now(timezone.utc)

    for g in groups:  # deterministic output order: lane, lane, ..., barrier
        label = "lane %s" % g["index"] if g["kind"] == "lane" else g["kind"]
        print("running [%s]: %s" % (label, " ".join(g["cmd"])))
        if g["stdout"]:
            sys.stdout.write(g["stdout"])
        if g["stderr"]:
            sys.stderr.write(g["stderr"])
    sys.stdout.flush()
    sys.stderr.flush()

    # Exit-code precedence, identical to the legacy path: a nonzero ctest
    # code propagates verbatim (first group in deterministic order); only
    # an all-zero set is then verified per-test Passed (ctest exits 0 even
    # for Skipped/Not Run, so status lines + summary total decide).
    exit_code = EXIT_OK
    verified = False
    for g in groups:
        if g["rc"] != 0:
            exit_code = g["rc"] if g["rc"] >= 0 else 1
            break
    if exit_code == EXIT_OK:
        bad = []
        mismatch = []
        for g in groups:
            bad.extend(n for n in g["names"] if g["status"].get(n) != "Passed")
            if g["summary_total"] != len(g["names"]):
                mismatch.append(g["kind"])
        if bad or mismatch:
            print("error: VERIFY FAILED: ctest exited 0 but not every verified test "
                  "Passed (non-passed: %s; summary mismatch groups: %s); refusing success"
                  % (bad or "-", mismatch or "-"), file=sys.stderr)
            exit_code = EXIT_STALE
        else:
            verified = True
            print("verified: all %d verified tests Passed" % len(intended))

    if args.wall_manifest:
        per_test = {}
        for g in groups:
            for n in g["names"]:
                per_test[n] = {"status": g["status"].get(n),
                               "seconds": g["seconds"].get(n),
                               "group": g["kind"], "group_index": g["index"]}
        manifest = {
            "schema": "arcmesh-test-speed-wall/v1",
            "build_dir": str(args.build_dir), "profile": args.profile,
            "started_utc": started.isoformat(), "finished_utc": finished.isoformat(),
            "wall_s": round(wall_s, 3), "exit_code": exit_code, "verified": verified,
            "coverage": cov, "pin": pin_info,
            "mode": {"lanes": args.lanes, "schedule": args.schedule if args.lanes else None,
                     "jobs": args.jobs if not args.lanes else 1},
            "groups": [{"kind": g["kind"], "index": g["index"], "tests": g["names"],
                        "rc": g["rc"], "wall_s": round(g["wall_s"], 3),
                        "summary_total": g["summary_total"],
                        "estimated_load_s": (round(lane_loads[g["index"]], 2)
                                             if g["kind"] == "lane" else None)}
                       for g in groups],
            "per_test": per_test,
            "selected_seconds_sum": round(sum(v["seconds"] for v in per_test.values()
                                                if v["seconds"] is not None), 3),
            "critical_path_s": round(max((g["wall_s"] for g in groups), default=0.0), 3),
        }
        try:
            with open(args.wall_manifest, "x", encoding="utf-8") as fh:
                json.dump(manifest, fh, indent=2)
                fh.write("\n")
        except OSError as exc:
            print("error: cannot write --wall-manifest %s: %s"
                  % (args.wall_manifest, exc), file=sys.stderr)
            return EXIT_STALE
        print("wall manifest: %s (wall %.3fs, critical path %.3fs)"
              % (args.wall_manifest, wall_s, manifest["critical_path_s"]))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
