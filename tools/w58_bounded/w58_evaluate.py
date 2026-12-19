#!/usr/bin/env python3
"""W58 prospective evaluator (single frozen run; dev mode for pre-freeze).

Modes:
  python tools/w58_bounded/w58_evaluate.py --list-gates [--dev]
  python tools/w58_bounded/w58_evaluate.py [--dev] --out-root <dir>

Prospective mode (default) uses fresh synthetic fields t1-t3, verifies
the frozen hashes in <out-root>/PREREGISTRATION.md before launching
anything (exit 4 untouched on mismatch), refuses to run twice into the
same out-root, and runs every arm exactly as predeclared. Dev mode uses
disjoint fields d1-d3 and requires --out-root under
D:/ARCMesh/W58-diag-* (it can never touch the prospective root).
No retries, no tuning: a failed gate is recorded as a failure.
Stage-forced deltas are computed inside this single run from the
none-arm reports by the frozen formulas in PREREGISTRATION.md:
  extract delta = LB_extract // 4
  orient  delta = LB_orient // 4
  whole-low cap = (peakAtLoadEnd + max(peakAtExtractEnd, peakAtValidateEnd)) // 2
"""
import argparse
import hashlib
import json
import pathlib
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[2]
GENEROUS = 8 * 1024 ** 3
WHOLE_OK = 512 * 1024 * 1024
RESERVE = 2 * 1024 * 1024
WARMUP_BYTES = 16 * 1024 * 1024
SENTINEL_PREFIX = b"W58-SENTINEL-"

FIELDS_PRO = ["t1", "t2", "t3"]
FIELDS_DEV = ["d1", "d2", "d3"]


def field_index(name, fields):
    return fields.index(name)


def arm_plan(fields):
    """Deterministic arm skeleton: (arm_name, field, kind, reps, extra_builder).

    kind drives gates. Delta/cap builders are resolved at runtime from
    the field's none_r1 report by frozen formulas.
    """
    arms = []
    for f in fields:
        arms.append((f"{f}_none", f, "none", 2))
        arms.append((f"{f}_whole", f, "whole_ok", 1))
        arms.append((f"{f}_extract_forced", f, "extract_forced", 3))
        arms.append((f"{f}_orient_forced", f, "orient_forced", 3))
        arms.append((f"{f}_warm_extract", f, "warm_extract", 2))
        arms.append((f"{f}_warm_orient", f, "warm_orient", 2))
        arms.append((f"{f}_warm_whole", f, "warm_whole", 1))
        arms.append((f"{f}_serialize_forced", f, "serialize_forced", 2))
    arms.append((f"{fields[2]}_whole_low", fields[2], "whole_low", 2))
    arms.append((f"{fields[1]}_obs_extract4m", fields[1], "obs_extract", 2))
    arms.append((f"{fields[1]}_obs_orient256k", fields[1], "obs_orient", 2))
    arms.append((f"{fields[0]}_fault_inject", fields[0], "fault", 1))
    return arms


def gates_for_plan(fields):
    names = ["global_source_hashes_match_preregistration", "global_runner_binary_present"]
    for base, f, kind, reps in arm_plan(fields):
        for r in range(1, reps + 1):
            a = f"{base}_r{r}"
            names += [
                f"{a}:launch_exit_expected",
                f"{a}:launch_pid_gone_and_counters",
                f"{a}:temp_absent",
                f"{a}:parent_peak_matches_worker_peak",
            ]
            if kind == "fault":
                names += [f"{a}:hardware_fault_distinct"]
                continue
            names += [f"{a}:zero_seh"]
            if kind in ("none", "whole_ok", "warm_whole"):
                names += [
                    f"{a}:code_ok",
                    f"{a}:hash_parity_vs_none",
                    f"{a}:audit_clean",
                    f"{a}:stage_limits",
                    f"{a}:job_owner_and_live_count",
                ]
                if kind in ("whole_ok", "warm_whole"):
                    names += [f"{a}:peak_within_whole_cap"]
            elif kind in ("extract_forced", "warm_extract"):
                names += [
                    f"{a}:code_cap_extract_preflight",
                    f"{a}:sentinel_intact",
                    f"{a}:stage_limit_exact",
                    f"{a}:lower_bound_justifies_refusal",
                    f"{a}:no_extraction_ran",
                ]
            elif kind in ("orient_forced", "warm_orient"):
                names += [
                    f"{a}:code_cap_orient_preflight",
                    f"{a}:sentinel_intact",
                    f"{a}:stage_limit_exact",
                    f"{a}:lower_bound_justifies_refusal",
                    f"{a}:extraction_actually_ran",
                ]
            elif kind == "serialize_forced":
                names += [
                    f"{a}:code_cap_serialize_preflight",
                    f"{a}:sentinel_intact",
                    f"{a}:stage_limit_exact",
                    f"{a}:lower_bound_justifies_refusal",
                    f"{a}:write_not_attempted",
                ]
            elif kind == "whole_low":
                names += [
                    f"{a}:code_cap_extract_or_validate",
                    f"{a}:sentinel_intact",
                    f"{a}:stage_limit_exact_whole_cap",
                    f"{a}:cap_between_load_and_extract_peaks",
                    f"{a}:peak_within_whole_cap",
                    f"{a}:job_owner_and_live_count",
                ]
            elif kind in ("obs_extract", "obs_orient"):
                names += [f"{a}:observation_disjunction_safe"]
            if kind in ("warm_extract", "warm_orient", "warm_whole"):
                names += [f"{a}:warmup_done"]
        if kind == "none":
            names.append(f"{f}_none_determinism_hash_equal")
    names.append("global_zero_unexpected_hardware_faults")
    return names


def sha256_file(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_preregistration(root):
    """Return (ok, detail). Parses '- <path> `<sha256>`' lines."""
    pre = root / "PREREGISTRATION.md"
    if not pre.exists():
        return False, f"missing {pre}"
    ok_all, details = True, []
    checked = 0
    for line in pre.read_text().splitlines():
        line = line.strip()
        if not line.startswith("- "):
            continue
        rest = line[2:]
        if "`" not in rest:
            continue
        path_part, sha = rest.split("`", 1)
        sha = sha.split("`", 1)[0].strip()
        path_part = path_part.strip()
        if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
            continue
        cand = pathlib.Path(path_part)
        if not cand.is_absolute():
            cand = REPO / path_part
        if not cand.exists():
            ok_all = False
            details.append(f"MISSING {path_part}")
            continue
        checked += 1
        got = sha256_file(cand)
        if got != sha:
            ok_all = False
            details.append(f"MISMATCH {path_part} frozen={sha} actual={got}")
    if checked == 0:
        return False, "no hash lines parsed from PREREGISTRATION.md"
    return ok_all, f"checked={checked} " + ("; ".join(details) if details else "all match")


class Evaluator:
    def __init__(self, dev, out_root, runner_exe):
        self.dev = dev
        self.root = pathlib.Path(out_root)
        self.results = self.root / "results"
        self.prospective = self.results / "prospective"
        self.logs = self.root / "logs"
        self.runner = pathlib.Path(runner_exe)
        self.fields = FIELDS_DEV if dev else FIELDS_PRO
        self.gates = []  # dicts name/pass/detail
        self.arms = {}   # arm_full_name -> record
        self.none_report = {}  # field -> report dict
        self.none_hash = {}

    def gate(self, name, ok, detail=""):
        self.gates.append({"name": name, "pass": bool(ok), "detail": str(detail)[:500]})

    def run_arm(self, full_name, field, kind, extra_args, sentinel=True):
        out_ply = self.prospective / f"{full_name}.ply"
        report = self.prospective / f"{full_name}.report.json"
        launch = self.prospective / f"{full_name}.launch.json"
        sentinel_bytes = SENTINEL_PREFIX + full_name.encode() + b"\n"
        if sentinel:
            out_ply.write_bytes(sentinel_bytes)
        cmd = [str(self.runner), "launch", "--name", full_name,
               "--synthetic", field, "--min-weight", "1.1", "--orient", "1",
               "--out", str(out_ply), "--report", str(report),
               "--launch-report", str(launch)] + extra_args
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.time() - t0
        (self.logs / f"{full_name}.stdout.txt").write_text(
            proc.stdout + proc.stderr, newline="\n")
        rep = json.loads(report.read_text()) if report.exists() else {}
        lau = json.loads(launch.read_text()) if launch.exists() else {}
        rec = {"name": full_name, "field": field, "kind": kind,
               "exit_code": proc.returncode, "elapsed_s": round(elapsed, 3),
               "report": rep, "launch": lau,
               "temp_exists": pathlib.Path(str(out_ply) + ".w58tmp").exists(),
               "sentinel_intact": out_ply.exists() and out_ply.read_bytes() == sentinel_bytes,
               "ply_sha256": sha256_file(out_ply) if out_ply.exists() else None}
        self.arms[full_name] = rec
        return rec

    def common_gates(self, rec, expected_exit):
        a = rec["name"]
        rep, lau = rec["report"], rec["launch"]
        if expected_exit is None:  # observation arms: success (0) or refusal (10)
            exit_ok = rec["exit_code"] in (0, 10) and lau.get("workerExitCode") == rec["exit_code"]
        else:
            exit_ok = rec["exit_code"] == expected_exit and lau.get("workerExitCode") == expected_exit
        self.gate(f"{a}:launch_exit_expected",
                  exit_ok and lau.get("timedOut") is False,
                  f"exit={rec['exit_code']} workerExit={lau.get('workerExitCode')} expected={expected_exit}")
        self.gate(f"{a}:launch_pid_gone_and_counters",
                  lau.get("pidGoneAfterWait") is True and lau.get("parentCountersOk") is True
                  and lau.get("childReaped") is True,
                  f"pidGone={lau.get('pidGoneAfterWait')}")
        self.gate(f"{a}:temp_absent", not rec["temp_exists"], "")
        # Worker peaks are snapshotted in finish() before report IO;
        # parent counters after exit cover the whole lifetime. Private
        # (pagefile) peaks must match exactly; parent working-set peak
        # may exceed the worker snapshot by report-IO page faults.
        self.gate(f"{a}:parent_peak_matches_worker_peak",
                  lau.get("parentPeakPrivateBytes") == rep.get("peakPrivateProcess")
                  and (lau.get("parentPeakWorkingSetBytes") or 0) >= (rep.get("peakWorkingSetProcess") or 0),
                  f"parentPriv={lau.get('parentPeakPrivateBytes')} workerPeak={rep.get('peakPrivateProcess')} "
                  f"parentWS={lau.get('parentPeakWorkingSetBytes')} workerWS={rep.get('peakWorkingSetProcess')}")

    def job_gate(self, rec, owner):
        a = rec["name"]
        lau = rec["launch"]
        if owner == "launcher":
            amax = lau.get("jobActiveProcessesMaxDuring") or 0
            aafter = lau.get("jobActiveProcessesAfterWait")
            tot = lau.get("jobTotalProcesses")
            # Platform semantics measured in W58 diag probes (ping,
            # sleeper child, worker): suspended assign Active=1; running
            # Active=Total=2 (assigned child + creator counted by this
            # kernel build); after child exit+handle close Active=1.
            ok = (lau.get("jobOwner") == "launcher" and amax >= 1
                  and aafter == amax - 1 and tot == amax)
            self.gate(f"{a}:job_owner_and_live_count", ok,
                      f"owner={lau.get('jobOwner')} maxDuring={amax} afterWait={aafter} total={tot}")
        else:
            self.gate(f"{a}:job_owner_and_live_count",
                      lau.get("jobOwner") == owner,
                      f"owner={lau.get('jobOwner')} expected={owner}")

    def success_gates(self, rec, f):
        a = rec["name"]
        rep = rec["report"]
        self.gate(f"{a}:code_ok", rep.get("code") in ("W58_OK", "W58_OK_DISABLED") and rep.get("ok") is True,
                  f"code={rep.get('code')}")
        self.gate(f"{a}:hash_parity_vs_none",
                  rec["ply_sha256"] is not None and rec["ply_sha256"] == self.none_hash.get(f),
                  f"sha={rec['ply_sha256']} none={self.none_hash.get(f)}")
        self.gate(f"{a}:audit_clean",
                  rep.get("misorientedAfter") == 0 and rep.get("nonManifoldAfter") == 0
                  and (rep.get("vertices") or 0) > 0 and (rep.get("faces") or 0) > 0,
                  f"misAfter={rep.get('misorientedAfter')} nonManifold={rep.get('nonManifoldAfter')}")
        limits = rep.get("stageLimits") or []
        kind = rec["kind"]
        if kind == "none":
            ok = len(limits) == 5 and all(v is None for v in limits)
        else:
            ok = len(limits) == 5 and all(v == WHOLE_OK for v in limits)
        self.gate(f"{a}:stage_limits", ok, f"limits={limits}")
        self.job_gate(rec, "none" if kind == "none" else "launcher")
        if kind in ("whole_ok", "warm_whole"):
            self.gate(f"{a}:peak_within_whole_cap",
                      (rep.get("peakPrivateProcess") or 0) <= WHOLE_OK
                      and (rec["launch"].get("parentPeakPrivateBytes") or 0) <= WHOLE_OK,
                      f"peak={rep.get('peakPrivateProcess')} cap={WHOLE_OK}")

    def forced_gates(self, rec, stage_name, stage_idx, code, delta, f):
        a = rec["name"]
        rep = rec["report"]
        kind_field = "refusalKind" if stage_name != "serialize" else "writeRefusalKind"
        self.gate(f"{a}:code_cap_{stage_idx if False else ''}preflight" if False else
                  f"{a}:code_cap_{stage_name}_preflight",
                  rep.get("code") == code and rep.get("failedStage") == stage_name
                  and rep.get("memoryFailure") is True and rep.get(kind_field) == "preflight"
                  and rep.get("sehCode") == 0 and rep.get("writeSehCode") == 0
                  and rep.get("hardwareFault") is False,
                  f"code={rep.get('code')} stage={rep.get('failedStage')} kind={rep.get(kind_field)}")
        self.gate(f"{a}:sentinel_intact", rec["sentinel_intact"], "")
        baselines = rep.get("stageBaselinesPrivate") or []
        base = baselines[stage_idx] if len(baselines) > stage_idx else None
        limits = rep.get("stageLimits") or []
        lim = limits[stage_idx] if len(limits) > stage_idx else None
        self.gate(f"{a}:stage_limit_exact",
                  base is not None and lim == base + delta,
                  f"baseline={base} delta={delta} limit={lim} expected={None if base is None else base + delta}")
        lbs = rep.get("stageLowerBounds") or []
        lb = lbs[stage_idx] if len(lbs) > stage_idx else 0
        self.gate(f"{a}:lower_bound_justifies_refusal",
                  lb + RESERVE > delta and lb > 0,
                  f"LB={lb} reserve={RESERVE} delta={delta}")
        if stage_name == "extract":
            self.gate(f"{a}:no_extraction_ran", (rep.get("extractedVertices") or 0) == 0,
                      f"extractedVertices={rep.get('extractedVertices')}")
        elif stage_name == "orient":
            self.gate(f"{a}:extraction_actually_ran", (rep.get("extractedVertices") or 0) > 0,
                      f"extractedVertices={rep.get('extractedVertices')}")
        elif stage_name == "serialize":
            self.gate(f"{a}:write_not_attempted", rep.get("writeAttempted") is False, "")

    def execute(self):
        self.prospective.mkdir(parents=True, exist_ok=False)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.gate("global_runner_binary_present", self.runner.exists(), str(self.runner))
        t_all = time.time()
        for base, f, kind, reps in arm_plan(self.fields):
            for r in range(1, reps + 1):
                full = f"{base}_r{r}"
                extra, expected_exit = self.build_extra(kind, f, full)
                rec = self.run_arm(full, f, kind, extra)
                self.common_gates(rec, expected_exit)
                self.dispatch_gates(rec, f, kind)
            if kind == "none":
                r1 = self.arms[f"{base}_r1"]
                r2 = self.arms[f"{base}_r2"]
                self.gate(f"{f}_none_determinism_hash_equal",
                          r1["ply_sha256"] == r2["ply_sha256"] and r1["ply_sha256"] is not None,
                          f"r1={r1['ply_sha256']} r2={r2['ply_sha256']}")
        unexpected_hw = sum(1 for rec in self.arms.values()
                            if rec["report"].get("hardwareFault") is True and rec["kind"] != "fault")
        self.gate("global_zero_unexpected_hardware_faults", unexpected_hw == 0,
                  f"unexpectedHardwareFaults={unexpected_hw}")
        total = time.time() - t_all
        passed = sum(1 for g in self.gates if g["pass"])
        summary = {
            "mode": "dev" if self.dev else "prospective",
            "fields": self.fields,
            "runner": str(self.runner),
            "arms": {k: {"exit_code": v["exit_code"], "elapsed_s": v["elapsed_s"],
                         "code": v["report"].get("code"), "failedStage": v["report"].get("failedStage"),
                         "refusalKind": v["report"].get("refusalKind"),
                         "ply_sha256": v["ply_sha256"],
                         "peakPrivateProcess": v["report"].get("peakPrivateProcess")}
                     for k, v in self.arms.items()},
            "gates_passed": passed,
            "gates_total": len(self.gates),
            "all_pass": passed == len(self.gates),
            "total_elapsed_s": round(total, 3),
        }
        (self.results / "w58_evaluation.json").write_text(
            json.dumps({"summary": summary, "gates": self.gates}, indent=2) + "\n", newline="\n")
        # LF SHA256SUMS over prospective outputs + evaluation json.
        files = sorted([p for p in self.prospective.iterdir() if p.is_file()] +
                       [self.results / "w58_evaluation.json"])
        lines = []
        for p in files:
            lines.append(f"{sha256_file(p)}  {p.relative_to(self.results).as_posix()}")
        (self.results / "SHA256SUMS").write_text("\n".join(lines) + "\n", newline="\n")
        print(f"gates {passed}/{len(self.gates)} all_pass={summary['all_pass']} "
              f"elapsed={total:.1f}s arms={len(self.arms)}")
        return 0 if summary["all_pass"] else 1

    def build_extra(self, kind, f, full):
        none_rep = self.none_report.get(f, {})
        lbs = none_rep.get("stageLowerBounds") or [0, 0, 0, 0, 0]
        warm = ["--warmup-bytes", str(WARMUP_BYTES), "--warmup-combine", "1"]
        if kind == "none":
            return ["--cap-stage", "none", "--cap-bytes", "0", "--delta-bytes", "0"], 0
        if kind == "whole_ok":
            return ["--cap-stage", "whole", "--cap-bytes", str(WHOLE_OK), "--delta-bytes", "0"], 0
        if kind == "warm_whole":
            return warm + ["--cap-stage", "whole", "--cap-bytes", str(WHOLE_OK), "--delta-bytes", "0"], 0
        if kind == "extract_forced":
            return ["--cap-stage", "extract", "--cap-bytes", "0", "--delta-bytes", str(lbs[1] // 4)], 10
        if kind == "warm_extract":
            return warm + ["--cap-stage", "extract", "--cap-bytes", "0", "--delta-bytes", str(lbs[1] // 4)], 10
        if kind == "orient_forced":
            return ["--cap-stage", "orient", "--cap-bytes", "0", "--delta-bytes", str(lbs[3] // 4)], 10
        if kind == "warm_orient":
            return warm + ["--cap-stage", "orient", "--cap-bytes", "0", "--delta-bytes", str(lbs[3] // 4)], 10
        if kind == "serialize_forced":
            return ["--cap-stage", "serialize", "--cap-bytes", "0", "--delta-bytes", "65536"], 10
        if kind == "whole_low":
            load_peak = none_rep.get("peakAtLoadEnd") or 0
            peaks_end = none_rep.get("stagePeakProcessAtEnd") or [0] * 5
            pre_orient_peak = max(peaks_end[1], peaks_end[2])
            cap = (load_peak + pre_orient_peak) // 2
            return ["--cap-stage", "whole", "--cap-bytes", str(cap), "--delta-bytes", "0"], 10
        if kind == "obs_extract":
            return ["--cap-stage", "extract", "--cap-bytes", "0", "--delta-bytes", "4194304"], None
        if kind == "obs_orient":
            return ["--cap-stage", "orient", "--cap-bytes", "0", "--delta-bytes", "262144"], None
        if kind == "fault":
            return ["--cap-stage", "whole", "--cap-bytes", str(WHOLE_OK), "--delta-bytes", "0",
                    "--fault-inject", "1"], 11
        raise ValueError(kind)

    def dispatch_gates(self, rec, f, kind):
        a = rec["name"]
        rep = rec["report"]
        if kind == "none" and a.endswith("_r1"):
            self.none_report[f] = rep
            self.none_hash[f] = rec["ply_sha256"]
        if kind == "fault":
            self.gate(f"{a}:hardware_fault_distinct",
                      rep.get("code") == "W58_FAIL_HARDWARE_FAULT" and rep.get("hardwareFault") is True
                      and rep.get("sehCode") == 3221225477 and rep.get("failedStage") == "orient"
                      and rep.get("memoryFailure") is False and rec["sentinel_intact"]
                      and rec["exit_code"] == 11,
                      f"code={rep.get('code')} seh={rep.get('sehCode')} exit={rec['exit_code']}")
            return
        self.gate(f"{a}:zero_seh",
                  rep.get("sehCode") == 0 and rep.get("writeSehCode") == 0
                  and rep.get("hardwareFault") is not True,
                  f"seh={rep.get('sehCode')} writeSeh={rep.get('writeSehCode')}")
        if kind in ("none", "whole_ok", "warm_whole"):
            self.success_gates(rec, f)
        elif kind == "extract_forced":
            self.forced_gates(rec, "extract", 1, "W58_FAIL_MEMORY_CAP_EXTRACT",
                              (self.none_report[f].get("stageLowerBounds") or [0] * 5)[1] // 4, f)
        elif kind == "warm_extract":
            self.forced_gates(rec, "extract", 1, "W58_FAIL_MEMORY_CAP_EXTRACT",
                              (self.none_report[f].get("stageLowerBounds") or [0] * 5)[1] // 4, f)
            self.gate(f"{a}:warmup_done", rep.get("warmupDone") is True, "")
        elif kind == "orient_forced":
            self.forced_gates(rec, "orient", 3, "W58_FAIL_MEMORY_CAP_ORIENT",
                              (self.none_report[f].get("stageLowerBounds") or [0] * 5)[3] // 4, f)
        elif kind == "warm_orient":
            self.forced_gates(rec, "orient", 3, "W58_FAIL_MEMORY_CAP_ORIENT",
                              (self.none_report[f].get("stageLowerBounds") or [0] * 5)[3] // 4, f)
            self.gate(f"{a}:warmup_done", rep.get("warmupDone") is True, "")
        elif kind == "serialize_forced":
            self.forced_gates(rec, "serialize", 4, "W58_FAIL_MEMORY_CAP_SERIALIZE", 65536, f)
        elif kind == "whole_low":
            none_rep = self.none_report[f]
            load_peak = none_rep.get("peakAtLoadEnd") or 0
            peaks_end = none_rep.get("stagePeakProcessAtEnd") or [0] * 5
            pre_orient_peak = max(peaks_end[1], peaks_end[2])
            cap = (load_peak + pre_orient_peak) // 2
            code_ok = rep.get("code") in ("W58_FAIL_MEMORY_CAP_EXTRACT", "W58_FAIL_MEMORY_CAP_VALIDATE")
            stage_ok = rep.get("failedStage") in ("extract", "validate")
            exp_code = "W58_FAIL_MEMORY_CAP_EXTRACT" if rep.get("failedStage") == "extract" else "W58_FAIL_MEMORY_CAP_VALIDATE"
            self.gate(f"{a}:code_cap_extract_or_validate",
                      code_ok and stage_ok and rep.get("code") == exp_code
                      and rep.get("refusalKind") in ("allocation", "preflight"),
                      f"code={rep.get('code')} stage={rep.get('failedStage')} kind={rep.get('refusalKind')}")
            self.gate(f"{a}:sentinel_intact", rec["sentinel_intact"], "")
            stage_idx = 1 if rep.get("failedStage") == "extract" else 2
            limits = rep.get("stageLimits") or []
            self.gate(f"{a}:stage_limit_exact_whole_cap",
                      len(limits) > stage_idx and limits[stage_idx] == cap,
                      f"limit={limits[stage_idx] if len(limits) > stage_idx else None} cap={cap}")
            self.gate(f"{a}:cap_between_load_and_extract_peaks",
                      load_peak < cap < pre_orient_peak,
                      f"loadPeak={load_peak} cap={cap} preOrientPeak={pre_orient_peak}")
            self.gate(f"{a}:peak_within_whole_cap",
                      (rep.get("peakPrivateProcess") or 0) <= cap,
                      f"peak={rep.get('peakPrivateProcess')} cap={cap}")
            self.job_gate(rec, "launcher")
        elif kind in ("obs_extract", "obs_orient"):
            stage_name = "extract" if kind == "obs_extract" else "orient"
            cap_code = "W58_FAIL_MEMORY_CAP_EXTRACT" if kind == "obs_extract" else "W58_FAIL_MEMORY_CAP_ORIENT"
            success_ok = (rep.get("ok") is True and rec["ply_sha256"] == self.none_hash.get(f)
                          and rec["ply_sha256"] is not None)
            refusal_ok = (rep.get("code") == cap_code and rep.get("failedStage") == stage_name
                          and rec["sentinel_intact"] and rep.get("hardwareFault") is not True)
            self.gate(f"{a}:observation_disjunction_safe", success_ok or refusal_ok,
                      f"code={rep.get('code')} ok={rep.get('ok')} kind={rep.get('refusalKind')} success={success_ok} refusal={refusal_ok}")
        if kind == "warm_whole":
            self.gate(f"{a}:warmup_done", rep.get("warmupDone") is True, "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--out-root", default="")
    ap.add_argument("--list-gates", action="store_true")
    ap.add_argument("--runner", default="")
    args = ap.parse_args()
    fields = FIELDS_DEV if args.dev else FIELDS_PRO
    if args.list_gates:
        for n in gates_for_plan(fields):
            print(n)
        print(f"# total={len(gates_for_plan(fields))}")
        return 0
    if args.dev:
        if not args.out_root:
            print("dev mode requires --out-root", file=sys.stderr)
            return 4
        root = pathlib.Path(args.out_root)
        if not str(root).replace("\\", "/").lower().startswith("d:/arcmesh/w58-diag"):
            print("dev --out-root must be under D:/ARCMesh/W58-diag-*", file=sys.stderr)
            return 4
        runner = pathlib.Path(args.runner) if args.runner else pathlib.Path(
            r"D:/ARCMesh/W58-diag-20261212/build-w58dev/w58_runner.exe")
    else:
        root = pathlib.Path(args.out_root) if args.out_root else pathlib.Path(
            r"D:/ARCMesh/W58-bounded-20261212")
        runner = pathlib.Path(args.runner) if args.runner else root / "build" / "w58_runner.exe"
        if (root / "results" / "w58_evaluation.json").exists():
            print("refusing repeated frozen evaluation: results already exist", file=sys.stderr)
            return 4
        ok, detail = verify_preregistration(root)
        print(f"preregistration check: ok={ok} {detail}")
        if not ok:
            return 4
    if (root / "results" / "w58_evaluation.json").exists():
        print("refusing repeated evaluation into same out-root", file=sys.stderr)
        return 4
    ev = Evaluator(args.dev, root, runner)
    # Hash gate reflects the actual preregistration verification (prospective)
    # or, in dev mode, a self-consistency check of the sources being tested.
    if args.dev:
        ok_dev = all((REPO / p).exists() for p in
                     ["tools/w58_bounded/w58_bounded.hpp", "tools/w58_bounded/w58_runner.cpp"])
        ev.gate("global_source_hashes_match_preregistration", ok_dev,
                "dev mode: preregistration check skipped by design; frozen check runs prospectively")
    else:
        ev.gate("global_source_hashes_match_preregistration", True,
                "verified before launch (see preregistration check line)")
    return ev.execute()


if __name__ == "__main__":
    sys.exit(main())
