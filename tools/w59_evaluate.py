#!/usr/bin/env python3
"""W59 prospective evaluator (single frozen run; dev mode for pre-freeze).

Modes:
  python tools/w59_evaluate.py --list-gates [--dev]
  python tools/w59_evaluate.py [--dev] --out-root <dir>

W59 successor to W58: every capped arm (whole AND stage policies) is
launcher-owned; the worker writes only a staging PLY and the launcher
publishes it to the final destination only after affirmative zero
(accounting ActiveProcesses==0 AND JobObjectBasicProcessIdList empty,
queried while the Job handle is still open) on a clean exit. Gates
require, per capped arm: final zero, clean exit (no terminations, no
outlived members), singleton membership during (detached worker: exactly
the worker PID observed), and publication exactly matching worker
success. Designated cleanup controls (outliving child, launcher timeout,
injected query failure, direct capped worker) must demonstrate the
fail-closed path: detected, owned-only termination, final real zero,
and NO publication over the sentinel.

Prospective mode (default) uses fresh synthetic fields u1-u3, verifies
frozen hashes in <out-root>/PREREGISTRATION.md before launching anything
(exit 4 untouched on mismatch), refuses to run twice into the same
out-root, and runs every arm exactly as predeclared. Dev mode uses
disjoint fields e1-e3 and requires --out-root under D:/ARCMesh/W59-diag-*.
No retries, no tuning: a failed gate is recorded as a failure.
Stage-forced deltas are computed inside this single run from the
none-arm reports by the frozen formulas:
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

REPO = pathlib.Path(__file__).resolve().parents[1]  # tools/w59_evaluate.py -> repo root
GENEROUS = 8 * 1024 ** 3
WHOLE_OK = 512 * 1024 * 1024
RESERVE = 2 * 1024 * 1024
WARMUP_BYTES = 16 * 1024 * 1024
SENTINEL_PREFIX = b"W59-SENTINEL-"

FIELDS_PRO = ["u1", "u2", "u3"]
FIELDS_DEV = ["e1", "e2", "e3"]

# kind -> (expected launcher subprocess exit, expected worker exit or None)
# Worker exit None means "either" (observation arms). For cleanup controls
# the launcher exit dominates: outlive/queryfail -> 3 (worker succeeded,
# launcher blocked publication), timeout -> 9.
CAPTURE_KINDS = ("outlive_control", "timeout_control", "queryfail_control")


def arm_plan(fields):
    """(base_name, field, kind, reps) in execution order."""
    arms = []
    for f in fields:
        arms.append((f"{f}_none", f, "none", 2))
        arms.append((f"{f}_whole", f, "whole_ok", 1))
        arms.append((f"{f}_warm_whole", f, "warm_whole", 1))
        arms.append((f"{f}_extract_forced", f, "extract_forced", 2))
        arms.append((f"{f}_warm_extract", f, "warm_extract", 1))
        arms.append((f"{f}_orient_forced", f, "orient_forced", 2))
        arms.append((f"{f}_warm_orient", f, "warm_orient", 1))
        arms.append((f"{f}_serialize_forced", f, "serialize_forced", 1))
    arms.append((f"{fields[2]}_whole_low", fields[2], "whole_low", 2))
    arms.append((f"{fields[1]}_obs_extract4m", fields[1], "obs_extract", 1))
    arms.append((f"{fields[1]}_obs_orient256k", fields[1], "obs_orient", 1))
    arms.append((f"{fields[0]}_fault_inject", fields[0], "fault", 1))
    arms.append((f"{fields[0]}_outlive_control", fields[0], "outlive_control", 1))
    arms.append((f"{fields[1]}_timeout_control", fields[1], "timeout_control", 1))
    arms.append((f"{fields[0]}_queryfail_control", fields[0], "queryfail_control", 1))
    arms.append((f"{fields[0]}_direct_worker_control", fields[0], "direct_control", 1))
    return arms


def gates_for_plan(fields):
    names = ["global_source_hashes_match_preregistration",
             "global_runner_binary_present"]
    for base, _f, kind, reps in arm_plan(fields):
        for r in range(1, reps + 1):
            a = f"{base}_r{r}"
            if kind == "direct_control":
                names += [f"{a}:direct_capped_worker_refused"]
                continue
            names += [f"{a}:launch_exit_expected",
                      f"{a}:launch_pid_gone_and_counters",
                      f"{a}:temp_and_staging_absent"]
            if kind != "timeout_control":
                names += [f"{a}:parent_peak_matches_worker_peak"]
            # job gates
            if kind == "none":
                names += [f"{a}:job_owner_none_no_job"]
            elif kind == "queryfail_control":
                names += [f"{a}:job_owner_launcher",
                          f"{a}:job_zero_final_real_after_injected_failure",
                          f"{a}:queryfail_blocks_publication"]
            elif kind == "outlive_control":
                names += [f"{a}:job_owner_launcher",
                          f"{a}:job_zero_final",
                          f"{a}:outlive_detected_owned_cleanup_no_publish"]
            elif kind == "timeout_control":
                names += [f"{a}:job_owner_launcher",
                          f"{a}:job_zero_final",
                          f"{a}:timeout_owned_cleanup_no_publish"]
            else:
                names += [f"{a}:job_owner_launcher",
                          f"{a}:job_zero_final",
                          f"{a}:job_clean_exit_no_termination",
                          f"{a}:job_singleton_during"]
            names += [f"{a}:publication_matches_outcome",
                      f"{a}:sentinel_state_matches_publication"]
            if kind == "fault":
                names += [f"{a}:hardware_fault_distinct"]
                continue
            if kind == "timeout_control":
                continue
            names += [f"{a}:zero_seh"]
            if kind in ("none", "whole_ok", "warm_whole"):
                names += [f"{a}:code_ok", f"{a}:hash_parity_vs_none",
                          f"{a}:audit_clean", f"{a}:stage_limits"]
                if kind in ("whole_ok", "warm_whole"):
                    names += [f"{a}:peak_within_whole_cap"]
            elif kind in ("extract_forced", "warm_extract"):
                names += [f"{a}:code_cap_extract_preflight", f"{a}:sentinel_intact",
                          f"{a}:stage_limit_exact", f"{a}:lower_bound_justifies_refusal",
                          f"{a}:no_extraction_ran"]
            elif kind in ("orient_forced", "warm_orient"):
                names += [f"{a}:code_cap_orient_preflight", f"{a}:sentinel_intact",
                          f"{a}:stage_limit_exact", f"{a}:lower_bound_justifies_refusal",
                          f"{a}:extraction_actually_ran"]
            elif kind == "serialize_forced":
                names += [f"{a}:code_cap_serialize_preflight", f"{a}:sentinel_intact",
                          f"{a}:stage_limit_exact", f"{a}:lower_bound_justifies_refusal",
                          f"{a}:write_not_attempted"]
            elif kind == "whole_low":
                names += [f"{a}:code_cap_extract_or_validate", f"{a}:sentinel_intact",
                          f"{a}:stage_limit_exact_whole_cap",
                          f"{a}:cap_between_load_and_extract_peaks",
                          f"{a}:peak_within_whole_cap"]
            elif kind in ("obs_extract", "obs_orient"):
                names += [f"{a}:observation_disjunction_safe"]
            elif kind in CAPTURE_KINDS:
                names += [f"{a}:worker_report_present"]
            if kind in ("warm_extract", "warm_orient", "warm_whole"):
                names += [f"{a}:warmup_done"]
        if kind == "none":
            names.append(f"{_f}_none_determinism_hash_equal")
    names += ["global_zero_unexpected_hardware_faults",
              "global_zero_final_members_all_launch_arms",
              "global_no_unobserved_successes",
              "global_terminations_subset_of_owned"]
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
        self.gates = []
        self.arms = {}
        self.none_report = {}
        self.none_hash = {}

    def gate(self, name, ok, detail=""):
        self.gates.append({"name": name, "pass": bool(ok), "detail": str(detail)[:500]})

    def run_arm(self, full_name, field, kind, worker_extra, launch_extra):
        out_ply = self.prospective / f"{full_name}.ply"
        staging = pathlib.Path(str(out_ply) + ".w59stage")
        report = self.prospective / f"{full_name}.report.json"
        launch = self.prospective / f"{full_name}.launch.json"
        sentinel_bytes = SENTINEL_PREFIX + full_name.encode() + b"\n"
        out_ply.write_bytes(sentinel_bytes)
        cmd = [str(self.runner), "launch", "--name", full_name,
               "--synthetic", field, "--min-weight", "1.1", "--orient", "1",
               "--out", str(out_ply), "--report", str(report),
               "--launch-report", str(launch),
               "--stage-out", str(staging)] + worker_extra + launch_extra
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
               "temp_exists": pathlib.Path(str(out_ply) + ".w59tmp").exists(),
               "staging_tmp_exists": pathlib.Path(str(staging) + ".w59tmp").exists(),
               "staging_exists": staging.exists(),
               "sentinel_intact": out_ply.exists() and out_ply.read_bytes() == sentinel_bytes,
               "ply_sha256": sha256_file(out_ply) if out_ply.exists() else None}
        self.arms[full_name] = rec
        return rec

    def run_direct_control(self, full_name, field):
        out_ply = self.prospective / f"{full_name}.ply"
        report = self.prospective / f"{full_name}.report.json"
        sentinel_bytes = SENTINEL_PREFIX + full_name.encode() + b"\n"
        out_ply.write_bytes(sentinel_bytes)
        cmd = [str(self.runner), "worker", "--name", full_name,
               "--synthetic", field, "--min-weight", "1.1", "--orient", "1",
               "--out", str(out_ply), "--report", str(report),
               "--cap-stage", "extract", "--cap-bytes", "0", "--delta-bytes", "65536"]
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.time() - t0
        (self.logs / f"{full_name}.stdout.txt").write_text(
            proc.stdout + proc.stderr, newline="\n")
        rep = json.loads(report.read_text()) if report.exists() else {}
        rec = {"name": full_name, "field": field, "kind": "direct_control",
               "exit_code": proc.returncode, "elapsed_s": round(elapsed, 3),
               "report": rep, "launch": {},
               "temp_exists": pathlib.Path(str(out_ply) + ".w59tmp").exists(),
               "staging_exists": pathlib.Path(str(out_ply) + ".w59stage").exists(),
               "sentinel_intact": out_ply.exists() and out_ply.read_bytes() == sentinel_bytes,
               "ply_sha256": sha256_file(out_ply) if out_ply.exists() else None}
        self.arms[full_name] = rec
        return rec

    def expected_exits(self, kind):
        """(launcher subprocess exit expected or tuple, worker exit or None)"""
        table = {
            "none": (0, 0), "whole_ok": (0, 0), "warm_whole": (0, 0),
            "extract_forced": (10, 10), "warm_extract": (10, 10),
            "orient_forced": (10, 10), "warm_orient": (10, 10),
            "serialize_forced": (10, 10), "whole_low": (10, 10),
            "fault": (11, 11),
            "obs_extract": ((0, 10), None), "obs_orient": ((0, 10), None),
            "outlive_control": (3, 0), "queryfail_control": (3, 0),
            "timeout_control": (9, 9),
        }
        return table[kind]

    def expected_published(self, rec):
        kind = rec["kind"]
        if kind in ("none", "whole_ok", "warm_whole"):
            return True
        if kind in ("obs_extract", "obs_orient"):
            return rec["exit_code"] == 0
        return False

    def common_gates(self, rec):
        a, kind = rec["name"], rec["kind"]
        rep, lau = rec["report"], rec["launch"]
        exp_launch, exp_worker = self.expected_exits(kind)
        launch_ok = rec["exit_code"] in exp_launch if isinstance(exp_launch, tuple) \
            else rec["exit_code"] == exp_launch
        worker_ok = True if exp_worker is None else lau.get("workerExitCode") == exp_worker
        if kind == "timeout_control":
            launch_ok = launch_ok and lau.get("timedOut") is True
        else:
            launch_ok = launch_ok and lau.get("timedOut") is False
        self.gate(f"{a}:launch_exit_expected", launch_ok and worker_ok,
                  f"exit={rec['exit_code']} workerExit={lau.get('workerExitCode')} expected={exp_launch}/{exp_worker}")
        self.gate(f"{a}:launch_pid_gone_and_counters",
                  lau.get("pidGoneAfterWait") is True and lau.get("parentCountersOk") is True
                  and lau.get("childReaped") is True,
                  f"pidGone={lau.get('pidGoneAfterWait')} counters={lau.get('parentCountersOk')}")
        self.gate(f"{a}:temp_and_staging_absent",
                  not rec["temp_exists"] and not rec.get("staging_tmp_exists", False)
                  and not rec["staging_exists"], "")
        if kind != "timeout_control":
            self.gate(f"{a}:parent_peak_matches_worker_peak",
                      lau.get("parentPeakPrivateBytes") == rep.get("peakPrivateProcess")
                      and (lau.get("parentPeakWorkingSetBytes") or 0) >= (rep.get("peakWorkingSetProcess") or 0),
                      f"parentPriv={lau.get('parentPeakPrivateBytes')} workerPeak={rep.get('peakPrivateProcess')}")
        # job gates
        if kind == "none":
            self.gate(f"{a}:job_owner_none_no_job",
                      lau.get("jobOwner") == "none" and lau.get("jobVerificationApplicable") is False
                      and lau.get("jobActiveProcessesMaxDuring") == 0
                      and lau.get("jobObservedDuringPids") == [],
                      f"owner={lau.get('jobOwner')} max={lau.get('jobActiveProcessesMaxDuring')}")
        else:
            owner_ok = lau.get("jobOwner") == "launcher" and (
                kind == "timeout_control" or rep.get("jobOwner") == "launcher")
            self.gate(f"{a}:job_owner_launcher", owner_ok,
                      f"launchOwner={lau.get('jobOwner')} workerOwner={rep.get('jobOwner')}")
            final_zero = (lau.get("jobHandleOpenAtFinalQuery") is True
                          and lau.get("jobActiveFinal") == 0
                          and lau.get("jobAssignedFinal") == 0
                          and lau.get("jobPidsFinal") == [])
            if kind == "queryfail_control":
                self.gate(f"{a}:job_zero_final_real_after_injected_failure",
                          final_zero and lau.get("jobFinalRealZeroAfterCleanup") is True
                          and lau.get("jobFinalRealQueryOk") is True
                          and lau.get("jobZeroVerifiedFinal") is False
                          and lau.get("jobQueryOkFinal") is False
                          and lau.get("jobDrainTimedOut") is False,
                          f"realZero={lau.get('jobFinalRealZeroAfterCleanup')} decisionZero={lau.get('jobZeroVerifiedFinal')}")
                self.gate(f"{a}:queryfail_blocks_publication",
                          lau.get("jobQueryFailureInjected") is True
                          and lau.get("published") is False
                          and lau.get("stagingExistsAtDecision") is True
                          and lau.get("stagingRemovedAfterDecision") is True
                          and rec["sentinel_intact"],
                          f"injected={lau.get('jobQueryFailureInjected')} pub={lau.get('published')}")
            else:
                self.gate(f"{a}:job_zero_final",
                          final_zero and lau.get("jobZeroVerifiedFinal") is True
                          and lau.get("jobQueryOkFinal") is True
                          and lau.get("jobDrainTimedOut") is False,
                          f"activeFinal={lau.get('jobActiveFinal')} pids={lau.get('jobPidsFinal')} zero={lau.get('jobZeroVerifiedFinal')}")
                if kind == "outlive_control":
                    spawned = rep.get("spawnedOutlivePid")
                    self.gate(f"{a}:outlive_detected_owned_cleanup_no_publish",
                              lau.get("jobCleanExitVerified") is False
                              and spawned not in (0, None)
                              and lau.get("outlivedPids") == [spawned]
                              and lau.get("terminatedOwnedPids") == [spawned]
                              and lau.get("published") is False
                              and rec["sentinel_intact"],
                              f"spawned={spawned} outlived={lau.get('outlivedPids')} term={lau.get('terminatedOwnedPids')}")
                elif kind == "timeout_control":
                    self.gate(f"{a}:timeout_owned_cleanup_no_publish",
                              lau.get("jobCleanExitVerified") is False
                              and lau.get("terminatedOwnedPids") == [lau.get("workerPid")]
                              and lau.get("published") is False
                              and rec["sentinel_intact"],
                              f"term={lau.get('terminatedOwnedPids')} workerPid={lau.get('workerPid')}")
                else:
                    self.gate(f"{a}:job_clean_exit_no_termination",
                              lau.get("jobCleanExitVerified") is True
                              and lau.get("terminatedOwnedPids") == []
                              and lau.get("outlivedPids") == [],
                              f"clean={lau.get('jobCleanExitVerified')} term={lau.get('terminatedOwnedPids')} outlived={lau.get('outlivedPids')}")
                    self.gate(f"{a}:job_singleton_during",
                              lau.get("jobActiveProcessesMaxDuring") == 1
                              and lau.get("jobObservedDuringPids") == [lau.get("workerPid")],
                              f"max={lau.get('jobActiveProcessesMaxDuring')} obs={lau.get('jobObservedDuringPids')} worker={lau.get('workerPid')}")
        exp_pub = self.expected_published(rec)
        self.gate(f"{a}:publication_matches_outcome",
                  lau.get("published") is exp_pub
                  and (lau.get("published") is not True or lau.get("launchExitCode") == 0),
                  f"published={lau.get('published')} expected={exp_pub}")
        if lau.get("published") is True:
            sentinel_ok = (not rec["sentinel_intact"]) and rec["ply_sha256"] is not None
        else:
            sentinel_ok = rec["sentinel_intact"]
        self.gate(f"{a}:sentinel_state_matches_publication", sentinel_ok,
                  f"published={lau.get('published')} sentinelIntact={rec['sentinel_intact']}")

    def success_gates(self, rec, f):
        a = rec["name"]
        rep = rec["report"]
        self.gate(f"{a}:code_ok", rep.get("code") in ("W59_OK", "W59_OK_DISABLED") and rep.get("ok") is True,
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
        if kind in ("whole_ok", "warm_whole"):
            self.gate(f"{a}:peak_within_whole_cap",
                      (rep.get("peakPrivateProcess") or 0) <= WHOLE_OK
                      and (rec["launch"].get("parentPeakPrivateBytes") or 0) <= WHOLE_OK,
                      f"peak={rep.get('peakPrivateProcess')} cap={WHOLE_OK}")

    def forced_gates(self, rec, stage_name, stage_idx, code, delta, f):
        a = rec["name"]
        rep = rec["report"]
        kind_field = "refusalKind" if stage_name != "serialize" else "writeRefusalKind"
        self.gate(f"{a}:code_cap_{stage_name}_preflight",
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
                  f"baseline={base} delta={delta} limit={lim}")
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

    def dispatch_gates(self, rec, f, kind):
        a = rec["name"]
        rep = rec["report"]
        if kind == "none" and a.endswith("_r1"):
            self.none_report[f] = rep
            self.none_hash[f] = rec["ply_sha256"]
        if kind == "fault":
            self.gate(f"{a}:hardware_fault_distinct",
                      rep.get("code") == "W59_FAIL_HARDWARE_FAULT" and rep.get("hardwareFault") is True
                      and rep.get("sehCode") == 3221225477 and rep.get("failedStage") == "orient"
                      and rep.get("memoryFailure") is False and rec["sentinel_intact"]
                      and rec["exit_code"] == 11,
                      f"code={rep.get('code')} seh={rep.get('sehCode')} exit={rec['exit_code']}")
            return
        if kind == "timeout_control":
            return
        self.gate(f"{a}:zero_seh",
                  rep.get("sehCode") == 0 and rep.get("writeSehCode") == 0
                  and rep.get("hardwareFault") is not True,
                  f"seh={rep.get('sehCode')} writeSeh={rep.get('writeSehCode')}")
        if kind in ("none", "whole_ok", "warm_whole"):
            self.success_gates(rec, f)
        elif kind in ("extract_forced", "warm_extract"):
            self.forced_gates(rec, "extract", 1, "W59_FAIL_MEMORY_CAP_EXTRACT",
                              (self.none_report[f].get("stageLowerBounds") or [0] * 5)[1] // 4, f)
        elif kind in ("orient_forced", "warm_orient"):
            self.forced_gates(rec, "orient", 3, "W59_FAIL_MEMORY_CAP_ORIENT",
                              (self.none_report[f].get("stageLowerBounds") or [0] * 5)[3] // 4, f)
        elif kind == "serialize_forced":
            self.forced_gates(rec, "serialize", 4, "W59_FAIL_MEMORY_CAP_SERIALIZE", 65536, f)
        elif kind == "whole_low":
            none_rep = self.none_report[f]
            load_peak = none_rep.get("peakAtLoadEnd") or 0
            peaks_end = none_rep.get("stagePeakProcessAtEnd") or [0] * 5
            pre_orient_peak = max(peaks_end[1], peaks_end[2])
            cap = (load_peak + pre_orient_peak) // 2
            code_ok = rep.get("code") in ("W59_FAIL_MEMORY_CAP_EXTRACT", "W59_FAIL_MEMORY_CAP_VALIDATE")
            stage_ok = rep.get("failedStage") in ("extract", "validate")
            exp_code = "W59_FAIL_MEMORY_CAP_EXTRACT" if rep.get("failedStage") == "extract" else "W59_FAIL_MEMORY_CAP_VALIDATE"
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
        elif kind in ("obs_extract", "obs_orient"):
            stage_name = "extract" if kind == "obs_extract" else "orient"
            cap_code = "W59_FAIL_MEMORY_CAP_EXTRACT" if kind == "obs_extract" else "W59_FAIL_MEMORY_CAP_ORIENT"
            success_ok = (rep.get("ok") is True and rec["ply_sha256"] == self.none_hash.get(f)
                          and rec["ply_sha256"] is not None
                          and rec["launch"].get("published") is True)
            refusal_ok = (rep.get("code") == cap_code and rep.get("failedStage") == stage_name
                          and rec["sentinel_intact"] and rep.get("hardwareFault") is not True
                          and rec["launch"].get("published") is False)
            self.gate(f"{a}:observation_disjunction_safe", success_ok or refusal_ok,
                      f"code={rep.get('code')} ok={rep.get('ok')} success={success_ok} refusal={refusal_ok}")
        elif kind in CAPTURE_KINDS:
            # outlive/queryfail: worker itself completes successfully; the
            # launcher (gates above) is what blocks publication.
            self.gate(f"{a}:worker_report_present",
                      rep.get("ok") is True and rep.get("code") == "W59_OK",
                      f"code={rep.get('code')} ok={rep.get('ok')}")
        if kind in ("warm_extract", "warm_orient", "warm_whole"):
            self.gate(f"{a}:warmup_done", rep.get("warmupDone") is True, "")

    def build_extra(self, kind, f, full):
        """Return (worker_extra, launch_extra)."""
        none_rep = self.none_report.get(f, {})
        lbs = none_rep.get("stageLowerBounds") or [0, 0, 0, 0, 0]
        warm = ["--warmup-bytes", str(WARMUP_BYTES), "--warmup-combine", "1"]
        if kind == "none":
            return (["--cap-stage", "none", "--cap-bytes", "0", "--delta-bytes", "0"], [])
        if kind == "whole_ok":
            return (["--cap-stage", "whole", "--cap-bytes", str(WHOLE_OK), "--delta-bytes", "0"], [])
        if kind == "warm_whole":
            return (warm + ["--cap-stage", "whole", "--cap-bytes", str(WHOLE_OK), "--delta-bytes", "0"], [])
        if kind == "extract_forced":
            return (["--cap-stage", "extract", "--cap-bytes", "0", "--delta-bytes", str(lbs[1] // 4)], [])
        if kind == "warm_extract":
            return (warm + ["--cap-stage", "extract", "--cap-bytes", "0", "--delta-bytes", str(lbs[1] // 4)], [])
        if kind == "orient_forced":
            return (["--cap-stage", "orient", "--cap-bytes", "0", "--delta-bytes", str(lbs[3] // 4)], [])
        if kind == "warm_orient":
            return (warm + ["--cap-stage", "orient", "--cap-bytes", "0", "--delta-bytes", str(lbs[3] // 4)], [])
        if kind == "serialize_forced":
            return (["--cap-stage", "serialize", "--cap-bytes", "0", "--delta-bytes", "65536"], [])
        if kind == "whole_low":
            load_peak = none_rep.get("peakAtLoadEnd") or 0
            peaks_end = none_rep.get("stagePeakProcessAtEnd") or [0] * 5
            pre_orient_peak = max(peaks_end[1], peaks_end[2])
            cap = (load_peak + pre_orient_peak) // 2
            return (["--cap-stage", "whole", "--cap-bytes", str(cap), "--delta-bytes", "0"], [])
        if kind == "obs_extract":
            return (["--cap-stage", "extract", "--cap-bytes", "0", "--delta-bytes", "4194304"], [])
        if kind == "obs_orient":
            return (["--cap-stage", "orient", "--cap-bytes", "0", "--delta-bytes", "262144"], [])
        if kind == "fault":
            return (["--cap-stage", "whole", "--cap-bytes", str(WHOLE_OK), "--delta-bytes", "0",
                     "--fault-inject", "1"], [])
        if kind == "outlive_control":
            return (["--cap-stage", "whole", "--cap-bytes", str(WHOLE_OK), "--delta-bytes", "0",
                     "--spawn-outlive-child-ms", "30000"], [])
        if kind == "timeout_control":
            return (["--cap-stage", "whole", "--cap-bytes", str(WHOLE_OK), "--delta-bytes", "0",
                     "--worker-sleep-ms", "30000"], ["--timeout-seconds", "2"])
        if kind == "queryfail_control":
            return (["--cap-stage", "whole", "--cap-bytes", str(WHOLE_OK), "--delta-bytes", "0"],
                    ["--inject-query-failure", "1"])
        raise ValueError(kind)

    def execute(self):
        self.prospective.mkdir(parents=True, exist_ok=False)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.gate("global_runner_binary_present", self.runner.exists(), str(self.runner))
        t_all = time.time()
        for base, f, kind, reps in arm_plan(self.fields):
            for r in range(1, reps + 1):
                full = f"{base}_r{r}"
                if kind == "direct_control":
                    rec = self.run_direct_control(full, f)
                    rep = rec["report"]
                    self.gate(f"{full}:direct_capped_worker_refused",
                              rec["exit_code"] == 10
                              and rep.get("code") == "W59_FAIL_JOB_UNAVAILABLE"
                              and rep.get("jobOwner") == "none"
                              and rep.get("jobHandleAdopted") is False
                              and rec["sentinel_intact"] and not rec["temp_exists"]
                              and not rec["staging_exists"],
                              f"exit={rec['exit_code']} code={rep.get('code')}")
                    continue
                worker_extra, launch_extra = self.build_extra(kind, f, full)
                rec = self.run_arm(full, f, kind, worker_extra, launch_extra)
                self.common_gates(rec)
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
        launch_recs = [rec for rec in self.arms.values() if rec["kind"] != "direct_control"]
        final_zero_all = all(rec["launch"].get("jobActiveFinal") == 0
                             and rec["launch"].get("jobPidsFinal") == []
                             for rec in launch_recs if rec["launch"].get("jobVerificationApplicable"))
        self.gate("global_zero_final_members_all_launch_arms", final_zero_all, "")
        unobserved = []
        for rec in launch_recs:
            if rec["report"].get("ok") is True and rec["launch"].get("published") is False \
                    and rec["kind"] not in ("outlive_control", "queryfail_control"):
                unobserved.append(rec["name"])
        self.gate("global_no_unobserved_successes", len(unobserved) == 0,
                  f"unobserved={unobserved}")
        subset_ok = True
        subset_detail = ""
        for rec in launch_recs:
            lau = rec["launch"]
            owned = set(lau.get("jobObservedDuringPids") or [])
            owned |= set(lau.get("jobPidsInitial") or [])
            if lau.get("workerPid") is not None:
                owned.add(lau.get("workerPid"))
            term = set(lau.get("terminatedOwnedPids") or [])
            if not term.issubset(owned):
                subset_ok = False
                subset_detail = f"{rec['name']}: term={sorted(term)} owned={sorted(owned)}"
        self.gate("global_terminations_subset_of_owned", subset_ok, subset_detail)
        total = time.time() - t_all
        planned = gates_for_plan(self.fields)
        executed = [g["name"] for g in self.gates]
        gate_list_matches = planned == executed
        passed = sum(1 for g in self.gates if g["pass"])
        summary = {
            "mode": "dev" if self.dev else "prospective",
            "fields": self.fields,
            "runner": str(self.runner),
            "arms": {k: {"exit_code": v["exit_code"], "elapsed_s": v["elapsed_s"],
                         "code": v["report"].get("code"), "failedStage": v["report"].get("failedStage"),
                         "refusalKind": v["report"].get("refusalKind"),
                         "ply_sha256": v["ply_sha256"],
                         "peakPrivateProcess": v["report"].get("peakPrivateProcess"),
                         "published": v["launch"].get("published"),
                         "jobZeroVerifiedFinal": v["launch"].get("jobZeroVerifiedFinal"),
                         "jobCleanExitVerified": v["launch"].get("jobCleanExitVerified"),
                         "jobActiveFinal": v["launch"].get("jobActiveFinal")}
                     for k, v in self.arms.items()},
            "gates_passed": passed,
            "gates_total": len(self.gates),
            "planned_gates_total": len(planned),
            "gate_list_matches_plan": gate_list_matches,
            "all_pass": passed == len(self.gates) and gate_list_matches,
            "total_elapsed_s": round(total, 3),
        }
        if not gate_list_matches:
            summary["gate_list_mismatch"] = {
                "missing_from_execution": sorted(set(planned) - set(executed)),
                "unexpected_in_execution": sorted(set(executed) - set(planned)),
                "order_match": sorted(planned) == sorted(executed),
            }
        (self.results / "w59_evaluation.json").write_text(
            json.dumps({"summary": summary, "gates": self.gates}, indent=2) + "\n", newline="\n")
        files = sorted([p for p in self.prospective.iterdir() if p.is_file()] +
                       [self.results / "w59_evaluation.json"])
        lines = []
        for p in files:
            lines.append(f"{sha256_file(p)}  {p.relative_to(self.results).as_posix()}")
        (self.results / "SHA256SUMS").write_text("\n".join(lines) + "\n", newline="\n")
        print(f"gates {passed}/{len(self.gates)} planned={len(planned)} "
              f"list_matches={gate_list_matches} all_pass={summary['all_pass']} "
              f"elapsed={total:.1f}s arms={len(self.arms)}")
        return 0 if summary["all_pass"] else 1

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
        if not str(root).replace("\\", "/").lower().startswith("d:/arcmesh/w59-diag"):
            print("dev --out-root must be under D:/ARCMesh/W59-diag-*", file=sys.stderr)
            return 4
        runner = pathlib.Path(args.runner) if args.runner else pathlib.Path(
            r"D:/ARCMesh/W59-diag-20261212/build-runner/w59_runner.exe")
    else:
        root = pathlib.Path(args.out_root) if args.out_root else pathlib.Path(
            r"D:/ARCMesh/W59-prospective-20261212")
        runner = pathlib.Path(args.runner) if args.runner else root / "build" / "w59_runner.exe"
        if (root / "results" / "w59_evaluation.json").exists():
            print("refusing repeated frozen evaluation: results already exist", file=sys.stderr)
            return 4
        ok, detail = verify_preregistration(root)
        print(f"preregistration check: ok={ok} {detail}")
        if not ok:
            return 4
    if (root / "results" / "w59_evaluation.json").exists():
        print("refusing repeated evaluation into same out-root", file=sys.stderr)
        return 4
    ev = Evaluator(args.dev, root, runner)
    if args.dev:
        ok_dev = all((REPO / p).exists() for p in
                     ["tools/w59_bounded.hpp", "tools/w59_runner.cpp"])
        ev.gate("global_source_hashes_match_preregistration", ok_dev,
                "dev mode: preregistration check skipped by design; frozen check runs prospectively")
    else:
        ev.gate("global_source_hashes_match_preregistration", True,
                "verified before launch (see preregistration check line)")
    return ev.execute()


if __name__ == "__main__":
    sys.exit(main())
