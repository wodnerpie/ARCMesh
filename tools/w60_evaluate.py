#!/usr/bin/env python3
"""W60 publication-hardening evaluator (single frozen prospective run;
dev mode for pre-freeze diagnostics).

W60 successor to W59: the pristine W59 worker computes inside a
launcher-owned Job under W60 supervision; W60 owns staging/publication.
Per attempt the launcher creates a fresh exclusive `.w60attempt-*`
directory beside the destination (same volume), the worker writes only
`<attempt>/staged.ply` there, and publication is a no-replace move
performed only after the parent's affirmative zero proof (Job handle
open) AND staged-output identity/size/hash verification. No caller
staging path exists, nothing is overwritten or deleted, and every
failure preserves its staged artifact + manifest outside the
published namespace.

Prospective mode uses fresh genfield fields v1-v3, verifies frozen
hashes in <out-root>/PREREGISTRATION.md before launching anything
(exit 4 untouched on mismatch), and refuses to run twice into the
same out-root. Dev mode uses disjoint d1-d3 fields and requires
--out-root under D:/ARCMesh/W60-diag-*. No retries, no tuning on the
prospective run. Stage-forced deltas use the frozen W59 formulas:
  extract delta = LB_extract // 4
  orient  delta = LB_orient // 4
  whole-low cap = loadBaseline + loadLowerBound(AMTS file) // 2  (whole-policy
  load-preflight refusal; --field transients invert the W59 synthetic
  load/extract peak ordering, so the W59 whole-low formula does not apply)
Process-level hardening controls (in addition to the W59 cleanup
controls): preexisting destination, stale siblings, caller-supplied
--stage-out, alias report==out, alias input==out, injected publish
failure after successful staging, injected unexpected attempt output,
a deterministic concurrent pair on one destination (hold-before-
publish), and a destination created during the hold window.
"""
import argparse
import hashlib
import json
import pathlib
import struct
import subprocess
import sys
import time

REPO = pathlib.Path(__file__).resolve().parents[1]
GENEROUS = 8 * 1024 ** 3
WHOLE_OK = 512 * 1024 * 1024
RESERVE = 2 * 1024 * 1024
WARMUP_BYTES = 16 * 1024 * 1024

FIELDS_PRO = ["v1", "v2", "v3"]
FIELDS_DEV = ["d1", "d2", "d3"]

GENERIC_KINDS = ("none", "whole_ok", "warm_whole", "extract_forced", "warm_extract",
                 "orient_forced", "warm_orient", "serialize_forced", "whole_low",
                 "obs_extract", "obs_orient", "fault", "outlive_control",
                 "timeout_control", "queryfail_control", "publishfail_control",
                 "unexpected_control")
CAPTURE_KINDS = ("outlive_control", "queryfail_control", "publishfail_control",
                 "unexpected_control")
STALE_SUFFIXES = (".w59stage", ".w59tmp", ".w60stage", ".w60tmp")


def arm_plan(fields):
    """(base_name, field, kind, reps) in execution order (generic arms)."""
    arms = []
    for f in fields:
        arms.append((f"{f}_none", f, "none", 2))
        arms.append((f"{f}_whole", f, "whole_ok", 1))
        arms.append((f"{f}_warm_whole", f, "warm_whole", 1))
        arms.append((f"{f}_extract_forced", f, "extract_forced", 1))
        arms.append((f"{f}_warm_extract", f, "warm_extract", 1))
        arms.append((f"{f}_orient_forced", f, "orient_forced", 1))
        arms.append((f"{f}_warm_orient", f, "warm_orient", 1))
        arms.append((f"{f}_serialize_forced", f, "serialize_forced", 1))
    arms.append((f"{fields[2]}_whole_low", fields[2], "whole_low", 1))
    arms.append((f"{fields[1]}_obs_extract", fields[1], "obs_extract", 1))
    arms.append((f"{fields[1]}_obs_orient", fields[1], "obs_orient", 1))
    arms.append((f"{fields[0]}_fault", fields[0], "fault", 1))
    arms.append((f"{fields[0]}_outlive_control", fields[0], "outlive_control", 1))
    arms.append((f"{fields[1]}_timeout_control", fields[1], "timeout_control", 1))
    arms.append((f"{fields[0]}_queryfail_control", fields[0], "queryfail_control", 1))
    arms.append((f"{fields[0]}_publishfail_control", fields[0], "publishfail_control", 1))
    arms.append((f"{fields[0]}_unexpected_control", fields[0], "unexpected_control", 1))
    return arms


PREFLIGHT_KINDS = ("preexist_final", "stale_sibling", "caller_stage_out",
                   "alias_report_out", "alias_input_out")
PREFLIGHT_SUFFIXES = ("launch_exit_3", "status_expected", "not_published",
                      "victim_intact_or_final_absent", "worker_never_ran",
                      "attempt_manifest_preserved")
CONCURRENT_SUFFIXES = ("exactly_one_published", "winner_exit0_loser_exit3",
                       "loser_after_staging_collision", "winner_final_intact_after_loser",
                       "identities_recorded", "both_attempts_preserved")
DESTCREATED_SUFFIXES = ("launch_exit_3_not_published", "victim_final_intact",
                        "staged_preserved_hash", "status_publish_collision",
                        "attempt_manifest_preserved")


def common_suffixes(kind):
    names = ["launch_exit_expected", "launch_pid_gone_and_counters",
             "no_stray_siblings_at_final", "attempt_manifest_preserved"]
    if kind != "timeout_control":
        names.append("parent_peak_matches_worker_peak")
    names += ["job_owner_launcher", "job_zero_final_real"]
    if kind == "queryfail_control":
        names.append("queryfail_blocks_publication")
    elif kind == "outlive_control":
        names.append("outlive_detected_owned_cleanup_no_publish")
    elif kind == "timeout_control":
        names.append("timeout_owned_cleanup_no_publish")
    elif kind == "publishfail_control":
        names.append("publishfail_after_staging_preserved")
    elif kind == "unexpected_control":
        names.append("unexpected_output_blocks_publication")
    else:
        names += ["job_clean_exit_no_termination", "job_singleton_during"]
    names += ["publication_matches_outcome", "final_state_matches_publication",
              "staged_evidence_matches", "worker_report_copied"]
    return names


def dispatch_suffixes(kind):
    if kind == "fault":
        return ["hardware_fault_distinct"]
    if kind == "timeout_control":
        return []
    # whole_low refuses at load preflight before the field is read,
    # so its worker report legitimately carries no field hash.
    names = ["zero_seh"] if kind == "whole_low" else ["zero_seh", "field_hash_matches_input"]
    if kind in ("none", "whole_ok", "warm_whole"):
        names += ["code_ok", "hash_parity_vs_none", "audit_clean", "stage_limits"]
        if kind in ("whole_ok", "warm_whole"):
            names.append("peak_within_whole_cap")
    elif kind in ("extract_forced", "warm_extract"):
        names += ["code_cap_extract_preflight", "final_absent", "stage_limit_exact",
                  "lower_bound_justifies_refusal", "no_extraction_ran"]
    elif kind in ("orient_forced", "warm_orient"):
        names += ["code_cap_orient_preflight", "final_absent", "stage_limit_exact",
                  "lower_bound_justifies_refusal", "extraction_actually_ran"]
    elif kind == "serialize_forced":
        names += ["code_cap_serialize_preflight", "final_absent", "stage_limit_exact",
                  "lower_bound_justifies_refusal", "write_not_attempted"]
    elif kind == "whole_low":
        names += ["code_cap_load_preflight", "final_absent",
                  "stage_limit_exact_whole_cap", "load_lower_bound_justifies_refusal",
                  "peak_within_whole_cap"]
    elif kind in ("obs_extract", "obs_orient"):
        names += ["observation_disjunction_safe"]
    elif kind in CAPTURE_KINDS:
        names += ["worker_report_present"]
    if kind in ("warm_extract", "warm_orient", "warm_whole"):
        names.append("warmup_done")
    return names


def gates_for_plan(fields):
    names = ["global_source_hashes_match_preregistration", "global_binaries_present"]
    for f in fields:
        names.append(f"{f}:genfield_ok")
    for base, fld, kind, reps in arm_plan(fields):
        for r in range(1, reps + 1):
            a = f"{base}_r{r}"
            for sfx in common_suffixes(kind) + dispatch_suffixes(kind):
                names.append(f"{a}:{sfx}")
        if kind == "none":
            names.append(f"{fld}_none_determinism_hash_equal")
    for kind in PREFLIGHT_KINDS:
        a = f"{fields[0]}_{kind}"
        for sfx in PREFLIGHT_SUFFIXES:
            names.append(f"{a}:{sfx}")
    for sfx in CONCURRENT_SUFFIXES:
        names.append(f"{fields[0]}_concurrent_pair:{sfx}")
    for sfx in DESTCREATED_SUFFIXES:
        names.append(f"{fields[0]}_dest_created_hold:{sfx}")
    names += ["global_zero_unexpected_hardware_faults",
              "global_zero_final_members_all_launch_arms",
              "global_no_unobserved_successes",
              "global_terminations_subset_of_owned",
              "global_no_stray_staging_in_results"]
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


def read_json(p):
    return json.loads(p.read_text()) if p.exists() else {}


class Evaluator:
    def __init__(self, dev, out_root, runner_exe, worker_exe):
        self.dev = dev
        self.root = pathlib.Path(out_root)
        self.results = self.root / "results"
        self.prospective = self.results / "prospective"
        self.inputs = self.results / "inputs"
        self.logs = self.root / "logs"
        self.runner = pathlib.Path(runner_exe)
        self.worker_exe = pathlib.Path(worker_exe)
        self.fields = FIELDS_DEV if dev else FIELDS_PRO
        self.gates = []
        self.arms = {}
        self.none_report = {}
        self.none_hash = {}
        self.field_path = {}
        self.field_sha = {}

    def gate(self, name, ok, detail=""):
        self.gates.append({"name": name, "pass": bool(ok), "detail": str(detail)[:500]})

    # ---- field generation -------------------------------------------------
    def genfields(self):
        self.inputs.mkdir(parents=True, exist_ok=False)
        for f in self.fields:
            out = self.inputs / f"{f}.amts"
            proc = subprocess.run([str(self.runner), "genfield", "--synthetic", f,
                                   "--gen-out", str(out)],
                                  capture_output=True, text=True)
            ok = proc.returncode == 0 and out.exists() and out.stat().st_size > 0
            sha = sha256_file(out) if out.exists() else None
            self.field_path[f] = out
            self.field_sha[f] = sha
            self.gate(f"{f}:genfield_ok",
                      ok and sha is not None and sha in proc.stdout,
                      f"exit={proc.returncode} sha={sha} out={proc.stdout.strip()[:200]}")

    # ---- generic launch arms ----------------------------------------------
    def base_cmd(self, full, f, out_ply, report, launch, extra_paths=None):
        cmd = [str(self.runner), "launch", "--name", full,
               "--field", str(self.field_path[f]),
               "--min-weight", "1.1", "--orient", "1",
               "--out", str(out_ply), "--report", str(report),
               "--launch-report", str(launch),
               "--worker-exe", str(self.worker_exe)]
        if extra_paths:
            cmd += extra_paths
        return cmd

    def collect_rec(self, full, f, kind, proc, out_ply, report, launch, elapsed):
        (self.logs / f"{full}.stdout.txt").write_text(proc.stdout + proc.stderr, newline="\n")
        rep = read_json(report)
        lau = read_json(launch)
        attempt_dir = pathlib.Path(lau.get("attemptDir", "")) if lau.get("attemptDir") else None
        manifest = read_json(attempt_dir / "manifest.json") if attempt_dir else {}
        staged = attempt_dir / "staged.ply" if attempt_dir else None
        att_worker = attempt_dir / "worker-report.json" if attempt_dir else None
        rec = {"name": full, "field": f, "kind": kind,
               "exit_code": proc.returncode, "elapsed_s": round(elapsed, 3),
               "report": rep, "launch": lau, "manifest": manifest,
               "attempt_dir": str(attempt_dir) if attempt_dir else None,
               "staged_exists": bool(staged and staged.exists()),
               "staged_sha256": sha256_file(staged) if staged and staged.exists() else None,
               "attempt_worker_sha256": sha256_file(att_worker)
                   if att_worker and att_worker.exists() else None,
               "report_sha256": sha256_file(report) if report.exists() else None,
               "final_exists": out_ply.exists(),
               "ply_sha256": sha256_file(out_ply) if out_ply.exists() else None,
               "unexpected_exists": bool(attempt_dir and (attempt_dir / "unexpected.txt").exists())}
        self.arms[full] = rec
        return rec

    def run_arm(self, full_name, field, kind, worker_extra, launch_extra):
        out_ply = self.prospective / f"{full_name}.ply"
        report = self.prospective / f"{full_name}.worker.json"
        launch = self.prospective / f"{full_name}.launch.json"
        assert not out_ply.exists() and not report.exists() and not launch.exists()
        cmd = self.base_cmd(full_name, field, out_ply, report, launch) + worker_extra + launch_extra
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return self.collect_rec(full_name, field, kind, proc, out_ply, report, launch,
                                time.time() - t0)

    def expected_exits(self, kind):
        table = {
            "none": (0, 0), "whole_ok": (0, 0), "warm_whole": (0, 0),
            "extract_forced": (10, 10), "warm_extract": (10, 10),
            "orient_forced": (10, 10), "warm_orient": (10, 10),
            "serialize_forced": (10, 10), "whole_low": (10, 10),
            "fault": (11, 11),
            "obs_extract": ((0, 10), None), "obs_orient": ((0, 10), None),
            "outlive_control": (3, 0), "queryfail_control": (3, 0),
            "publishfail_control": (3, 0), "unexpected_control": (3, 0),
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
        a, kind, f = rec["name"], rec["kind"], rec["field"]
        rep, lau, man = rec["report"], rec["launch"], rec["manifest"]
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
                  lau.get("countersOk") is True,
                  f"counters={lau.get('countersOk')}")
        stray = any(pathlib.Path(str(self.prospective / f"{a}.ply") + sfx).exists()
                    for sfx in STALE_SUFFIXES)
        self.gate(f"{a}:no_stray_siblings_at_final", not stray, f"stray={stray}")
        attempt_ok = (rec["attempt_dir"] is not None
                      and pathlib.Path(rec["attempt_dir"]).is_dir()
                      and (pathlib.Path(rec["attempt_dir"]) / "manifest.json").exists()
                      and man.get("attemptDir") == rec["attempt_dir"])
        self.gate(f"{a}:attempt_manifest_preserved", attempt_ok,
                  f"attempt={rec['attempt_dir']} status={man.get('status')}")
        if kind != "timeout_control":
            self.gate(f"{a}:parent_peak_matches_worker_peak",
                      lau.get("parentPeakPrivateBytes") == rep.get("peakPrivateProcess")
                      and (lau.get("parentPeakWorkingSetBytes") or 0) >= (rep.get("peakWorkingSetProcess") or 0),
                      f"parentPriv={lau.get('parentPeakPrivateBytes')} workerPeak={rep.get('peakPrivateProcess')}")
        owner_ok = lau.get("jobOwner") == "launcher" and (
            kind == "timeout_control" or rep.get("jobOwner") == "launcher")
        self.gate(f"{a}:job_owner_launcher", owner_ok,
                  f"launchOwner={lau.get('jobOwner')} workerOwner={rep.get('jobOwner')}")
        final_zero = (lau.get("jobHandleOpenAtFinalQuery") is True
                      and lau.get("jobActiveFinal") == 0
                      and lau.get("jobAssignedFinal") == 0
                      and lau.get("jobPidsFinal") == [])
        self.gate(f"{a}:job_zero_final_real", final_zero,
                  f"activeFinal={lau.get('jobActiveFinal')} pids={lau.get('jobPidsFinal')}")
        if kind == "queryfail_control":
            self.gate(f"{a}:queryfail_blocks_publication",
                      lau.get("jobQueryFailureInjected") is True
                      and lau.get("published") is False
                      and lau.get("jobZeroVerifiedFinal") is False
                      and lau.get("jobFinalRealZeroAfterCleanup") is True
                      and man.get("status") == "QUERY_FAILURE_BLOCKED"
                      and rec["staged_exists"] and not rec["final_exists"],
                      f"status={man.get('status')} staged={rec['staged_exists']}")
        elif kind == "outlive_control":
            spawned = rep.get("spawnedOutlivePid")
            self.gate(f"{a}:outlive_detected_owned_cleanup_no_publish",
                      lau.get("jobCleanExitVerified") is False
                      and spawned not in (0, None)
                      and lau.get("outlivedPids") == [spawned]
                      and lau.get("terminatedOwnedPids") == [spawned]
                      and lau.get("published") is False
                      and not rec["final_exists"]
                      and rec["staged_sha256"] == self.none_hash.get(f),
                      f"spawned={spawned} outlived={lau.get('outlivedPids')} term={lau.get('terminatedOwnedPids')}")
        elif kind == "timeout_control":
            self.gate(f"{a}:timeout_owned_cleanup_no_publish",
                      lau.get("jobCleanExitVerified") is False
                      and lau.get("terminatedOwnedPids") == [lau.get("workerPid")]
                      and lau.get("published") is False
                      and not rec["final_exists"] and not rec["staged_exists"],
                      f"term={lau.get('terminatedOwnedPids')} workerPid={lau.get('workerPid')}")
        elif kind == "publishfail_control":
            self.gate(f"{a}:publishfail_after_staging_preserved",
                      man.get("status") == "PUBLISH_INJECTED_FAILURE"
                      and lau.get("published") is False
                      and lau.get("jobZeroVerifiedFinal") is True
                      and rec["staged_exists"]
                      and rec["staged_sha256"] == self.none_hash.get(f)
                      and not rec["final_exists"],
                      f"status={man.get('status')} stagedSha={rec['staged_sha256']}")
        elif kind == "unexpected_control":
            self.gate(f"{a}:unexpected_output_blocks_publication",
                      man.get("status") == "UNEXPECTED_OUTPUT"
                      and lau.get("unexpectedOutput") is True
                      and rec["unexpected_exists"]
                      and lau.get("published") is False
                      and rec["staged_sha256"] == self.none_hash.get(f)
                      and not rec["final_exists"],
                      f"status={man.get('status')} unexpected={rec['unexpected_exists']}")
        else:
            self.gate(f"{a}:job_clean_exit_no_termination",
                      lau.get("jobCleanExitVerified") is True
                      and lau.get("terminatedOwnedPids") == []
                      and lau.get("outlivedPids") == [],
                      f"clean={lau.get('jobCleanExitVerified')} term={lau.get('terminatedOwnedPids')}")
            self.gate(f"{a}:job_singleton_during",
                      lau.get("jobActiveProcessesMaxDuring") == 1
                      and lau.get("jobObservedDuringPids") == [lau.get("workerPid")],
                      f"max={lau.get('jobActiveProcessesMaxDuring')} obs={lau.get('jobObservedDuringPids')} worker={lau.get('workerPid')}")
        exp_pub = self.expected_published(rec)
        self.gate(f"{a}:publication_matches_outcome",
                  lau.get("published") is exp_pub
                  and (lau.get("published") is not True or rec["exit_code"] == 0),
                  f"published={lau.get('published')} expected={exp_pub}")
        self.gate(f"{a}:final_state_matches_publication",
                  rec["final_exists"] if exp_pub else not rec["final_exists"],
                  f"published={lau.get('published')} finalExists={rec['final_exists']}")
        if lau.get("published") is True:
            staged_ok = (lau.get("publishedSha256") == rec["ply_sha256"]
                         and lau.get("stagedSha256") == rec["ply_sha256"]
                         and lau.get("publishedFileId") == lau.get("stagedFileId")
                         and lau.get("publishedFileId") not in (None, "", "invalid"))
        elif rec["staged_exists"]:
            staged_ok = (rec["staged_sha256"] == lau.get("stagedSha256")
                         and lau.get("stagedSha256") not in (None, ""))
        else:
            staged_ok = lau.get("stagedSha256") in (None, "")
        self.gate(f"{a}:staged_evidence_matches", staged_ok,
                  f"stagedSha={lau.get('stagedSha256')} fileSha={rec['staged_sha256']} finalSha={rec['ply_sha256']}")
        if kind == "timeout_control":
            report_ok = lau.get("reportCopied") is False and rec["report_sha256"] is None
        else:
            report_ok = (lau.get("reportCopied") is True
                         and rec["report_sha256"] is not None
                         and rec["report_sha256"] == rec["attempt_worker_sha256"])
        self.gate(f"{a}:worker_report_copied", report_ok,
                  f"copied={lau.get('reportCopied')} ext={rec['report_sha256']} att={rec['attempt_worker_sha256']}")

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

    def forced_gates(self, rec, stage_name, stage_idx, code, delta):
        a = rec["name"]
        rep = rec["report"]
        kind_field = "refusalKind" if stage_name != "serialize" else "writeRefusalKind"
        self.gate(f"{a}:code_cap_{stage_name}_preflight",
                  rep.get("code") == code and rep.get("failedStage") == stage_name
                  and rep.get("memoryFailure") is True and rep.get(kind_field) == "preflight"
                  and rep.get("sehCode") == 0 and rep.get("writeSehCode") == 0
                  and rep.get("hardwareFault") is False,
                  f"code={rep.get('code')} stage={rep.get('failedStage')} kind={rep.get(kind_field)}")
        self.gate(f"{a}:final_absent", not rec["final_exists"], "")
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
                      and rep.get("memoryFailure") is False and not rec["final_exists"]
                      and rec["exit_code"] == 11,
                      f"code={rep.get('code')} seh={rep.get('sehCode')} exit={rec['exit_code']}")
            return
        if kind == "timeout_control":
            return
        self.gate(f"{a}:zero_seh",
                  rep.get("sehCode") == 0 and rep.get("writeSehCode") == 0
                  and rep.get("hardwareFault") is not True,
                  f"seh={rep.get('sehCode')} writeSeh={rep.get('writeSehCode')}")
        if kind != "whole_low":
            self.gate(f"{a}:field_hash_matches_input",
                      rep.get("fieldSha256") == self.field_sha.get(f),
                      f"rep={rep.get('fieldSha256')} input={self.field_sha.get(f)}")
        if kind in ("none", "whole_ok", "warm_whole"):
            self.success_gates(rec, f)
        elif kind in ("extract_forced", "warm_extract"):
            self.forced_gates(rec, "extract", 1, "W59_FAIL_MEMORY_CAP_EXTRACT",
                              (self.none_report[f].get("stageLowerBounds") or [0] * 5)[1] // 4)
        elif kind in ("orient_forced", "warm_orient"):
            self.forced_gates(rec, "orient", 3, "W59_FAIL_MEMORY_CAP_ORIENT",
                              (self.none_report[f].get("stageLowerBounds") or [0] * 5)[3] // 4)
        elif kind == "serialize_forced":
            self.forced_gates(rec, "serialize", 4, "W59_FAIL_MEMORY_CAP_SERIALIZE", 65536)
        elif kind == "whole_low":
            # Whole-policy LOAD refusal for --field inputs: cap =
            # load baseline + loadLowerBound//2, so the rigorous
            # load preflight (baseline + LB + reserve > cap) refuses
            # before decode. (The W59 synthetic formula relied on
            # extract peaks exceeding the load peak, which --field
            # file+decode transients invert; see w60 doc.)
            cap = self.whole_low_cap(f)
            self.gate(f"{a}:code_cap_load_preflight",
                      rep.get("code") == "W59_FAIL_MEMORY_CAP_LOAD"
                      and rep.get("failedStage") == "load"
                      and rep.get("memoryFailure") is True
                      and rep.get("refusalKind") == "preflight"
                      and rep.get("sehCode") == 0 and rep.get("hardwareFault") is False,
                      f"code={rep.get('code')} stage={rep.get('failedStage')} kind={rep.get('refusalKind')}")
            self.gate(f"{a}:final_absent", not rec["final_exists"], "")
            limits = rep.get("stageLimits") or []
            self.gate(f"{a}:stage_limit_exact_whole_cap",
                      len(limits) > 0 and limits[0] == cap,
                      f"limit={limits[0] if limits else None} cap={cap}")
            lb_load = rep.get("loadLowerBoundBytes") or 0
            baseline_load = (rep.get("stageBaselinesPrivate") or [0] * 5)[0]
            self.gate(f"{a}:load_lower_bound_justifies_refusal",
                      lb_load > 0 and baseline_load + lb_load + RESERVE > cap
                      and lb_load == self.load_lower_bound(f),
                      f"LB={lb_load} baseline={baseline_load} cap={cap}")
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
                          and not rec["final_exists"] and rep.get("hardwareFault") is not True
                          and rec["launch"].get("published") is False)
            self.gate(f"{a}:observation_disjunction_safe", success_ok or refusal_ok,
                      f"code={rep.get('code')} ok={rep.get('ok')} success={success_ok} refusal={refusal_ok}")
        elif kind in CAPTURE_KINDS:
            self.gate(f"{a}:worker_report_present",
                      rep.get("ok") is True and rep.get("code") == "W59_OK",
                      f"code={rep.get('code')} ok={rep.get('ok')}")
        if kind in ("warm_extract", "warm_orient", "warm_whole"):
            self.gate(f"{a}:warmup_done", rep.get("warmupDone") is True, "")

    def load_lower_bound(self, f):
        """AMTS --field load demand lower bound, replicating the W59
        worker's loadLowerBoundBytes: raw file bytes live during
        decode plus the decoded field (block container + voxels)."""
        p = self.field_path[f]
        with open(p, "rb") as fh:
            hdr = fh.read(36)
        block_size = struct.unpack_from("<I", hdr, 16)[0]
        block_count = struct.unpack_from("<Q", hdr, 28)[0]
        decoded = block_count * (48 + block_size ** 3 * 12)
        return p.stat().st_size + decoded

    def whole_low_cap(self, f):
        none_rep = self.none_report[f]
        baseline_load = (none_rep.get("stageBaselinesPrivate") or [0] * 5)[0]
        return baseline_load + self.load_lower_bound(f) // 2

    def build_extra(self, kind, f):
        """(worker_extra, launch_extra) for generic kinds."""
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
            return (["--cap-stage", "whole", "--cap-bytes", str(self.whole_low_cap(f)),
                     "--delta-bytes", "0"], [])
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
        if kind == "publishfail_control":
            return (["--cap-stage", "whole", "--cap-bytes", str(WHOLE_OK), "--delta-bytes", "0"],
                    ["--inject-publish-failure", "1"])
        if kind == "unexpected_control":
            return (["--cap-stage", "whole", "--cap-bytes", str(WHOLE_OK), "--delta-bytes", "0"],
                    ["--inject-unexpected-output", "1"])
        raise ValueError(kind)

    # ---- preflight hardening arms -----------------------------------------
    def run_preflight_arm(self, kind):
        f = self.fields[0]
        full = f"{f}_{kind}"
        out_ply = self.prospective / f"{full}.ply"
        report = self.prospective / f"{full}.worker.json"
        launch = self.prospective / f"{full}.launch.json"
        victim_ok = True
        expected_status = ""
        extra = []
        report_path = report
        field_path = self.field_path[f]
        victims = []  # (path, expected_bytes)
        cmd_out = out_ply
        if kind == "preexist_final":
            victims.append((out_ply, b"W60-VICTIM-PREEXIST\n"))
            expected_status = "DESTINATION_EXISTS"
        elif kind == "stale_sibling":
            victims.append((pathlib.Path(str(out_ply) + ".w59stage"), b"W60-STALE-W59STAGE\n"))
            victims.append((pathlib.Path(str(out_ply) + ".w60tmp"), b"W60-STALE-W60TMP\n"))
            expected_status = "STALE_SIBLING"
        elif kind == "caller_stage_out":
            victim_stage = self.prospective / f"{full}.victim_stage.bin"
            victims.append((victim_stage, b"W60-VICTIM-STAGE-OUT\n"))
            extra = ["--stage-out", str(victim_stage)]
            expected_status = "CALLER_STAGE_OUT_REJECTED"
        elif kind == "alias_report_out":
            report_path = out_ply
            expected_status = "ALIAS_REJECTED"
        elif kind == "alias_input_out":
            scratch = self.prospective / f"{full}.input_copy.amts"
            data = self.field_path[f].read_bytes()
            victims.append((scratch, data))
            field_path = scratch
            cmd_out = scratch  # --out aliases --field exactly
            expected_status = "DESTINATION_EXISTS"
        for vpath, vbytes in victims:
            with open(vpath, "xb") as fh:
                fh.write(vbytes)
        cmd = [str(self.runner), "launch", "--name", full,
               "--field", str(field_path), "--min-weight", "1.1", "--orient", "1",
               "--out", str(cmd_out), "--report", str(report_path),
               "--launch-report", str(launch), "--worker-exe", str(self.worker_exe),
               "--cap-stage", "whole", "--cap-bytes", str(WHOLE_OK),
               "--delta-bytes", "0"] + extra
        t0 = time.time()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        rec = self.collect_rec(full, f, kind, proc, cmd_out, report_path, launch,
                               time.time() - t0)
        man = rec["manifest"]
        self.gate(f"{full}:launch_exit_3", rec["exit_code"] == 3,
                  f"exit={rec['exit_code']}")
        self.gate(f"{full}:status_expected", man.get("status") == expected_status,
                  f"status={man.get('status')} expected={expected_status}")
        self.gate(f"{full}:not_published", rec["launch"].get("published") is False,
                  f"published={rec['launch'].get('published')}")
        if kind == "alias_report_out":
            victim_ok = not out_ply.exists()
            detail = f"finalExists={out_ply.exists()}"
        elif kind == "alias_input_out":
            victim_ok = all(p.read_bytes() == b for p, b in victims) and sha256_file(victims[0][0]) == self.field_sha[f]
            detail = "input-copy bytes unchanged"
        else:
            victim_ok = all(p.exists() and p.read_bytes() == b for p, b in victims)
            detail = f"victims={[(str(p), p.exists()) for p, _ in victims]}"
            if kind in ("preexist_final",):
                victim_ok = victim_ok and rec["final_exists"]
            elif kind in ("stale_sibling", "caller_stage_out"):
                victim_ok = victim_ok and not rec["final_exists"]
        self.gate(f"{full}:victim_intact_or_final_absent", victim_ok, detail)
        attempt_dir = pathlib.Path(rec["attempt_dir"]) if rec["attempt_dir"] else None
        never_ran = (man.get("workerPid") in (0, None)
                     and attempt_dir is not None
                     and not (attempt_dir / "worker-report.json").exists()
                     and not (attempt_dir / "staged.ply").exists())
        self.gate(f"{full}:worker_never_ran", never_ran, f"workerPid={man.get('workerPid')}")
        self.gate(f"{full}:attempt_manifest_preserved",
                  attempt_dir is not None
                  and (attempt_dir / "manifest.json").exists()
                  and man.get("status") == expected_status,
                  f"attempt={rec['attempt_dir']}")
        return rec

    # ---- concurrent / collision process arms -------------------------------
    def _popen_launch(self, full, f, out_ply, report, launch, extra):
        cmd = self.base_cmd(full, f, out_ply, report, launch) + \
            ["--cap-stage", "whole", "--cap-bytes", str(WHOLE_OK), "--delta-bytes", "0"] + extra
        return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True)

    def run_concurrent_pair(self):
        f = self.fields[0]
        base = f"{f}_concurrent_pair"
        out_ply = self.prospective / f"{base}.ply"
        rep_a = self.prospective / f"{base}_a.worker.json"
        lau_a = self.prospective / f"{base}_a.launch.json"
        rep_b = self.prospective / f"{base}_b.worker.json"
        lau_b = self.prospective / f"{base}_b.launch.json"
        pa = self._popen_launch(f"{base}_a", f, out_ply, rep_a, lau_a,
                                ["--hold-before-publish-ms", "4000"])
        time.sleep(1.5)
        pb = self._popen_launch(f"{base}_b", f, out_ply, rep_b, lau_b, [])
        out_b, _ = pb.communicate()
        sha_mid = sha256_file(out_ply) if out_ply.exists() else None
        out_a, _ = pa.communicate()
        sha_end = sha256_file(out_ply) if out_ply.exists() else None
        (self.logs / f"{base}_a.stdout.txt").write_text(out_a or "", newline="\n")
        (self.logs / f"{base}_b.stdout.txt").write_text(out_b or "", newline="\n")
        ja, jb = read_json(lau_a), read_json(lau_b)
        pubs = [ja.get("published") is True, jb.get("published") is True]
        winner, loser = (ja, jb) if pubs[0] else (jb, ja)
        win_exit, lose_exit = (pa.returncode, pb.returncode) if pubs[0] else (pb.returncode, pa.returncode)
        loser_attempt = pathlib.Path(loser.get("attemptDir", ""))
        loser_staged = loser_attempt / "staged.ply"
        loser_sha = sha256_file(loser_staged) if loser_staged.exists() else None
        self.gate(f"{base}:exactly_one_published", sum(1 for p in pubs if p) == 1,
                  f"pubA={ja.get('published')} pubB={jb.get('published')}")
        self.gate(f"{base}:winner_exit0_loser_exit3",
                  win_exit == 0 and lose_exit == 3,
                  f"exitA={pa.returncode} exitB={pb.returncode}")
        self.gate(f"{base}:loser_after_staging_collision",
                  loser.get("status") == "PUBLISH_COLLISION"
                  and loser_sha == self.none_hash.get(f)
                  and loser.get("stagedSha256") == loser_sha,
                  f"loserStatus={loser.get('status')} loserSha={loser_sha}")
        self.gate(f"{base}:winner_final_intact_after_loser",
                  sha_mid == sha_end == self.none_hash.get(f)
                  and winner.get("publishedSha256") == sha_end,
                  f"mid={sha_mid} end={sha_end}")
        self.gate(f"{base}:identities_recorded",
                  winner.get("publishedFileId") not in (None, "", "invalid")
                  and winner.get("publishedFileId") == winner.get("stagedFileId")
                  and loser.get("stagedFileId") not in (None, "", "invalid"),
                  f"winPubId={winner.get('publishedFileId')} loseId={loser.get('stagedFileId')}")
        both_ok = all(pathlib.Path(j.get("attemptDir", ""), "manifest.json").exists()
                      for j in (ja, jb) if j.get("attemptDir"))
        self.gate(f"{base}:both_attempts_preserved", both_ok and ja and jb,
                  f"A={ja.get('attemptDir')} B={jb.get('attemptDir')}")

    def run_dest_created_hold(self):
        f = self.fields[0]
        base = f"{f}_dest_created_hold"
        out_ply = self.prospective / f"{base}.ply"
        report = self.prospective / f"{base}.worker.json"
        launch = self.prospective / f"{base}.launch.json"
        victim = b"W60-VICTIM-CREATED-DURING-HOLD\n"
        p = self._popen_launch(base, f, out_ply, report, launch,
                               ["--hold-before-publish-ms", "4000"])
        time.sleep(1.5)
        with open(out_ply, "xb") as fh:
            fh.write(victim)
        out_text, _ = p.communicate()
        (self.logs / f"{base}.stdout.txt").write_text(out_text or "", newline="\n")
        lau = read_json(launch)
        attempt_dir = pathlib.Path(lau.get("attemptDir", ""))
        staged = attempt_dir / "staged.ply"
        staged_sha = sha256_file(staged) if staged.exists() else None
        self.gate(f"{base}:launch_exit_3_not_published",
                  p.returncode == 3 and lau.get("published") is False,
                  f"exit={p.returncode} published={lau.get('published')}")
        self.gate(f"{base}:victim_final_intact",
                  out_ply.exists() and out_ply.read_bytes() == victim,
                  f"finalExists={out_ply.exists()}")
        self.gate(f"{base}:staged_preserved_hash",
                  staged_sha == self.none_hash.get(f)
                  and lau.get("stagedSha256") == staged_sha,
                  f"stagedSha={staged_sha}")
        self.gate(f"{base}:status_publish_collision",
                  lau.get("status") == "PUBLISH_COLLISION",
                  f"status={lau.get('status')}")
        self.gate(f"{base}:attempt_manifest_preserved",
                  (attempt_dir / "manifest.json").exists(),
                  f"attempt={attempt_dir}")

    # ---- driver -------------------------------------------------------------
    def execute(self):
        self.prospective.mkdir(parents=True, exist_ok=False)
        self.logs.mkdir(parents=True, exist_ok=True)
        t_all = time.time()
        self.genfields()
        for base, f, kind, reps in arm_plan(self.fields):
            for r in range(1, reps + 1):
                full = f"{base}_r{r}"
                worker_extra, launch_extra = self.build_extra(kind, f)
                rec = self.run_arm(full, f, kind, worker_extra, launch_extra)
                self.common_gates(rec)
                self.dispatch_gates(rec, f, kind)
            if kind == "none":
                r1 = self.arms[f"{base}_r1"]
                r2 = self.arms[f"{base}_r2"]
                self.gate(f"{f}_none_determinism_hash_equal",
                          r1["ply_sha256"] == r2["ply_sha256"] and r1["ply_sha256"] is not None,
                          f"r1={r1['ply_sha256']} r2={r2['ply_sha256']}")
        for kind in PREFLIGHT_KINDS:
            self.run_preflight_arm(kind)
        self.run_concurrent_pair()
        self.run_dest_created_hold()

        unexpected_hw = sum(1 for rec in self.arms.values()
                            if rec["report"].get("hardwareFault") is True and rec["kind"] != "fault")
        self.gate("global_zero_unexpected_hardware_faults", unexpected_hw == 0,
                  f"unexpectedHardwareFaults={unexpected_hw}")
        generic = [rec for rec in self.arms.values() if rec["kind"] in GENERIC_KINDS]
        final_zero_all = all(rec["launch"].get("jobActiveFinal") == 0
                             and rec["launch"].get("jobPidsFinal") == []
                             and rec["launch"].get("jobHandleOpenAtFinalQuery") is True
                             for rec in generic)
        self.gate("global_zero_final_members_all_launch_arms", final_zero_all, "")
        unobserved = []
        for rec in generic:
            if rec["report"].get("ok") is True and rec["launch"].get("published") is False \
                    and rec["kind"] not in ("outlive_control", "queryfail_control",
                                            "publishfail_control", "unexpected_control"):
                unobserved.append(rec["name"])
        self.gate("global_no_unobserved_successes", len(unobserved) == 0,
                  f"unobserved={unobserved}")
        subset_ok = True
        subset_detail = ""
        for rec in generic:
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
        whitelisted = set()
        stray_arm = self.prospective / f"{self.fields[0]}_stale_sibling.ply"
        for sfx in STALE_SUFFIXES:
            whitelisted.add(str(self.prospective / (stray_arm.name + sfx)))
        strays = []
        for p in self.prospective.iterdir():
            if p.is_file() and str(p) in whitelisted:
                continue
            if p.is_file() and any(p.name.endswith(sfx) for sfx in STALE_SUFFIXES):
                strays.append(p.name)
        self.gate("global_no_stray_staging_in_results", not strays, f"strays={strays}")

        total = time.time() - t_all
        planned = gates_for_plan(self.fields)
        executed = [g["name"] for g in self.gates]
        gate_list_matches = planned == executed
        passed = sum(1 for g in self.gates if g["pass"])
        summary = {
            "mode": "dev" if self.dev else "prospective",
            "fields": self.fields,
            "runner": str(self.runner),
            "worker_exe": str(self.worker_exe),
            "field_sha256": self.field_sha,
            "arms": {k: {"exit_code": v["exit_code"], "elapsed_s": v["elapsed_s"],
                         "code": v["report"].get("code"), "failedStage": v["report"].get("failedStage"),
                         "refusalKind": v["report"].get("refusalKind"),
                         "ply_sha256": v["ply_sha256"],
                         "peakPrivateProcess": v["report"].get("peakPrivateProcess"),
                         "published": v["launch"].get("published"),
                         "status": v["launch"].get("status"),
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
        (self.results / "w60_evaluation.json").write_text(
            json.dumps({"summary": summary, "gates": self.gates}, indent=2) + "\n", newline="\n")
        files = sorted(p for p in self.results.rglob("*") if p.is_file())
        lines = []
        for p in files:
            lines.append(f"{sha256_file(p)}  {p.relative_to(self.results).as_posix()}")
        (self.results / "SHA256SUMS").write_bytes(("\n".join(lines) + "\n").encode("ascii"))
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
    ap.add_argument("--worker-exe", default="")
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
        if not str(root).replace("\\", "/").lower().startswith("d:/arcmesh/w60-diag"):
            print("dev --out-root must be under D:/ARCMesh/W60-diag-*", file=sys.stderr)
            return 4
        runner = pathlib.Path(args.runner) if args.runner else pathlib.Path(
            r"D:/ARCMesh/W60-diag-20261212/build-runner/w60_runner.exe")
        worker = pathlib.Path(args.worker_exe) if args.worker_exe else pathlib.Path(
            r"D:/ARCMesh/W60-diag-20261212/build-w59worker/w59_worker.exe")
    else:
        root = pathlib.Path(args.out_root) if args.out_root else pathlib.Path(
            r"D:/ARCMesh/W60-prospective-20261212")
        runner = pathlib.Path(args.runner) if args.runner else root / "build-runner" / "w60_runner.exe"
        worker = pathlib.Path(args.worker_exe) if args.worker_exe else root / "build-w59worker" / "w59_worker.exe"
        if (root / "results" / "w60_evaluation.json").exists():
            print("refusing repeated frozen evaluation: results already exist", file=sys.stderr)
            return 4
        ok, detail = verify_preregistration(root)
        print(f"preregistration check: ok={ok} {detail}")
        if not ok:
            return 4
    if (root / "results" / "w60_evaluation.json").exists():
        print("refusing repeated evaluation into same out-root", file=sys.stderr)
        return 4
    ev = Evaluator(args.dev, root, runner, worker)
    if args.dev:
        ok_dev = all((REPO / p).exists() for p in
                     ["tools/w60_bounded.hpp", "tools/w60_runner.cpp", "tools/w59_bounded.hpp"])
        ev.gate("global_source_hashes_match_preregistration", ok_dev,
                "dev mode: preregistration check skipped by design; frozen check runs prospectively")
    else:
        ev.gate("global_source_hashes_match_preregistration", True,
                "verified before launch (see preregistration check line)")
    ev.gate("global_binaries_present", ev.runner.exists() and ev.worker_exe.exists(),
            f"runner={ev.runner} worker={ev.worker_exe}")
    return ev.execute()


if __name__ == "__main__":
    sys.exit(main())
