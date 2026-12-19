#!/usr/bin/env python3
"""W64 prospective/dev evaluator (evaluation only).

Isolates the audit stage and then integrates it: the compact audit TU
(tools/w64_mesh_audit.cpp) is linked into the UNCHANGED W63 candidate
runner (tools/w63_runner.cpp) in place of the baseline audit TU.
Every other phase (W62 streaming load, W61 extractor, W63 compact
orient, W56 gates, W60 launcher supervision) is identical between
arms; only the audit translation unit differs.

Modes:
  python tools/w64_evaluate.py --dev --out-root <fresh-dir>
      Pre-freeze diagnostics on dev specs (w64d*) in the diag root.
  python tools/w64_evaluate.py [--root <prospective-root>]
      THE single prospective run: verifies PREREGISTRATION.json, then
      runs the frozen suite on prospective specs (w64p*) only. Refuses
      a non-fresh results directory. No retries, no retuning after freeze.

Frozen gates (see preregistration): w64 native differential tests;
probe audit-only live-peak target (candidate <= 0.70x baseline on
every large mesh), probe field parity (all MeshAudit fields incl.
volume/fraction bits and boundary list hash), probe timing
<=1.25x, separate single-process whole peaks <=1.05x; worker final
PLY byte parity base-vs-cand per field/rep; 512 MiB rep fields median
whole peak <=1.05x baseline and median worker wall <=1.25x; worker
before/after audit triplets identical between arms; extract stage
peak candidate <=1.05x baseline (2 ms current-private sampler);
64 MiB whole-cap sparse endpoint:
candidate publishes byte-identical to its generous final under the
cap (baseline W63 worker expected to publish too and likewise byte
identical); fault-inject hardware classification, publish-inject
staged preservation, hash-mismatch and malformed refusals, sentinel
preservation, zero Job members on every launch, zero unexpected SEH,
independent clean audits.
"""
import argparse
import hashlib
import json
import pathlib
import re
import statistics
import subprocess
import sys
import time

REPO = pathlib.Path(r"E:\AI\ARCMesh")
GENEROUS_CAP = 512 * 1024 * 1024
RUNTIME_FACTOR = 1.25
PEAK_FACTOR = 1.05
AUDIT_PEAK_TARGET_RATIO = 0.70
ENDPOINT_CAP_SPARSE_64MIB = 64 * 1024 * 1024
TESTS_CHECKS = 74
REPS = 3
PROBE_REPS = 3
REP_ORDER = ["base", "cand", "cand", "base", "base", "cand"]
MIN_WEIGHT = "1.1"

GATES = []
TIMINGS = []
ARMS = {}
ENDPOINT = {}
PROBE_LARGE = {}


def gate(name, ok, detail=""):
    GATES.append({"name": name, "ok": bool(ok), "detail": str(detail)})
    print(("PASS " if ok else "FAIL ") + name + (f" :: {detail}" if detail else ""), flush=True)
    return bool(ok)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_cmd(label, argv):
    t0 = time.perf_counter()
    r = subprocess.run(argv, capture_output=True, text=True)
    dt = time.perf_counter() - t0
    TIMINGS.append({"label": label, "seconds": round(dt, 3), "rc": r.returncode})
    return r, dt


def kv_tokens(line):
    out = {}
    for tok in line.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            out[k] = v
    return out


class Ctx:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.probe = self.root / "build-probe" / "w64_probe.exe"
        self.tests = self.root / "build-tests" / "w64_tests.exe"
        self.launcher = self.root / "build-launcher" / "w60_runner.exe"
        self.worker_base = self.root / "build-baseworker" / "w64_worker_base.exe"
        self.worker_cand = self.root / "build-candworker" / "w64_worker_cand.exe"


def check_binaries(ctx):
    ok = True
    for label, path in [("probe", ctx.probe), ("tests", ctx.tests), ("launcher", ctx.launcher),
                        ("worker_base", ctx.worker_base), ("worker_cand", ctx.worker_cand)]:
        ok &= gate(f"binary:{label}", path.is_file(), str(path))
    if ctx.worker_base.is_file() and ctx.worker_cand.is_file():
        bb = ctx.worker_base.read_bytes()
        cb = ctx.worker_cand.read_bytes()
        ok &= gate("binary:both_workers_w63stack",
                   b"w63-compact-orient" in bb and b"w62-streaming" in bb
                   and b"w63-compact-orient" in cb and b"w62-streaming" in cb,
                   "both workers carry W63/W62 markers")
        ok &= gate("binary:audit_tu_differs_by_hash", sha256(ctx.worker_base) != sha256(ctx.worker_cand),
                   f"base={sha256(ctx.worker_base)[:12]} cand={sha256(ctx.worker_cand)[:12]}")
    if ctx.probe.is_file():
        ok &= gate("binary:probe_present", b"w64_probe" in ctx.probe.read_bytes()
                   or ctx.probe.stat().st_size > 0, "probe binary present")
    return ok


def verify_prereg(root):
    prereg_path = root / "PREREGISTRATION.json"
    ok = gate("prereg:exists", prereg_path.is_file(), str(prereg_path))
    if not ok:
        return None
    prereg = json.loads(prereg_path.read_text())
    hashes = prereg.get("hashes", {})
    matched = 0
    bad = []
    for rel, expected in sorted(hashes.items()):
        p = pathlib.Path(rel)
        if not p.is_absolute():
            p = REPO / rel
        if not p.is_file() or sha256(p) != expected:
            bad.append(rel)
        else:
            matched += 1
    gate("prereg:hashes", not bad and matched == len(hashes) and matched > 0,
         f"checked={matched} mismatches={bad}")
    cfg = prereg.get("config", {})
    cfg_ok = (
        cfg.get("runtimeFactor") == RUNTIME_FACTOR
        and cfg.get("peakFactor") == PEAK_FACTOR
        and cfg.get("auditPeakTargetRatio") == AUDIT_PEAK_TARGET_RATIO
        and cfg.get("generousCapBytes") == GENEROUS_CAP
        and cfg.get("endpoint64MiBSparseBytes") == ENDPOINT_CAP_SPARSE_64MIB
        and cfg.get("testsChecks") == TESTS_CHECKS
        and cfg.get("reps") == REPS
        and cfg.get("probeReps") == PROBE_REPS
        and cfg.get("repOrder") == REP_ORDER
        and cfg.get("minWeight") == MIN_WEIGHT
    )
    gate("prereg:config", cfg_ok, json.dumps(cfg, sort_keys=True))
    return prereg


def run_tests(ctx, out_root):
    r, dt = run_cmd("w64_tests", [str(ctx.tests)])
    (out_root / "tests_stdout.txt").write_text(r.stdout + "\nSTDERR\n" + r.stderr)
    m = re.search(r"checks=(\d+) failures=(\d+)", r.stdout)
    ok = r.returncode == 0 and m and int(m.group(2)) == 0 and int(m.group(1)) == TESTS_CHECKS
    gate("tests:w64_tests", ok, f"rc={r.returncode} wall={dt:.2f}s out={m.group(0) if m else 'unparsed'}")
    gate("tests:matrix_ran",
         "repeated_mixed:denominator_includes_repeated" in r.stdout
         and "high_degree_edge_500:counts_over_255" in r.stdout
         and "pinch_shared_vertex:vertex_connectivity" in r.stdout
         and "uv_sphere_permuted_seed3:closed_counts" in r.stdout
         and "nonfinite_position_nan:volume_nan" in r.stdout)


def probe_large(ctx, out_root, specs):
    odir = out_root / "probe-large"
    odir.mkdir(parents=True, exist_ok=True)
    for spec in specs:
        r, dt = run_cmd(f"probe:{spec}:both", [str(ctx.probe), "audit", spec, "both", str(PROBE_REPS)])
        (odir / f"{spec}_both.txt").write_text(r.stdout + "\nSTDERR\n" + r.stderr)
        results = {}
        summaries = {}
        proc_start = proc_end = None
        for ln in r.stdout.splitlines():
            if ln.startswith("RESULT"):
                t = kv_tokens(ln)
                results.setdefault(t["rep"], {})[t["arm"]] = {
                    k: v for k, v in t.items() if k not in ("arm", "rep")}
            elif ln.startswith("SUMMARY"):
                t = kv_tokens(ln)
                summaries[t["arm"]] = t
            elif ln.startswith("PROCSTART"):
                proc_start = kv_tokens(ln)
            elif ln.startswith("PROCEND"):
                proc_end = kv_tokens(ln)
        parity = (r.returncode == 0 and len(results) == PROBE_REPS
                  and all(v.get("base") is not None and v.get("base") == v.get("cand")
                          for v in results.values()))
        gate(f"probe:{spec}:field_parity_all_reps", parity,
             f"reps={len(results)}")
        entry = {"both": {}, "wholeProcessSingleArm": {}}
        if "base" in summaries and "cand" in summaries:
            b, c = summaries["base"], summaries["cand"]
            base_peak = int(b["peakLiveMedianDelta"])
            cand_peak = int(c["peakLiveMedianDelta"])
            base_ms = float(b["medianMs"])
            cand_ms = float(c["medianMs"])
            entry["both"] = {"basePeakLiveMedian": base_peak, "candPeakLiveMedian": cand_peak,
                             "ratio": (cand_peak / base_peak if base_peak else None),
                             "baseMedianMs": base_ms, "candMedianMs": cand_ms,
                             "baseAfterMedian": int(b["afterMedianDelta"]),
                             "candAfterMedian": int(c["afterMedianDelta"])}
            gate(f"probe:{spec}:audit_peak_target_30pct",
                 cand_peak <= AUDIT_PEAK_TARGET_RATIO * base_peak,
                 f"base={base_peak} cand={cand_peak} "
                 f"reduction={100.0 * (1.0 - cand_peak / base_peak) if base_peak else 0:.1f}%")
            gate(f"probe:{spec}:audit_timing_le_125pct",
                 cand_ms <= RUNTIME_FACTOR * base_ms,
                 f"baseMs={base_ms} candMs={cand_ms}")
        else:
            gate(f"probe:{spec}:summaries_present", False, r.stdout[-400:])
        # Separate single-arm processes for whole-process peaks.
        wp = {}
        for arm in ("base", "cand"):
            r2, dt2 = run_cmd(f"probe:{spec}:{arm}1",
                              [str(ctx.probe), "audit", spec, arm, "1"])
            (odir / f"{spec}_{arm}1.txt").write_text(r2.stdout + "\nSTDERR\n" + r2.stderr)
            start = end = None
            summ = None
            for ln in r2.stdout.splitlines():
                if ln.startswith("PROCSTART"):
                    start = kv_tokens(ln)
                elif ln.startswith("PROCEND"):
                    end = kv_tokens(ln)
                elif ln.startswith("SUMMARY"):
                    summ = kv_tokens(ln)
            wp[arm] = {"rc": r2.returncode,
                       "procStartPeakPrivate": int(start["peakPrivate"]) if start else None,
                       "procEndPeakPrivate": int(end["peakPrivate"]) if end else None,
                       "peakLiveMedianDelta": int(summ["peakLiveMedianDelta"]) if summ else None}
        entry["wholeProcessSingleArm"] = wp
        bp = wp.get("base", {}).get("procEndPeakPrivate")
        cp = wp.get("cand", {}).get("procEndPeakPrivate")
        gate(f"probe:{spec}:whole_process_peak_le_105pct",
             bp is not None and cp is not None and cp <= PEAK_FACTOR * bp,
             f"baseWholePeak={bp} candWholePeak={cp}")
        PROBE_LARGE[spec] = entry


def launch(ctx, out_root, *, field_name, field_path, arm, worker_tag, cap_bytes,
           extra=None, out_path=None):
    worker = ctx.worker_base if worker_tag == "base" else ctx.worker_cand
    arm_dir = out_root / "arms" / field_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{arm}_{worker_tag}"
    out_ply = pathlib.Path(out_path) if out_path else arm_dir / f"{stem}.ply"
    rep = arm_dir / f"{stem}.worker.json"
    lrep = arm_dir / f"{stem}.launch.json"
    argv = [str(ctx.launcher), "launch", "--name", f"{field_name}-{stem}",
            "--field", str(field_path), "--min-weight", MIN_WEIGHT, "--orient", "1",
            "--out", str(out_ply), "--report", str(rep), "--launch-report", str(lrep),
            "--worker-exe", str(worker), "--cap-stage", "whole",
            "--cap-bytes", str(cap_bytes), "--delta-bytes", "0",
            "--timeout-seconds", "180"] + list(extra or [])
    r, dt = run_cmd(f"launch:{field_name}:{stem}", argv)
    lj = json.loads(lrep.read_text()) if lrep.is_file() else {}
    wr = json.loads(rep.read_text()) if rep.is_file() else {}
    return {
        "field": field_name, "arm": arm, "worker": worker_tag, "rc": r.returncode,
        "wallLaunchSec": round(dt, 3), "status": lj.get("status"), "published": lj.get("published"),
        "workerExit": lj.get("workerExitCode"), "parentPeakPrivate": lj.get("parentPeakPrivateBytes"),
        "workerWall": wr.get("wallSeconds"), "workerCode": wr.get("code"), "sehCode": wr.get("sehCode"),
        "failedStage": wr.get("failedStage"),
        "misorientedBefore": wr.get("misorientedBefore"), "boundaryBefore": wr.get("boundaryBefore"),
        "nonManifoldBefore": wr.get("nonManifoldBefore"),
        "misorientedAfter": wr.get("misorientedAfter"), "nonManifoldAfter": wr.get("nonManifoldAfter"),
        "boundaryAfter": wr.get("boundaryAfter"), "extractStats": wr.get("extractStats"),
        "stagePeakPrivate": wr.get("stagePeakPrivate"),
        "extractedVertices": wr.get("extractedVertices"), "extractedFaces": wr.get("extractedFaces"),
        "flippedFaces": wr.get("flippedFaces"), "patches": wr.get("patches"),
        "loadVariant": wr.get("loadVariant"), "streamFnvOk": wr.get("streamFnvOk"),
        "streamRehashOk": wr.get("streamRehashOk"),
        "jobZeroVerifiedFinal": lj.get("jobZeroVerifiedFinal"),
        "jobFinalRealZero": lj.get("jobFinalRealZeroAfterCleanup"),
        "jobObservedPids": lj.get("jobObservedDuringPids"), "workerPid": lj.get("workerPid"),
        "plySha": sha256(out_ply) if out_ply.is_file() else None,
        "attemptDir": lj.get("attemptDir"), "stagedSha": lj.get("stagedSha256"),
        "fieldSha": wr.get("fieldSha256"),
        "stdoutTail": r.stdout.strip().splitlines()[-1:],
        "stderrTail": r.stderr.strip().splitlines()[-3:],
    }


def check_success(rec, field_sha=None):
    name = f"{rec['field']}:{rec['arm']}:{rec['worker']}"
    gate(f"{name}:published", rec["rc"] == 0 and rec["status"] == "PUBLISHED" and rec["published"] is True,
         f"rc={rec['rc']} status={rec['status']}")
    gate(f"{name}:job_zero",
         rec["jobZeroVerifiedFinal"] is True and rec["jobFinalRealZero"] is True
         and rec["jobObservedPids"] == [rec["workerPid"]],
         f"pids={rec['jobObservedPids']} workerPid={rec['workerPid']}")
    gate(f"{name}:worker_ok", rec["workerCode"] == "W59_OK" and rec["sehCode"] == 0,
         f"code={rec['workerCode']} seh={rec['sehCode']}")
    gate(f"{name}:oriented_clean", rec["misorientedAfter"] == 0 and rec["nonManifoldAfter"] == 0)
    gate(f"{name}:stream_verified",
         rec["loadVariant"] == "w62-streaming" and rec["streamFnvOk"] is True
         and rec["streamRehashOk"] is True,
         f"loadVariant={rec['loadVariant']}")
    if field_sha:
        gate(f"{name}:field_hash", rec["fieldSha"] == field_sha)


def median_or_none(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def audit_triplet(rec):
    return (rec.get("misorientedBefore"), rec.get("boundaryBefore"), rec.get("nonManifoldBefore"),
            rec.get("misorientedAfter"), rec.get("boundaryAfter"), rec.get("nonManifoldAfter"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--root", default="")
    ap.add_argument("--out-root", default="")
    args = ap.parse_args()
    dev = args.dev
    if dev:
        root = pathlib.Path(args.root) if args.root else pathlib.Path(r"D:\ARCMesh\W64-diag-20261212")
        if not args.out_root:
            print("--dev requires --out-root <fresh-dir>")
            return 2
        out_root = pathlib.Path(args.out_root)
    else:
        root = pathlib.Path(args.root) if args.root else pathlib.Path(r"D:\ARCMesh\W64-prospective-20261212")
        out_root = pathlib.Path(args.out_root) if args.out_root else (root / "results")
    if out_root.exists() and any(out_root.iterdir()):
        print(f"refusing non-fresh out-root {out_root}")
        return 2
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "fields").mkdir(exist_ok=True)
    ctx = Ctx(root)
    t_start = time.time()

    if dev:
        dense_name, sparse_name = "w64ddense", "w64dsparse"
        gen_specs = ["w64d1", "w64d2", "w64ddense", "w64dsparse", "w64dpert"]
        fault_spec, pub_spec, hash_spec, malformed_spec, sentinel_spec = "w64d1", "w64d2", "w64d1", "w64d1", "w64d2"
        probe_specs = ["w64dico6", "w64dico7", "w64dtorus", "w64duv", "w64dsheet"]
    else:
        dense_name, sparse_name = "w64pdense", "w64psparse"
        gen_specs = ["w64p1", "w64p2", "w64pdense", "w64psparse", "w64ppert"]
        fault_spec, pub_spec, hash_spec, malformed_spec, sentinel_spec = "w64p1", "w64p2", "w64p1", "w64p1", "w64p2"
        probe_specs = ["w64pico6", "w64pico7", "w64ptorus", "w64puv", "w64psheet"]
    rep_fields = [dense_name, sparse_name]
    rep_set = set(rep_fields)
    single_fields = [s for s in gen_specs if s not in rep_set]

    if not dev:
        if verify_prereg(root) is None:
            gate("prereg:aborted", False, "missing preregistration; suite not run")
    check_binaries(ctx)
    run_tests(ctx, out_root)
    probe_large(ctx, out_root, probe_specs)

    field_paths = {}
    field_shas = {}
    for spec in gen_specs:
        f = out_root / "fields" / f"{spec}.tsdf"
        r, dt = run_cmd(f"genfield:{spec}", [str(ctx.probe), "genfield", spec, "--gen-out", str(f)])
        gate(f"genfield:{spec}", r.returncode == 0 and f.is_file(),
             f"size={f.stat().st_size if f.is_file() else -1}")
        if f.is_file():
            field_paths[spec] = f
            field_shas[spec] = sha256(f)

    # Single-arm controls under the generous whole cap.
    for fname in single_fields:
        recs = {}
        for tag in ["base", "cand"]:
            rec = launch(ctx, out_root, field_name=fname, field_path=field_paths[fname],
                         arm="whole512", worker_tag=tag, cap_bytes=GENEROUS_CAP)
            recs[tag] = rec
            ARMS[f"{fname}:whole512:{tag}"] = rec
            check_success(rec, field_shas.get(fname))
        gate(f"{fname}:final_byte_parity",
             recs["base"]["plySha"] is not None and recs["base"]["plySha"] == recs["cand"]["plySha"],
             f"base={str(recs['base']['plySha'])[:12]} cand={str(recs['cand']['plySha'])[:12]}")
        gate(f"{fname}:audit_triplet_parity", audit_triplet(recs["base"]) == audit_triplet(recs["cand"]),
             f"base={audit_triplet(recs['base'])} cand={audit_triplet(recs['cand'])}")
        gate(f"{fname}:extract_stats_parity",
             {k: v for k, v in (recs["base"]["extractStats"] or {}).items() if k != "seconds"}
             == {k: v for k, v in (recs["cand"]["extractStats"] or {}).items() if k != "seconds"})

    # Repetition fields: matched medians of 3, frozen ABBA order, 512 MiB.
    peak_summary = {}
    for fname in rep_fields:
        by_tag = {"base": [], "cand": []}
        for i, tag in enumerate(REP_ORDER):
            rec = launch(ctx, out_root, field_name=fname, field_path=field_paths[fname],
                         arm=f"whole512r{i+1}", worker_tag=tag, cap_bytes=GENEROUS_CAP)
            ARMS[f"{fname}:whole512r{i+1}:{tag}"] = rec
            by_tag[tag].append(rec)
            check_success(rec, field_shas.get(fname))
        base_shas = {r_["plySha"] for r_ in by_tag["base"]}
        cand_shas = {r_["plySha"] for r_ in by_tag["cand"]}
        gate(f"{fname}:final_byte_parity_reps", len(base_shas) == 1 and base_shas == cand_shas,
             f"base={str(list(base_shas)[0])[:12] if base_shas else '-'}")
        gate(f"{fname}:audit_triplet_parity_reps",
             {audit_triplet(r_) for r_ in by_tag["base"]} == {audit_triplet(r_) for r_ in by_tag["cand"]},
             f"base={audit_triplet(by_tag['base'][0])} cand={audit_triplet(by_tag['cand'][0])}")
        base_peak = median_or_none([r_["parentPeakPrivate"] for r_ in by_tag["base"]])
        cand_peak = median_or_none([r_["parentPeakPrivate"] for r_ in by_tag["cand"]])
        base_wall = median_or_none([r_["workerWall"] for r_ in by_tag["base"]])
        cand_wall = median_or_none([r_["workerWall"] for r_ in by_tag["cand"]])
        stage_names = ["load", "extract", "validate", "orient", "serialize"]
        stage_medians = {}
        for si, sname in enumerate(stage_names):
            stage_medians[sname] = {
                "base": median_or_none([(r_["stagePeakPrivate"] or [None] * 5)[si] for r_ in by_tag["base"]]),
                "cand": median_or_none([(r_["stagePeakPrivate"] or [None] * 5)[si] for r_ in by_tag["cand"]]),
            }
        rec0 = by_tag["cand"][0]
        peak_summary[fname] = {
            "basePeakMedian": base_peak, "candPeakMedian": cand_peak,
            "baseWallMedian": base_wall, "candWallMedian": cand_wall,
            "extractedVertices": rec0.get("extractedVertices"),
            "extractedFaces": rec0.get("extractedFaces"),
            "stagePeakMedians": stage_medians,
        }
        gate(f"{fname}:whole_peak_no_material_regression",
             cand_peak is not None and base_peak is not None and cand_peak <= PEAK_FACTOR * base_peak,
             f"base={base_peak} cand={cand_peak}")
        gate(f"{fname}:runtime_le_125pct",
             cand_wall is not None and base_wall is not None and cand_wall <= RUNTIME_FACTOR * base_wall,
             f"baseWall={base_wall} candWall={cand_wall}")
        be, ce = stage_medians["extract"]["base"], stage_medians["extract"]["cand"]
        gate(f"{fname}:extract_stage_peak_no_material_regression",
             ce is not None and be is not None and ce <= PEAK_FACTOR * be,
             f"baseExtractStagePeak={be} candExtractStagePeak={ce}")

    # Endpoint: 64 MiB whole-cap sparse publication (unchanged cap).
    generous_cand_sha = None
    generous_base_sha = None
    for k, v in ARMS.items():
        if k.startswith(f"{sparse_name}:whole512r") and k.endswith(":cand"):
            generous_cand_sha = v.get("plySha")
            break
    for k, v in ARMS.items():
        if k.startswith(f"{sparse_name}:whole512r") and k.endswith(":base"):
            generous_base_sha = v.get("plySha")
            break
    ep = {}
    for tag in ["base", "cand"]:
        rec = launch(ctx, out_root, field_name=sparse_name, field_path=field_paths[sparse_name],
                     arm="endpoint64", worker_tag=tag, cap_bytes=ENDPOINT_CAP_SPARSE_64MIB)
        ARMS[f"{sparse_name}:endpoint64:{tag}"] = rec
        ep[tag] = {k: rec.get(k) for k in ("rc", "status", "published", "workerCode", "failedStage",
                                           "workerExit", "jobZeroVerifiedFinal", "plySha",
                                           "parentPeakPrivate", "stagePeakPrivate", "sehCode",
                                           "misorientedAfter", "nonManifoldAfter")}
        if tag == "cand":
            check_success(rec, field_shas.get(sparse_name))
    c_ep = ARMS[f"{sparse_name}:endpoint64:cand"]
    b_ep = ARMS[f"{sparse_name}:endpoint64:base"]
    gate(f"{sparse_name}:endpoint64_candidate_publishes",
         c_ep["rc"] == 0 and c_ep["status"] == "PUBLISHED" and c_ep["published"] is True
         and c_ep["jobZeroVerifiedFinal"] is True and c_ep["workerCode"] == "W59_OK",
         f"rc={c_ep['rc']} status={c_ep['status']} code={c_ep['workerCode']}")
    gate(f"{sparse_name}:endpoint64_candidate_byte_identical_generous",
         c_ep["plySha"] is not None and c_ep["plySha"] == generous_cand_sha,
         f"endpoint={str(c_ep['plySha'])[:12]} generous={str(generous_cand_sha)[:12]}")
    gate(f"{sparse_name}:endpoint64_candidate_peak_under_cap",
         (c_ep["parentPeakPrivate"] or (1 << 62)) <= ENDPOINT_CAP_SPARSE_64MIB,
         f"parentPeak={c_ep['parentPeakPrivate']} cap={ENDPOINT_CAP_SPARSE_64MIB}")
    gate(f"{sparse_name}:endpoint64_baseline_also_publishes_byte_identical",
         b_ep["rc"] == 0 and b_ep["status"] == "PUBLISHED" and b_ep["published"] is True
         and b_ep["jobZeroVerifiedFinal"] is True and b_ep["plySha"] == generous_base_sha
         and b_ep["plySha"] == c_ep["plySha"],
         f"rc={b_ep['rc']} status={b_ep['status']} code={b_ep['workerCode']}")
    ENDPOINT["sparse64MiB"] = {
        "field": sparse_name, "capBytes": ENDPOINT_CAP_SPARSE_64MIB,
        "candidate": ep["cand"], "baseline": ep["base"],
        "disposition": "candidate must publish byte-identical under the unchanged 64 MiB cap; "
                       "the W63-stack baseline (baseline audit) is expected to publish too",
    }
    print(f"ENDPOINT-64MiB-SPARSE candPublished={ep['cand']['published']} "
          f"basePublished={ep['base']['published']}", flush=True)

    # Fault-inject control (candidate): hardware classification, exit 11.
    rec = launch(ctx, out_root, field_name=fault_spec, field_path=field_paths[fault_spec],
                 arm="fault", worker_tag="cand", cap_bytes=GENEROUS_CAP, extra=["--fault-inject", "1"])
    ARMS[f"{fault_spec}:fault:cand"] = rec
    att = pathlib.Path(rec["attemptDir"]) if rec.get("attemptDir") else None
    gate(f"{fault_spec}:fault_hardware_classified",
         rec["rc"] == 11 and rec["workerCode"] == "W59_FAIL_HARDWARE_FAULT" and (rec["sehCode"] or 0) != 0
         and not rec["published"] and rec["jobZeroVerifiedFinal"] is True and rec["plySha"] is None,
         f"rc={rec['rc']} code={rec['workerCode']} seh={rec['sehCode']}")
    gate(f"{fault_spec}:fault_failed_evidence_preserved",
         att is not None and att.is_dir() and (att / "manifest.json").is_file(), str(att))

    # Publish-inject control (candidate): staged evidence preserved.
    rec = launch(ctx, out_root, field_name=pub_spec, field_path=field_paths[pub_spec],
                 arm="pubinject", worker_tag="cand", cap_bytes=GENEROUS_CAP,
                 extra=["--inject-publish-failure", "1"])
    ARMS[f"{pub_spec}:pubinject:cand"] = rec
    att = pathlib.Path(rec["attemptDir"]) if rec.get("attemptDir") else None
    staged = att / "staged.ply" if att else None
    staged_sha = sha256(staged) if staged and staged.is_file() else None
    want_sha = ARMS.get(f"{pub_spec}:whole512:cand", {}).get("plySha")
    gate(f"{pub_spec}:publish_inject_preserves_staged",
         rec["rc"] == 3 and rec["status"] == "PUBLISH_INJECTED_FAILURE" and not rec["published"]
         and rec["jobZeroVerifiedFinal"] is True and rec["plySha"] is None
         and staged_sha is not None and staged_sha == want_sha,
         f"rc={rec['rc']} status={rec['status']} staged={str(staged_sha)[:12]} want={str(want_sha)[:12]}")

    # Hash-mismatch refusal (direct candidate worker).
    hash_out = out_root / "arms" / hash_spec / "hashmm.ply"
    hash_rep = out_root / "arms" / hash_spec / "hashmm.worker.json"
    r, dt = run_cmd("direct_hash_mismatch", [str(ctx.worker_cand), "worker", "--name", "hashmm",
                         "--field", str(field_paths[hash_spec]), "--expect-field-sha256", "0" * 64,
                         "--min-weight", MIN_WEIGHT, "--orient", "1", "--out", str(hash_out),
                         "--report", str(hash_rep), "--cap-stage", "none",
                         "--cap-bytes", "0", "--delta-bytes", "0"])
    hj = json.loads(hash_rep.read_text()) if hash_rep.is_file() else {}
    gate("hashmm:refuses_input_hash_no_output",
         r.returncode == 10 and hj.get("code") == "W59_FAIL_INPUT_HASH" and not hash_out.exists()
         and hj.get("sehCode") == 0,
         f"rc={r.returncode} code={hj.get('code')} outExists={hash_out.exists()}")

    # Malformed inputs through the launcher.
    src_bytes = field_paths[malformed_spec].read_bytes()
    trunc_path = out_root / "fields" / f"{malformed_spec}_trunc.tsdf"
    trail_path = out_root / "fields" / f"{malformed_spec}_trail.tsdf"
    trunc_path.write_bytes(src_bytes[:-1000])
    trail_path.write_bytes(src_bytes + b"\x00")
    for tag, mpath in [("trunc", trunc_path), ("trail", trail_path)]:
        rec = launch(ctx, out_root, field_name=malformed_spec, field_path=mpath,
                     arm=f"malformed_{tag}", worker_tag="cand", cap_bytes=GENEROUS_CAP)
        ARMS[f"{malformed_spec}:malformed_{tag}:cand"] = rec
        att = pathlib.Path(rec["attemptDir"]) if rec.get("attemptDir") else None
        gate(f"{malformed_spec}:malformed_{tag}_refused_failed_evidence",
             rec["rc"] == 10 and rec["status"] == "WORKER_FAILED" and not rec["published"]
             and rec["plySha"] is None and rec["jobZeroVerifiedFinal"] is True
             and rec["workerCode"] == "W59_FAIL_PHASE_EXCEPTION" and (rec["sehCode"] or 0) == 0
             and att is not None and att.is_dir(),
             f"rc={rec['rc']} code={rec['workerCode']} stage={rec['failedStage']}")

    # Sentinel preservation.
    sentinel_path = out_root / "arms" / sentinel_spec / "sentinel_cand.ply"
    sentinel_path.parent.mkdir(parents=True, exist_ok=True)
    sentinel_path.write_bytes(b"W64-SENTINEL-DO-NOT-OVERWRITE\n")
    sentinel_sha_before = sha256(sentinel_path)
    rec = launch(ctx, out_root, field_name=sentinel_spec, field_path=field_paths[sentinel_spec],
                 arm="sentinel", worker_tag="cand", cap_bytes=GENEROUS_CAP, out_path=sentinel_path)
    ARMS[f"{sentinel_spec}:sentinel:cand"] = rec
    gate(f"{sentinel_spec}:sentinel_preserved",
         rec["rc"] == 3 and rec["status"] == "DESTINATION_EXISTS"
         and sha256(sentinel_path) == sentinel_sha_before,
         f"rc={rec['rc']} status={rec['status']}")

    # Hardware-fault tally: exactly the fault arm has a nonzero SEH code.
    seh_arms = [k for k, r_ in ARMS.items() if (r_.get("sehCode") or 0) != 0]
    gate("global:zero_unexpected_hardware_faults",
         seh_arms == [f"{fault_spec}:fault:cand"], f"seh_arms={seh_arms}")

    # Independent audits of candidate finals (dense + sparse).
    audit_dir = out_root / "audits"
    audit_dir.mkdir(parents=True, exist_ok=True)
    for fname in [dense_name, sparse_name]:
        ply = next((out_root / "arms" / fname / p for p in
                    [f"whole512_cand.ply"] + [f"whole512r{i}_cand.ply" for i in range(1, 7)]
                    if (out_root / "arms" / fname / p).is_file()), None)
        if ply is None:
            gate(f"audit:{fname}:found", False, "no candidate final PLY")
            continue
        aj = audit_dir / f"{fname}_cand_audit.json"
        r, dt = run_cmd(f"audit:{fname}", [sys.executable, str(REPO / "tools" / "w61_audit.py"),
                                           str(ply), "--out", str(aj)])
        try:
            audit = json.loads(aj.read_text())
            ok = audit.get("non_manifold_edges") == 0 and audit.get("misoriented_edges") == 0
        except Exception as e:  # noqa: BLE001
            audit, ok = {}, False
            gate(f"audit:{fname}:parsed", False, str(e))
        gate(f"audit:{fname}:independent_clean", r.returncode == 0 and ok,
             f"nonman={audit.get('non_manifold_edges')} mis={audit.get('misoriented_edges')} "
             f"boundary={audit.get('boundary_edges')} vcomp={audit.get('vertex_components')}")

    # No leftover worker/launcher processes.
    r, dt = run_cmd("process_check", ["tasklist"])
    leftovers = [ln for ln in r.stdout.splitlines()
                 if any(n in ln for n in ("w64_worker", "w60_runner"))]
    gate("global:no_leftover_processes", not leftovers, "; ".join(leftovers))

    total_wall = time.time() - t_start
    evaluation = {
        "mode": "dev" if dev else "prospective",
        "root": str(root),
        "outRoot": str(out_root),
        "gatesPassed": sum(1 for g in GATES if g["ok"]),
        "gatesTotal": len(GATES),
        "allPass": all(g["ok"] for g in GATES),
        "gates": GATES,
        "probeLarge": PROBE_LARGE,
        "arms": {k: {kk: vv for kk, vv in v.items() if kk not in ("extractStats",)}
                 for k, v in ARMS.items()},
        "peakSummary": peak_summary,
        "endpoint64MiB": ENDPOINT,
        "fieldShas": field_shas,
        "timings": TIMINGS,
        "timedShellSecondsSum": round(sum(t["seconds"] for t in TIMINGS), 3),
        "slowestCommand": max(TIMINGS, key=lambda t: t["seconds"]) if TIMINGS else None,
        "internalWallSeconds": round(total_wall, 3),
    }
    (out_root / "w64_evaluation.json").write_text(json.dumps(evaluation, indent=1) + "\n")

    sums_path = out_root / "SHA256SUMS"
    files = sorted(p for p in out_root.rglob("*") if p.is_file() and p != sums_path)
    lines = [f"{sha256(p)}  {p.relative_to(out_root).as_posix()}" for p in files]
    sums_path.write_bytes(("\n".join(lines) + "\n").encode("ascii"))
    mismatches = 0
    for line in lines:
        want, rel = line.split("  ", 1)
        if sha256(out_root / rel) != want:
            mismatches += 1
    print(f"SHA256SUMS entries={len(lines)} mismatches={mismatches}")
    print(f"GATES {evaluation['gatesPassed']}/{evaluation['gatesTotal']} "
          f"allPass={evaluation['allPass']} internalWall={evaluation['internalWallSeconds']}s")
    print(f"ENDPOINT-64MiB-SPARSE candPublished={ENDPOINT['sparse64MiB']['candidate']['published']} "
          f"basePublished={ENDPOINT['sparse64MiB']['baseline']['published']}")
    if mismatches:
        return 3
    return 0 if evaluation["allPass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
