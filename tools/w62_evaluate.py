#!/usr/bin/env python3
"""W62 prospective/dev evaluator (evaluation only).

Drives the unchanged W60 launcher supervising two matched workers that
share the W61 low-memory extractor and W56/W54 stages and differ ONLY
in the load stage:
  base  = pristine W59 worker source (full-buffer AMTS load) + W61 extractor
  cand  = W62 streaming-load worker (tools/w62_runner.cpp) + W61 extractor

Modes:
  python tools/w62_evaluate.py --dev --out-root <fresh-dir>
      Pre-freeze diagnostics on dev specs (wd*) in the diag root.
  python tools/w62_evaluate.py [--root <prospective-root>]
      THE single prospective run: verifies PREREGISTRATION.json, then
      runs the frozen suite on prospective specs (wp*) only. Refuses a
      non-fresh results directory. No retries, no retuning after freeze.

Frozen gates (see preregistration): decoded-field parity via direct
probe buffered-vs-stream (pre-orientation PLY + stats), final PLY parity
per field, >=20% median whole-process peak reduction on the dense field
under the same 512 MiB W60 whole cap, sparse/control peak no material
regression (<=1.05x), <=1.25x median worker wall, launcher peak no
material regression (its hashing already streams; measured separately),
load-preflight demand delta equals fileSize-chunk, discriminating dense
cap (candidate publishes, baseline refuses at load), malformed/hash
refusals, concurrent-change denial during the held load handle,
sentinel preservation, fault-inject hardware classification (exit 11),
publish-inject staged preservation, zero Job members on every launch,
zero unexpected SEH. The 64 MiB sparse publication check is a SEPARATE
explicit outstanding endpoint (recorded, not a primary gate).
"""
import argparse
import ctypes
import ctypes.wintypes as wt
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
REDUCTION_THRESHOLD = 0.20
RUNTIME_FACTOR = 1.25
SPARSE_PEAK_FACTOR = 1.05
LAUNCHER_PEAK_FACTOR = 1.25
LAUNCHER_PEAK_SLACK = 4 * 1024 * 1024
DISC_CAP_DENSE = 131 * 1024 * 1024  # floor-to-MiB midpoint of dev dense medians (166,023,168 / 110,211,072)
ENDPOINT_CAP_SPARSE_64MIB = 64 * 1024 * 1024
CHUNK_BYTES = 65536
TESTS_CHECKS = 56
REPS = 3
REP_ORDER = ["base", "cand", "cand", "base", "base", "cand"]
MIN_WEIGHT = "1.1"

GATES = []
TIMINGS = []
ARMS = {}
ENDPOINT = {}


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


def parse_kv_lines(text):
    out = {}
    for line in text.splitlines():
        for tok in line.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                out[k] = v
    return out


# ---- Launcher-process peak polling (separate measurement) --------------------
_PSAPI = ctypes.WinDLL("psapi")


class _PMCEx(ctypes.Structure):
    _fields_ = [
        ("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t),
        ("PrivateUsage", ctypes.c_size_t),
    ]


def process_peak_private(pid):
    h = ctypes.windll.kernel32.OpenProcess(0x0400 | 0x0010, False, pid)
    if not h:
        return 0
    try:
        c = _PMCEx()
        c.cb = ctypes.sizeof(c)
        ok = _PSAPI.GetProcessMemoryInfo(h, ctypes.byref(c), ctypes.sizeof(c))
        return int(c.PeakPagefileUsage) if ok else 0
    finally:
        ctypes.windll.kernel32.CloseHandle(h)


class Ctx:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.probe = self.root / "build-probe" / "w62_probe.exe"
        self.tests = self.root / "build-tests" / "w62_tests.exe"
        self.launcher = self.root / "build-launcher" / "w60_runner.exe"
        self.worker_base = self.root / "build-baseworker" / "w62_worker_base.exe"
        self.worker_cand = self.root / "build-candworker" / "w62_worker_cand.exe"


def check_binaries(ctx):
    for label, path in [("probe", ctx.probe), ("tests", ctx.tests), ("launcher", ctx.launcher),
                        ("worker_base", ctx.worker_base), ("worker_cand", ctx.worker_cand)]:
        gate(f"binary:{label}", path.is_file(), str(path))
    if ctx.worker_cand.is_file():
        b = ctx.worker_cand.read_bytes()
        gate("binary:candidate_worker_is_w62stream_w61", b"w62-streaming" in b and b"w61 lowmem" in b,
             "candidate worker contains w62-streaming + w61 markers")
    if ctx.worker_base.is_file():
        b = ctx.worker_base.read_bytes()
        gate("binary:baseline_worker_is_w61_buffered",
             b"w61 lowmem" in b and b"w62-streaming" not in b,
             "baseline worker contains w61 marker, not w62-streaming")
    if ctx.probe.is_file():
        b = ctx.probe.read_bytes()
        gate("binary:probe_is_w62stream_w61", b"w62-streaming" in b and b"w61 lowmem" in b,
             "probe contains both markers")
    return all(g["ok"] for g in GATES[-8:])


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
        cfg.get("reductionThreshold") == REDUCTION_THRESHOLD
        and cfg.get("runtimeFactor") == RUNTIME_FACTOR
        and cfg.get("sparsePeakFactor") == SPARSE_PEAK_FACTOR
        and cfg.get("launcherPeakFactor") == LAUNCHER_PEAK_FACTOR
        and cfg.get("launcherPeakSlackBytes") == LAUNCHER_PEAK_SLACK
        and cfg.get("generousCapBytes") == GENEROUS_CAP
        and cfg.get("discCapDenseBytes") == DISC_CAP_DENSE
        and cfg.get("endpoint64MiBSparseBytes") == ENDPOINT_CAP_SPARSE_64MIB
        and cfg.get("chunkBytes") == CHUNK_BYTES
        and cfg.get("testsChecks") == TESTS_CHECKS
        and cfg.get("reps") == REPS
        and cfg.get("repOrder") == REP_ORDER
        and cfg.get("minWeight") == MIN_WEIGHT
    )
    gate("prereg:config", cfg_ok, json.dumps(cfg, sort_keys=True))
    return prereg


def run_tests(ctx, out_root):
    work = out_root / "test-work"
    work.mkdir(parents=True, exist_ok=True)
    r, dt = run_cmd("w62_tests", [str(ctx.tests), str(work)])
    (out_root / "tests_stdout.txt").write_text(r.stdout + "\nSTDERR\n" + r.stderr)
    m = re.search(r"checks=(\d+) failures=(\d+)", r.stdout)
    ok = r.returncode == 0 and m and int(m.group(2)) == 0 and int(m.group(1)) == TESTS_CHECKS
    gate("tests:w62_tests", ok, f"rc={r.returncode} wall={dt:.2f}s out={m.group(0) if m else 'unparsed'}")
    gate("tests:concurrent_and_malformed_ran",
         "concurrentWriteDenied" in r.stdout and "rejectTrailingByte" in r.stdout
         and "estimatorValidDemand" in r.stdout)


STAT_KEYS = ["vertices", "triangles", "edges", "boundary", "nonmanifold", "misoriented",
             "repeated", "components", "largestFaces", "crossingLoops", "sharedFaceFallbacks",
             "diagonalInfeasibleLoops", "degenerateTriangles", "conflictLoops",
             "conflictResolvedLoops", "conflictClusters", "conflictMaxClusterLoops",
             "conflictSharedFaceDiagonals", "conflictWindingLoops", "conflictChangedLoops",
             "conflictChangedTriangles", "conflictSearchNodes"]


def direct_parity(ctx, out_root, specs, field_paths, field_shas):
    """Buffered vs streaming load over the identical W61 extractor."""
    ddir = out_root / "direct"
    ddir.mkdir(parents=True, exist_ok=True)
    results = {}

    def probe_file(load, spec):
        ply = ddir / f"{spec}_{load}.ply"
        args = [str(ctx.probe), "field", str(field_paths[spec]), "candidate", MIN_WEIGHT, str(ply),
                "--load", load]
        if load == "stream":
            args += ["--expect-sha256", field_shas[spec]]
        r, dt = run_cmd(f"probe:{spec}:{load}", args)
        kv = parse_kv_lines(r.stdout)
        h = sha256(ply) if ply.is_file() and r.returncode == 0 else None
        (ddir / f"{spec}_{load}.txt").write_text(r.stdout + "\nSTDERR\n" + r.stderr)
        return r, kv, h

    for spec in specs:
        rb, kb, hb = probe_file("buffered", spec)
        rc, kc, hc = probe_file("stream", spec)
        same_stats = all(kb.get(k) == kc.get(k) for k in STAT_KEYS)
        gate(f"direct:{spec}:byte_parity", rb.returncode == 0 and rc.returncode == 0 and hb == hc and hb is not None,
             f"buffered={str(hb)[:12]} stream={str(hc)[:12]}")
        gate(f"direct:{spec}:stats_parity", same_stats,
             " ".join(f"{k}={kc.get(k)}" for k in ["vertices", "triangles", "boundary", "nonmanifold", "misoriented", "conflictLoops"]))
        gate(f"direct:{spec}:stream_verification_tokens",
             kb.get("loadVariant") == "buffered" and kc.get("loadVariant") == "stream"
             and kc.get("streamFnvOk") == "1" and kc.get("streamShaPass1") == field_shas[spec]
             and kc.get("streamShaPass2") == field_shas[spec],
             f"streamSha1={str(kc.get('streamShaPass1'))[:12]} fnv={kc.get('streamFnvOk')}")
        gate(f"direct:{spec}:clean_topology",
             kc.get("nonmanifold") == "0" and kc.get("sharedFaceFallbacks") == "0" and kc.get("repeated") == "0")
        results[spec] = {"bufferedSha": hb, "streamSha": hc,
                         "peakPrivateBuffered": int(kb.get("peakPrivateBytes", 0) or 0),
                         "peakPrivateStream": int(kc.get("peakPrivateBytes", 0) or 0)}
    return results


def launch(ctx, out_root, *, field_name, field_path, arm, worker_tag, cap_bytes,
           extra=None, out_path=None):
    worker = ctx.worker_base if worker_tag == "base" else ctx.worker_cand
    arm_dir = out_root / "arms" / field_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{arm}_{worker_tag}"
    out_ply = pathlib.Path(out_path) if out_path else arm_dir / f"{stem}.ply"
    rep = arm_dir / f"{stem}.worker.json"
    lrep = arm_dir / f"{stem}.launch.json"
    label = f"launch:{field_name}:{stem}"
    argv = [str(ctx.launcher), "launch", "--name", f"{field_name}-{stem}",
            "--field", str(field_path), "--min-weight", MIN_WEIGHT, "--orient", "1",
            "--out", str(out_ply), "--report", str(rep), "--launch-report", str(lrep),
            "--worker-exe", str(worker), "--cap-stage", "whole",
            "--cap-bytes", str(cap_bytes), "--delta-bytes", "0",
            "--timeout-seconds", "180"] + list(extra or [])
    t0 = time.perf_counter()
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    launcher_peak = 0
    while proc.poll() is None:
        launcher_peak = max(launcher_peak, process_peak_private(proc.pid))
        time.sleep(0.005)
    so, se = proc.communicate()
    dt = time.perf_counter() - t0
    TIMINGS.append({"label": label, "seconds": round(dt, 3), "rc": proc.returncode})
    lj = json.loads(lrep.read_text()) if lrep.is_file() else {}
    wr = json.loads(rep.read_text()) if rep.is_file() else {}
    rec = {
        "field": field_name, "arm": arm, "worker": worker_tag, "rc": proc.returncode,
        "wallLaunchSec": round(dt, 3), "status": lj.get("status"), "published": lj.get("published"),
        "workerExit": lj.get("workerExitCode"), "parentPeakPrivate": lj.get("parentPeakPrivateBytes"),
        "launcherPeakPrivatePoll": launcher_peak,
        "workerWall": wr.get("wallSeconds"), "workerCode": wr.get("code"), "sehCode": wr.get("sehCode"),
        "failedStage": wr.get("failedStage"),
        "misorientedAfter": wr.get("misorientedAfter"), "nonManifoldAfter": wr.get("nonManifoldAfter"),
        "boundaryAfter": wr.get("boundaryAfter"), "extractStats": wr.get("extractStats"),
        "stagePeakPrivate": wr.get("stagePeakPrivate"),
        "loadLowerBoundBytes": wr.get("loadLowerBoundBytes"),
        "loadVariant": wr.get("loadVariant"), "streamFnvOk": wr.get("streamFnvOk"),
        "streamRehashOk": wr.get("streamRehashOk"), "streamFileBytes": wr.get("streamFileBytes"),
        "streamDecodedDemandBytes": wr.get("streamDecodedDemandBytes"),
        "peakAtLoadEnd": wr.get("peakAtLoadEnd"),
        "jobZeroVerifiedFinal": lj.get("jobZeroVerifiedFinal"),
        "jobFinalRealZero": lj.get("jobFinalRealZeroAfterCleanup"),
        "jobObservedPids": lj.get("jobObservedDuringPids"), "workerPid": lj.get("workerPid"),
        "plySha": sha256(out_ply) if out_ply.is_file() else None,
        "attemptDir": lj.get("attemptDir"), "stagedSha": lj.get("stagedSha256"),
        "fieldSha": wr.get("fieldSha256"), "stdoutTail": so.strip().splitlines()[-1:],
        "stderrTail": se.strip().splitlines()[-3:],
    }
    return rec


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
    if rec["worker"] == "cand":
        gate(f"{name}:stream_verified",
             rec["loadVariant"] == "w62-streaming" and rec["streamFnvOk"] is True
             and rec["streamRehashOk"] is True,
             f"loadVariant={rec['loadVariant']} fnv={rec['streamFnvOk']} rehash={rec['streamRehashOk']}")
    if field_sha:
        gate(f"{name}:field_hash", rec["fieldSha"] == field_sha)


def median_or_none(vals):
    vals = [v for v in vals if v is not None]
    return statistics.median(vals) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev", action="store_true")
    ap.add_argument("--root", default="")
    ap.add_argument("--out-root", default="")
    args = ap.parse_args()
    dev = args.dev
    if dev:
        root = pathlib.Path(args.root) if args.root else pathlib.Path(r"D:\ARCMesh\W62-diag-20261212")
        if not args.out_root:
            print("--dev requires --out-root <fresh-dir>")
            return 2
        out_root = pathlib.Path(args.out_root)
    else:
        root = pathlib.Path(args.root) if args.root else pathlib.Path(r"D:\ARCMesh\W62-prospective-20261212")
        out_root = pathlib.Path(args.out_root) if args.out_root else (root / "results")
    if out_root.exists() and any(out_root.iterdir()):
        print(f"refusing non-fresh out-root {out_root}")
        return 2
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "fields").mkdir(exist_ok=True)
    ctx = Ctx(root)
    t_start = time.time()

    if dev:
        dense_name, sparse_name = "wddense", "wdsparse"
        gen_specs = ["wd1", "wd2", "wddense", "wdsparse", "wdpert", "wdadj"]
        fault_spec, pub_spec, concurrent_spec = "wd1", "wd2", "wd2"
        hash_spec, malformed_spec = "wd1", "wd1"
    else:
        dense_name, sparse_name = "wpdense", "wpsparse"
        gen_specs = ["wp1", "wp2", "wpdense", "wpsparse", "wppert", "wpadj"]
        fault_spec, pub_spec, concurrent_spec = "wp1", "wp2", "wp2"
        hash_spec, malformed_spec = "wp1", "wp1"
    rep_fields = [dense_name, sparse_name]
    rep_set = set(rep_fields)
    single_fields = [s for s in gen_specs if s not in rep_set]

    prereg = None
    if not dev:
        prereg = verify_prereg(root)
        if prereg is None:
            gate("prereg:aborted", False, "missing preregistration; suite not run")
    check_binaries(ctx)
    run_tests(ctx, out_root)

    # Generate AMTS fields (prospective specs touched only in prospective mode).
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

    direct = direct_parity(ctx, out_root, gen_specs, field_paths, field_shas)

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
        base_shas = {r["plySha"] for r in by_tag["base"]}
        cand_shas = {r["plySha"] for r in by_tag["cand"]}
        gate(f"{fname}:final_byte_parity_reps", len(base_shas) == 1 and base_shas == cand_shas,
             f"base={str(list(base_shas)[0])[:12] if base_shas else '-'}")
        base_peak = median_or_none([r["parentPeakPrivate"] for r in by_tag["base"]])
        cand_peak = median_or_none([r["parentPeakPrivate"] for r in by_tag["cand"]])
        base_wall = median_or_none([r["workerWall"] for r in by_tag["base"]])
        cand_wall = median_or_none([r["workerWall"] for r in by_tag["cand"]])
        base_lpeak = median_or_none([r["launcherPeakPrivatePoll"] for r in by_tag["base"]])
        cand_lpeak = median_or_none([r["launcherPeakPrivatePoll"] for r in by_tag["cand"]])
        base_lb = median_or_none([r["loadLowerBoundBytes"] for r in by_tag["base"]])
        cand_lb = median_or_none([r["loadLowerBoundBytes"] for r in by_tag["cand"]])
        reduction = None
        if base_peak and cand_peak is not None:
            reduction = (base_peak - cand_peak) / base_peak
        fsize = field_paths[fname].stat().st_size
        lb_delta = (base_lb - cand_lb) if (base_lb is not None and cand_lb is not None) else None
        peak_summary[fname] = {"basePeakMedian": base_peak, "candPeakMedian": cand_peak,
                               "reduction": reduction, "baseWallMedian": base_wall,
                               "candWallMedian": cand_wall,
                               "baseLauncherPeakMedianPoll": base_lpeak,
                               "candLauncherPeakMedianPoll": cand_lpeak,
                               "baseLoadLBMedian": base_lb, "candLoadLBMedian": cand_lb,
                               "fieldSizeBytes": fsize,
                               "baseStagePeakExtractMedian": median_or_none(
                                   [(r["stagePeakPrivate"] or [None] * 5)[1] for r in by_tag["base"]]),
                               "candStagePeakExtractMedian": median_or_none(
                                   [(r["stagePeakPrivate"] or [None] * 5)[1] for r in by_tag["cand"]])}
        if fname == dense_name:
            gate(f"{fname}:peak_reduction_ge20pct",
                 reduction is not None and reduction >= REDUCTION_THRESHOLD,
                 f"base={base_peak} cand={cand_peak} reduction={reduction}")
        else:
            gate(f"{fname}:peak_no_material_regression",
                 cand_peak is not None and base_peak is not None
                 and cand_peak <= SPARSE_PEAK_FACTOR * base_peak,
                 f"base={base_peak} cand={cand_peak} ratio={(cand_peak / base_peak) if base_peak and cand_peak else None}")
        gate(f"{fname}:runtime_le_125pct",
             cand_wall is not None and base_wall is not None and cand_wall <= RUNTIME_FACTOR * base_wall,
             f"baseWall={base_wall} candWall={cand_wall}")
        gate(f"{fname}:launcher_peak_no_material_regression",
             cand_lpeak is not None and base_lpeak is not None
             and cand_lpeak <= LAUNCHER_PEAK_FACTOR * base_lpeak + LAUNCHER_PEAK_SLACK,
             f"baseLauncherPeakPoll={base_lpeak} candLauncherPeakPoll={cand_lpeak}")
        gate(f"{fname}:load_preflight_demand_delta",
             lb_delta is not None and abs(lb_delta - (fsize - CHUNK_BYTES)) <= 1024 * 1024,
             f"baseLB={base_lb} candLB={cand_lb} delta={lb_delta} want={fsize - CHUNK_BYTES}")

    # Discriminating dense cap (frozen from dev medians): cand publishes,
    # baseline refuses at load preflight.
    for tag in ["base", "cand"]:
        rec = launch(ctx, out_root, field_name=dense_name, field_path=field_paths[dense_name],
                     arm="discdense", worker_tag=tag, cap_bytes=DISC_CAP_DENSE)
        ARMS[f"{dense_name}:discdense:{tag}"] = rec
    b_disc = ARMS[f"{dense_name}:discdense:base"]
    c_disc = ARMS[f"{dense_name}:discdense:cand"]
    gate(f"{dense_name}:disc_cap_candidate_publishes",
         c_disc["rc"] == 0 and c_disc["status"] == "PUBLISHED" and c_disc["jobZeroVerifiedFinal"] is True,
         f"rc={c_disc['rc']} status={c_disc['status']} code={c_disc['workerCode']} cap={DISC_CAP_DENSE}")
    gate(f"{dense_name}:disc_cap_baseline_refuses_load",
         b_disc["rc"] == 10 and b_disc["status"] == "WORKER_FAILED" and not b_disc["published"]
         and b_disc["jobZeroVerifiedFinal"] is True and b_disc["plySha"] is None
         and b_disc["workerCode"] == "W59_FAIL_MEMORY_CAP_LOAD",
         f"rc={b_disc['rc']} code={b_disc['workerCode']} stage={b_disc['failedStage']}")
    att = pathlib.Path(b_disc["attemptDir"]) if b_disc.get("attemptDir") else None
    gate(f"{dense_name}:disc_failed_attempt_preserved",
         att is not None and att.is_dir() and (att / "manifest.json").is_file(), str(att))

    # ---- Separate outstanding endpoint: 64 MiB sparse publication ----
    ep = {}
    for tag in ["base", "cand"]:
        rec = launch(ctx, out_root, field_name=sparse_name, field_path=field_paths[sparse_name],
                     arm="endpoint64", worker_tag=tag, cap_bytes=ENDPOINT_CAP_SPARSE_64MIB)
        ARMS[f"{sparse_name}:endpoint64:{tag}"] = rec
        ep[tag] = {k: rec.get(k) for k in ("rc", "status", "published", "workerCode", "failedStage",
                                           "workerExit", "jobZeroVerifiedFinal", "plySha",
                                           "parentPeakPrivate")}
    ENDPOINT["sparse64MiB"] = {
        "field": sparse_name, "capBytes": ENDPOINT_CAP_SPARSE_64MIB,
        "candidatePublished": bool(ep["cand"]["published"]),
        "candidate": ep["cand"], "baseline": ep["base"],
        "disposition": "SEPARATE OUTSTANDING ENDPOINT - not counted in primary gates; "
                       "reported honestly in the W62 record (no cap raise, no retune)",
    }
    print(f"OUTSTANDING-ENDPOINT-64MiB-SPARSE published={ENDPOINT['sparse64MiB']['candidatePublished']} "
          f"candCode={ep['cand']['workerCode']} candStage={ep['cand']['failedStage']} "
          f"baseCode={ep['base']['workerCode']} baseStage={ep['base']['failedStage']}", flush=True)

    # Fault-inject control (candidate): hardware classification, exit 11.
    rec = launch(ctx, out_root, field_name=fault_spec, field_path=field_paths[fault_spec],
                 arm="fault", worker_tag="cand", cap_bytes=GENEROUS_CAP, extra=["--fault-inject", "1"])
    ARMS[f"{fault_spec}:fault:cand"] = rec
    gate(f"{fault_spec}:fault_hardware_classified",
         rec["rc"] == 11 and rec["workerCode"] == "W59_FAIL_HARDWARE_FAULT" and (rec["sehCode"] or 0) != 0
         and not rec["published"] and rec["jobZeroVerifiedFinal"] is True and rec["plySha"] is None,
         f"rc={rec['rc']} code={rec['workerCode']} seh={rec['sehCode']}")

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

    # Hash-mismatch refusal (direct candidate worker, no launcher needed:
    # the launcher always supplies the file's own hash).
    {
    }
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

    # Malformed inputs through the launcher (hash matches the mutated
    # bytes; structure/FNV validation must refuse before publication).
    src_bytes = field_paths[malformed_spec].read_bytes()
    trunc_path = out_root / "fields" / f"{malformed_spec}_trunc.tsdf"
    trail_path = out_root / "fields" / f"{malformed_spec}_trail.tsdf"
    trunc_path.write_bytes(src_bytes[:-1000])
    trail_path.write_bytes(src_bytes + b"\x00")
    for tag, mpath in [("trunc", trunc_path), ("trail", trail_path)]:
        rec = launch(ctx, out_root, field_name=malformed_spec, field_path=mpath,
                     arm=f"malformed_{tag}", worker_tag="cand", cap_bytes=GENEROUS_CAP)
        ARMS[f"{malformed_spec}:malformed_{tag}:cand"] = rec
        gate(f"{malformed_spec}:malformed_{tag}_refused",
             rec["rc"] == 10 and rec["status"] == "WORKER_FAILED" and not rec["published"]
             and rec["plySha"] is None and rec["jobZeroVerifiedFinal"] is True
             and rec["workerCode"] == "W59_FAIL_PHASE_EXCEPTION" and (rec["sehCode"] or 0) == 0,
             f"rc={rec['rc']} code={rec['workerCode']} stage={rec['failedStage']}")

    # Sentinel preservation: pre-existing destination refuses, bytes intact.
    sentinel_path = out_root / "arms" / concurrent_spec / "sentinel_cand.ply"
    sentinel_path.parent.mkdir(parents=True, exist_ok=True)
    sentinel_path.write_bytes(b"W62-SENTINEL-DO-NOT-OVERWRITE\n")
    sentinel_sha_before = sha256(sentinel_path)
    rec = launch(ctx, out_root, field_name=concurrent_spec, field_path=field_paths[concurrent_spec],
                 arm="sentinel", worker_tag="cand", cap_bytes=GENEROUS_CAP, out_path=sentinel_path)
    ARMS[f"{concurrent_spec}:sentinel:cand"] = rec
    gate(f"{concurrent_spec}:sentinel_preserved",
         rec["rc"] == 3 and rec["status"] == "DESTINATION_EXISTS"
         and sha256(sentinel_path) == sentinel_sha_before,
         f"rc={rec['rc']} status={rec['status']}")

    # Concurrent-change prevention end-to-end: worker holds the load
    # handle (--hold-load-ms); write/rename probes must be denied.
    conc = run_concurrent_arm(ctx, out_root, concurrent_spec, field_paths[concurrent_spec])
    ARMS[f"{concurrent_spec}:concurrent:cand"] = conc["rec"]
    gate(f"{concurrent_spec}:concurrent_writes_denied",
         conc["writeDenied"] and conc["readWriteDenied"] and conc["renameDenied"],
         f"write={conc['writeDenied']} readwrite={conc['readWriteDenied']} rename={conc['renameDenied']}")
    gate(f"{concurrent_spec}:concurrent_published_parity_zero",
         conc["rec"]["rc"] == 0 and conc["rec"]["status"] == "PUBLISHED"
         and conc["rec"]["plySha"] == ARMS.get(f"{concurrent_spec}:whole512:cand", {}).get("plySha")
         and conc["rec"]["jobZeroVerifiedFinal"] is True,
         f"rc={conc['rec']['rc']} status={conc['rec']['status']}")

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
                 if any(n in ln for n in ("w62_worker", "w60_runner"))]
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
        "arms": {k: {kk: vv for kk, vv in v.items() if kk not in ("extractStats",)}
                 for k, v in ARMS.items()},
        "peakSummary": peak_summary,
        "direct": direct,
        "outstandingEndpoint": ENDPOINT,
        "fieldShas": field_shas,
        "timings": TIMINGS,
        "timedShellSecondsSum": round(sum(t["seconds"] for t in TIMINGS), 3),
        "slowestCommand": max(TIMINGS, key=lambda t: t["seconds"]) if TIMINGS else None,
        "internalWallSeconds": round(total_wall, 3),
    }
    (out_root / "w62_evaluation.json").write_text(json.dumps(evaluation, indent=1) + "\n")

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
    print(f"OUTSTANDING-ENDPOINT-64MiB-SPARSE published={ENDPOINT['sparse64MiB']['candidatePublished']} "
          f"(separate endpoint, not in primary gates)")
    if mismatches:
        return 3
    return 0 if evaluation["allPass"] else 1


def run_concurrent_arm(ctx, out_root, field_name, field_path):
    """Launcher arm with --hold-load-ms: probe write/rename denial via
    CreateFileW(OPEN_EXISTING, no truncate) + MoveFileW while the worker
    holds its stable load handle. Nothing is written or moved by probes
    that succeed; denial is the expected outcome."""
    arm_dir = out_root / "arms" / field_name
    stem = "concurrent_cand"
    out_ply = arm_dir / f"{stem}.ply"
    rep = arm_dir / f"{stem}.worker.json"
    lrep = arm_dir / f"{stem}.launch.json"
    argv = [str(ctx.launcher), "launch", "--name", f"{field_name}-{stem}",
            "--field", str(field_path), "--min-weight", MIN_WEIGHT, "--orient", "1",
            "--out", str(out_ply), "--report", str(rep), "--launch-report", str(lrep),
            "--worker-exe", str(ctx.worker_cand), "--cap-stage", "whole",
            "--cap-bytes", str(GENEROUS_CAP), "--delta-bytes", "0",
            "--timeout-seconds", "180", "--hold-load-ms", "6000"]
    t0 = time.perf_counter()
    proc = subprocess.Popen(argv, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(1.5)
    k32 = ctypes.windll.kernel32
    k32.CreateFileW.restype = wt.HANDLE
    k32.CreateFileW.argtypes = [wt.LPCWSTR, wt.DWORD, wt.DWORD, ctypes.c_void_p, wt.DWORD, wt.DWORD,
                                wt.HANDLE]
    fpath = str(field_path)
    INVALID = ctypes.c_void_p(-1).value

    def probe(access, share):
        h = k32.CreateFileW(fpath, access, share, None, 3, 0x80, None)  # OPEN_EXISTING, NORMAL
        if h and ctypes.c_void_p(h).value != INVALID:
            k32.CloseHandle(h)
            return False
        return True

    write_denied = probe(0x40000000, 0)          # GENERIC_WRITE, no sharing
    rw_denied = probe(0x40000000 | 0x80000000, 1)  # GENERIC_READ|WRITE, FILE_SHARE_READ
    moved = arm_dir / "concurrent_moved.tsdf"
    rename_denied = not k32.MoveFileW(fpath, str(moved))
    so, se = proc.communicate()
    dt = time.perf_counter() - t0
    TIMINGS.append({"label": f"launch:{field_name}:{stem}", "seconds": round(dt, 3), "rc": proc.returncode})
    lj = json.loads(lrep.read_text()) if lrep.is_file() else {}
    wr = json.loads(rep.read_text()) if rep.is_file() else {}
    rec = {
        "field": field_name, "arm": "concurrent", "worker": "cand", "rc": proc.returncode,
        "wallLaunchSec": round(dt, 3), "status": lj.get("status"), "published": lj.get("published"),
        "workerExit": lj.get("workerExitCode"), "parentPeakPrivate": lj.get("parentPeakPrivateBytes"),
        "launcherPeakPrivatePoll": 0,
        "workerWall": wr.get("wallSeconds"), "workerCode": wr.get("code"), "sehCode": wr.get("sehCode"),
        "failedStage": wr.get("failedStage"),
        "jobZeroVerifiedFinal": lj.get("jobZeroVerifiedFinal"),
        "jobFinalRealZero": lj.get("jobFinalRealZeroAfterCleanup"),
        "jobObservedPids": lj.get("jobObservedDuringPids"), "workerPid": lj.get("workerPid"),
        "plySha": sha256(out_ply) if out_ply.is_file() else None,
        "attemptDir": lj.get("attemptDir"), "fieldSha": wr.get("fieldSha256"),
        "holdLoadMs": wr.get("holdLoadMs"),
    }
    return {"rec": rec, "writeDenied": bool(write_denied), "readWriteDenied": bool(rw_denied),
            "renameDenied": bool(rename_denied)}


if __name__ == "__main__":
    raise SystemExit(main())
