#!/usr/bin/env python3
"""W63 prospective/dev evaluator (evaluation only).

Drives the unchanged W60 launcher supervising two matched workers that
share the W62 streaming load, the W61 low-memory extractor and the W56
serialized-safety gates and differ ONLY in the orient stage:
  base  = W62 candidate worker (tools/w62_runner.cpp, frozen W56/W54 orient)
  cand  = W63 worker (tools/w63_runner.cpp, compact w63 orient in place)

Modes:
  python tools/w63_evaluate.py --dev --out-root <fresh-dir>
      Pre-freeze diagnostics on dev specs (w63d*) in the diag root.
  python tools/w63_evaluate.py [--root <prospective-root>]
      THE single prospective run: verifies PREREGISTRATION.json, then
      runs the frozen suite on prospective specs (w63p*) only. Refuses a
      non-fresh results directory. No retries, no retuning after freeze.

Frozen primary gates (see preregistration): w63 native tests (143);
direct probe pre-orientation buffered-vs-stream parity; direct probe
orient parity (baseline vs compact, unscrambled and scrambled) incl.
full diag text and compact peak <= baseline peak; final PLY byte parity
per field/rep; at the 512 MiB generous cap both rep fields: median whole
peak <=1.05x baseline, median worker wall <=1.25x, launcher poll peak
<=1.25x+4MiB, candidate orient lower bound equals the proven compact
formula, candidate orient stage-peak median <= baseline; PRIMARY
ENDPOINT: at the unchanged 64 MiB whole cap the sparse field candidate
publishes byte-identical to its generous final while the baseline
refuses at orient (W59_FAIL_MEMORY_CAP_ORIENT); retained W29 ordinary /
thin-gap regression (hash-allowlisted fields, W54 reference final
hashes, natural flip counts); fault-inject hardware classification,
publish-inject staged preservation, hash-mismatch and malformed
refusals, sentinel preservation, concurrent-change denial during the
held load handle, zero Job members on every launch, zero unexpected
SEH, independent audits clean.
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
RUNTIME_FACTOR = 1.25
PEAK_FACTOR = 1.05
LAUNCHER_PEAK_FACTOR = 1.25
LAUNCHER_PEAK_SLACK = 4 * 1024 * 1024
ENDPOINT_CAP_SPARSE_64MIB = 64 * 1024 * 1024
CHUNK_BYTES = 65536
TESTS_CHECKS = 143
REPS = 3
REP_ORDER = ["base", "cand", "cand", "base", "base", "cand"]
MIN_WEIGHT = "1.1"
ORIENT_VARIANT = "w63-compact-orient"

# W52 hash-allowlisted retained W29 synthetic development-positive fields
# (regression only, exactly as in W61/W62; hashes verified before use).
RETAINED = {
    "ordinary": {
        "field": "D:/ARCMesh/W29-topology-admission-20261211/runs/eval-ordinary-ring24/native/dense/field.tsdf",
        "fieldSha": "4f6cbe32fe1b47648ab27f1e22213fecc67a2b20b0588da65a4debafa2004c9b",
        "finalPlyShaW54": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
        "flippedFaces": 64,
    },
    "thingap": {
        "field": "D:/ARCMesh/W29-topology-admission-20261211/runs/eval-thin-gap-small-part-32/native/dense/field.tsdf",
        "fieldSha": "6bf73603e96559fa4d254b22dec41116b402113c8c43e23ef3445dafa78f24cc",
        "finalPlyShaW54": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
        "flippedFaces": 104,
    },
}


def orient_lb63(vertices, faces):
    """Mirror of w63::orientLowerBoundBytes63 (proven compact formula)."""
    if not faces:
        return 0
    return max(16 * faces, 8 * vertices, 8 * faces + 4 * vertices, 62 * faces)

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
        self.probe = self.root / "build-probe" / "w63_probe.exe"
        self.tests = self.root / "build-tests" / "w63_tests.exe"
        self.launcher = self.root / "build-launcher" / "w60_runner.exe"
        self.worker_base = self.root / "build-baseworker" / "w63_worker_base.exe"
        self.worker_cand = self.root / "build-candworker" / "w63_worker_cand.exe"


def check_binaries(ctx):
    for label, path in [("probe", ctx.probe), ("tests", ctx.tests), ("launcher", ctx.launcher),
                        ("worker_base", ctx.worker_base), ("worker_cand", ctx.worker_cand)]:
        gate(f"binary:{label}", path.is_file(), str(path))
    if ctx.worker_cand.is_file():
        b = ctx.worker_cand.read_bytes()
        gate("binary:candidate_worker_is_w63compact_w62stream_w61",
             b"w63-compact-orient" in b and b"w62-streaming" in b and b"w61 lowmem" in b,
             "candidate worker contains w63-compact-orient + w62-streaming + w61 markers")
    if ctx.worker_base.is_file():
        b = ctx.worker_base.read_bytes()
        gate("binary:baseline_worker_is_w62stream_w61_no_w63",
             b"w62-streaming" in b and b"w61 lowmem" in b and b"w63-compact-orient" not in b,
             "baseline worker is the W62 candidate (streaming+w61, no w63 marker)")
    if ctx.probe.is_file():
        b = ctx.probe.read_bytes()
        gate("binary:probe_is_w63compact_w62stream_w61",
             b"w63-compact-orient" in b and b"w62-streaming" in b and b"w61 lowmem" in b,
             "probe contains w63 + streaming + w61 markers")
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
        cfg.get("runtimeFactor") == RUNTIME_FACTOR
        and cfg.get("peakFactor") == PEAK_FACTOR
        and cfg.get("launcherPeakFactor") == LAUNCHER_PEAK_FACTOR
        and cfg.get("launcherPeakSlackBytes") == LAUNCHER_PEAK_SLACK
        and cfg.get("generousCapBytes") == GENEROUS_CAP
        and cfg.get("endpoint64MiBSparseBytes") == ENDPOINT_CAP_SPARSE_64MIB
        and cfg.get("chunkBytes") == CHUNK_BYTES
        and cfg.get("testsChecks") == TESTS_CHECKS
        and cfg.get("reps") == REPS
        and cfg.get("repOrder") == REP_ORDER
        and cfg.get("minWeight") == MIN_WEIGHT
        and cfg.get("retainedFieldShas") == {k: v["fieldSha"] for k, v in RETAINED.items()}
        and cfg.get("retainedFinalShas") == {k: v["finalPlyShaW54"] for k, v in RETAINED.items()}
        and cfg.get("retainedFlippedFaces") == {k: v["flippedFaces"] for k, v in RETAINED.items()}
    )
    gate("prereg:config", cfg_ok, json.dumps(cfg, sort_keys=True))
    return prereg


def run_tests(ctx, out_root):
    work = out_root / "test-work"
    work.mkdir(parents=True, exist_ok=True)
    r, dt = run_cmd("w63_tests", [str(ctx.tests), str(work)])
    (out_root / "tests_stdout.txt").write_text(r.stdout + "\nSTDERR\n" + r.stderr)
    m = re.search(r"checks=(\d+) failures=(\d+)", r.stdout)
    ok = r.returncode == 0 and m and int(m.group(2)) == 0 and int(m.group(1)) == TESTS_CHECKS
    gate("tests:w63_tests", ok, f"rc={r.returncode} wall={dt:.2f}s out={m.group(0) if m else 'unparsed'}")
    gate("tests:parity_and_failure_matrix_ran",
         "demand:lb63_sparse_scale_exact" in r.stdout
         and "inplace:mobius_failure_mesh_untouched" in r.stdout
         and "permutation_sphere_seed1:canonical_outcome_parity" in r.stdout
         and "core_degenerate:counted_once" in r.stdout)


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


def _orient_diag_lines(text):
    lines = []
    for ln in text.splitlines():
        if ln.startswith(("ORIENTDIAG", "ORIENTPATCH", "ORIENTMSG")):
            lines.append(ln)
    return lines


def _kv_of_line(text, prefix):
    for ln in text.splitlines():
        if ln.startswith(prefix):
            return parse_kv_lines(ln)
    return {}


def direct_orient_parity(ctx, out_root, items):
    """Baseline vs compact orient on identical extracted meshes.

    items: list of (label, field_path, field_sha). Each arm runs in its
    own probe process (unscrambled + deterministically scrambled), so
    ORIENTMEM process peaks are comparable arm-to-arm.
    """
    odir = out_root / "direct-orient"
    odir.mkdir(parents=True, exist_ok=True)
    results = {}
    for label, field_path, field_sha in items:
        entry = {}
        peaks = {}
        for scramble in (0, 1):
            tag = f"scramble{scramble}"
            shas, diags = {}, {}
            for variant in ("baseline", "compact"):
                ply = odir / f"{label}_{variant}_{tag}.ply"
                args = [str(ctx.probe), "orient", str(field_path), variant, tag,
                        MIN_WEIGHT, str(ply), "--expect-sha256", field_sha]
                r, dt = run_cmd(f"orient:{label}:{variant}:{tag}", args)
                (odir / f"{label}_{variant}_{tag}.txt").write_text(r.stdout + "\nSTDERR\n" + r.stderr)
                shas[variant] = sha256(ply) if ply.is_file() and r.returncode == 0 else None
                diags[variant] = _orient_diag_lines(r.stdout)
                kv = _kv_of_line(r.stdout, "ORIENTMEM")
                peaks[(variant, scramble)] = int(kv.get("peakPrivateAfter", 0) or 0)
                entry[f"{variant}_{tag}_rc"] = r.returncode
            gate(f"orient:{label}:{tag}:byte_parity",
                 shas["baseline"] is not None and shas["baseline"] == shas["compact"],
                 f"base={str(shas['baseline'])[:12]} comp={str(shas['compact'])[:12]}")
            gate(f"orient:{label}:{tag}:diag_parity",
                 bool(diags["baseline"]) and diags["baseline"] == diags["compact"],
                 f"lines={len(diags['compact'])}")
        # Scramble must have exercised real flips in the compact arm.
        comp_txt = (odir / f"{label}_compact_scramble1.txt").read_text() \
            if (odir / f"{label}_compact_scramble1.txt").is_file() else ""
        dkv = _kv_of_line(comp_txt, "ORIENTDIAG")
        flipped = int(dkv.get("flippedFaces", 0) or 0)
        gate(f"orient:{label}:scramble1_real_flips", flipped > 0, f"flippedFaces={flipped}")
        gate(f"orient:{label}:compact_peak_le_baseline_scramble1",
             peaks.get(("compact", 1), 1 << 62) <= peaks.get(("baseline", 1), 0),
             f"basePeak={peaks.get(('baseline', 1))} compPeak={peaks.get(('compact', 1))}")
        gate(f"orient:{label}:compact_variant_token",
             f"orientVariant={ORIENT_VARIANT}" in comp_txt, "probe compact arm marker")
        entry["flippedScramble1"] = flipped
        entry["peakBaselineScramble1"] = peaks.get(("baseline", 1))
        entry["peakCompactScramble1"] = peaks.get(("compact", 1))
        results[label] = entry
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
        "stageLowerBounds": wr.get("stageLowerBounds"),
        "extractedVertices": wr.get("extractedVertices"), "extractedFaces": wr.get("extractedFaces"),
        "flippedFaces": wr.get("flippedFaces"), "patches": wr.get("patches"),
        "initiallyMisoriented": wr.get("initiallyMisoriented"),
        "extraBytesEstimate": wr.get("extraBytesEstimate"),
        "orientVariant": wr.get("orientVariant"),
        "orientCompactDemandBytes": wr.get("orientCompactDemandBytes"),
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
        gate(f"{name}:orient_variant_compact",
             rec.get("orientVariant") == ORIENT_VARIANT
             and rec.get("orientCompactDemandBytes") ==
             orient_lb63(rec.get("extractedVertices") or 0, rec.get("extractedFaces") or 0),
             f"orientVariant={rec.get('orientVariant')} demand={rec.get('orientCompactDemandBytes')}")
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
        root = pathlib.Path(args.root) if args.root else pathlib.Path(r"D:\ARCMesh\W63-diag-20261212")
        if not args.out_root:
            print("--dev requires --out-root <fresh-dir>")
            return 2
        out_root = pathlib.Path(args.out_root)
    else:
        root = pathlib.Path(args.root) if args.root else pathlib.Path(r"D:\ARCMesh\W63-prospective-20261212")
        out_root = pathlib.Path(args.out_root) if args.out_root else (root / "results")
    if out_root.exists() and any(out_root.iterdir()):
        print(f"refusing non-fresh out-root {out_root}")
        return 2
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "fields").mkdir(exist_ok=True)
    ctx = Ctx(root)
    t_start = time.time()

    if dev:
        dense_name, sparse_name = "w63ddense", "w63dsparse"
        gen_specs = ["w63d1", "w63d2", "w63ddense", "w63dsparse", "w63dpert", "w63dadj"]
        fault_spec, pub_spec, concurrent_spec = "w63d1", "w63d2", "w63d2"
        hash_spec, malformed_spec = "w63d1", "w63d1"
    else:
        dense_name, sparse_name = "w63pdense", "w63psparse"
        gen_specs = ["w63p1", "w63p2", "w63pdense", "w63psparse", "w63ppert", "w63padj"]
        fault_spec, pub_spec, concurrent_spec = "w63p1", "w63p2", "w63p2"
        hash_spec, malformed_spec = "w63p1", "w63p1"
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

    # Retained W29 fields: hash-allowlist verification before any use.
    retained_items = []
    for rname, rspec in RETAINED.items():
        rpath = pathlib.Path(rspec["field"])
        rsha = sha256(rpath) if rpath.is_file() else None
        gate(f"retained:{rname}:field_hash_allowlisted", rsha == rspec["fieldSha"],
             f"sha={str(rsha)[:12]} want={rspec['fieldSha'][:12]}")
        retained_items.append((rname, rpath, rspec["fieldSha"]))

    # Direct orient parity (baseline vs compact) on every generated field
    # plus the retained fields, unscrambled and deterministically scrambled.
    orient_items = [(s, field_paths[s], field_shas[s]) for s in gen_specs] + retained_items
    direct_orient = direct_orient_parity(ctx, out_root, orient_items)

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

    # Retained regression workers: both arms must reproduce the W54
    # reference finals (natural extraction flips: ordinary 64, thin-gap 104).
    for rname, rspec in RETAINED.items():
        rpath = pathlib.Path(rspec["field"])
        rrecs = {}
        for tag in ["base", "cand"]:
            rec = launch(ctx, out_root, field_name=rname, field_path=rpath,
                         arm="whole512", worker_tag=tag, cap_bytes=GENEROUS_CAP)
            rrecs[tag] = rec
            ARMS[f"{rname}:whole512:{tag}"] = rec
            check_success(rec, rspec["fieldSha"])
        gate(f"retained:{rname}:final_byte_parity",
             rrecs["base"]["plySha"] is not None
             and rrecs["base"]["plySha"] == rrecs["cand"]["plySha"],
             f"base={str(rrecs['base']['plySha'])[:12]} cand={str(rrecs['cand']['plySha'])[:12]}")
        gate(f"retained:{rname}:w54_reference_final_hash",
             rrecs["cand"]["plySha"] == rspec["finalPlyShaW54"]
             and rrecs["base"]["plySha"] == rspec["finalPlyShaW54"],
             f"cand={str(rrecs['cand']['plySha'])[:12]} want={rspec['finalPlyShaW54'][:12]}")
        gate(f"retained:{rname}:natural_flip_count",
             rrecs["cand"].get("flippedFaces") == rspec["flippedFaces"]
             and rrecs["base"].get("flippedFaces") == rspec["flippedFaces"],
             f"baseFlips={rrecs['base'].get('flippedFaces')} candFlips={rrecs['cand'].get('flippedFaces')} "
             f"want={rspec['flippedFaces']}")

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
        stage_names = ["load", "extract", "validate", "orient", "serialize"]
        stage_medians = {}
        for si, sname in enumerate(stage_names):
            stage_medians[sname] = {
                "base": median_or_none([(r["stagePeakPrivate"] or [None] * 5)[si]
                                        for r in by_tag["base"]]),
                "cand": median_or_none([(r["stagePeakPrivate"] or [None] * 5)[si]
                                        for r in by_tag["cand"]]),
            }
        cand_lb = median_or_none([r.get("orientCompactDemandBytes") for r in by_tag["cand"]])
        base_olb = median_or_none([((r.get("stageLowerBounds") or [None] * 5)[3])
                                   for r in by_tag["base"]])
        cand_rec0 = by_tag["cand"][0] if by_tag["cand"] else {}
        want_lb = orient_lb63(cand_rec0.get("extractedVertices") or 0,
                              cand_rec0.get("extractedFaces") or 0)
        peak_summary[fname] = {
            "basePeakMedian": base_peak, "candPeakMedian": cand_peak,
            "baseWallMedian": base_wall, "candWallMedian": cand_wall,
            "baseLauncherPeakMedianPoll": base_lpeak,
            "candLauncherPeakMedianPoll": cand_lpeak,
            "extractedVertices": cand_rec0.get("extractedVertices"),
            "extractedFaces": cand_rec0.get("extractedFaces"),
            "fieldSizeBytes": field_paths[fname].stat().st_size,
            "baseOrientLBMedian": base_olb, "candOrientLBMedian": cand_lb,
            "wantOrientLB63": want_lb,
            "stagePeakMedians": stage_medians,
            "baseFlippedMedian": median_or_none([r.get("flippedFaces") for r in by_tag["base"]]),
            "candFlippedMedian": median_or_none([r.get("flippedFaces") for r in by_tag["cand"]]),
        }
        gate(f"{fname}:peak_no_material_regression",
             cand_peak is not None and base_peak is not None
             and cand_peak <= PEAK_FACTOR * base_peak,
             f"base={base_peak} cand={cand_peak} ratio={(cand_peak / base_peak) if base_peak and cand_peak else None}")
        gate(f"{fname}:runtime_le_125pct",
             cand_wall is not None and base_wall is not None and cand_wall <= RUNTIME_FACTOR * base_wall,
             f"baseWall={base_wall} candWall={cand_wall}")
        gate(f"{fname}:launcher_peak_no_material_regression",
             cand_lpeak is not None and base_lpeak is not None
             and cand_lpeak <= LAUNCHER_PEAK_FACTOR * base_lpeak + LAUNCHER_PEAK_SLACK,
             f"baseLauncherPeakPoll={base_lpeak} candLauncherPeakPoll={cand_lpeak}")
        gate(f"{fname}:orient_lb_formula",
             cand_lb is not None and cand_lb == want_lb,
             f"candLB={cand_lb} want={want_lb} baseLB={base_olb}")
        bo, co = stage_medians["orient"]["base"], stage_medians["orient"]["cand"]
        gate(f"{fname}:orient_stage_peak_no_regression",
             co is not None and bo is not None and co <= bo,
             f"baseOrientStagePeak={bo} candOrientStagePeak={co}")

    # ---- PRIMARY ENDPOINT: 64 MiB whole-cap sparse publication ----
    # Unchanged cap (67108864 B). The prospective sparse field is the same
    # scale class as W62 wpsparse (no shrinking to fit); the baseline arm
    # must demonstrate orient pressure by refusing at orient here.
    generous_cand_sha = None
    for k, v in ARMS.items():
        if k.startswith(f"{sparse_name}:whole512r") and k.endswith(":cand"):
            generous_cand_sha = v.get("plySha")
            break
    ep = {}
    for tag in ["base", "cand"]:
        rec = launch(ctx, out_root, field_name=sparse_name, field_path=field_paths[sparse_name],
                     arm="endpoint64", worker_tag=tag, cap_bytes=ENDPOINT_CAP_SPARSE_64MIB)
        ARMS[f"{sparse_name}:endpoint64:{tag}"] = rec
        ep[tag] = {k: rec.get(k) for k in ("rc", "status", "published", "workerCode", "failedStage",
                                           "workerExit", "jobZeroVerifiedFinal", "plySha",
                                           "parentPeakPrivate", "stagePeakPrivate",
                                           "orientCompactDemandBytes", "sehCode",
                                           "misorientedAfter", "nonManifoldAfter")}
        if tag == "cand":
            check_success(rec, field_shas.get(sparse_name))
    c_ep, b_ep = ARMS[f"{sparse_name}:endpoint64:cand"], ARMS[f"{sparse_name}:endpoint64:base"]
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
    gate(f"{sparse_name}:endpoint64_baseline_refuses_orient",
         b_ep["rc"] == 10 and b_ep["status"] == "WORKER_FAILED" and not b_ep["published"]
         and b_ep["jobZeroVerifiedFinal"] is True and b_ep["plySha"] is None
         and b_ep["workerCode"] == "W59_FAIL_MEMORY_CAP_ORIENT"
         and b_ep["failedStage"] == "orient",
         f"rc={b_ep['rc']} code={b_ep['workerCode']} stage={b_ep['failedStage']}")
    att = pathlib.Path(b_ep["attemptDir"]) if b_ep.get("attemptDir") else None
    gate(f"{sparse_name}:endpoint64_failed_attempt_preserved",
         att is not None and att.is_dir() and (att / "manifest.json").is_file(), str(att))
    ENDPOINT["sparse64MiB"] = {
        "field": sparse_name, "capBytes": ENDPOINT_CAP_SPARSE_64MIB,
        "candidatePublished": bool(ep["cand"]["published"]),
        "candidate": ep["cand"], "baseline": ep["base"],
        "disposition": "PRIMARY GATE in W63 (unchanged 64 MiB cap; candidate must publish "
                       "byte-identical to generous, baseline must refuse at orient)",
    }
    print(f"ENDPOINT-64MiB-SPARSE published={ENDPOINT['sparse64MiB']['candidatePublished']} "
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
    sentinel_path.write_bytes(b"W63-SENTINEL-DO-NOT-OVERWRITE\n")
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

    # Independent audits of candidate finals (dense + sparse + thin-gap).
    audit_dir = out_root / "audits"
    audit_dir.mkdir(parents=True, exist_ok=True)
    for fname in [dense_name, sparse_name, "thingap"]:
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
                 if any(n in ln for n in ("w63_worker", "w60_runner"))]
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
        "directOrient": direct_orient,
        "endpoint64MiB": ENDPOINT,
        "fieldShas": field_shas,
        "timings": TIMINGS,
        "timedShellSecondsSum": round(sum(t["seconds"] for t in TIMINGS), 3),
        "slowestCommand": max(TIMINGS, key=lambda t: t["seconds"]) if TIMINGS else None,
        "internalWallSeconds": round(total_wall, 3),
    }
    (out_root / "w63_evaluation.json").write_text(json.dumps(evaluation, indent=1) + "\n")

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
    print(f"ENDPOINT-64MiB-SPARSE published={ENDPOINT['sparse64MiB']['candidatePublished']} "
          f"(primary gate)")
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
