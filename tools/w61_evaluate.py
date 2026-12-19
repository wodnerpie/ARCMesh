#!/usr/bin/env python3
"""W61 prospective/dev evaluator (evaluation only).

Drives the unchanged W60 launcher supervising the pristine W59 worker
(baseline build: W53 overlay extractor) and the W61 candidate worker
(same W59 runner source, W61 low-memory extractor TU), plus direct
extractor probes for pre-orientation byte parity.

Modes:
  python tools/w61_evaluate.py --dev --out-root <fresh-dir>
      Pre-freeze diagnostics on dev specs (d*) + retained regression.
  python tools/w61_evaluate.py [--root <prospective-root>]
      THE single prospective run: verifies PREREGISTRATION.json, then
      runs the frozen suite on prospective specs (p*) + retained.
      Refuses to run into a non-fresh results directory.

Frozen gates (see preregistration): byte parity (direct pre-orientation
PLY and W60 final PLY, baseline vs candidate; W54 reference hashes for
retained finals), >=20% median process-peak-private reduction on
thin-gap and the largest fresh field under the same 512 MiB W60 whole
cap, <=1.25x median worker wall on large fields, discriminating-cap
arms (candidate publishes where baseline refuses), fault-inject arm
classified hardware (exit 11, never a cap refusal), publish-inject
arm preserves staged evidence, Job zero on every launch, block-layout
parity, adjacent-infeasible + winding controls. No retries: each arm
runs exactly the frozen number of times; failures are recorded.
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
REDUCTION_THRESHOLD = 0.20
RUNTIME_FACTOR = 1.25
REPS = 3
MIN_WEIGHT = "1.1"
DISC_CAP_THINGAP = 100 * 1024 * 1024
DISC_CAP_BIG = 64 * 1024 * 1024

RETAINED = {
    "ordinary": {
        "field": "D:/ARCMesh/W29-topology-admission-20261211/runs/eval-ordinary-ring24/native/dense/field.tsdf",
        "fieldSha": "4f6cbe32fe1b47648ab27f1e22213fecc67a2b20b0588da65a4debafa2004c9b",
        "preorientPlySha": "473ddb13d9ecca320ba2bab94f5ffb8840e6264f55af502edb5e256e6e38a6e9",
        "finalPlyShaW54": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
        "vertices": 14795, "triangles": 28246, "boundary": 1400, "misoriented": 110,
        "conflictLoops": 2, "conflictWindingLoops": 18, "conflictChangedTriangles": 72,
        "conflictSearchNodes": 266,
    },
    "thingap": {
        "field": "D:/ARCMesh/W29-topology-admission-20261211/runs/eval-thin-gap-small-part-32/native/dense/field.tsdf",
        "fieldSha": "6bf73603e96559fa4d254b22dec41116b402113c8c43e23ef3445dafa78f24cc",
        "preorientPlySha": "b8822e322a8e1255bf5bba0f47047167e5b3adc569e7d8368e328e4dec87c78d",
        "finalPlyShaW54": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
        "vertices": 75959, "triangles": 142583, "boundary": 9851, "misoriented": 183,
        "conflictLoops": 1, "conflictWindingLoops": 33, "conflictChangedTriangles": 120,
        "conflictSearchNodes": 430,
    },
}

GATES = []
TIMINGS = []
ARMS = {}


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
    """Parse 'key=value key=value' first/stats lines of probe output."""
    out = {}
    for line in text.splitlines():
        for tok in line.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                out[k] = v
    return out


class Ctx:
    def __init__(self, root):
        self.root = pathlib.Path(root)
        self.probe_base = self.root / "build-probe-base" / "w61_probe_base.exe"
        self.probe_cand = self.root / "build-probe-cand" / "w61_probe_cand.exe"
        self.tests = self.root / "build-tests" / "w61_tests.exe"
        self.launcher = self.root / "build-launcher" / "w60_runner.exe"
        self.worker_base = self.root / "build-baseworker" / "w59_worker.exe"
        self.worker_cand = self.root / "build-candworker" / "w61_worker_cand.exe"


def check_binaries(ctx):
    for label, path in [("probe_base", ctx.probe_base), ("probe_cand", ctx.probe_cand),
                        ("tests", ctx.tests), ("launcher", ctx.launcher),
                        ("worker_base", ctx.worker_base), ("worker_cand", ctx.worker_cand)]:
        gate(f"binary:{label}", path.is_file(), str(path))
    if ctx.worker_cand.is_file():
        b = ctx.worker_cand.read_bytes()
        gate("binary:candidate_worker_is_w61", b"w61 lowmem" in b and b"w53 conflict-local" not in b,
             "candidate worker contains w61 marker, not w53 marker")
    if ctx.worker_base.is_file():
        b = ctx.worker_base.read_bytes()
        gate("binary:baseline_worker_is_w53", b"w53 conflict-local" in b and b"w61 lowmem" not in b,
             "baseline worker contains w53 marker, not w61 marker")
    if ctx.probe_cand.is_file():
        b = ctx.probe_cand.read_bytes()
        gate("binary:candidate_probe_is_w61", b"w61 lowmem" in b, "candidate probe marker")
    return all(g["ok"] for g in GATES[-4:])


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
        and cfg.get("generousCapBytes") == GENEROUS_CAP
        and cfg.get("discCapThingapBytes") == DISC_CAP_THINGAP
        and cfg.get("discCapBigBytes") == DISC_CAP_BIG
        and cfg.get("reps") == REPS
        and cfg.get("repOrder") == ["base", "cand", "cand", "base", "base", "cand"]
        and cfg.get("minWeight") == MIN_WEIGHT
    )
    gate("prereg:config", cfg_ok, json.dumps(cfg, sort_keys=True))
    return prereg


def run_tests(ctx, out_root):
    r, dt = run_cmd("w61_tests", [str(ctx.tests)])
    (out_root / "tests_stdout.txt").write_text(r.stdout + "\nSTDERR\n" + r.stderr)
    m = re.search(r"checks=(\d+) failures=(\d+)", r.stdout)
    ok = r.returncode == 0 and m and int(m.group(2)) == 0 and int(m.group(1)) == 23
    gate("tests:w61_tests_23of23", ok, f"rc={r.returncode} wall={dt:.2f}s out={m.group(0) if m else 'unparsed'}")
    # Adjacent-infeasible + winding-relevant lines are inside the tests;
    # require the adjacent checks to have run (23 checks include them).
    gate("tests:adjacent_and_chord_ran",
         "adjacentPair" in r.stdout and "chord orientations=48" in r.stdout)


def direct_parity(ctx, out_root, specs, retained_names):
    ddir = out_root / "direct"
    ddir.mkdir(parents=True, exist_ok=True)
    results = {}

    def probe(exe, args, tag):
        ply = ddir / f"{tag}.ply"
        r, dt = run_cmd(f"probe:{tag}", [str(exe)] + args + [str(ply)])
        kv = parse_kv_lines(r.stdout)
        return r, kv, (sha256(ply) if ply.is_file() and r.returncode == 0 else None), ply

    stat_keys = ["vertices", "triangles", "edges", "boundary", "nonmanifold", "misoriented",
                 "repeated", "components", "largestFaces", "crossingLoops", "sharedFaceFallbacks",
                 "diagonalInfeasibleLoops", "degenerateTriangles", "conflictLoops",
                 "conflictResolvedLoops", "conflictClusters", "conflictMaxClusterLoops",
                 "conflictSharedFaceDiagonals", "conflictWindingLoops", "conflictChangedLoops",
                 "conflictChangedTriangles", "conflictSearchNodes"]
    for spec in specs:
        rb, kb, hb, _ = probe(ctx.probe_base, ["synth", spec, "candidate", MIN_WEIGHT], f"{spec}_base")
        rc, kc, hc, _ = probe(ctx.probe_cand, ["synth", spec, "candidate", MIN_WEIGHT], f"{spec}_cand")
        same_stats = all(kb.get(k) == kc.get(k) for k in stat_keys)
        gate(f"direct:{spec}:byte_parity", rb.returncode == 0 and rc.returncode == 0 and hb == hc and hb is not None,
             f"base={str(hb)[:12]} cand={str(hc)[:12]}")
        gate(f"direct:{spec}:stats_parity", same_stats,
             " ".join(f"{k}={kc.get(k)}" for k in ["vertices", "triangles", "boundary", "nonmanifold", "misoriented", "conflictLoops"]))
        gate(f"direct:{spec}:markers", kb.get("extractorVariant") == "w53-baseline" and kc.get("extractorVariant") == "w61-lowmem")
        gate(f"direct:{spec}:clean_topology",
             kc.get("nonmanifold") == "0" and kc.get("sharedFaceFallbacks") == "0" and kc.get("repeated") == "0")
        results[spec] = {"baseSha": hb, "candSha": hc,
                         "peakPrivateBase": int(kb.get("peakPrivateBytes", 0) or 0),
                         "peakPrivateCand": int(kc.get("peakPrivateBytes", 0) or 0),
                         "w61": {k: kc.get(k) for k in ["deferredLoops", "streamedPerfectLoops"]}}
        (ddir / f"{spec}_base.txt").write_text(rb.stdout + "\nSTDERR\n" + rb.stderr)
        (ddir / f"{spec}_cand.txt").write_text(rc.stdout + "\nSTDERR\n" + rc.stderr)
    for name in retained_names:
        spec = RETAINED[name]
        gate(f"retained:{name}:field_hash", sha256(spec["field"]) == spec["fieldSha"], spec["fieldSha"][:12])
        rb, kb, hb, _ = probe(ctx.probe_base, ["field", spec["field"], "candidate", MIN_WEIGHT], f"ret_{name}_base")
        rc, kc, hc, _ = probe(ctx.probe_cand, ["field", spec["field"], "candidate", MIN_WEIGHT], f"ret_{name}_cand")
        same_stats = all(kb.get(k) == kc.get(k) for k in stat_keys)
        gate(f"retained:{name}:byte_parity", rb.returncode == 0 and rc.returncode == 0 and hb == hc,
             f"base={str(hb)[:12]} cand={str(hc)[:12]}")
        gate(f"retained:{name}:stats_parity", same_stats)
        gate(f"retained:{name}:preorient_hash_frozen", hc == spec["preorientPlySha"], str(hc)[:12])
        abs_ok = all(str(kc.get(k)) == str(spec[k]) for k in
                     ["vertices", "triangles", "boundary", "misoriented", "conflictLoops",
                      "conflictWindingLoops", "conflictChangedTriangles", "conflictSearchNodes"])
        gate(f"retained:{name}:absolute_stats", abs_ok,
             " ".join(f"{k}={kc.get(k)}" for k in ["vertices", "triangles", "misoriented", "conflictWindingLoops"]))
        results[f"ret_{name}"] = {"baseSha": hb, "candSha": hc,
                                  "peakPrivateBase": int(kb.get("peakPrivateBytes", 0) or 0),
                                  "peakPrivateCand": int(kc.get("peakPrivateBytes", 0) or 0)}
    return results


def layout_parity(ctx, out_root, spec):
    ddir = out_root / "direct"
    hashes = {}
    for bs in [None, 3, 8]:
        ply = ddir / f"layout_{spec}_bs{bs or 'def'}.ply"
        args = [str(ctx.probe_cand), "synth", spec, "candidate", MIN_WEIGHT, str(ply)]
        if bs:
            args += ["--block-size", str(bs)]
        r, dt = run_cmd(f"layout:{spec}:{bs}", args)
        hashes[bs] = sha256(ply) if r.returncode == 0 and ply.is_file() else None
    gate(f"layout:{spec}:blocksize_parity", len(set(hashes.values())) == 1 and None not in hashes.values(),
         " ".join(f"{k}={str(v)[:8]}" for k, v in hashes.items()))


def launch(ctx, out_root, *, field_name, field_path, arm, worker_tag, cap_bytes,
           extra=None, subdir=None):
    worker = ctx.worker_base if worker_tag == "base" else ctx.worker_cand
    arm_dir = out_root / "arms" / field_name
    arm_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{arm}_{worker_tag}"
    out_ply = arm_dir / f"{stem}.ply"
    rep = arm_dir / f"{stem}.worker.json"
    lrep = arm_dir / f"{stem}.launch.json"
    label = f"launch:{field_name}:{stem}"
    argv = [str(ctx.launcher), "launch", "--name", f"{field_name}-{stem}",
            "--field", str(field_path), "--min-weight", MIN_WEIGHT, "--orient", "1",
            "--out", str(out_ply), "--report", str(rep), "--launch-report", str(lrep),
            "--worker-exe", str(worker), "--cap-stage", "whole",
            "--cap-bytes", str(cap_bytes), "--delta-bytes", "0",
            "--timeout-seconds", "180"] + list(extra or [])
    r, dt = run_cmd(label, argv)
    lj = json.loads(lrep.read_text()) if lrep.is_file() else {}
    wr = json.loads(rep.read_text()) if rep.is_file() else {}
    rec = {
        "field": field_name, "arm": arm, "worker": worker_tag, "rc": r.returncode,
        "wallLaunchSec": round(dt, 3), "status": lj.get("status"), "published": lj.get("published"),
        "workerExit": lj.get("workerExitCode"), "parentPeakPrivate": lj.get("parentPeakPrivateBytes"),
        "workerWall": wr.get("wallSeconds"), "workerCode": wr.get("code"), "sehCode": wr.get("sehCode"),
        "misorientedAfter": wr.get("misorientedAfter"), "nonManifoldAfter": wr.get("nonManifoldAfter"),
        "boundaryAfter": wr.get("boundaryAfter"), "extractStats": wr.get("extractStats"),
        "stagePeakPrivate": wr.get("stagePeakPrivate"),
        "jobZeroVerifiedFinal": lj.get("jobZeroVerifiedFinal"),
        "jobFinalRealZero": lj.get("jobFinalRealZeroAfterCleanup"),
        "jobObservedPids": lj.get("jobObservedDuringPids"), "workerPid": lj.get("workerPid"),
        "plySha": sha256(out_ply) if out_ply.is_file() else None,
        "attemptDir": lj.get("attemptDir"), "stagedSha": lj.get("stagedSha256"),
        "fieldSha": wr.get("fieldSha256"), "stdoutTail": r.stdout.strip().splitlines()[-1:] ,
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
        root = pathlib.Path(args.root) if args.root else pathlib.Path(r"D:\ARCMesh\W61-diag-20261212")
        if not args.out_root:
            print("--dev requires --out-root <fresh-dir>")
            return 2
        out_root = pathlib.Path(args.out_root)
    else:
        root = pathlib.Path(args.root) if args.root else pathlib.Path(r"D:\ARCMesh\W61-prospective-20261212")
        out_root = pathlib.Path(args.out_root) if args.out_root else (root / "results")
    if out_root.exists() and any(out_root.iterdir()):
        print(f"refusing non-fresh out-root {out_root}")
        return 2
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "fields").mkdir(exist_ok=True)
    ctx = Ctx(root)
    t_start = time.time()

    if dev:
        synth_specs = ["ds1", "ds2", "ds3", "ds3big", "dsparse", "dpert", "dadj"]
        gen_specs = ["ds1", "ds2", "dpert", "dadj", "dsparse", "ds3big"]
        rep_fields = [("thingap", None), ("dsparse", None)]
        layout_spec = "ds2"
        fault_spec, pub_spec = "ds1", "ds2"
    else:
        synth_specs = ["ps1", "ps2", "ps3", "psbig", "ppert", "padj"]
        gen_specs = ["ps1", "ps2", "ps3", "ppert", "padj", "psbig"]
        rep_fields = [("thingap", None), ("psbig", None), ("ps3", None)]
        layout_spec = "ps2"
        fault_spec, pub_spec = "ps1", "ps2"

    prereg = None
    if not dev:
        prereg = verify_prereg(root)
        if prereg is None:
            gate("prereg:aborted", False, "missing preregistration; suite not run")
    check_binaries(ctx)
    run_tests(ctx, out_root)
    direct = direct_parity(ctx, out_root, synth_specs, ["ordinary", "thingap"])
    layout_parity(ctx, out_root, layout_spec)

    # Generate AMTS fields (prospective specs are touched only here).
    field_paths = {}
    field_shas = {}
    for spec in gen_specs:
        f = out_root / "fields" / f"{spec}.tsdf"
        r, dt = run_cmd(f"genfield:{spec}", [str(ctx.probe_cand), "genfield", spec, "--gen-out", str(f)])
        gate(f"genfield:{spec}", r.returncode == 0 and f.is_file(),
             f"size={f.stat().st_size if f.is_file() else -1}")
        if f.is_file():
            field_paths[spec] = f
            field_shas[spec] = sha256(f)
    for name, spec in RETAINED.items():
        field_paths[name] = pathlib.Path(spec["field"])
        field_shas[name] = spec["fieldSha"]
        gate(f"field:{name}:hash", sha256(field_paths[name]) == spec["fieldSha"])

    # W60 whole-cap arms. Repetition fields use the frozen ABBA order.
    rep_field_names = {n for n, _ in rep_fields}
    single_fields = [s for s in gen_specs if s not in rep_field_names] + ["ordinary"]
    # thingap is a rep field in both modes; psbig/dsparse likewise.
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

    peak_summary = {}
    for fname, _ in rep_fields:
        order = ["base", "cand", "cand", "base", "base", "cand"]
        by_tag = {"base": [], "cand": []}
        for i, tag in enumerate(order):
            rec = launch(ctx, out_root, field_name=fname, field_path=field_paths[fname],
                         arm=f"whole512r{i+1}", worker_tag=tag, cap_bytes=GENEROUS_CAP)
            ARMS[f"{fname}:whole512r{i+1}:{tag}"] = rec
            by_tag[tag].append(rec)
            check_success(rec, field_shas.get(fname))
        base_shas = {r["plySha"] for r in by_tag["base"]}
        cand_shas = {r["plySha"] for r in by_tag["cand"]}
        gate(f"{fname}:final_byte_parity_reps", len(base_shas) == 1 and base_shas == cand_shas,
             f"base={str(list(base_shas)[0])[:12] if base_shas else '-'}")
        # warmup note: no warmup arms are used; all reps are cold launches.
        base_peak = median_or_none([r["parentPeakPrivate"] for r in by_tag["base"]])
        cand_peak = median_or_none([r["parentPeakPrivate"] for r in by_tag["cand"]])
        base_wall = median_or_none([r["workerWall"] for r in by_tag["base"]])
        cand_wall = median_or_none([r["workerWall"] for r in by_tag["cand"]])
        reduction = None
        if base_peak and cand_peak is not None:
            reduction = (base_peak - cand_peak) / base_peak
        peak_summary[fname] = {"basePeakMedian": base_peak, "candPeakMedian": cand_peak,
                               "reduction": reduction, "baseWallMedian": base_wall,
                               "candWallMedian": cand_wall,
                               "baseStagePeakExtractMedian": median_or_none(
                                   [ (r["stagePeakPrivate"] or [None]*5)[1] for r in by_tag["base"]]),
                               "candStagePeakExtractMedian": median_or_none(
                                   [ (r["stagePeakPrivate"] or [None]*5)[1] for r in by_tag["cand"]])}
        gate(f"{fname}:peak_reduction_ge20pct",
             reduction is not None and reduction >= REDUCTION_THRESHOLD,
             f"base={base_peak} cand={cand_peak} reduction={reduction}")
        gate(f"{fname}:runtime_le_125pct",
             cand_wall is not None and base_wall is not None and cand_wall <= RUNTIME_FACTOR * base_wall,
             f"baseWall={base_wall} candWall={cand_wall}")

    # Retained final hashes must equal the frozen W54 references (both arms).
    for name in ["ordinary", "thingap"]:
        spec = RETAINED[name]
        if name == "ordinary":
            cand_sha = ARMS.get(f"ordinary:whole512:cand", {}).get("plySha")
            base_sha = ARMS.get(f"ordinary:whole512:base", {}).get("plySha")
        else:
            cand_sha = next(iter({r["plySha"] for k, r in ARMS.items() if k.startswith("thingap:whole512") and k.endswith(":cand")}), None)
            base_sha = next(iter({r["plySha"] for k, r in ARMS.items() if k.startswith("thingap:whole512") and k.endswith(":base")}), None)
        gate(f"retained:{name}:final_w54_hash",
             cand_sha == spec["finalPlyShaW54"] and base_sha == spec["finalPlyShaW54"],
             f"base={str(base_sha)[:12]} cand={str(cand_sha)[:12]} want={spec['finalPlyShaW54'][:12]}")

    # Discriminating whole-cap arms.
    if dev:
        disc = [("thingap", DISC_CAP_THINGAP), ("dsparse", DISC_CAP_BIG)]
    else:
        disc = [("thingap", DISC_CAP_THINGAP), ("psbig", DISC_CAP_BIG)]
    for fname, cap in disc:
        for tag in ["base", "cand"]:
            rec = launch(ctx, out_root, field_name=fname, field_path=field_paths[fname],
                         arm="disc", worker_tag=tag, cap_bytes=cap)
            ARMS[f"{fname}:disc:{tag}"] = rec
        b = ARMS[f"{fname}:disc:base"]
        c = ARMS[f"{fname}:disc:cand"]
        gate(f"{fname}:disc_cap_candidate_publishes",
             c["rc"] == 0 and c["status"] == "PUBLISHED" and c["jobZeroVerifiedFinal"] is True,
             f"rc={c['rc']} status={c['status']} cap={cap}")
        gate(f"{fname}:disc_cap_baseline_refuses",
             b["rc"] == 10 and b["status"] == "WORKER_FAILED" and not b["published"]
             and b["jobZeroVerifiedFinal"] is True and b["plySha"] is None,
             f"rc={b['rc']} code={b['workerCode']} failedStage={(b.get('extractStats') or {})}")
        # Failed staging evidence preserved: attempt dir with manifest exists.
        att = pathlib.Path(b["attemptDir"]) if b.get("attemptDir") else None
        gate(f"{fname}:disc_failed_attempt_preserved",
             att is not None and att.is_dir() and (att / "manifest.json").is_file(),
             str(att))

    # Fault-inject control (candidate only): hardware classification.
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

    # Hardware-fault tally: exactly the fault arm has a nonzero SEH code.
    seh_arms = [k for k, r in ARMS.items() if (r.get("sehCode") or 0) != 0]
    gate("global:zero_unexpected_hardware_faults",
         seh_arms == [f"{fault_spec}:fault:cand"], f"seh_arms={seh_arms}")

    # Independent audits of final candidate PLYs (retained + largest fresh).
    audit_fields = ["ordinary", "thingap", ("psbig" if not dev else "dsparse"), ("ps3" if not dev else "ds3big")]
    audit_dir = out_root / "audits"
    audit_dir.mkdir(parents=True, exist_ok=True)
    for fname in audit_fields:
        if fname in RETAINED:
            ply = next((out_root / "arms" / fname / p for p in
                        [f"whole512_cand.ply"] + [f"whole512r{i}_cand.ply" for i in range(1, 4)]
                        if (out_root / "arms" / fname / p).is_file()), None)
        else:
            ply = next((out_root / "arms" / fname / p for p in
                        [f"whole512_cand.ply"] + [f"whole512r{i}_cand.ply" for i in range(1, 4)]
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
                 if any(n in ln for n in ("w59_worker", "w61_worker", "w60_runner"))]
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
        "fieldShas": field_shas,
        "timings": TIMINGS,
        "timedShellSecondsSum": round(sum(t["seconds"] for t in TIMINGS), 3),
        "slowestCommand": max(TIMINGS, key=lambda t: t["seconds"]) if TIMINGS else None,
        "internalWallSeconds": round(total_wall, 3),
    }
    (out_root / "w61_evaluation.json").write_text(json.dumps(evaluation, indent=1) + "\n")

    # LF SHA256SUMS over the results tree (excluding itself), then verify.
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
    if mismatches:
        return 3
    return 0 if evaluation["allPass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
