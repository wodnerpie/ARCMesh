#!/usr/bin/env python3
"""W57 prospective evaluation runner (FROZEN before the single run).

Protocol (strict preflight BEFORE any measurement):
  1. Verify SHA-256 of every input BEFORE launching a worker:
     the two W52-allowlisted W29 development-positive TSDF fields
     (ordinary-ring24, thin-gap-small-part-32) and the W53 candidate /
     W54 fixed reference PLYs. Any mismatch aborts (exit 4) untouched.
  2. Require the frozen PREREGISTRATION.md next to the artifacts.
  3. Run each arm exactly once through w57_runner launch (worker in a
     self-assigned Job Object). No tuning, no retries after this run.
Writes D:/ARCMesh/W57-bounded-20261212/results/w57_evaluation.json.
Exit 0 iff every frozen gate passes, 3 on gate failure, 4 on preflight.
Nothing is deleted; refused destinations keep their sentinels.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w57_audit  # noqa: E402

DROOT = Path(r"D:\ARCMesh\W57-bounded-20261212")
EXE = DROOT / "build" / "w57_runner.exe"
RESULTS = DROOT / "results"
LOGS = DROOT / "logs"
OUTDIR = RESULTS / "prospective"
PREREG = DROOT / "PREREGISTRATION.md"
SENTINEL = b"W57-SENTINEL-DO-NOT-REPLACE\n"

W29_DIR = Path(r"D:\ARCMesh\W29-topology-admission-20261211\runs")
W53_DIR = Path(r"D:\ARCMesh\W53-conflict-local-20261212\results\prospective_w29")
W54_DIR = Path(r"D:\ARCMesh\W54-orientation-20261212\results\prospective_w29")

# Frozen budgets (bytes). Normal whole-path budget generous for both
# retained fields (W53 thin-gap candidate peak WS was 118 MB); forced
# relative deltas sized from dev calibration on synthetic fields only.
WHOLE_OK_BYTES = 512 << 20
WHOLE_LOW_BYTES = 24 << 20
DELTA_EXTRACT_BYTES = 4 << 20
DELTA_ORIENT_BYTES = 256 << 10
MIN_WEIGHT = "1.1"

W29_FIELDS = {
    "ordinary": {
        "field": W29_DIR / "eval-ordinary-ring24/native/dense/field.tsdf",
        "field_sha256": "4f6cbe32fe1b47648ab27f1e22213fecc67a2b20b0588da65a4debafa2004c9b",
        "w53_candidate": W53_DIR / "ordinary_candidate.ply",
        "w53_candidate_sha256": "473ddb13d9ecca320ba2bab94f5ffb8840e6264f55af502edb5e256e6e38a6e9",
        "w54_fixed": W54_DIR / "ordinary_candidate_fixed.ply",
        "w54_fixed_sha256": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
        "expected_mis_before": 110,
        "expected_flips": 64,
        "expected_boundary": 1400,
        "expected_pinches": 6,
        "expected_largest_vertex": 27849,
        "expected_largest_edge": 27838,
        "expected_rank2_vertex": 72,
        "expected_v": 14795,
        "expected_f": 28246,
    },
    "thin_gap": {
        "field": W29_DIR / "eval-thin-gap-small-part-32/native/dense/field.tsdf",
        "field_sha256": "6bf73603e96559fa4d254b22dec41116b402113c8c43e23ef3445dafa78f24cc",
        "w53_candidate": W53_DIR / "thin_gap_candidate.ply",
        "w53_candidate_sha256": "b8822e322a8e1255bf5bba0f47047167e5b3adc569e7d8368e328e4dec87c78d",
        "w54_fixed": W54_DIR / "thin_gap_candidate_fixed.ply",
        "w54_fixed_sha256": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
        "expected_mis_before": 183,
        "expected_flips": 104,
        "expected_boundary": 9851,
        "expected_pinches": 33,
        "expected_largest_vertex": 137773,
        "expected_largest_edge": 137633,
        "expected_rank2_vertex": 3266,
        "expected_v": 75959,
        "expected_f": 142583,
    },
}
SYNTHETIC_SCALES = ["s1", "s2", "s3", "s4"]

W29_GATES = [
    "worker_none_ok", "none_matches_w54_fixed_sha",
    "worker_whole_ok", "whole_matches_none_sha", "whole_matches_w54_fixed_sha",
    "whole_peak_within_cap", "whole_headroom_nonnegative", "whole_no_seh",
    "mis_before_expected", "flips_expected", "directed_flips_match",
    "mis_after_zero", "nonmanifold_zero", "duplicates_zero", "repeated_zero",
    "degenerate_zero", "vf_exact", "boundary_set_preserved",
    "vertex_block_preserved", "header_preserved", "unoriented_preserved",
    "vertex_components_preserved", "edge_components_preserved",
    "pinches_preserved", "largest_vertex_preserved", "largest_edge_preserved",
    "separated_piece_preserved", "deterministic_rerun",
    "extract_forced_refusal", "extract_sentinel_preserved", "extract_no_temp",
    "orient_forced_refusal", "orient_sentinel_preserved", "orient_no_temp",
    "no_leaked_processes",
]
SYNTHETIC_GATES = ["none_ok", "whole_ok", "bounded_parity", "clean_audit"]
GLOBAL_GATES = ["input_hashes_match", "reference_hashes_match", "preregistration_present"]
FROZEN_GATE_COUNT = 95  # from --list-gates at freeze time; asserted below


def gate_names():
    names = [f"global:{g}" for g in GLOBAL_GATES]
    for f in W29_FIELDS:
        names += [f"w29:{f}:{g}" for g in W29_GATES]
    for s in SYNTHETIC_SCALES:
        names += [f"synthetic:{s}:{g}" for g in SYNTHETIC_GATES]
    names += [
        "synthetic_forced:extract_refusal", "synthetic_forced:extract_safety",
        "synthetic_forced:orient_refusal", "synthetic_forced:orient_safety",
        "synthetic_forced:wholelow_refusal", "synthetic_forced:wholelow_safety",
    ]
    return names


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_launch(label, extra_args):
    """One frozen launch. Returns (launch_rc, report, launch_report, seconds)."""
    rep = OUTDIR / f"{label}.report.json"
    lrep = OUTDIR / f"{label}.launch.json"
    cmd = [str(EXE), "launch", "--name", label, "--min-weight", MIN_WEIGHT,
           "--orient", "1", "--report", str(rep), "--launch-report", str(lrep)] + extra_args
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    LOGS.mkdir(parents=True, exist_ok=True)
    (LOGS / f"w57_{label}.log").write_text(proc.stdout + proc.stderr)
    report = json.loads(rep.read_text()) if rep.exists() else {}
    launch_report = json.loads(lrep.read_text()) if lrep.exists() else {}
    return proc.returncode, report, launch_report, seconds


def audit_ply(path):
    verts, tris, info = w57_audit.read_ply(str(path))
    return verts, tris, info, w57_audit.audit(verts, tris)


def slim(a, info):
    keys = ["vertices", "triangles", "boundary_edges", "non_manifold_edges",
            "misoriented_edges", "repeated_index_triangles",
            "degenerate_zero_area_triangles", "duplicate_triangles_extra",
            "duplicate_position_groups", "vertex_components",
            "edge_component_count", "pinched_vertices", "largest_vertex_faces",
            "largest_edge_faces", "rank2_vertex_faces", "rank2_edge_faces",
            "total_area"]
    out = {k: a.get(k) for k in keys}
    out["boundary_set_sha256"] = a.get("boundary_set_sha256")
    out["vertex_sizes_sha256"] = a.get("vertex_sizes_sha256")
    out["edge_sizes_sha256"] = a.get("edge_sizes_sha256")
    out["unoriented_multiset_sha256"] = a.get("unoriented_multiset_sha256")
    out["header_sha256"] = info["header_sha256"]
    out["vertex_block_sha256"] = info["vertex_block_sha256"]
    out["sha256"] = info["sha256"]
    out["size"] = info["size"]
    return out


def place_sentinel(dest):
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(SENTINEL)


def safety(dest):
    temp = Path(str(dest) + ".w57tmp")
    return (dest.exists() and dest.read_bytes() == SENTINEL), (not temp.exists())


def evaluate_w29_field(name, spec, gates, results):
    p = f"w29:{name}"
    entry = {"field": str(spec["field"])}
    g = lambda n, ok: gates.__setitem__(f"{p}:{n}", bool(ok))  # noqa: E731

    dest_none = OUTDIR / f"{name}_none.ply"
    dest_whole = OUTDIR / f"{name}_whole.ply"
    dest_rerun = OUTDIR / f"{name}_none_rerun.ply"
    dest_extract = OUTDIR / f"{name}_extract_forced.ply"
    dest_orient = OUTDIR / f"{name}_orient_forced.ply"
    for d in (dest_extract, dest_orient):
        place_sentinel(d)

    base = ["--field", str(spec["field"]), "--expect-field-sha256", spec["field_sha256"]]
    rc_n, rep_n, lan_n, sec_n = run_launch(f"{name}_none",
        base + ["--out", str(dest_none), "--cap-stage", "none"])
    rc_w, rep_w, lan_w, sec_w = run_launch(f"{name}_whole",
        base + ["--out", str(dest_whole), "--cap-stage", "whole",
                "--cap-bytes", str(WHOLE_OK_BYTES)])
    rc_r, rep_r, lan_r, sec_r = run_launch(f"{name}_none_rerun",
        base + ["--out", str(dest_rerun), "--cap-stage", "none"])
    rc_e, rep_e, lan_e, sec_e = run_launch(f"{name}_extract_forced",
        base + ["--out", str(dest_extract), "--cap-stage", "extract",
                "--delta-bytes", str(DELTA_EXTRACT_BYTES)])
    rc_o, rep_o, lan_o, sec_o = run_launch(f"{name}_orient_forced",
        base + ["--out", str(dest_orient), "--cap-stage", "orient",
                "--delta-bytes", str(DELTA_ORIENT_BYTES)])
    entry["arms"] = {
        "none": {"rc": rc_n, "wall_seconds": sec_n, "report": rep_n, "launch": lan_n},
        "whole": {"rc": rc_w, "wall_seconds": sec_w, "report": rep_w, "launch": lan_w},
        "rerun": {"rc": rc_r, "wall_seconds": sec_r, "report": rep_r, "launch": lan_r},
        "extract_forced": {"rc": rc_e, "wall_seconds": sec_e, "report": rep_e, "launch": lan_e},
        "orient_forced": {"rc": rc_o, "wall_seconds": sec_o, "report": rep_o, "launch": lan_o},
    }
    g("worker_none_ok", rc_n == 0 and rep_n.get("ok") is True and rep_n.get("code") == "W57_OK"
      and rep_n.get("fieldSha256") == spec["field_sha256"])
    g("none_matches_w54_fixed_sha", dest_none.exists()
      and sha256_of(dest_none) == spec["w54_fixed_sha256"])
    g("worker_whole_ok", rc_w == 0 and rep_w.get("ok") is True and rep_w.get("code") == "W57_OK")
    g("whole_matches_none_sha", dest_whole.exists() and dest_none.exists()
      and sha256_of(dest_whole) == sha256_of(dest_none))
    g("whole_matches_w54_fixed_sha", dest_whole.exists()
      and sha256_of(dest_whole) == spec["w54_fixed_sha256"])
    parent_peak_w = lan_w.get("parentPeakPrivateBytes", -1)
    g("whole_peak_within_cap", 0 < parent_peak_w <= WHOLE_OK_BYTES)
    g("whole_headroom_nonnegative", (rep_w.get("headroomWholeBytes") or -1) >= 0)
    g("whole_no_seh", rep_w.get("sehCode") == 0 and rep_w.get("writeSehCode") == 0
      and rep_n.get("sehCode") == 0 and rep_n.get("writeSehCode") == 0)

    # Independent audits: reference candidate, our unbounded, our bounded.
    _cv, ctris, cinfo, caud = audit_ply(spec["w53_candidate"])
    entry["w53_candidate_audit"] = slim(caud, cinfo)
    have = dest_none.exists() and dest_whole.exists()
    naud = waud = ntris = None
    if have:
        nv, ntris, ninfo, naud = audit_ply(dest_none)
        wv, wtris, winfo, waud = audit_ply(dest_whole)
        entry["none_audit"] = slim(naud, ninfo)
        entry["whole_audit"] = slim(waud, winfo)
        entry["whole_equals_none_triangles"] = (wtris == ntris)
    flips_directed = -1
    if have:
        flips_directed = sum(1 for a, b in zip(ctris, ntris) if a != b)
    entry["directed_diff_vs_w53_candidate"] = flips_directed

    g("mis_before_expected", rep_n.get("misorientedBefore") == spec["expected_mis_before"]
      and rep_n.get("initiallyMisoriented") == spec["expected_mis_before"]
      and caud["misoriented_edges"] == spec["expected_mis_before"])
    g("flips_expected", rep_n.get("flippedFaces") == spec["expected_flips"]
      and rep_w.get("flippedFaces") == spec["expected_flips"])
    g("directed_flips_match", flips_directed == spec["expected_flips"])
    if have:
        g("mis_after_zero", naud["misoriented_edges"] == 0 and waud["misoriented_edges"] == 0)
        g("nonmanifold_zero", naud["non_manifold_edges"] == 0)
        g("duplicates_zero", naud["duplicate_triangles_extra"] == 0)
        g("repeated_zero", naud["repeated_index_triangles"] == 0)
        g("degenerate_zero", naud["degenerate_zero_area_triangles"] == 0)
        g("vf_exact", naud["vertices"] == spec["expected_v"] and naud["triangles"] == spec["expected_f"]
          and naud["vertices"] == caud["vertices"] and naud["triangles"] == caud["triangles"])
        g("boundary_set_preserved", naud["boundary_set_sha256"] == caud["boundary_set_sha256"]
          and naud["boundary_edges"] == spec["expected_boundary"]
          and waud["boundary_set_sha256"] == caud["boundary_set_sha256"])
        g("vertex_block_preserved", ninfo["vertex_block_sha256"] == cinfo["vertex_block_sha256"]
          and winfo["vertex_block_sha256"] == cinfo["vertex_block_sha256"])
        g("header_preserved", ninfo["header_sha256"] == cinfo["header_sha256"])
        g("unoriented_preserved", naud["unoriented_multiset_sha256"] == caud["unoriented_multiset_sha256"])
        g("vertex_components_preserved", naud["vertex_components"] == caud["vertex_components"]
          and naud["vertex_sizes_sha256"] == caud["vertex_sizes_sha256"])
        g("edge_components_preserved", naud["edge_component_count"] == caud["edge_component_count"]
          and naud["edge_sizes_sha256"] == caud["edge_sizes_sha256"])
        g("pinches_preserved", naud["pinched_vertices"] == caud["pinched_vertices"]
          and naud["pinched_vertices"] == spec["expected_pinches"])
        g("largest_vertex_preserved", naud["largest_vertex_faces"] == spec["expected_largest_vertex"])
        g("largest_edge_preserved", naud["largest_edge_faces"] == spec["expected_largest_edge"])
        g("separated_piece_preserved", naud["rank2_vertex_faces"] == spec["expected_rank2_vertex"]
          and naud["rank2_vertex_faces"] == caud["rank2_vertex_faces"])
    else:
        for gn in W29_GATES:
            if f"{p}:{gn}" not in gates:
                g(gn, False)
    g("deterministic_rerun", dest_rerun.exists() and dest_none.exists()
      and sha256_of(dest_rerun) == sha256_of(dest_none) and rc_r == 0)
    g("extract_forced_refusal", rc_e == 10 and rep_e.get("ok") is False
      and rep_e.get("code") == "W57_FAIL_MEMORY_CAP_EXTRACT"
      and rep_e.get("failedStage") == "extract" and rep_e.get("memoryFailure") is True)
    sent_e, notmp_e = safety(dest_extract)
    g("extract_sentinel_preserved", sent_e)
    g("extract_no_temp", notmp_e)
    g("orient_forced_refusal", rc_o == 10 and rep_o.get("ok") is False
      and rep_o.get("code") == "W57_FAIL_MEMORY_CAP_ORIENT"
      and rep_o.get("failedStage") == "orient" and rep_o.get("memoryFailure") is True)
    sent_o, notmp_o = safety(dest_orient)
    g("orient_sentinel_preserved", sent_o)
    g("orient_no_temp", notmp_o)
    g("no_leaked_processes", all(
        lan.get("launched") is True and lan.get("childReaped") is True
        and lan.get("pidGoneAfterWait") is True and lan.get("timedOut") is False
        for lan in (lan_n, lan_w, lan_r, lan_e, lan_o)))
    results[name] = entry


def evaluate_synthetic(gates, results):
    for s in SYNTHETIC_SCALES:
        p = f"synthetic:{s}"
        dest_n = OUTDIR / f"{s}_none.ply"
        dest_w = OUTDIR / f"{s}_whole.ply"
        rc_n, rep_n, lan_n, sec_n = run_launch(f"{s}_none",
            ["--synthetic", s, "--out", str(dest_n), "--cap-stage", "none"])
        rc_w, rep_w, lan_w, sec_w = run_launch(f"{s}_whole",
            ["--synthetic", s, "--out", str(dest_w), "--cap-stage", "whole",
             "--cap-bytes", str(WHOLE_OK_BYTES)])
        entry = {"none": {"rc": rc_n, "wall_seconds": sec_n, "report": rep_n, "launch": lan_n},
                 "whole": {"rc": rc_w, "wall_seconds": sec_w, "report": rep_w, "launch": lan_w}}
        gates[f"{p}:none_ok"] = bool(rc_n == 0 and rep_n.get("ok") is True and rep_n.get("code") == "W57_OK")
        gates[f"{p}:whole_ok"] = bool(rc_w == 0 and rep_w.get("ok") is True and rep_w.get("code") == "W57_OK"
                                      and (lan_w.get("parentPeakPrivateBytes") or -1) <= WHOLE_OK_BYTES)
        parity = bool(dest_n.exists() and dest_w.exists() and sha256_of(dest_n) == sha256_of(dest_w))
        gates[f"{p}:bounded_parity"] = parity
        clean = False
        if dest_n.exists():
            _v, _t, info, aud = audit_ply(dest_n)
            entry["none_audit"] = slim(aud, info)
            clean = bool(aud["non_manifold_edges"] == 0 and aud["misoriented_edges"] == 0
                         and aud["degenerate_zero_area_triangles"] == 0
                         and aud["boundary_edges"] == 0
                         and aud["duplicate_triangles_extra"] == 0
                         and aud["repeated_index_triangles"] == 0)
        gates[f"{p}:clean_audit"] = clean
        results[s] = entry

    # Forced-cap arms on s2 (extract/orient) and s4 (whole-low absolute).
    dest_e = OUTDIR / "s2_extract_forced.ply"
    dest_o = OUTDIR / "s2_orient_forced.ply"
    dest_l = OUTDIR / "s4_wholelow_forced.ply"
    for d in (dest_e, dest_o, dest_l):
        place_sentinel(d)
    rc_e, rep_e, lan_e, sec_e = run_launch("s2_extract_forced",
        ["--synthetic", "s2", "--out", str(dest_e), "--cap-stage", "extract",
         "--delta-bytes", str(DELTA_EXTRACT_BYTES)])
    rc_o, rep_o, lan_o, sec_o = run_launch("s2_orient_forced",
        ["--synthetic", "s2", "--out", str(dest_o), "--cap-stage", "orient",
         "--delta-bytes", str(DELTA_ORIENT_BYTES)])
    rc_l, rep_l, lan_l, sec_l = run_launch("s4_wholelow_forced",
        ["--synthetic", "s4", "--out", str(dest_l), "--cap-stage", "whole",
         "--cap-bytes", str(WHOLE_LOW_BYTES)])
    forced = {
        "extract": {"rc": rc_e, "report": rep_e, "launch": lan_e, "wall_seconds": sec_e},
        "orient": {"rc": rc_o, "report": rep_o, "launch": lan_o, "wall_seconds": sec_o},
        "wholelow": {"rc": rc_l, "report": rep_l, "launch": lan_l, "wall_seconds": sec_l},
    }
    results["synthetic_forced"] = forced
    s_e, t_e = safety(dest_e)
    s_o, t_o = safety(dest_o)
    s_l, t_l = safety(dest_l)
    gates["synthetic_forced:extract_refusal"] = bool(
        rc_e == 10 and rep_e.get("code") == "W57_FAIL_MEMORY_CAP_EXTRACT"
        and rep_e.get("failedStage") == "extract")
    gates["synthetic_forced:extract_safety"] = bool(s_e and t_e)
    gates["synthetic_forced:orient_refusal"] = bool(
        rc_o == 10 and rep_o.get("code") == "W57_FAIL_MEMORY_CAP_ORIENT"
        and rep_o.get("failedStage") == "orient")
    gates["synthetic_forced:orient_safety"] = bool(s_o and t_o)
    gates["synthetic_forced:wholelow_refusal"] = bool(
        rc_l == 10 and rep_l.get("code") in ("W57_FAIL_MEMORY_CAP_LOAD", "W57_FAIL_MEMORY_CAP_EXTRACT")
        and rep_l.get("failedStage") in ("load", "extract"))
    gates["synthetic_forced:wholelow_safety"] = bool(s_l and t_l)


def main():
    if "--list-gates" in sys.argv:
        for n in gate_names():
            print(n)
        return 0
    results = {"exe_sha256": sha256_of(EXE) if EXE.exists() else None,
               "budgets": {"whole_ok_bytes": WHOLE_OK_BYTES, "whole_low_bytes": WHOLE_LOW_BYTES,
                           "delta_extract_bytes": DELTA_EXTRACT_BYTES,
                           "delta_orient_bytes": DELTA_ORIENT_BYTES, "min_weight": MIN_WEIGHT}}
    gates = {}

    # ---- PREFLIGHT: hash verification BEFORE any worker launch ----
    if not EXE.exists():
        print("FAIL preflight: w57_runner.exe missing")
        RESULTS.mkdir(parents=True, exist_ok=True)
        results["gates"] = gates
        (RESULTS / "w57_evaluation.json").write_text(json.dumps(results, indent=1))
        return 4
    gates["global:preregistration_present"] = PREREG.exists()
    input_ok = True
    ref_ok = True
    input_hashes = {}
    for name, spec in W29_FIELDS.items():
        fh = sha256_of(spec["field"]) if spec["field"].exists() else None
        input_hashes[f"{name}:field"] = fh
        input_ok &= (fh == spec["field_sha256"])
        for key in ("w53_candidate", "w54_fixed"):
            rh = sha256_of(spec[key]) if spec[key].exists() else None
            input_hashes[f"{name}:{key}"] = rh
            ref_ok &= (rh == spec[key + "_sha256"])
    results["input_hashes"] = input_hashes
    gates["global:input_hashes_match"] = bool(input_ok)
    gates["global:reference_hashes_match"] = bool(ref_ok)
    if not (input_ok and ref_ok and gates["global:preregistration_present"]):
        print("PREFLIGHT FAILED — no worker launched")
        results["gates"] = gates
        results["aborted_before_measurement"] = True
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "w57_evaluation.json").write_text(json.dumps(results, indent=1))
        return 4

    OUTDIR.mkdir(parents=True, exist_ok=True)
    for name, spec in W29_FIELDS.items():
        evaluate_w29_field(name, spec, gates, results)
    evaluate_synthetic(gates, results)

    # Fill any gate helper gaps (defensive: every frozen name scored).
    for n in gate_names():
        gates.setdefault(n, False)
    results["gates"] = gates
    results["gate_count"] = len(gates)
    results["gates_passed"] = sum(1 for v in gates.values() if v)
    results["gate_count_matches_frozen"] = (FROZEN_GATE_COUNT == 0 or len(gates) == FROZEN_GATE_COUNT)
    results["all_gates_pass"] = bool(all(gates.values()) and results["gate_count_matches_frozen"])
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "w57_evaluation.json").write_text(json.dumps(results, indent=1))
    for key in sorted(gates):
        print(("PASS " if gates[key] else "FAIL ") + key)
    print(f"GATES {results['gates_passed']}/{results['gate_count']} (frozen {FROZEN_GATE_COUNT})")
    print("ALL_GATES_PASS" if results["all_gates_pass"] else "SOME_GATES_FAILED")
    return 0 if results["all_gates_pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
