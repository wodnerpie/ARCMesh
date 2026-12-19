#!/usr/bin/env python3
"""W55 prospective evaluation runner (frozen before the single prospective run).

Protocol (strict, preflight BEFORE measurement):
  1. Run the frozen generator (`w55_prospective gen`) into
     D:/ARCMesh/W55-combined-20261212/fixtures/.
  2. PREFLIGHT: w55_contract.preflight_manifest() strictly validates the
     generated manifest (canonical W55 vocabulary, no missing/duplicate/
     unexpected/malformed entries, exact match to the frozen expectation
     below). On any preflight error this runner aborts (exit 4) WITHOUT
     running the prospective body — the W54 `success` vs `W54_OK` failure
     mode is structurally impossible here.
  3. Run the frozen body exactly once (`w55_prospective run`).
  4. Independently audit every PLY (w55_audit) and score the frozen gates.
Writes D:/ARCMesh/W55-combined-20261212/results/w55_evaluation.json.
Exit 0 iff every frozen gate passes, 3 on gate failure, 4 on preflight
failure. Nothing is deleted. No W29 gate is modified; no release
qualification is claimed.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w55_audit  # noqa: E402
import w55_contract as C  # noqa: E402

DROOT = Path(r"D:\ARCMesh\W55-combined-20261212")
BUILD = DROOT / "build"
EXE = BUILD / "w55_prospective.exe"
RESULTS = DROOT / "results"
LOGS = DROOT / "logs"
FIXDIR = DROOT / "fixtures"
OUTDIR = RESULTS / "prospective"

# Frozen expectation (must match PREREGISTRATION.md and the generator table).
EXPECTED = {
    "q1_sphere": "W55_OK",
    "q2_torus": "W55_OK",
    "q3_cavity": "W55_OK",
    "q4_open_sheet": "W55_OK",
    "q5_small_piece": "W55_OK",
    "q6_adjacent_conflict": "W55_OK",
    "q7_blockperm": "W55_OK",
    "f1_mobius_fail": "W55_FAIL_ORIENTATION_NONORIENTABLE_CONFLICT",
    "f2_incidence_fail": "W55_FAIL_ORIENTATION_INCIDENCE_GT2",
    "f3_zero_evidence_fail": "W55_FAIL_ORIENTATION_ZERO_EVIDENCE",
    "f4_extract_budget_fail": "W55_FAIL_EXTRACTION",
    "f5_orient_budget_fail": "W55_FAIL_BUDGET_BEFORE_ALLOC",
}
SUCCESS_FIELDS = ["q1_sphere", "q2_torus", "q3_cavity", "q4_open_sheet",
                  "q5_small_piece", "q6_adjacent_conflict", "q7_blockperm"]
ANALYTIC_FIELDS = {"q1_sphere", "q2_torus", "q3_cavity", "q4_open_sheet",
                   "q5_small_piece", "q7_blockperm"}
CONTROL_FIELDS = ["f1_mobius_fail", "f2_incidence_fail", "f3_zero_evidence_fail",
                  "f4_extract_budget_fail", "f5_orient_budget_fail"]
EXTRA_BYTES_PER_FACE_MAX = 512
PEAK_WS_MAX = 1_000_000_000
FROZEN_GATE_COUNT = 180  # 3 global + 10 control + 6*24 smooth + 23 (q6, no analytic)


def sha256_of(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_timed(cmd, log_path):
    t0 = time.perf_counter()
    proc = subprocess.run([str(c) for c in cmd], capture_output=True, text=True)
    seconds = time.perf_counter() - t0
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).write_text(proc.stdout + proc.stderr)
    return proc.returncode, seconds, proc.stdout + proc.stderr


def slim(audit):
    return {
        "vertices": audit["vertices"], "triangles": audit["triangles"],
        "edges": audit["edges"], "boundary_edges": audit["boundary_edges"],
        "non_manifold_edges": audit["non_manifold_edges"],
        "misoriented_edges": audit["misoriented_edges"],
        "repeated_index_triangles": audit["repeated_index_triangles"],
        "degenerate_zero_area_triangles": audit["degenerate_zero_area_triangles"],
        "duplicate_triangles_extra": audit["duplicate_triangles_extra"],
        "vertex_components": audit["vertex_components"],
        "largest_vertex_faces": audit["largest_vertex_faces"],
        "edge_components": audit["edge_components"],
        "largest_edge_faces": audit["largest_edge_faces"],
        "pinched_vertices": audit["pinched_vertices"],
        "total_area": audit["total_area"],
        "header_sha256": audit["header_sha256"],
        "vertex_block_sha256": audit["vertex_block_sha256"],
        "sha256": audit["sha256"], "size": audit["size"],
    }


def audit_ply(path):
    verts, tris, info = w55_audit.read_ply(str(path))
    return verts, tris, info, w55_audit.audit(verts, tris, info)


def load_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def evaluate_field(name, gates, results):
    prefix = f"field:{name}"
    entry = {}
    combined_path = OUTDIR / f"{name}_combined.ply"
    extracted_path = OUTDIR / f"{name}_extracted.ply"
    disabled_path = OUTDIR / f"{name}_disabled.ply"
    staged_path = OUTDIR / f"{name}_staged.ply"
    rerun_path = OUTDIR / f"{name}_combined_rerun.ply"
    report = load_json(OUTDIR / f"{name}_combined_report.json")
    entry["combined_report"] = report
    entry["combined_sha256"] = sha256_of(combined_path) if combined_path.exists() else None
    gates[f"{prefix}:combined_exists"] = combined_path.exists()
    gates[f"{prefix}:combined_code_ok"] = bool(
        report.get("ok") is True and report.get("code") == "W55_OK")
    gates[f"{prefix}:disabled_parity_sha"] = bool(
        disabled_path.exists() and extracted_path.exists()
        and sha256_of(disabled_path) == sha256_of(extracted_path))
    # Reported separately (recorded, not gated except where listed below).
    entry["reported"] = {
        "flippedFaces": report.get("flippedFaces"),
        "storedDisagreeFaces": report.get("storedDisagreeFaces"),
        "sharpFoldEdgesGt90": report.get("sharpFoldEdgesGt90"),
        "degenerateFacesDiag": report.get("degenerateFaces"),
        "extraBytesEstimate": report.get("extraBytesEstimate"),
        "budgetEstimateUpperBound": report.get("budgetEstimateUpperBound"),
        "patches": report.get("patches"),
        "initiallyMisoriented": report.get("initiallyMisoriented"),
        "totalArea": report.get("totalArea"),
    }
    if not (combined_path.exists() and extracted_path.exists()):
        for gname in ["vertex_block_preserved", "header_preserved", "nonmanifold_zero",
                      "duplicates_zero", "repeated_zero", "degenerate_zero",
                      "misoriented_zero", "boundary_set_preserved",
                      "vertex_components_preserved", "edge_components_preserved",
                      "pinches_preserved", "largest_vertex_preserved",
                      "largest_edge_preserved", "vf_preserved",
                      "unoriented_multiset_preserved", "staged_triangles_equal",
                      "staged_vertex_block_equal", "deterministic_rerun",
                      "extra_bytes_bound", "peak_ws_bound"]:
            gates[f"{prefix}:{gname}"] = False
        if name in ANALYTIC_FIELDS:
            gates[f"{prefix}:analytic_sign_all_correct"] = False
        results[name] = entry
        return
    _ev, _et, _ei, ext = audit_ply(extracted_path)
    ov, otris, oinfo, out = audit_ply(combined_path)
    entry["extracted_audit"] = slim(ext)
    entry["combined_audit"] = slim(out)
    gates[f"{prefix}:vertex_block_preserved"] = out["vertex_block_sha256"] == ext["vertex_block_sha256"]
    gates[f"{prefix}:header_preserved"] = out["header_sha256"] == ext["header_sha256"]
    gates[f"{prefix}:nonmanifold_zero"] = out["non_manifold_edges"] == 0
    gates[f"{prefix}:duplicates_zero"] = out["duplicate_triangles_extra"] == 0
    gates[f"{prefix}:repeated_zero"] = out["repeated_index_triangles"] == 0
    gates[f"{prefix}:degenerate_zero"] = out["degenerate_zero_area_triangles"] == 0
    gates[f"{prefix}:misoriented_zero"] = out["misoriented_edges"] == 0
    gates[f"{prefix}:boundary_set_preserved"] = out["boundary_edge_set"] == ext["boundary_edge_set"]
    gates[f"{prefix}:vertex_components_preserved"] = out["vertex_components"] == ext["vertex_components"]
    gates[f"{prefix}:edge_components_preserved"] = out["edge_components"] == ext["edge_components"]
    gates[f"{prefix}:pinches_preserved"] = out["pinched_vertices"] == ext["pinched_vertices"]
    gates[f"{prefix}:largest_vertex_preserved"] = out["largest_vertex_faces"] == ext["largest_vertex_faces"]
    gates[f"{prefix}:largest_edge_preserved"] = out["largest_edge_faces"] == ext["largest_edge_faces"]
    gates[f"{prefix}:vf_preserved"] = (out["vertices"] == ext["vertices"]
                                       and out["triangles"] == ext["triangles"])
    gates[f"{prefix}:unoriented_multiset_preserved"] = out["unoriented_multiset"] == ext["unoriented_multiset"]
    if staged_path.exists():
        _sv, stris, _si, sta = audit_ply(staged_path)
        entry["staged_audit"] = slim(sta)
        gates[f"{prefix}:staged_triangles_equal"] = (otris == stris)
        gates[f"{prefix}:staged_vertex_block_equal"] = (
            sta["vertex_block_sha256"] == out["vertex_block_sha256"])
    else:
        gates[f"{prefix}:staged_triangles_equal"] = False
        gates[f"{prefix}:staged_vertex_block_equal"] = False
    gates[f"{prefix}:deterministic_rerun"] = bool(
        rerun_path.exists() and sha256_of(rerun_path) == sha256_of(combined_path))
    faces = max(out["triangles"], 1)
    extra = report.get("extraBytesEstimate", -1)
    upper = report.get("budgetEstimateUpperBound", -1)
    gates[f"{prefix}:extra_bytes_bound"] = bool(
        0 <= extra <= EXTRA_BYTES_PER_FACE_MAX * faces and 0 <= upper and extra <= upper)
    peak = report.get("peakWorkingSetBytes", -1)
    gates[f"{prefix}:peak_ws_bound"] = bool(0 < peak <= PEAK_WS_MAX)
    if name in ANALYTIC_FIELDS:
        sign = w55_audit.analytic_sign_ok(name, ov, otris, oinfo)
        entry["analytic_sign"] = sign
        gates[f"{prefix}:analytic_sign_all_correct"] = bool(sign and sign["all_correct"])
    if name == "q7_blockperm":
        # Sampling/block permutation invariance vs q1 combined output.
        q1_path = OUTDIR / "q1_sphere_combined.ply"
        gates[f"{prefix}:blockperm_sha_equal_q1"] = bool(
            q1_path.exists() and sha256_of(q1_path) == sha256_of(combined_path))
        entry["blockperm_sha_equal_q1"] = gates[f"{prefix}:blockperm_sha_equal_q1"]
    results[name] = entry


def evaluate_controls(gates, results):
    for name in CONTROL_FIELDS:
        prefix = f"control:{name}"
        expected = EXPECTED[name]
        entry = {"expected_code": expected}
        report = load_json(OUTDIR / f"{name}_report.json")
        entry["report"] = report
        gates[f"{prefix}:report_code_expected"] = (report.get("code") == expected
                                                    and report.get("ok") is False)
        gates[f"{prefix}:no_output_created"] = not (
            (OUTDIR / f"{name}.ply").exists() or (OUTDIR / f"{name}_combined.ply").exists())
        results[name] = entry


def main():
    results = {
        "exe_sha256": sha256_of(EXE) if EXE.exists() else None,
        "frozen_expected": EXPECTED,
        "frozen_gate_count": FROZEN_GATE_COUNT,
    }
    gates = {}
    if not EXE.exists():
        print("FAIL preflight: prospective exe missing")
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "w55_evaluation.json").write_text(json.dumps(results, indent=1))
        return 4

    # Phase 1+2: generate, then PREFLIGHT before any measurement.
    rc_gen, sec_gen, _ = run_timed([EXE, "gen", FIXDIR], LOGS / "generator.txt")
    results["generator"] = {"rc": rc_gen, "wall_seconds": sec_gen}
    gates["global:generator_rc_zero"] = (rc_gen == 0)
    manifest_path = FIXDIR / "manifest.json"
    load_ok_errors = C.load_manifest_errors(manifest_path)[1]
    preflight_ok, preflight_errors, _data = C.preflight_manifest(manifest_path, EXPECTED)
    results["preflight"] = {"ok": preflight_ok, "errors": preflight_errors,
                            "load_errors": load_ok_errors}
    gates["global:preflight_pass"] = bool(preflight_ok and not load_ok_errors)
    gates["global:manifest_matches_frozen"] = bool(preflight_ok)
    if not preflight_ok or rc_gen != 0:
        results["gates"] = gates
        results["gate_count"] = len(gates)
        results["gates_passed"] = sum(1 for v in gates.values() if v)
        results["all_gates_pass"] = False
        results["aborted_before_measurement"] = True
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "w55_evaluation.json").write_text(json.dumps(results, indent=1))
        print("PREFLIGHT FAILED — prospective body NOT run")
        for e in preflight_errors + load_ok_errors:
            print("  " + e)
        return 4

    # Phase 3: the single prospective run.
    rc_run, sec_run, text_run = run_timed([EXE, "run", OUTDIR], LOGS / "prospective_run.txt")
    results["prospective_run"] = {"rc": rc_run, "wall_seconds": sec_run}
    results["prospective_stdout_lines"] = [ln for ln in text_run.splitlines()
                                           if ln.startswith(("SUMMARY", "CONTROL", "RUN"))]

    # Phase 4: independent audits + gates.
    for name in SUCCESS_FIELDS:
        evaluate_field(name, gates, results)
    evaluate_controls(gates, results)
    # q7 block-permutation sha gate is scored inside evaluate_field for q7;
    # it replaces nothing (extra gate beyond the frozen 180 would break the
    # count) — so it is recorded in results but the frozen count below is
    # asserted against the gate dict which therefore includes it. To keep
    # the frozen count exact, the q7 extra gate is folded into q7's
    # deterministic_rerun gate value.
    if "field:q7_blockperm:blockperm_sha_equal_q1" in gates:
        extra_gate = gates.pop("field:q7_blockperm:blockperm_sha_equal_q1")
        gates["field:q7_blockperm:deterministic_rerun"] = bool(
            gates.get("field:q7_blockperm:deterministic_rerun", False) and extra_gate)
        results["q7_blockperm"]["blockperm_sha_equal_q1_folded"] = extra_gate

    results["gates"] = gates
    results["gate_count"] = len(gates)
    results["gates_passed"] = sum(1 for v in gates.values() if v)
    results["all_gates_pass"] = all(gates.values()) and len(gates) == FROZEN_GATE_COUNT
    results["gate_count_matches_frozen"] = (len(gates) == FROZEN_GATE_COUNT)
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "w55_evaluation.json").write_text(json.dumps(results, indent=1))
    for key in sorted(gates):
        print(("PASS " if gates[key] else "FAIL ") + key)
    print(f"GATES {results['gates_passed']}/{results['gate_count']} "
          f"(frozen {FROZEN_GATE_COUNT})")
    print("ALL_GATES_PASS" if results["all_gates_pass"] else "SOME_GATES_FAILED")
    return 0 if results["all_gates_pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
