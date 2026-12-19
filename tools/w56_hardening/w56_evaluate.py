#!/usr/bin/env python3
"""W56 prospective evaluation runner (frozen before the single prospective run).

Protocol (strict, preflight BEFORE measurement):
  1. Run the frozen generator (`w56_prospective gen`) into
     D:/ARCMesh/W56-hardening-20261212/fixtures/.
  2. PREFLIGHT: w56_contract.preflight_manifest() strictly validates the
     manifest against the frozen expectation below. On error, abort
     (exit 4) WITHOUT running the prospective body.
  3. Run the frozen body exactly once (`w56_prospective run`).
  4. Independently audit every PLY (w56_audit: exact Fraction zero-area,
     duplicate float32 positions, corrected Y-axis torus gradient) and
     score the frozen gates (258 = 3 global + 7*24 smooth positives
     + 25 flip case + 23 adjacent-conflict + 13*3 controls).
Writes D:/ARCMesh/W56-hardening-20261212/results/w56_evaluation.json.
Refusal safety (no output / sentinel preserved / precise code) is recorded
in a separate results section and reported separately; a refused positive
still FAILS its gates above. Exit 0 iff every frozen gate passes, 3 on
gate failure, 4 on preflight failure. Nothing is deleted.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w56_audit  # noqa: E402
import w56_contract as C  # noqa: E402

DROOT = Path(r"D:\ARCMesh\W56-hardening-20261212")
BUILD = DROOT / "build"
EXE = BUILD / "w56_prospective.exe"
RESULTS = DROOT / "results"
LOGS = DROOT / "logs"
FIXDIR = DROOT / "fixtures"
OUTDIR = RESULTS / "prospective"
SENTINEL = b"W56-SENTINEL-DO-NOT-REPLACE\n"

EXPECTED = {
    "p1_sphere": "W56_OK",
    "p2_torus_y": "W56_OK",
    "p3_cavity": "W56_OK",
    "p4_open_sheet": "W56_OK",
    "p5_gap_sheet": "W56_OK",
    "p6_small_piece": "W56_OK",
    "p7_blockperm": "W56_OK",
    "p8_flip_sphere": "W56_OK",
    "p9_adjacent_conflict": "W56_OK",
    "c1_mobius_fail": "W56_FAIL_ORIENTATION_NONORIENTABLE_CONFLICT",
    "c2_incidence_fail": "W56_FAIL_ORIENTATION_INCIDENCE_GT2",
    "c3_zero_evidence_fail": "W56_FAIL_ORIENTATION_ZERO_EVIDENCE",
    "c4_extract_budget_fail": "W56_FAIL_EXTRACTION",
    "c5_orient_budget_fail": "W56_FAIL_BUDGET_BEFORE_ALLOC",
    "c6_unsorted_blocks": "W56_FAIL_BLOCKS_UNSORTED",
    "c7_duplicate_blocks": "W56_FAIL_BLOCKS_DUPLICATE",
    "c8_zero_area_float_only": "W56_FAIL_GEOMETRY_ZERO_AREA",
    "c9_zero_area_collinear": "W56_FAIL_GEOMETRY_ZERO_AREA",
    "c10_exact_grid_hit": "W56_FAIL_GEOMETRY_ZERO_AREA",
    "c11_q2_regression_torus": "W56_FAIL_GEOMETRY_ZERO_AREA",
    "c12_nonfinite_geometry": "W56_FAIL_GEOMETRY_NONFINITE",
    "c13_block_voxel_count": "W56_FAIL_BLOCKS_INVALID",
}
SMOOTH_FIELDS = ["p1_sphere", "p2_torus_y", "p3_cavity", "p4_open_sheet",
                 "p5_gap_sheet", "p6_small_piece", "p7_blockperm"]
ANALYTIC_FIELDS = set(SMOOTH_FIELDS) | {"p8_flip_sphere"}
CONTROL_FIELDS = [f"c{i}_{n}" for i, n in [
    (1, "mobius_fail"), (2, "incidence_fail"), (3, "zero_evidence_fail"),
    (4, "extract_budget_fail"), (5, "orient_budget_fail"),
    (6, "unsorted_blocks"), (7, "duplicate_blocks"),
    (8, "zero_area_float_only"), (9, "zero_area_collinear"),
    (10, "exact_grid_hit"), (11, "q2_regression_torus"),
    (12, "nonfinite_geometry"), (13, "block_voxel_count")]]
EXTRA_BYTES_PER_FACE_MAX = 512
PEAK_WS_MAX = 1_000_000_000
FROZEN_GATE_COUNT = 258

SMOOTH_GATES = ["vertex_block_preserved", "header_preserved", "nonmanifold_zero",
                "duplicates_zero", "repeated_zero", "degenerate_zero",
                "misoriented_zero", "boundary_set_preserved",
                "vertex_components_preserved", "edge_components_preserved",
                "pinches_preserved", "largest_vertex_preserved",
                "largest_edge_preserved", "vf_preserved",
                "unoriented_multiset_preserved", "staged_triangles_equal",
                "staged_vertex_block_equal", "deterministic_rerun",
                "extra_bytes_bound", "peak_ws_bound"]

FLIP_GATES = ["flips_positive", "flips_equal_scrambled", "restored_equals_original",
              "vertex_block_preserved", "header_preserved", "nonmanifold_zero",
              "duplicates_zero", "repeated_zero", "degenerate_zero",
              "misoriented_zero", "boundary_set_preserved",
              "vertex_components_preserved", "edge_components_preserved",
              "pinches_preserved", "largest_vertex_preserved",
              "largest_edge_preserved", "vf_preserved",
              "unoriented_multiset_preserved", "deterministic_rerun",
              "extra_bytes_bound", "peak_ws_bound", "analytic_sign_all_correct"]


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
        "zero_area_face_indices": audit["zero_area_face_indices"][:16],
        "duplicate_position_groups": audit["duplicate_position_groups"],
        "duplicate_extra_vertices": audit["duplicate_extra_vertices"],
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
    verts, tris, info = w56_audit.read_ply(str(path))
    return verts, tris, info, w56_audit.audit(verts, tris, info)


def load_json(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else {}


def safety_entry(name, report):
    """Refusal safety, reported separately from gates (never repairs)."""
    code = report.get("code", "")
    refused = isinstance(code, str) and code.startswith("W56_FAIL")
    dest = OUTDIR / f"{name}_combined.ply"
    temp = Path(str(dest) + ".w56tmp")
    sentinel_ok = dest.exists() and dest.read_bytes() == SENTINEL
    no_output = not dest.exists() and not (OUTDIR / f"{name}.ply").exists()
    safe = (not refused) or (sentinel_ok or no_output) and not temp.exists() and bool(code)
    return {
        "code": code,
        "refused": refused,
        "precise_reason_nonempty": bool(report.get("message")),
        "sentinel_preserved": sentinel_ok,
        "no_output_created": no_output,
        "temp_created": temp.exists(),
        "safe": bool(safe),
    }


def evaluate_smooth(name, gates, results, safety, analytic=True):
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
        report.get("ok") is True and report.get("code") == "W56_OK")
    gates[f"{prefix}:disabled_parity_sha"] = bool(
        disabled_path.exists() and extracted_path.exists()
        and sha256_of(disabled_path) == sha256_of(extracted_path))
    entry["reported"] = {
        "flippedFaces": report.get("flippedFaces"),
        "storedDisagreeFaces": report.get("storedDisagreeFaces"),
        "sharpFoldEdgesGt90": report.get("sharpFoldEdgesGt90"),
        "degenerateFacesDiag": report.get("degenerateFaces"),
        "geometryZeroAreaFaces": report.get("geometryZeroAreaFaces"),
        "geometryDuplicateGroups": report.get("geometryDuplicateGroups"),
        "extraBytesEstimate": report.get("extraBytesEstimate"),
        "budgetEstimateUpperBound": report.get("budgetEstimateUpperBound"),
        "patches": report.get("patches"),
        "initiallyMisoriented": report.get("initiallyMisoriented"),
        "totalArea": report.get("totalArea"),
    }
    safety[name] = safety_entry(name, report)
    if not (combined_path.exists() and extracted_path.exists()):
        for gname in SMOOTH_GATES:
            gates[f"{prefix}:{gname}"] = False
        if analytic:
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
    det = bool(rerun_path.exists() and sha256_of(rerun_path) == sha256_of(combined_path))
    if name == "p7_blockperm":
        chk = load_json(OUTDIR / "p7_blockperm_check.json")
        entry["blockperm_check"] = chk
        fold = bool(chk.get("shuffled_was_unsorted") and chk.get("restored_keys_equal")
                    and chk.get("combined_equal_original"))
        det = bool(det and fold)
        entry["blockperm_folded_into_deterministic"] = fold
    gates[f"{prefix}:deterministic_rerun"] = det
    faces = max(out["triangles"], 1)
    extra = report.get("extraBytesEstimate", -1)
    upper = report.get("budgetEstimateUpperBound", -1)
    gates[f"{prefix}:extra_bytes_bound"] = bool(
        0 <= extra <= EXTRA_BYTES_PER_FACE_MAX * faces and 0 <= upper and extra <= upper)
    peak = report.get("peakWorkingSetBytes", -1)
    gates[f"{prefix}:peak_ws_bound"] = bool(0 < peak <= PEAK_WS_MAX)
    if analytic:
        sign = w56_audit.analytic_sign_ok(name, ov, otris, oinfo)
        entry["analytic_sign"] = sign
        gates[f"{prefix}:analytic_sign_all_correct"] = bool(sign and sign["all_correct"])
    results[name] = entry


def evaluate_flip(gates, results, safety):
    name = "p8_flip_sphere"
    prefix = f"field:{name}"
    entry = {}
    combined_path = OUTDIR / f"{name}_combined.ply"
    extracted_path = OUTDIR / f"{name}_extracted.ply"
    scrambled_path = OUTDIR / f"{name}_scrambled.ply"
    disabled_path = OUTDIR / f"{name}_disabled.ply"
    rerun_path = OUTDIR / f"{name}_combined_rerun.ply"
    report = load_json(OUTDIR / f"{name}_combined_report.json")
    entry["combined_report"] = report
    gates[f"{prefix}:combined_exists"] = combined_path.exists()
    gates[f"{prefix}:combined_code_ok"] = bool(
        report.get("ok") is True and report.get("code") == "W56_OK")
    gates[f"{prefix}:disabled_parity_sha"] = bool(
        disabled_path.exists() and extracted_path.exists()
        and sha256_of(disabled_path) == sha256_of(extracted_path))
    safety[name] = safety_entry(name, report)
    if not (combined_path.exists() and extracted_path.exists() and scrambled_path.exists()):
        for gname in FLIP_GATES:
            gates[f"{prefix}:{gname}"] = False
        results[name] = entry
        return
    _ev, etris_ext, _ei, ext = audit_ply(extracted_path)
    _sv, _stris_scr, _si, scr = audit_ply(scrambled_path)
    ov, otris, oinfo, out = audit_ply(combined_path)
    entry["extracted_audit"] = slim(ext)
    entry["scrambled_audit"] = slim(scr)
    entry["combined_audit"] = slim(out)
    entry["reported"] = {
        "scrambledCount": report.get("scrambledCount"),
        "misBeforeScrambled": report.get("misBeforeScrambled"),
        "flippedFaces": report.get("flippedFaces"),
        "restoredEqual_report": report.get("restoredEqual"),
    }
    gates[f"{prefix}:flips_positive"] = bool(
        (report.get("scrambledCount") or 0) > 0 and (report.get("flippedFaces") or 0) > 0)
    gates[f"{prefix}:flips_equal_scrambled"] = bool(
        report.get("flippedFaces") == report.get("scrambledCount"))
    gates[f"{prefix}:restored_equals_original"] = bool(otris == etris_ext)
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
    gates[f"{prefix}:deterministic_rerun"] = bool(
        rerun_path.exists() and sha256_of(rerun_path) == sha256_of(combined_path))
    faces = max(out["triangles"], 1)
    extra = report.get("extraBytesEstimate", -1)
    upper = report.get("budgetEstimateUpperBound", -1)
    gates[f"{prefix}:extra_bytes_bound"] = bool(
        0 <= extra <= EXTRA_BYTES_PER_FACE_MAX * faces and 0 <= upper and extra <= upper)
    peak = report.get("peakWorkingSetBytes", -1)
    gates[f"{prefix}:peak_ws_bound"] = bool(0 < peak <= PEAK_WS_MAX)
    sign = w56_audit.analytic_sign_ok(name, ov, otris, oinfo)
    entry["analytic_sign"] = sign
    gates[f"{prefix}:analytic_sign_all_correct"] = bool(sign and sign["all_correct"])
    results[name] = entry


def evaluate_controls(gates, results, safety):
    for name in CONTROL_FIELDS:
        prefix = f"control:{name}"
        expected = EXPECTED[name]
        entry = {"expected_code": expected}
        report = load_json(OUTDIR / f"{name}_report.json")
        entry["report"] = report
        dest = OUTDIR / f"{name}_combined.ply"
        temp = Path(str(dest) + ".w56tmp")
        sentinel_ok = dest.exists() and dest.read_bytes() == SENTINEL
        gates[f"{prefix}:report_code_expected"] = (report.get("code") == expected
                                                    and report.get("ok") is False)
        gates[f"{prefix}:no_output_created"] = not (
            (OUTDIR / f"{name}.ply").exists() or temp.exists())
        gates[f"{prefix}:sentinel_preserved"] = sentinel_ok
        safety[name] = safety_entry(name, report)
        results[name] = entry


def main():
    results = {
        "exe_sha256": sha256_of(EXE) if EXE.exists() else None,
        "frozen_expected": EXPECTED,
        "frozen_gate_count": FROZEN_GATE_COUNT,
    }
    gates = {}
    safety = {}
    if not EXE.exists():
        print("FAIL preflight: prospective exe missing")
        RESULTS.mkdir(parents=True, exist_ok=True)
        (RESULTS / "w56_evaluation.json").write_text(json.dumps(results, indent=1))
        return 4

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
        (RESULTS / "w56_evaluation.json").write_text(json.dumps(results, indent=1))
        print("PREFLIGHT FAILED — prospective body NOT run")
        for e in preflight_errors + load_ok_errors:
            print("  " + e)
        return 4

    rc_run, sec_run, text_run = run_timed([EXE, "run", OUTDIR], LOGS / "prospective_run.txt")
    results["prospective_run"] = {"rc": rc_run, "wall_seconds": sec_run}
    results["prospective_stdout_lines"] = [ln for ln in text_run.splitlines()
                                           if ln.startswith(("SUMMARY", "CONTROL", "RUN", "BLOCKPERM"))]

    for name in SMOOTH_FIELDS:
        evaluate_smooth(name, gates, results, safety, analytic=True)
    evaluate_flip(gates, results, safety)
    evaluate_smooth("p9_adjacent_conflict", gates, results, safety, analytic=False)
    evaluate_controls(gates, results, safety)

    results["gates"] = gates
    results["gate_count"] = len(gates)
    results["gates_passed"] = sum(1 for v in gates.values() if v)
    results["all_gates_pass"] = all(gates.values()) and len(gates) == FROZEN_GATE_COUNT
    results["gate_count_matches_frozen"] = (len(gates) == FROZEN_GATE_COUNT)
    results["refusal_safety"] = safety
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "w56_evaluation.json").write_text(json.dumps(results, indent=1))
    for key in sorted(gates):
        print(("PASS " if gates[key] else "FAIL ") + key)
    for key in sorted(safety):
        s = safety[key]
        print(f"SAFETY {key} refused={1 if s['refused'] else 0} safe={1 if s['safe'] else 0} "
              f"code={s['code']} sentinel={1 if s['sentinel_preserved'] else 0}")
    print(f"GATES {results['gates_passed']}/{results['gate_count']} "
          f"(frozen {FROZEN_GATE_COUNT})")
    print("ALL_GATES_PASS" if results["all_gates_pass"] else "SOME_GATES_FAILED")
    return 0 if results["all_gates_pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
