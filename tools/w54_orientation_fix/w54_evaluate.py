#!/usr/bin/env python3
"""W54 prospective evaluation runner (frozen before the single prospective run).

Runs, exactly once after the freeze in
D:/ARCMesh/W54-orientation-20261212/PREREGISTRATION.md:
  * W29 part: the native orientation-fix tool on the read-only W53
    candidate PLYs (ordinary / thin-gap); legacy and guarded PLYs are
    baseline references only. No TSDF extraction is rerun.
  * Fixture part: the frozen fixture generator's fresh analytic PLYs
    (success fixtures must be repaired and analytically sign-correct;
    fail fixtures must fail closed with the frozen codes and no output).
Independent audit via w54_audit on every input/output PLY.
Writes D:/ARCMesh/W54-orientation-20261212/results/w54_evaluation.json.
Exit 0 iff every frozen gate passes, else 3. Nothing is deleted.
"""
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import w54_audit  # noqa: E402

DROOT = Path(r"D:\ARCMesh\W54-orientation-20261212")
BUILD = DROOT / "build"
TOOL = BUILD / "w54_tool.exe"
FIXGEN = BUILD / "w54_fixtures.exe"
RESULTS = DROOT / "results"
LOGS = DROOT / "logs"
FIXDIR = DROOT / "fixtures"

W53_DIR = Path(r"D:\ARCMesh\W53-conflict-local-20261212\results\prospective_w29")
FROZEN_HASHES = {
    "ordinary_legacy": "de942eea46ff42755e74e0f05484e5ee664af6cf1a87b6030e4821edf742e0ef",
    "ordinary_guarded": "b3831f9831bd43870e6d578e838b88f13667b38040b0a7c1697d600c66342490",
    "ordinary_candidate": "473ddb13d9ecca320ba2bab94f5ffb8840e6264f55af502edb5e256e6e38a6e9",
    "thin_gap_legacy": "2bef736d45d44dc24a8e66cb9ae76ae9c17e539d525c2410818a4414244b55dc",
    "thin_gap_guarded": "a62e9f7b2da3b1cd5d7be416712fccc80c96bca9cbebd45a6a5c8032912f540e",
    "thin_gap_candidate": "b8822e322a8e1255bf5bba0f47047167e5b3adc569e7d8368e328e4dec87c78d",
}
W29_FIELDS = ["ordinary", "thin_gap"]
FIXTURE_EXPECTED = {
    "f1_sphere": "W54_OK",
    "f2_two_spheres": "W54_OK",
    "f3_cavity": "W54_OK",
    "f4_open_sheet": "W54_OK",
    "f5_torus": "W54_OK",
    "f6_mobius_fail": "W54_FAIL_NONORIENTABLE_CONFLICT",
    "f7_incidence_fail": "W54_FAIL_INCIDENCE_GT2",
    "f8_zero_fail": "W54_FAIL_ZERO_EVIDENCE",
    "f9_mixed_sphere": "W54_OK",
    "f10_pinch": "W54_OK",
}
EXTRA_BYTES_PER_FACE_MAX = 512
PEAK_WS_MAX = 1_000_000_000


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
    text = proc.stdout + proc.stderr
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    Path(log_path).write_text(text)
    return proc.returncode, seconds, text


def edge_set_hash(edge_set):
    txt = "\n".join(f"{a},{b}" for a, b in sorted(edge_set))
    return hashlib.sha256(txt.encode()).hexdigest()


def slim(audit):
    return {
        "vertices": audit["vertices"], "triangles": audit["triangles"],
        "edges": audit["edges"], "boundary_edges": audit["boundary_edges"],
        "non_manifold_edges": audit["non_manifold_edges"],
        "misoriented_edges": audit["misoriented_edges"],
        "misoriented_edge_set_sha256": edge_set_hash(audit["misoriented_edge_set"]),
        "repeated_index_triangles": audit["repeated_index_triangles"],
        "degenerate_zero_area_triangles": audit["degenerate_zero_area_triangles"],
        "duplicate_triangles_extra": audit["duplicate_triangles_extra"],
        "incidence_histogram": audit["incidence_histogram"],
        "vertex_components": audit["vertex_components"],
        "largest_vertex_faces": audit["largest_vertex_faces"],
        "edge_components": audit["edge_components"],
        "largest_edge_faces": audit["largest_edge_faces"],
        "pinched_vertices": audit["pinched_vertices"],
        "total_area": audit["total_area"],
        "header_sha256": audit["header_sha256"],
        "vertex_block_sha256": audit["vertex_block_sha256"],
        "sha256": audit["sha256"],
        "size": audit["size"],
    }


def audit_ply(path):
    verts, tris, info = w54_audit.read_ply(str(path))
    return verts, tris, info, w54_audit.audit(verts, tris, info)


def check_extra_peak(report, faces, gates, prefix):
    extra_ok = (0 <= report.get("extraBytesEstimate", -1) <= EXTRA_BYTES_PER_FACE_MAX * max(faces, 1))
    peak = report.get("peakWorkingSetBytes", -1)
    peak_ok = (0 < peak <= PEAK_WS_MAX)
    gates[f"{prefix}:extra_bytes_bound"] = bool(extra_ok)
    gates[f"{prefix}:peak_ws_bound"] = bool(peak_ok)
    return extra_ok, peak_ok


def evaluate_w29(results):
    gates = {}
    out_dir = RESULTS / "prospective_w29"
    for name in W29_FIELDS:
        prefix = f"w29:{name}"
        entry = {}
        arms = {}
        audits = {}
        for arm in ("legacy", "guarded", "candidate"):
            key = f"{name}_{arm}"
            path = W53_DIR / f"{key}.ply"
            h = sha256_of(path)
            entry[f"input_{arm}_sha256"] = h
            gates[f"{prefix}:input_{arm}_hash_frozen"] = (h == FROZEN_HASHES[key])
            _v, _t, _i, a = audit_ply(path)
            audits[arm] = a
            arms[arm] = slim(a)
        entry["arms"] = arms
        gates[f"{prefix}:vertex_blocks_all_arms_equal"] = (
            audits["legacy"]["vertex_block_sha256"] == audits["guarded"]["vertex_block_sha256"]
            == audits["candidate"]["vertex_block_sha256"])
        out_ply = out_dir / f"{name}_candidate_fixed.ply"
        report_path = out_dir / f"{name}_candidate_fixed_report.json"
        rc, seconds, _text = run_timed([TOOL, W53_DIR / f"{name}_candidate.ply", out_ply, report_path],
                                       LOGS / f"w29_{name}_tool.txt")
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        entry["tool"] = {"rc": rc, "wall_seconds": seconds, "report": report,
                         "out_ply_sha256": sha256_of(out_ply) if out_ply.exists() else None}
        gates[f"{prefix}:tool_exit_zero"] = (rc == 0 and report.get("code") == "W54_OK")
        if out_ply.exists():
            _v, _t, _i, out = audit_ply(out_ply)
            entry["output_audit"] = slim(out)
            cand = audits["candidate"]
            gates[f"{prefix}:header_bytes_preserved"] = out["header_sha256"] == cand["header_sha256"]
            gates[f"{prefix}:vertex_block_preserved"] = out["vertex_block_sha256"] == cand["vertex_block_sha256"]
            gates[f"{prefix}:file_size_preserved"] = out["size"] == cand["size"]
            gates[f"{prefix}:unoriented_multiset_preserved"] = out["unoriented_multiset"] == cand["unoriented_multiset"]
            gates[f"{prefix}:misoriented_zero"] = out["misoriented_edges"] == 0
            gates[f"{prefix}:misoriented_not_above_candidate"] = out["misoriented_edges"] <= cand["misoriented_edges"]
            gates[f"{prefix}:new_mis_vs_legacy_zero"] = len(out["misoriented_edge_set"] - audits["legacy"]["misoriented_edge_set"]) == 0
            gates[f"{prefix}:new_mis_vs_guarded_zero"] = len(out["misoriented_edge_set"] - audits["guarded"]["misoriented_edge_set"]) == 0
            entry["new_mis_vs_legacy"] = len(out["misoriented_edge_set"] - audits["legacy"]["misoriented_edge_set"])
            entry["new_mis_vs_guarded"] = len(out["misoriented_edge_set"] - audits["guarded"]["misoriented_edge_set"])
            gates[f"{prefix}:nonmanifold_zero"] = out["non_manifold_edges"] == 0
            gates[f"{prefix}:duplicates_zero"] = out["duplicate_triangles_extra"] == 0
            gates[f"{prefix}:repeated_zero"] = out["repeated_index_triangles"] == 0
            gates[f"{prefix}:degenerate_preserved"] = out["degenerate_zero_area_triangles"] == cand["degenerate_zero_area_triangles"]
            gates[f"{prefix}:boundary_set_preserved"] = out["boundary_edge_set"] == cand["boundary_edge_set"]
            gates[f"{prefix}:boundary_count_vs_legacy"] = out["boundary_edges"] == audits["legacy"]["boundary_edges"]
            gates[f"{prefix}:vertex_components_preserved"] = out["vertex_components"] == cand["vertex_components"]
            gates[f"{prefix}:edge_components_preserved"] = out["edge_components"] == cand["edge_components"]
            gates[f"{prefix}:pinches_preserved"] = out["pinched_vertices"] == cand["pinched_vertices"]
            gates[f"{prefix}:largest_vertex_faces_preserved"] = out["largest_vertex_faces"] == cand["largest_vertex_faces"]
            gates[f"{prefix}:largest_edge_faces_preserved"] = out["largest_edge_faces"] == cand["largest_edge_faces"]
            gates[f"{prefix}:vf_preserved"] = (out["vertices"] == cand["vertices"] and out["triangles"] == cand["triangles"])
        else:
            for gname in ["header_bytes_preserved", "vertex_block_preserved", "file_size_preserved",
                          "unoriented_multiset_preserved", "misoriented_zero",
                          "misoriented_not_above_candidate", "new_mis_vs_legacy_zero",
                          "new_mis_vs_guarded_zero", "nonmanifold_zero", "duplicates_zero",
                          "repeated_zero", "degenerate_preserved", "boundary_set_preserved",
                          "boundary_count_vs_legacy", "vertex_components_preserved",
                          "edge_components_preserved", "pinches_preserved",
                          "largest_vertex_faces_preserved", "largest_edge_faces_preserved",
                          "vf_preserved"]:
                gates[f"{prefix}:{gname}"] = False
        # Determinism rerun (separate artifact; first output is the gated one).
        rerun_ply = out_dir / f"{name}_candidate_fixed_rerun.ply"
        rc2, sec2, _t2 = run_timed([TOOL, W53_DIR / f"{name}_candidate.ply", rerun_ply,
                                    out_dir / f"{name}_candidate_fixed_rerun_report.json"],
                                   LOGS / f"w29_{name}_tool_rerun.txt")
        entry["rerun"] = {"rc": rc2, "wall_seconds": sec2,
                          "sha256": sha256_of(rerun_ply) if rerun_ply.exists() else None}
        gates[f"{prefix}:deterministic_rerun"] = bool(
            out_ply.exists() and rerun_ply.exists()
            and sha256_of(out_ply) == sha256_of(rerun_ply))
        check_extra_peak(report, audits["candidate"]["triangles"], gates, prefix)
        results[name] = entry
    return gates


def evaluate_fixtures(results):
    gates = {}
    rc, seconds, _text = run_timed([FIXGEN, FIXDIR], LOGS / "fixture_generator.txt")
    results["fixture_generator"] = {"rc": rc, "wall_seconds": seconds}
    gates["global:generator_rc_zero"] = (rc == 0)
    manifest = {}
    mpath = FIXDIR / "manifest.txt"
    if mpath.exists():
        for line in mpath.read_text().splitlines():
            parts = line.split()
            if len(parts) == 2:
                manifest[parts[0]] = parts[1]
    results["fixture_manifest"] = manifest
    gates["global:manifest_matches_frozen"] = (manifest == FIXTURE_EXPECTED)
    out_dir = RESULTS / "fixtures"
    for name, expected_code in FIXTURE_EXPECTED.items():
        prefix = f"fixture:{name}"
        entry = {"expected_code": expected_code}
        in_ply = FIXDIR / f"{name}.ply"
        entry["input_sha256"] = sha256_of(in_ply) if in_ply.exists() else None
        if not in_ply.exists():
            results[name] = entry
            continue
        _iv, _it, _ii, ina = audit_ply(in_ply)
        entry["input_audit"] = slim(ina)
        out_ply = out_dir / f"{name}_fixed.ply"
        report_path = out_dir / f"{name}_fixed_report.json"
        rc2, sec2, _tx = run_timed([TOOL, in_ply, out_ply, report_path], LOGS / f"fixture_{name}_tool.txt")
        report = json.loads(report_path.read_text()) if report_path.exists() else {}
        entry["tool"] = {"rc": rc2, "wall_seconds": sec2, "report": report,
                         "out_ply_sha256": sha256_of(out_ply) if out_ply.exists() else None}
        if expected_code == "W54_OK":
            gates[f"{prefix}:tool_exit_zero"] = (rc2 == 0 and report.get("code") == "W54_OK")
            if out_ply.exists():
                ov, otris, oinfo, outa = audit_ply(out_ply)
                entry["output_audit"] = slim(outa)
                gates[f"{prefix}:header_preserved"] = outa["header_sha256"] == ina["header_sha256"]
                gates[f"{prefix}:vertex_preserved"] = outa["vertex_block_sha256"] == ina["vertex_block_sha256"]
                gates[f"{prefix}:size_preserved"] = outa["size"] == ina["size"]
                gates[f"{prefix}:multiset_preserved"] = outa["unoriented_multiset"] == ina["unoriented_multiset"]
                gates[f"{prefix}:misoriented_zero"] = outa["misoriented_edges"] == 0
                gates[f"{prefix}:nonmanifold_zero"] = outa["non_manifold_edges"] == 0
                gates[f"{prefix}:duplicates_zero"] = outa["duplicate_triangles_extra"] == 0
                gates[f"{prefix}:repeated_zero"] = outa["repeated_index_triangles"] == 0
                gates[f"{prefix}:boundary_set_preserved"] = outa["boundary_edge_set"] == ina["boundary_edge_set"]
                gates[f"{prefix}:vertex_components_preserved"] = outa["vertex_components"] == ina["vertex_components"]
                gates[f"{prefix}:edge_components_preserved"] = outa["edge_components"] == ina["edge_components"]
                gates[f"{prefix}:pinches_preserved"] = outa["pinched_vertices"] == ina["pinched_vertices"]
                sign = w54_audit.analytic_sign_ok(name, ov, otris, oinfo)
                entry["analytic_sign"] = sign
                gates[f"{prefix}:analytic_sign_all_correct"] = bool(sign and sign["all_correct"])
            else:
                for gname in ["header_preserved", "vertex_preserved", "size_preserved", "multiset_preserved",
                              "misoriented_zero", "nonmanifold_zero", "duplicates_zero", "repeated_zero",
                              "boundary_set_preserved", "vertex_components_preserved",
                              "edge_components_preserved", "pinches_preserved", "analytic_sign_all_correct"]:
                    gates[f"{prefix}:{gname}"] = False
            rerun_ply = out_dir / f"{name}_fixed_rerun.ply"
            rc3, sec3, _ty = run_timed([TOOL, in_ply, rerun_ply, out_dir / f"{name}_fixed_rerun_report.json"],
                                       LOGS / f"fixture_{name}_tool_rerun.txt")
            entry["rerun"] = {"rc": rc3, "wall_seconds": sec3,
                              "sha256": sha256_of(rerun_ply) if rerun_ply.exists() else None}
            gates[f"{prefix}:deterministic_rerun"] = bool(
                out_ply.exists() and rerun_ply.exists() and sha256_of(out_ply) == sha256_of(rerun_ply))
            check_extra_peak(report, ina["triangles"], gates, prefix)
        else:
            gates[f"{prefix}:tool_exit_3"] = (rc2 == 3)
            gates[f"{prefix}:no_output_created"] = (not out_ply.exists())
            gates[f"{prefix}:report_code_expected"] = (report.get("code") == expected_code)
        results[name] = entry
    return gates


def main():
    results = {
        "tool_exe_sha256": sha256_of(TOOL) if TOOL.exists() else None,
        "fixture_gen_exe_sha256": sha256_of(FIXGEN) if FIXGEN.exists() else None,
        "frozen_input_hashes": FROZEN_HASHES,
    }
    gates = {}
    gates.update(evaluate_w29(results))
    gates.update(evaluate_fixtures(results))
    results["gates"] = gates
    results["gate_count"] = len(gates)
    results["gates_passed"] = sum(1 for v in gates.values() if v)
    results["all_gates_pass"] = all(gates.values())
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "w54_evaluation.json").write_text(json.dumps(results, indent=1))
    for key in sorted(gates):
        print(("PASS " if gates[key] else "FAIL ") + key)
    print(f"GATES {results['gates_passed']}/{results['gate_count']}")
    print("ALL_GATES_PASS" if results["all_gates_pass"] else "SOME_GATES_FAILED")
    return 0 if results["all_gates_pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
