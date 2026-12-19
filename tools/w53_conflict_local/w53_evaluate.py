#!/usr/bin/env python3
"""W53 prospective evaluation runner (frozen before the single prospective run).

Runs, exactly once after the freeze:
  * W29 part: probe legacy/guarded/candidate on the two allowlisted retained
    synthetic-positive fields (ordinary-ring24, thin-gap-small-part-32),
    byte-parity of legacy vs the stored W29 mesh, determinism rerun, and
    independent Python audits (w53_audit) of every PLY.
  * Prospective part: the frozen w53_prospective generator (fresh analytic
    fields p1-p6 plus a sphere scaling series), independent audits of its
    legacy/guarded/candidate PLYs, and the frozen gates below.
Writes results/w53_evaluation.json. Exit 0 iff every gate passes, else 3.
`--selftest-dev` exercises only the audit/compare code on pre-freeze dev PLYs
(dev_* files) and never runs the prospective generator or the W29 fields.
"""
import hashlib, json, re, subprocess, sys, time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "build"
PROBE = BUILD / "w53_native_probe.exe"
PROSPECTIVE = BUILD / "w53_prospective.exe"
RESULTS = ROOT / "results"
LOGS = ROOT / "logs"
sys.path.insert(0, str(ROOT / "probe"))
import w53_audit  # noqa: E402

W29_DIR = Path(r"D:\ARCMesh\W29-topology-admission-20261211\runs")
ALLOWLIST = {
    "ordinary": {
        "field": W29_DIR / "eval-ordinary-ring24/native/dense/field.tsdf",
        "stored_mesh": W29_DIR / "eval-ordinary-ring24/native/dense/mesh.ply",
        "field_sha256": "4f6cbe32fe1b47648ab27f1e22213fecc67a2b20b0588da65a4debafa2004c9b",
        "mesh_sha256": "de942eea46ff42755e74e0f05484e5ee664af6cf1a87b6030e4821edf742e0ef",
        "voxel_size": 0.022593463968229411,
    },
    "thin_gap": {
        "field": W29_DIR / "eval-thin-gap-small-part-32/native/dense/field.tsdf",
        "stored_mesh": W29_DIR / "eval-thin-gap-small-part-32/native/dense/mesh.ply",
        "field_sha256": "6bf73603e96559fa4d254b22dec41116b402113c8c43e23ef3445dafa78f24cc",
        "mesh_sha256": "2bef736d45d44dc24a8e66cb9ae76ae9c17e539d525c2410818a4414244b55dc",
        "voxel_size": 0.0092179060602920592,
    },
}
EXPECTED_PROSPECTIVE_FIELDS = [
    "p1_sphere_coarse", "p2_torus", "p3_box", "p4_two_spheres",
    "p5_ellipsoid", "p6_adjacent_infeasible_xform",
]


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


def parse_kv(text):
    out = {}
    for key, value in re.findall(r"([A-Za-z][A-Za-z0-9]*)=([^\s]+)", text):
        out[key] = value
    return out


def mis_set(tris):
    inc = defaultdict(list)
    for t in tris:
        for k in range(3):
            x, y = t[k], t[(k + 1) % 3]
            inc[(min(x, y), max(x, y))].append(x < y)
    return {e for e, l in inc.items() if len(l) == 2 and l[0] == l[1]}


def incident_edges(tri_set):
    edges = set()
    for t in tri_set:
        for k in range(3):
            a, b = t[k], t[(k + 1) % 3]
            edges.add((min(a, b), max(a, b)))
    return edges


def compare_meshes(leg_tris, grd_tris, can_tris):
    mis_l, mis_g, mis_c = mis_set(leg_tris), mis_set(grd_tris), mis_set(can_tris)
    set_l = {tuple(sorted(t)) for t in leg_tris}
    set_g = {tuple(sorted(t)) for t in grd_tris}
    set_c = {tuple(sorted(t)) for t in can_tris}
    added = set_c - set_g
    removed = set_g - set_c
    inc_added = incident_edges(added)
    inc_removed = incident_edges(removed)
    return {
        "mis_legacy": len(mis_l),
        "mis_guarded": len(mis_g),
        "mis_candidate": len(mis_c),
        "changed_tris_vs_guarded": len(added),
        "removed_tris_vs_guarded": len(removed),
        "changed_tris_vs_legacy": len(set_c - set_l),
        "local_mis_candidate_incident_added": len(mis_c & inc_added),
        "local_mis_guarded_incident_removed": len(mis_g & inc_removed),
        "local_mis_legacy_incident_removed": len(mis_l & inc_removed),
        "new_mis_edges_vs_legacy": len(mis_c - mis_l),
        "new_mis_edges_vs_guarded": len(mis_c - mis_g),
        "new_mis_incident_added_vs_legacy": len((mis_c - mis_l) & inc_added),
        "new_mis_incident_added_vs_guarded": len((mis_c - mis_g) & inc_added),
    }


def audit_ply(path):
    verts, tris, _props = w53_audit.read_ply(str(path))
    return w53_audit.audit(verts, tris), tris


def slim(audit):
    keys = [
        "vertices", "triangles", "edges", "boundary_edges", "non_manifold_edges",
        "misoriented_edges", "repeated_index_triangles", "degenerate_zero_area_triangles",
        "duplicate_triangles_extra", "vertex_components", "largest_vertex_faces",
        "largest_vertex_face_fraction", "edge_components", "largest_edge_faces",
        "largest_edge_face_fraction", "pinched_vertices_vertex_vs_edge",
        "incidence_histogram", "euler_characteristic", "signed_volume", "total_area",
    ]
    return {k: audit.get(k) for k in keys}


def field_gates(prefix, leg, can, cmp_result):
    gates = {}
    def add(name, ok):
        gates[f"{prefix}:{name}"] = bool(ok)
    add("nonmanifold_zero", can["non_manifold_edges"] == 0)
    add("duplicate_zero", can["duplicate_triangles_extra"] == 0)
    add("repeated_zero", can["repeated_index_triangles"] == 0)
    add("degenerate_not_new", can["degenerate_zero_area_triangles"] <= leg["degenerate_zero_area_triangles"])
    add("boundary_preserved", can["boundary_edges"] == leg["boundary_edges"])
    add("misoriented_not_above_legacy", can["misoriented_edges"] <= leg["misoriented_edges"])
    add("vertex_components_preserved", can["vertex_components"] == leg["vertex_components"])
    add("edge_components_preserved", can["edge_components"] == leg["edge_components"])
    add("pinches_preserved", can["pinched_vertices_vertex_vs_edge"] == leg["pinched_vertices_vertex_vs_edge"])
    add("largest_vertex_faces_preserved", can["largest_vertex_faces"] == leg["largest_vertex_faces"])
    add("largest_edge_faces_preserved", can["largest_edge_faces"] == leg["largest_edge_faces"])
    add("local_misoriented_not_above_guarded",
        cmp_result["local_mis_candidate_incident_added"] <= cmp_result["local_mis_guarded_incident_removed"])
    add("vertex_set_preserved", can["vertices"] == leg["vertices"] and can["triangles"] == leg["triangles"])
    return gates


def evaluate_w29(results):
    gates = {}
    out_dir = RESULTS / "prospective_w29"
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, spec in ALLOWLIST.items():
        entry = {}
        field_hash = sha256_of(spec["field"])
        mesh_hash = sha256_of(spec["stored_mesh"])
        entry["input_field_sha256"] = field_hash
        entry["input_stored_mesh_sha256"] = mesh_hash
        gates[f"w29:{name}:input_hashes_match_allowlist"] = (
            field_hash == spec["field_sha256"] and mesh_hash == spec["mesh_sha256"])
        arms = {}
        audits = {}
        tris_by_arm = {}
        for arm in ("legacy", "guarded", "candidate"):
            ply = out_dir / f"{name}_{arm}.ply"
            rc, seconds, text = run_timed(
                [PROBE, spec["field"], arm, 1.1, ply], LOGS / f"prospective_w29_{name}_{arm}.txt")
            audit, tris = audit_ply(ply)
            tris_by_arm[arm] = tris
            audits[arm] = slim(audit)
            arms[arm] = {
                "rc": rc, "wall_seconds": seconds, "ply_sha256": sha256_of(ply),
                "probe_stats": {k: parse_kv(text).get(k) for k in (
                    "nonmanifold", "misoriented", "boundary", "sharedFaceFallbacks",
                    "diagonalInfeasibleLoops", "degenerateTriangles", "conflictLoops",
                    "conflictResolvedLoops", "conflictClusters", "conflictMaxClusterLoops",
                    "conflictSharedFaceDiagonals", "conflictWindingLoops",
                    "conflictChangedLoops", "conflictChangedTriangles",
                    "conflictSearchNodes", "extractSeconds", "peakWorkingSetBytes")},
                "audit": audits[arm],
            }
        cmp_result = compare_meshes(tris_by_arm["legacy"], tris_by_arm["guarded"], tris_by_arm["candidate"])
        entry["arms"] = arms
        entry["compare"] = cmp_result
        # Determinism rerun (candidate, same field).
        ply2 = out_dir / f"{name}_candidate_rerun.ply"
        rc2, sec2, _text2 = run_timed(
            [PROBE, spec["field"], "candidate", 1.1, ply2], LOGS / f"prospective_w29_{name}_candidate_rerun.txt")
        entry["candidate_rerun"] = {"rc": rc2, "wall_seconds": sec2, "ply_sha256": sha256_of(ply2)}
        gates[f"w29:{name}:legacy_byte_parity_stored"] = arms["legacy"]["ply_sha256"] == spec["mesh_sha256"]
        gates[f"w29:{name}:candidate_deterministic"] = (
            entry["candidate_rerun"]["ply_sha256"] == arms["candidate"]["ply_sha256"])
        stats = arms["candidate"]["probe_stats"]
        gates[f"w29:{name}:no_fan_fallback"] = stats.get("sharedFaceFallbacks") == "0"
        gates[f"w29:{name}:conflict_all_resolved"] = (
            stats.get("conflictLoops") == stats.get("conflictResolvedLoops")
            and stats.get("degenerateTriangles") == "0")
        gates[f"w29:{name}:changed_tris_stats_match_ply"] = (
            int(stats.get("conflictChangedTriangles", "-1")) == cmp_result["changed_tris_vs_guarded"])
        gates.update(field_gates(f"w29:{name}", audits["legacy"], audits["candidate"], cmp_result))
        results[name] = entry
    return gates


def evaluate_prospective(results):
    gates = {}
    out_dir = RESULTS / "prospective"
    out_dir.mkdir(parents=True, exist_ok=True)
    rc, seconds, text = run_timed(
        [PROSPECTIVE, out_dir], LOGS / "prospective_generator.txt")
    results["prospective_rc"] = rc
    results["prospective_wall_seconds"] = seconds
    gates["prospective:generator_rc_zero"] = rc == 0 and "PROSPECTIVE DONE" in text
    summaries = {}
    scaling = []
    for line in text.splitlines():
        if line.startswith("SUMMARY "):
            kv = parse_kv(line)
            summaries[kv["field"]] = kv
        elif line.startswith("SCALING "):
            scaling.append(parse_kv(line))
    results["scaling"] = scaling
    gates["prospective:scaling_all_candidate_nonmanifold_zero"] = all(
        s.get("candidateNonman") == "0" for s in scaling) and len(scaling) == 4
    for name in EXPECTED_PROSPECTIVE_FIELDS:
        entry = {"summary": summaries.get(name)}
        gates[f"prospective:{name}:summary_present"] = name in summaries
        if name not in summaries:
            results[name] = entry
            continue
        audits = {}
        tris_by_arm = {}
        for arm in ("legacy", "guarded", "candidate"):
            audit, tris = audit_ply(out_dir / f"{name}_{arm}.ply")
            tris_by_arm[arm] = tris
            audits[arm] = slim(audit)
        cmp_result = compare_meshes(tris_by_arm["legacy"], tris_by_arm["guarded"], tris_by_arm["candidate"])
        entry["audits"] = audits
        entry["compare"] = cmp_result
        gates.update(field_gates(f"prospective:{name}", audits["legacy"], audits["candidate"], cmp_result))
        summary = summaries[name]
        gates[f"prospective:{name}:deterministic"] = summary.get("deterministic") == "1"
        gates[f"prospective:{name}:no_fan_fallback"] = summary.get("fallbacksCand") == "0"
        gates[f"prospective:{name}:conflict_all_resolved"] = (
            summary.get("conflictLoops") == summary.get("conflictResolved"))
        gates[f"prospective:{name}:changed_tris_stats_match_ply"] = (
            summary.get("changedTrisStats") == summary.get("changedTrisPlyVsGuarded"))
        results[name] = entry
    return gates


def selftest_dev():
    out = {}
    for name, stem in (("ordinary", "dev_ordinary"), ("thin_gap", "dev_thin")):
        audits = {}
        tris_by_arm = {}
        for arm in ("legacy", "guarded", "candidate"):
            audit, tris = audit_ply(RESULTS / f"{stem}_{arm}.ply")
            tris_by_arm[arm] = tris
            audits[arm] = slim(audit)
        out[name] = {
            "audits": audits,
            "compare": compare_meshes(tris_by_arm["legacy"], tris_by_arm["guarded"], tris_by_arm["candidate"]),
        }
    print(json.dumps(out, indent=1))
    return 0


def main():
    if "--selftest-dev" in sys.argv:
        return selftest_dev()
    results = {"allowlist": {k: {"field": str(v["field"]), "stored_mesh": str(v["stored_mesh"])}
                             for k, v in ALLOWLIST.items()}}
    gates = {}
    gates.update(evaluate_w29(results))
    gates.update(evaluate_prospective(results))
    results["gates"] = gates
    results["all_gates_pass"] = all(gates.values())
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / "w53_evaluation.json").write_text(json.dumps(results, indent=1))
    for key in sorted(gates):
        print(("PASS " if gates[key] else "FAIL ") + key)
    print("ALL_GATES_PASS" if results["all_gates_pass"] else "SOME_GATES_FAILED")
    return 0 if results["all_gates_pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
