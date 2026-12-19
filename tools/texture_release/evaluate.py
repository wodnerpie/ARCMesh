#!/usr/bin/env python3
"""Texture-release decisive evaluator (evaluation only).

Modes:
  freeze      Hash every input/tool/binary named below into
              <evidence>/freeze/preregistration.json.
  preflight   Re-verify the preregistration hashes. Zero launches.
  run         The single decisive measurement: verify hashes, launch the
              fixed probe on both retained PLYs, the W72 strict GLB parser
              and the Blender import check on both GLBs, count within-chart
              UV overlap pairs with an independent exact-rational oracle,
              assemble summary.json against the frozen gates in
              Docs/07_validation/texture-release/PLAN.md, and write LF
              SHA256SUMS over the results. Refuses if summary.json exists.
  verify      Re-verify preregistration hashes and SHA256SUMS (fresh
              process, after all other tools have exited).
  oracle-selftest  Exact-oracle checks on known areas + grid-vs-brute-force.

Exit code: 0 = measurement completed and every gate passed; 1 = gates
failed or a launch errored (summary.json and SHA256SUMS are still written
when the run launches at all).
"""

import argparse
import glob
import hashlib
import json
import os
import random
import subprocess
import sys
from fractions import Fraction

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FORMULA_UNDER_TEST = "texture-release-20261213"

PLY_PATHS = {
    "ordinary": "D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/ordinary/whole512_cand.ply",
    "thingap": "D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/thingap/whole512_cand.ply",
}
PLY_SHA256 = {
    "ordinary": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
    "thingap": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
}

PRIMARY_GATES = [
    "validateAtlas", "oracleOverlapPairsZero", "leakageZero",
    "coverageGlobal99", "perComponentUnpainted", "sharpness",
    "seamMean", "distortionMax", "validateGlb", "strictTopology",
    "windingAgreement", "blenderImport", "blenderNormalMismatch",
]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def find_blender(explicit=None):
    if explicit:
        return explicit
    candidates = sorted(
        glob.glob("C:/Program Files/Blender Foundation/*/blender.exe"))
    if not candidates:
        return None
    # Prefer the newest Blender 5.2 the prior waves used.
    for path in candidates:
        if "5.2" in path:
            return path
    return candidates[-1]


def freeze_file_list(evidence_root, probe_exe, native_test_exes, blender_exe):
    entries = []  # (label, absolute path)

    def add(label, path):
        entries.append((label, os.path.abspath(path)))

    add("plan", os.path.join(REPO, "Docs/07_validation/texture-release/PLAN.md"))
    add("probe_source", os.path.join(REPO, "tools/texture_release/texture_release_probe.cpp"))
    add("probe_cmake", os.path.join(REPO, "tools/texture_release/CMakeLists.txt"))
    add("evaluator", os.path.join(REPO, "tools/texture_release/evaluate.py"))
    add("main_cmake", os.path.join(REPO, "CMakeLists.txt"))
    for rel in sorted(glob.glob("src/geometry/*.cpp") + glob.glob("src/geometry/*.h") +
                      glob.glob("src/image/*.cpp") + glob.glob("src/image/*.h") +
                      ["src/app/surface_export.cpp", "src/app/surface_export.h"]):
        add("src:" + rel.replace(os.sep, "/"), os.path.join(REPO, rel))
    for rel in ["tests/geometry/atlas_tests.cpp", "tests/geometry/atlas_compact_tests.cpp",
                "tests/geometry/bake_tests.cpp", "tests/geometry/raster_tests.cpp",
                "tests/geometry/glb_tests.cpp", "tests/app/surface_export_tests.cpp"]:
        add("testsrc:" + rel, os.path.join(REPO, rel))
    for rel in sorted(glob.glob("tests/testkit/*.h")):
        add("testkit:" + rel.replace(os.sep, "/"), os.path.join(REPO, rel))
    add("w72_strict", os.path.join(REPO, "tools/w72_glb_strict.py"))
    add("w72_blender", os.path.join(REPO, "tools/w72_blender_check.py"))
    for name, path in PLY_PATHS.items():
        add("ply:" + name, path)
    add("probe_exe", probe_exe)
    for label, path in native_test_exes:
        add("testexe:" + label, path)
    add("blender_exe", blender_exe)
    return entries


def build_preregistration(evidence_root, probe_exe, test_exes, blender_exe):
    files = {}
    for label, path in freeze_file_list(evidence_root, probe_exe, test_exes, blender_exe):
        if not os.path.isfile(path):
            raise SystemExit(f"freeze: missing file for {label}: {path}")
        files[label] = {"path": path.replace(os.sep, "/"), "sha256": sha256_file(path),
                        "bytes": os.path.getsize(path)}
    prereg = {
        "workstream": FORMULA_UNDER_TEST,
        "plan": "Docs/07_validation/texture-release/PLAN.md",
        "files": files,
        "gates": {
            "leakageZero": "leakedTexels == 0",
            "coverageGlobal99": "coverageFractionOfTexelsInsideTriangles >= 0.99",
            "perComponentUnpainted": "every component with >=16 covered texels has unpainted <= 0.01",
            "sharpness": ">= 0.80",
            "seamMean": "<= 0.08",
            "distortionMax": "<= 0.25 (layout and metrics)",
            "windingAgreement": ">= 0.999",
            "blenderNormalMismatch": "== 0 faces",
        },
    }
    out_dir = os.path.join(evidence_root, "freeze")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "preregistration.json")
    with open(out_path, "w", newline="\n") as handle:
        json.dump(prereg, handle, indent=1, sort_keys=True)
        handle.write("\n")
    print(f"freeze: {len(files)} files -> {out_path}")
    print(f"freeze: preregistration sha256 {sha256_file(out_path)}")
    return out_path


def load_preregistration(evidence_root):
    path = os.path.join(evidence_root, "freeze", "preregistration.json")
    with open(path) as handle:
        return json.load(handle), path


def verify_preregistration(evidence_root):
    prereg, _ = load_preregistration(evidence_root)
    bad = []
    for label, entry in sorted(prereg["files"].items()):
        path = entry["path"]
        if not os.path.isfile(path):
            bad.append(f"{label}: missing {path}")
        elif sha256_file(path) != entry["sha256"]:
            bad.append(f"{label}: hash mismatch {path}")
    return bad


# --------------------------------------------------------------- overlap oracle

def _signed_area2(poly):
    total = Fraction(0)
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        total += x0 * y1 - x1 * y0
    return total


def _clip_half_plane(subject, a, b, sign):
    """Keep the part of subject on the inside of edge a->b (sign=+1 keeps
    cross(b-a, p-a) >= 0, sign=-1 keeps <= 0). Exact Fraction arithmetic."""
    if not subject:
        return subject

    def side(p):
        return sign * ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))

    def intersect(p, q):
        sp, sq = side(p), side(q)
        # p + t (q-p) with side == 0; sp and sq have opposite signs here.
        t = sp / (sp - sq)
        return (p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]))

    out = []
    prev = subject[-1]
    prev_side = side(prev)
    for cur in subject:
        cur_side = side(cur)
        if cur_side >= 0:
            if prev_side < 0:
                out.append(intersect(prev, cur))
            out.append(cur)
        elif prev_side >= 0:
            out.append(intersect(prev, cur))
        prev, prev_side = cur, cur_side
    return out


def intersection_area2(subject_tri, clip_tri):
    """Twice the exact area of intersection of two triangles (2D points as
    Fraction pairs). Zero-area triangles never intersect with positive area."""
    if _signed_area2([tuple(p) for p in subject_tri]) == 0 or \
            _signed_area2([tuple(p) for p in clip_tri]) == 0:
        return Fraction(0)
    sign = 1 if _signed_area2(list(clip_tri)) > 0 else -1
    poly = [tuple(p) for p in subject_tri]
    for i in range(3):
        poly = _clip_half_plane(poly, tuple(clip_tri[i]), tuple(clip_tri[(i + 1) % 3]), sign)
        if not poly:
            return Fraction(0)
    return abs(_signed_area2(poly))


def _to_int_points(tris):
    """Scale dyadic-rational texel coordinates to exact integers per chart."""
    denom = 1
    for tri in tris:
        for (x, y) in tri:
            denom = max(denom, x.denominator, y.denominator)
    if denom == 1:
        return [[(int(x), int(y)) for (x, y) in tri] for tri in tris], 1
    scaled = [[(int(x * denom), int(y * denom)) for (x, y) in tri] for tri in tris]
    return scaled, denom


def _cross2(a, b, p):
    return (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])


def _int_pair_overlaps(outer, inner):
    """Exact positive-area test for two integer-coordinate triangles.
    Returns True/False, or None when the pair needs rational clipping.
    Shared full edges (the mesh-adjacency case) settle by the side test;
    strict separating edges settle disjointness; everything else is
    confirmed by exact Fraction clipping in the caller."""
    common = [p for p in outer if p in inner]
    if len(common) >= 2:
        a, b = common[0], common[1]
        rest_a = [p for p in outer if p not in common]
        rest_b = [p for p in inner if p not in common]
        if rest_a and rest_b:
            ca = _cross2(a, b, rest_a[0])
            cb = _cross2(a, b, rest_b[0])
            if ca == 0 or cb == 0:
                return False  # one triangle is degenerate along the shared edge
            return (ca > 0) == (cb > 0)
    # Separating-edge test with orientation: the other triangle is disjoint
    # only when all its points lie strictly on the EXTERIOR side of one edge
    # line (opposite to the signed-area side). Points on the interior side
    # (e.g. a contained triangle) prove nothing.
    for tri, other in ((outer, inner), (inner, outer)):
        area = _cross2(tri[0], tri[1], tri[2])
        if area == 0:
            continue
        for i in range(3):
            a, b = tri[i], tri[(i + 1) % 3]
            signs = [_cross2(a, b, p) for p in other]
            if area > 0 and all(s < 0 for s in signs):
                return False
            if area < 0 and all(s > 0 for s in signs):
                return False
    return None


def count_overlap_pairs(layout_path):
    with open(layout_path) as handle:
        layout = json.load(handle)
    width, height = layout["width"], layout["height"]
    vertices = layout["vertices"]
    triangles = layout["triangles"]
    charts = layout["charts"]
    total_pairs = 0
    pairs_detail = []
    for chart_index, chart in enumerate(charts):
        slots = range(chart["firstTriangle"],
                      chart["firstTriangle"] + chart["triangleCount"])
        tris = []
        for slot in slots:
            tri = []
            for corner in triangles[slot]:
                uv = vertices[corner]
                tri.append((Fraction(uv[1]) * width, Fraction(uv[2]) * height))
            tris.append(tri)
        int_tris, denom = _to_int_points(tris)
        cell = 4 * denom  # 4 texels in scaled integer coordinates
        alive = []
        bboxes = []
        for local_index, tri in enumerate(int_tris):
            xs = [p[0] for p in tri]
            ys = [p[1] for p in tri]
            area2 = _cross2(tri[0], tri[1], tri[2])
            bboxes.append((min(xs), max(xs), min(ys), max(ys)))
            if area2 != 0:
                alive.append(local_index)
        # Grid candidate generation on integer bboxes: every 4-texel cell a
        # tri's bbox touches. Superset of positive-overlap pairs by the
        # bbox-intersection argument (verified against brute force in the
        # selftest at the same cell logic).
        cells = {}
        for local_index in alive:
            bx0, bx1, by0, by1 = bboxes[local_index]
            for cx in range(bx0 // cell, bx1 // cell + 1):
                for cy in range(by0 // cell, by1 // cell + 1):
                    cells.setdefault((cx, cy), []).append(local_index)
        candidates = set()
        for members in cells.values():
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, b = members[i], members[j]
                    candidates.add((a, b) if a < b else (b, a))
        frac_cache = {}

        def frac_tri(index):
            if index not in frac_cache:
                frac_cache[index] = [(Fraction(x), Fraction(y)) for (x, y) in int_tris[index]]
            return frac_cache[index]

        for a, b in sorted(candidates):
            ba, bb = bboxes[a], bboxes[b]
            if ba[1] <= bb[0] or bb[1] <= ba[0] or ba[3] <= bb[2] or bb[3] <= ba[2]:
                continue  # bboxes touch at most: intersection area is zero
            verdict = _int_pair_overlaps(int_tris[a], int_tris[b])
            if verdict is None:
                verdict = intersection_area2(frac_tri(a), frac_tri(b)) > 0
            if verdict:
                total_pairs += 1
                pairs_detail.append({
                    "chart": chart_index,
                    "slotA": chart["firstTriangle"] + a,
                    "slotB": chart["firstTriangle"] + b,
                })
    return {"pairs": total_pairs, "detail": pairs_detail[:50],
            "detailTruncated": len(pairs_detail) > 50}


def oracle_selftest():
    F = Fraction
    def tri(*pts):
        return [(F(x), F(y)) for x, y in pts]
    cases = [
        ("identical", tri((0, 0), (16, 0), (0, 16)), tri((0, 0), (16, 0), (0, 16)), F(256)),
        ("nested", tri((0, 0), (32, 0), (0, 32)), tri((4, 4), (8, 4), (4, 8)), F(16)),
        ("shared edge", tri((0, 0), (16, 0), (0, 16)), tri((16, 0), (16, 16), (0, 16)), F(0)),
        ("vertex touch", tri((0, 0), (8, 0), (0, 8)), tri((8, 0), (16, 0), (8, 8)), F(0)),
        ("subtexel nested", tri((0, 0), (64, 0), (0, 64)),
         [(F(20), F(20)), (F(41, 2), F(20)), (F(20), F(41, 2))], F(1, 4)),
        ("vertex-on-edge (W104 case)",
         tri((8, 8), (40, 8), (8, 40)), tri((16, 16), (64, 0), (0, 64)), F(512)),
    ]
    failures = []
    for name, t1, t2, expected in cases:
        got = intersection_area2(t1, t2)
        if got != expected:
            failures.append(f"{name}: area2 {got} != expected {expected}")
        got_rev = intersection_area2(t2, t1)
        if got_rev != expected:
            failures.append(f"{name} (reversed): area2 {got_rev} != expected {expected}")
        int_pair, _denom = _to_int_points([t1, t2])
        verdict = _int_pair_overlaps(int_pair[0], int_pair[1])
        if verdict is not None and verdict != bool(expected > 0):
            failures.append(f"{name}: integer shortcut verdict {verdict} "
                            f"contradicts exact area2 {expected}")
    # Grid candidate generation must be a superset of brute force on random sets.
    rng = random.Random(20261213)
    for trial in range(30):
        tris = []
        for _ in range(40):
            pts = [(F(rng.randrange(0, 128)), F(rng.randrange(0, 128))) for _ in range(3)]
            if _signed_area2(pts) < 0:
                pts[1], pts[2] = pts[2], pts[1]
            tris.append(pts)
        brute = set()
        for i in range(len(tris)):
            for j in range(i + 1, len(tris)):
                if intersection_area2(tris[i], tris[j]) > 0:
                    brute.add((i, j))
        cell = 16
        cells = {}
        for idx, t in enumerate(tris):
            xs = [p[0] for p in t]; ys = [p[1] for p in t]
            if _signed_area2(t) == 0:
                continue
            for cx in range(int(min(xs) // cell), int(max(xs) // cell) + 1):
                for cy in range(int(min(ys) // cell), int(max(ys) // cell) + 1):
                    cells.setdefault((cx, cy), []).append(idx)
        cand = set()
        for members in cells.values():
            for i in range(len(members)):
                for j in range(i + 1, len(members)):
                    a, b = members[i], members[j]
                    cand.add((a, b) if a < b else (b, a))
        if not brute.issubset(cand):
            failures.append(f"random trial {trial}: grid misses {sorted(brute - cand)}")
        int_tris, _denom = _to_int_points(tris)
        for i in range(len(tris)):
            for j in range(i + 1, len(tris)):
                verdict = _int_pair_overlaps(int_tris[i], int_tris[j])
                if verdict is not None and verdict != ((i, j) in brute):
                    failures.append(f"random trial {trial} pair ({i},{j}): integer "
                                    f"shortcut verdict {verdict} contradicts exact clip")
    if failures:
        print("SELFTEST FAIL")
        for failure in failures:
            print("  " + failure)
        return 1
    print(f"oracle-selftest PASS ({len(cases)} analytic cases x2 ways, 30 random grid-vs-brute trials)")
    return 0


# ------------------------------------------------------------------- run mode

def run_launch(argv, log_path, env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    with open(log_path, "w", newline="\n") as log:
        proc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT,
                              env=env, cwd=REPO)
    return proc.returncode


def gates_for(run, strict, blender, oracle):
    metrics = run["metrics"]
    glb = run["glb"]
    failing_components = [c for c in run["components"]
                          if c["eligible"] and c["unpaintedFraction"] > 0.01]
    gates = {
        "validateAtlas": bool(run["validatePass"]),
        "oracleOverlapPairsZero": oracle["pairs"] == 0,
        "leakageZero": metrics["leakedTexels"] == 0,
        "coverageGlobal99": metrics["coverageFractionOfTexelsInsideTriangles"] >= 0.99,
        "perComponentUnpainted": len(failing_components) == 0,
        "sharpness": metrics["sharpnessRatio"] >= 0.80,
        "seamMean": metrics["seamErrorMean"] <= 0.08,
        "distortionMax": run["layoutMaxDistortion"] <= 0.25 and metrics["chartDistortionMax"] <= 0.25,
        "validateGlb": bool(glb.get("validateOk")),
        "strictTopology": bool(strict.get("passed")) if strict else False,
        "windingAgreement": bool(strict) and strict.get("winding_agreement", 0.0) >= 0.999,
        "blenderImport": bool(blender and blender.get("passed")
                              and blender.get("vertices") == glb.get("vertices")
                              and blender.get("triangles") == glb.get("triangles")
                              and blender.get("uv_out_of_range") == 0),
        "blenderNormalMismatch": bool(blender) and blender.get("normal_mismatch_faces") == 0,
    }
    return gates, failing_components


def run_decisive(evidence_root, probe_exe, blender_exe):
    results_dir = os.path.join(evidence_root, "results")
    summary_path = os.path.join(results_dir, "summary.json")
    if os.path.isfile(summary_path):
        print(f"run: refusing to relaunch, {summary_path} already exists")
        return 1
    bad = verify_preregistration(evidence_root)
    if bad:
        print("run: preregistration verification FAILED, zero launches:")
        for line in bad:
            print("  " + line)
        return 1
    print("run: preregistration verified, launching decisive measurement")
    os.makedirs(results_dir, exist_ok=True)
    launch_errors = []

    blender_config = os.path.join(results_dir, "_blender_config")
    blender_tmp = os.path.join(results_dir, "_blender_tmp")
    os.makedirs(blender_config, exist_ok=True)
    os.makedirs(blender_tmp, exist_ok=True)

    per_mesh = {}
    for name, ply_path in PLY_PATHS.items():
        out_dir = os.path.join(results_dir, name)
        os.makedirs(out_dir, exist_ok=True)
        glb_path = os.path.join(out_dir, f"{name}.glb")
        rc = run_launch([probe_exe, "run", ply_path, out_dir, glb_path],
                        os.path.join(out_dir, "probe.log"))
        if rc != 0:
            launch_errors.append(f"probe:{name} rc={rc}")
        strict = None
        strict_path = os.path.join(out_dir, "strict.json")
        rc = run_launch([sys.executable, os.path.join(REPO, "tools/w72_glb_strict.py"),
                         "--glb", glb_path, "--ply", ply_path, "--json", strict_path],
                        os.path.join(out_dir, "strict.log"))
        if os.path.isfile(strict_path):
            with open(strict_path) as handle:
                strict = json.load(handle)
        else:
            launch_errors.append(f"strict:{name} no json rc={rc}")
        blender = None
        blender_path = os.path.join(out_dir, "blender.json")
        rc = run_launch([blender_exe, "--background", "--factory-startup",
                         "--python", os.path.join(REPO, "tools/w72_blender_check.py"),
                         "--", "--glb", glb_path, "--json", blender_path],
                        os.path.join(out_dir, "blender.log"),
                        env_extra={"BLENDER_USER_CONFIG": blender_config,
                                   "TEMP": blender_tmp, "TMP": blender_tmp})
        if os.path.isfile(blender_path):
            with open(blender_path) as handle:
                blender = json.load(handle)
        else:
            launch_errors.append(f"blender:{name} no json rc={rc}")
        run_path = os.path.join(out_dir, "run.json")
        if not os.path.isfile(run_path):
            launch_errors.append(f"probe:{name} no run.json")
            per_mesh[name] = {"launchError": True}
            continue
        with open(run_path) as handle:
            run = json.load(handle)
        oracle = count_overlap_pairs(os.path.join(out_dir, "layout.json"))
        gates, failing = gates_for(run, strict, blender, oracle)
        per_mesh[name] = {
            "gates": gates,
            "gatePassCount": sum(1 for v in gates.values() if v),
            "gateCount": len(gates),
            "failingComponents": failing,
            "oracle": oracle,
            "strictPassed": strict.get("passed") if strict else None,
            "windingAgreement": strict.get("winding_agreement") if strict else None,
            "blenderNormalMismatchFaces": blender.get("normal_mismatch_faces") if blender else None,
            "run": run,
        }
        print(f"run:{name} gates {per_mesh[name]['gatePassCount']}/{len(gates)}")

    complete_gates = all(
        entry.get("gates") and all(entry["gates"].values())
        for entry in per_mesh.values())
    summary = {
        "workstream": FORMULA_UNDER_TEST,
        "launchErrors": launch_errors,
        "allGatesPass": bool(complete_gates and not launch_errors),
        "perMesh": per_mesh,
    }
    with open(summary_path, "w", newline="\n") as handle:
        json.dump(summary, handle, indent=1, sort_keys=True)
        handle.write("\n")

    sums_path = os.path.join(results_dir, "SHA256SUMS")
    members = []
    for root, _dirs, files in os.walk(results_dir):
        for filename in sorted(files):
            full = os.path.join(root, filename)
            rel = os.path.relpath(full, results_dir).replace(os.sep, "/")
            if rel.startswith("_blender"):
                continue
            members.append(rel)
    members.sort()
    with open(sums_path, "w", newline="\n") as handle:
        for rel in members:
            handle.write(f"{sha256_file(os.path.join(results_dir, rel))}  {rel}\n")
    print(f"run: summary -> {summary_path}")
    print(f"run: SHA256SUMS {len(members)} entries -> {sums_path}")
    return 0 if summary["allGatesPass"] else 1


def verify_only(evidence_root):
    bad = verify_preregistration(evidence_root)
    results_dir = os.path.join(evidence_root, "results")
    sums_path = os.path.join(results_dir, "SHA256SUMS")
    if not os.path.isfile(sums_path):
        bad.append("results/SHA256SUMS missing")
    else:
        with open(sums_path, "rb") as handle:
            raw = handle.read()
        if b"\r" in raw:
            bad.append("results/SHA256SUMS contains CR bytes")
        for line in raw.decode().splitlines():
            if not line.strip():
                continue
            digest, rel = line.split("  ", 1)
            path = os.path.join(results_dir, rel)
            if not os.path.isfile(path) or sha256_file(path) != digest:
                bad.append(f"SHA256SUMS mismatch: {rel}")
    if bad:
        print("verify: FAIL")
        for line in bad:
            print("  " + line)
        return 1
    print("verify: PASS (preregistration + SHA256SUMS)")
    return 0


def default_test_exes():
    base = os.path.join(REPO, "build/windows-relwithdebinfo")
    names = ["atlas", "atlas_compact", "bake", "raster", "glb", "surface_export"]
    return [(name, os.path.join(base, f"arcmesh_{name}_tests.exe")) for name in names]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=["freeze", "preflight", "run", "verify", "oracle-selftest"])
    parser.add_argument("--evidence-root", default="D:/ARCMesh/texture-release-20261213")
    parser.add_argument("--probe", default="D:/ARCMesh/texture-release-20261213/build/Release/texture_release_probe.exe")
    parser.add_argument("--blender", default=None)
    parser.add_argument("--test-exe-dir", default=None,
                        help="directory holding arcmesh_<name>_tests.exe (default repo build tree)")
    args = parser.parse_args()

    if args.mode == "oracle-selftest":
        return oracle_selftest()

    blender_exe = find_blender(args.blender)
    if args.mode == "freeze":
        if blender_exe is None:
            raise SystemExit("freeze: no blender.exe found")
        # Honour the allowlist hashes before freezing anything.
        for name, expected in PLY_SHA256.items():
            got = sha256_file(PLY_PATHS[name])
            if got != expected:
                raise SystemExit(f"freeze: PLY {name} hash {got} != frozen {expected}")
        if args.test_exe_dir:
            test_exes = [(label, os.path.join(args.test_exe_dir, os.path.basename(p)))
                         for label, p in default_test_exes()]
        else:
            test_exes = default_test_exes()
        build_preregistration(args.evidence_root, args.probe, test_exes, blender_exe)
        return 0
    if args.mode == "preflight":
        bad = verify_preregistration(args.evidence_root)
        if bad:
            print("preflight: FAIL")
            for line in bad:
                print("  " + line)
            return 1
        prereg, _ = load_preregistration(args.evidence_root)
        print(f"preflight: PASS ({len(prereg['files'])} files verified, zero launches)")
        return 0
    if args.mode == "verify":
        return verify_only(args.evidence_root)
    # run
    if blender_exe is None:
        print("run: no blender.exe found, zero launches")
        return 1
    return run_decisive(args.evidence_root, args.probe, blender_exe)


if __name__ == "__main__":
    sys.exit(main())
