#!/usr/bin/env python3
"""Atlas-perf-scale decisive evaluator (evaluation only).

Modes:
  freeze      Hash every input/tool/binary named below (including the
              frozen dev-baseline summary) into
              <evidence>/freeze/preregistration.json.
  preflight   Re-verify the preregistration hashes. Zero launches.
  dev-summary Assemble dev-baseline/summary.json from the retained dev
              runs (baseline probe, pre-change production).
  run         The decisive measurement: verify hashes, launch the fixed
              candidate probe over the frozen matrix (retained full
              pipeline x2 with oracle/strict/Blender, synthetic atlas-only
              scaling, synthetic full pipeline), assemble summary.json
              against the frozen gates, write LF SHA256SUMS. Per-case
              timeout 900 s recorded as a result. Resume after an
              interrupted invocation completes only unrecorded cases
              (see PLAN amendments); a completed summary refuses relaunch.
  verify      Re-verify preregistration hashes and SHA256SUMS (fresh
              process, after all other tools have exited).
  oracle-selftest  Exact-oracle checks (verbatim logic from
              tools/texture_release/evaluate.py).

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
FORMULA_UNDER_TEST = "atlas-perf-scale-20261213"
CASE_TIMEOUT_S = 900

PLY_PATHS = {
    "ordinary": "D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/ordinary/whole512_cand.ply",
    "thingap": "D:/ARCMesh/W66-diag-20261212/dev-eval1/results/arms/thingap/whole512_cand.ply",
}
PLY_SHA256 = {
    "ordinary": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef705aa4b1d487cc2e22d",
    "thingap": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
}
# Blender importer weld deltas published by texture-release RESULT.md on
# byte-identical GLBs (ordinary 19,301->19,298 V; thin-gap 108,468->108,459 V).
EXPECTED_WELDS = {"ordinary": 3, "thingap": 9}
SYNTH_KINDS = ["grid", "torus", "crumple", "fragments", "helicoid"]
SYNTH_SIZES = [50000, 200000, 800000]
FULL_SYNTH = [("torus", 200000), ("torus", 800000), ("crumple", 200000), ("crumple", 800000)]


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
    for path in candidates:
        if "5.2" in path:
            return path
    return candidates[-1]


def freeze_file_list(evidence_root, candidate_exe, baseline_exe, native_test_exes, blender_exe):
    entries = []

    def add(label, path):
        entries.append((label, os.path.abspath(path)))

    add("plan", os.path.join(REPO, "Docs/07_validation/atlas-perf-scale/PLAN.md"))
    add("probe_source", os.path.join(REPO, "tools/atlas_perf_scale/atlas_perf_probe.cpp"))
    add("probe_cmake", os.path.join(REPO, "tools/atlas_perf_scale/CMakeLists.txt"))
    add("evaluator", os.path.join(REPO, "tools/atlas_perf_scale/evaluate.py"))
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
    add("candidate_probe_exe", candidate_exe)
    add("baseline_probe_exe", baseline_exe)
    for label, path in native_test_exes:
        add("testexe:" + label, path)
    add("dev_baseline_summary", os.path.join(evidence_root, "dev-baseline", "summary.json"))
    add("blender_exe", blender_exe)
    return entries


def build_preregistration(evidence_root, candidate_exe, baseline_exe, test_exes, blender_exe):
    files = {}
    for label, path in freeze_file_list(evidence_root, candidate_exe, baseline_exe, test_exes, blender_exe):
        if not os.path.isfile(path):
            raise SystemExit(f"freeze: missing file for {label}: {path}")
        files[label] = {"path": path.replace(os.sep, "/"), "sha256": sha256_file(path),
                        "bytes": os.path.getsize(path)}
    prereg = {
        "workstream": FORMULA_UNDER_TEST,
        "plan": "Docs/07_validation/atlas-perf-scale/PLAN.md",
        "files": files,
        "gates": {
            "validateAtlas": "pass",
            "oracleOverlapPairsZero": "oracle pairs == 0",
            "leakageZero": "leakedTexels == 0",
            "coverageGlobal99": "coverageFractionOfTexelsInsideTriangles >= 0.99",
            "sharpness": ">= 0.80",
            "seamMean": "<= 0.08",
            "distortionMax": "<= 0.25 (layout)",
            "validateGlb": "ok, no errors",
            "strictTopology": "passed; winding >= 0.999",
            "blenderImport": "passed; triangles == GLB; UV out == 0; normal mismatch == 0; welds <= texture-release (3/9)",
            "identityRetained": "layoutHash and GLB SHA-256 equal dev-baseline on both retained meshes",
            "perfAtlasRetained": "candidate atlasBuildMs <= 0.5 x dev-baseline on each retained mesh",
            "perfPipelineRetained": "candidate atlas+bake+evaluate+export < dev-baseline on each retained mesh",
            "perfSynth": "candidate completes every synthetic case within 900 s; buildMs <= baseline where baseline completed; peak RSS <= baseline + 10% at matched sizes",
            "nativeSuites": "atlas, atlas_compact, bake, raster, glb, surface_export green (frozen exes, dev logs)",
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


# --------------------------------------------------------------- dev summary

def build_dev_summary(evidence_root):
    """Assemble the frozen comparator from retained dev-baseline runs."""
    base = os.path.join(evidence_root, "dev-baseline")
    summary = {"workstream": FORMULA_UNDER_TEST, "retained": {}, "synthAtlas": {}}
    published_glb_bytes = {"ordinary": 1519608, "thingap": 6082692}
    for name in ("ordinary", "thingap"):
        run_path = os.path.join(base, "full", name, "run.json")
        glb_path = os.path.join(base, "full", name, f"{name}.glb")
        if not os.path.isfile(run_path):
            summary["retained"][name] = {"status": "missing-dev-run"}
            continue
        with open(run_path) as handle:
            run = json.load(handle)
        summary["retained"][name] = {
            "status": "ok",
            "atlasBuildMs": run["atlasBuildMs"],
            "pipelineMs": run["atlasBuildMs"] + run["bakeMs"] + run["evaluateMs"] + run["exportMs"],
            "layoutHash": run["layoutHash"],
            "geomHash": run["geomHash"],
            "glbSha256": sha256_file(glb_path) if os.path.isfile(glb_path) else None,
            "glbBytes": run["glb"]["bytes"] if run.get("glb") else None,
            "glbBytesMatchTextureRelease": bool(run.get("glb")) and run["glb"]["bytes"] == published_glb_bytes[name],
            "expectedBlenderWelds": EXPECTED_WELDS[name],
            "peakRssMb": run["peakRssMb"],
            "charting": run["charting"],
        }
    scaling_dir = os.path.join(base, "scaling")
    for kind in SYNTH_KINDS:
        for target in SYNTH_SIZES:
            label = f"{kind}-{target}"
            path = os.path.join(scaling_dir, f"{label}.json")
            if not os.path.isfile(path):
                summary["synthAtlas"][label] = {"status": "not-run-dev"}
                continue
            with open(path) as handle:
                d = json.load(handle)
            summary["synthAtlas"][label] = {
                "status": "ok",
                "triangles": d["meshTriangles"],
                "atlasBuildMs": d["atlasBuildMs"],
                "validateMs": d["validateMs"],
                "validatePass": d["validatePass"],
                "peakRssMb": d["peakRssMb"],
                "layoutHash": d["layoutHash"],
                "charting": d["charting"],
            }
    out_path = os.path.join(base, "summary.json")
    with open(out_path, "w", newline="\n") as handle:
        json.dump(summary, handle, indent=1, sort_keys=True)
        handle.write("\n")
    print(f"dev-summary: -> {out_path} sha256 {sha256_file(out_path)}")
    return out_path


def load_dev_summary(evidence_root):
    path = os.path.join(evidence_root, "dev-baseline", "summary.json")
    with open(path) as handle:
        return json.load(handle)


# --------------------------------------------------------------- overlap oracle
# Verbatim logic from tools/texture_release/evaluate.py (exact-rational
# oracle; see that file for provenance). Kept identical so pair counts are
# comparable across workstreams.

def _signed_area2(poly):
    total = Fraction(0)
    for (x0, y0), (x1, y1) in zip(poly, poly[1:] + poly[:1]):
        total += x0 * y1 - x1 * y0
    return total


def _clip_half_plane(subject, a, b, sign):
    if not subject:
        return subject

    def side(p):
        return sign * ((b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]))

    def intersect(p, q):
        sp, sq = side(p), side(q)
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
    common = [p for p in outer if p in inner]
    if len(common) >= 2:
        a, b = common[0], common[1]
        rest_a = [p for p in outer if p not in common]
        rest_b = [p for p in inner if p not in common]
        if rest_a and rest_b:
            ca = _cross2(a, b, rest_a[0])
            cb = _cross2(a, b, rest_b[0])
            if ca == 0 or cb == 0:
                return False
            return (ca > 0) == (cb > 0)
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
        cell = 4 * denom
        alive = []
        bboxes = []
        for local_index, tri in enumerate(int_tris):
            xs = [p[0] for p in tri]
            ys = [p[1] for p in tri]
            area2 = _cross2(tri[0], tri[1], tri[2])
            bboxes.append((min(xs), max(xs), min(ys), max(ys)))
            if area2 != 0:
                alive.append(local_index)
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
                continue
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
            xs = [p[0] for p in t]
            ys = [p[1] for p in t]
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

def run_launch(argv, log_path, timeout_s, env_extra=None):
    env = dict(os.environ)
    if env_extra:
        env.update(env_extra)
    with open(log_path, "w", newline="\n") as log:
        try:
            proc = subprocess.run(argv, stdout=log, stderr=subprocess.STDOUT,
                                  env=env, cwd=REPO, timeout=timeout_s)
            return proc.returncode, False
        except subprocess.TimeoutExpired:
            return -9, True


def _load_json(path):
    try:
        with open(path) as handle:
            return json.load(handle)
    except Exception:
        return None


def case_done(results_dir, label):
    """Resume semantics: a recorded timeout or a parseable probe result
    (with the GLB for full cases) marks the case complete."""
    timeout_rec = os.path.join(results_dir, f"{label}.timeout.json")
    if os.path.isfile(timeout_rec):
        return _load_json(timeout_rec)
    run_rec = os.path.join(results_dir, label, "run.json")
    atlas_rec = os.path.join(results_dir, f"{label}.json")
    for path in (run_rec, atlas_rec):
        data = _load_json(path) if os.path.isfile(path) else None
        if data is not None and "layoutHash" in data:
            return data
    return None


def launch_full_case(results_dir, label, probe_exe, argv, glb_rel, blender_exe, ply_path=None):
    """Runs the probe plus (retained only) strict/Blender when ply_path set.
    Returns (run_dict_or_None, timeout_flag)."""
    out_dir = os.path.join(results_dir, label)
    os.makedirs(out_dir, exist_ok=True)
    run_path = os.path.join(out_dir, "run.json")
    run = _load_json(run_path) if os.path.isfile(run_path) else None
    if run is None or "layoutHash" not in run:
        glb_path = os.path.join(results_dir, glb_rel)
        rc, timed_out = run_launch(argv, os.path.join(out_dir, "probe.log"), CASE_TIMEOUT_S)
        if timed_out:
            with open(os.path.join(results_dir, f"{label}.timeout.json"), "w", newline="\n") as handle:
                json.dump({"case": label, "timeoutS": CASE_TIMEOUT_S}, handle, indent=1, sort_keys=True)
                handle.write("\n")
            return None, True
        run = _load_json(run_path)
        if run is None:
            print(f"run:{label} probe rc={rc} but no parseable run.json")
            return None, False
    if ply_path is not None:
        glb_path = os.path.join(results_dir, glb_rel)
        strict_path = os.path.join(out_dir, "strict.json")
        if not os.path.isfile(strict_path):
            run_launch([sys.executable, os.path.join(REPO, "tools/w72_glb_strict.py"),
                        "--glb", glb_path, "--ply", ply_path, "--json", strict_path],
                       os.path.join(out_dir, "strict.log"), 300)
        blender_path = os.path.join(out_dir, "blender.json")
        if not os.path.isfile(blender_path):
            blender_config = os.path.join(results_dir, "_blender_config")
            blender_tmp = os.path.join(results_dir, "_blender_tmp")
            os.makedirs(blender_config, exist_ok=True)
            os.makedirs(blender_tmp, exist_ok=True)
            run_launch([blender_exe, "--background", "--factory-startup",
                        "--python", os.path.join(REPO, "tools/w72_blender_check.py"),
                        "--", "--glb", glb_path, "--json", blender_path],
                       os.path.join(out_dir, "blender.log"), 600,
                       env_extra={"BLENDER_USER_CONFIG": blender_config,
                                  "TEMP": blender_tmp, "TMP": blender_tmp})
    return run, False


def retained_gates(run, strict, blender, oracle, name):
    metrics = run["metrics"]
    glb = run["glb"] or {}
    welds = None
    if blender is not None and glb.get("vertices") is not None and blender.get("vertices") is not None:
        welds = glb["vertices"] - blender["vertices"]
    gates = {
        "validateAtlas": bool(run["validatePass"]),
        "oracleOverlapPairsZero": oracle["pairs"] == 0,
        "leakageZero": metrics["leakedTexels"] == 0,
        "coverageGlobal99": metrics["coverageFractionOfTexelsInsideTriangles"] >= 0.99,
        "sharpness": metrics["sharpnessRatio"] >= 0.80,
        "seamMean": metrics["seamErrorMean"] <= 0.08,
        "distortionMax": run["layoutMaxDistortion"] <= 0.25,
        "validateGlb": bool(glb.get("validateOk")),
        "strictTopology": bool(strict.get("passed")) if strict else False,
        "windingAgreement": bool(strict) and strict.get("winding_agreement", 0.0) >= 0.999,
        "blenderImport": bool(blender and blender.get("passed")
                              and blender.get("triangles") == glb.get("triangles")
                              and blender.get("uv_out_of_range") == 0),
        "blenderNormalMismatch": bool(blender) and blender.get("normal_mismatch_faces") == 0,
        "blenderWeldsBounded": welds is not None and welds <= EXPECTED_WELDS[name],
    }
    return gates, welds


def run_decisive(evidence_root, probe_exe, blender_exe):
    results_dir = os.path.join(evidence_root, "results")
    summary_path = os.path.join(results_dir, "summary.json")
    if os.path.isfile(summary_path):
        print(f"run: refusing to relaunch, {summary_path} already exists (decisive complete)")
        return 1
    bad = verify_preregistration(evidence_root)
    if bad:
        print("run: preregistration verification FAILED, zero launches:")
        for line in bad:
            print("  " + line)
        return 1
    print("run: preregistration verified, launching decisive measurement")
    os.makedirs(results_dir, exist_ok=True)
    baseline = load_dev_summary(evidence_root)
    launch_errors = []
    per_mesh = {}
    synth_rows = []

    # Retained full pipeline + independent checks.
    for name, ply_path in PLY_PATHS.items():
        out_dir = os.path.join(results_dir, name)
        glb_rel = os.path.join(name, f"{name}.glb")
        done = case_done(results_dir, name)
        if done is not None and "timeoutS" in done:
            per_mesh[name] = {"timeout": True, "gates": {}, "gatePassCount": 0, "gateCount": 13}
            launch_errors.append(f"probe:{name} timeout>{CASE_TIMEOUT_S}s (recorded)")
            print(f"run:{name} TIMEOUT recorded (resume-skip)")
            continue
        argv = [probe_exe, "full-ply", ply_path, out_dir, os.path.join(results_dir, glb_rel), "1024"]
        run, timed_out = launch_full_case(results_dir, name, probe_exe, argv, glb_rel, blender_exe, ply_path)
        if timed_out or run is None:
            per_mesh[name] = {"timeout": bool(timed_out), "launchError": True}
            launch_errors.append(f"probe:{name} {'timeout' if timed_out else 'failed'}")
            continue
        strict = _load_json(os.path.join(out_dir, "strict.json"))
        blender = _load_json(os.path.join(out_dir, "blender.json"))
        oracle = count_overlap_pairs(os.path.join(out_dir, "layout.json"))
        gates, welds = retained_gates(run, strict, blender, oracle, name)
        glb_path = os.path.join(results_dir, glb_rel)
        base_row = baseline["retained"].get(name, {})
        cand_pipe = run["atlasBuildMs"] + run["bakeMs"] + run["evaluateMs"] + run["exportMs"]
        per_mesh[name] = {
            "gates": gates,
            "gatePassCount": sum(1 for v in gates.values() if v),
            "gateCount": len(gates),
            "oracle": oracle,
            "blenderWelds": welds,
            "glbSha256": sha256_file(glb_path) if os.path.isfile(glb_path) else None,
            "identityLayout": run["layoutHash"] == base_row.get("layoutHash"),
            "identityGlb": (sha256_file(glb_path) if os.path.isfile(glb_path) else None) == base_row.get("glbSha256"),
            "atlasRatio": run["atlasBuildMs"] / base_row["atlasBuildMs"] if base_row.get("atlasBuildMs") else None,
            "pipelineRatio": cand_pipe / base_row["pipelineMs"] if base_row.get("pipelineMs") else None,
            "run": run,
        }
        print(f"run:{name} gates {per_mesh[name]['gatePassCount']}/{len(gates)} "
              f"atlasRatio={per_mesh[name]['atlasRatio']} identity={per_mesh[name]['identityLayout'] and per_mesh[name]['identityGlb']}")

    # Synthetic atlas-only scaling.
    for kind in SYNTH_KINDS:
        for target in SYNTH_SIZES:
            label = f"{kind}-{target}"
            done = case_done(results_dir, label)
            if done is not None and "timeoutS" in done:
                synth_rows.append({"case": label, "timeout": CASE_TIMEOUT_S})
                print(f"run:{label} TIMEOUT recorded (resume-skip)")
                continue
            out_path = os.path.join(results_dir, f"{label}.json")
            if done is None:
                rc, timed_out = run_launch(
                    [probe_exe, "atlas-synth", kind, str(target), out_path, "1024", "32", "compact"],
                    os.path.join(results_dir, f"{label}.log"), CASE_TIMEOUT_S)
                if timed_out:
                    with open(os.path.join(results_dir, f"{label}.timeout.json"), "w", newline="\n") as handle:
                        json.dump({"case": label, "timeoutS": CASE_TIMEOUT_S}, handle, indent=1, sort_keys=True)
                        handle.write("\n")
                    synth_rows.append({"case": label, "timeout": CASE_TIMEOUT_S})
                    print(f"run:{label} TIMEOUT>{CASE_TIMEOUT_S}s")
                    continue
                done = _load_json(out_path)
                if done is None:
                    launch_errors.append(f"probe:{label} rc={rc} no json")
                    synth_rows.append({"case": label, "launchError": True})
                    continue
            base_row = baseline["synthAtlas"].get(label, {})
            row = {
                "case": label,
                "triangles": done["meshTriangles"],
                "atlasBuildMs": done["atlasBuildMs"],
                "validateMs": done["validateMs"],
                "validatePass": done["validatePass"],
                "peakRssMb": done["peakRssMb"],
                "layoutHash": done["layoutHash"],
                "charting": done["charting"],
                "baselineStatus": base_row.get("status"),
            }
            if base_row.get("status") == "ok":
                row["atlasRatio"] = done["atlasBuildMs"] / base_row["atlasBuildMs"]
                row["rssRatio"] = done["peakRssMb"] / base_row["peakRssMb"]
                row["identityLayout"] = done["layoutHash"] == base_row.get("layoutHash")
            synth_rows.append(row)
            print(f"run:{label} buildMs={done['atlasBuildMs']:.0f} ratio={row.get('atlasRatio')} identity={row.get('identityLayout')}")

    # Synthetic full pipeline.
    for kind, target in FULL_SYNTH:
        label = f"full-{kind}-{target}"
        done = case_done(results_dir, label)
        if done is not None and "timeoutS" in done:
            synth_rows.append({"case": label, "timeout": CASE_TIMEOUT_S})
            print(f"run:{label} TIMEOUT recorded (resume-skip)")
            continue
        out_dir = os.path.join(results_dir, label)
        glb_rel = os.path.join(label, f"{kind}.glb")
        argv = [probe_exe, "full-synth", kind, str(target), out_dir,
                os.path.join(results_dir, glb_rel), "1024"]
        run, timed_out = launch_full_case(results_dir, label, probe_exe, argv, glb_rel, blender_exe, None)
        if timed_out or run is None:
            synth_rows.append({"case": label, "timeout": bool(timed_out), "launchError": run is None})
            if not timed_out:
                launch_errors.append(f"probe:{label} failed")
            continue
        base_atlas = baseline["synthAtlas"].get(f"{kind}-{target}", {})
        synth_rows.append({
            "case": label,
            "triangles": run["meshTriangles"],
            "atlasBuildMs": run["atlasBuildMs"],
            "bakeMs": run["bakeMs"],
            "evaluateMs": run["evaluateMs"],
            "exportMs": run["exportMs"],
            "rigRenderMs": run["rigRenderMs"],
            "validatePass": run["validatePass"],
            "peakRssMb": run["peakRssMb"],
            "layoutHash": run["layoutHash"],
            "glbSha256": sha256_file(os.path.join(results_dir, glb_rel)) if os.path.isfile(os.path.join(results_dir, glb_rel)) else None,
            "metrics": run["metrics"],
            "charting": run["charting"],
            "atlasRatioVsAtlasOnlyBaseline": (run["atlasBuildMs"] / base_atlas["atlasBuildMs"]) if base_atlas.get("status") == "ok" else None,
            "identityLayoutVsAtlasOnlyBaseline": (run["layoutHash"] == base_atlas.get("layoutHash")) if base_atlas.get("status") == "ok" else None,
        })
        print(f"run:{label} atlasMs={run['atlasBuildMs']:.0f} bakeMs={run['bakeMs']:.0f} leaked={run['metrics']['leakedTexels']}")

    retained_ok = all(entry.get("gates") and all(entry["gates"].values()) for entry in per_mesh.values())
    perf_ok = True
    for name, entry in per_mesh.items():
        if entry.get("atlasRatio") is None or entry["atlasRatio"] > 0.5:
            perf_ok = False
        if entry.get("pipelineRatio") is None or entry["pipelineRatio"] >= 1.0:
            perf_ok = False
        if not (entry.get("identityLayout") and entry.get("identityGlb")):
            perf_ok = False
    synth_timeouts = [r["case"] for r in synth_rows if r.get("timeout")]
    synth_slow = [r["case"] for r in synth_rows
                  if r.get("atlasRatio") is not None and r["atlasRatio"] > 1.0]
    synth_rss = [r["case"] for r in synth_rows
                 if r.get("rssRatio") is not None and r["rssRatio"] > 1.10]
    synth_validate_fail = [r["case"] for r in synth_rows if r.get("validatePass") is False]
    synth_ok = not synth_timeouts and not synth_slow and not synth_rss and not synth_validate_fail
    all_ok = bool(retained_ok and perf_ok and synth_ok and not launch_errors)
    summary = {
        "workstream": FORMULA_UNDER_TEST,
        "launchErrors": launch_errors,
        "caseTimeoutS": CASE_TIMEOUT_S,
        "retainedGatesPass": bool(retained_ok),
        "perfBarPass": bool(perf_ok),
        "synthBarPass": bool(synth_ok),
        "synthTimeouts": synth_timeouts,
        "synthSlowerThanBaseline": synth_slow,
        "synthRssOver10Pct": synth_rss,
        "synthValidateFailures": synth_validate_fail,
        "allGatesPass": all_ok,
        "perMesh": per_mesh,
        "synth": synth_rows,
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
    parser.add_argument("mode", choices=["freeze", "preflight", "run", "verify", "oracle-selftest", "dev-summary"])
    parser.add_argument("--evidence-root", default="D:/ARCMesh/atlas-perf-scale-20261213")
    parser.add_argument("--probe", default="D:/ARCMesh/atlas-perf-scale-20261213/build-candidate/Release/atlas_perf_probe.exe")
    parser.add_argument("--baseline-probe", default="D:/ARCMesh/atlas-perf-scale-20261213/build-baseline/Release/atlas_perf_probe.exe")
    parser.add_argument("--blender", default=None)
    parser.add_argument("--test-exe-dir", default=None,
                        help="directory holding arcmesh_<name>_tests.exe (default repo build tree)")
    args = parser.parse_args()

    if args.mode == "oracle-selftest":
        return oracle_selftest()

    if args.mode == "dev-summary":
        build_dev_summary(args.evidence_root)
        return 0

    blender_exe = find_blender(args.blender)
    if args.mode == "freeze":
        if blender_exe is None:
            raise SystemExit("freeze: no blender.exe found")
        for name, expected in PLY_SHA256.items():
            got = sha256_file(PLY_PATHS[name])
            if got != expected:
                raise SystemExit(f"freeze: PLY {name} hash {got} != frozen {expected}")
        if args.test_exe_dir:
            test_exes = [(label, os.path.join(args.test_exe_dir, os.path.basename(p)))
                         for label, p in default_test_exes()]
        else:
            test_exes = default_test_exes()
        build_preregistration(args.evidence_root, args.probe, args.baseline_probe, test_exes, blender_exe)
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
    if blender_exe is None:
        print("run: no blender.exe found, zero launches")
        return 1
    return run_decisive(args.evidence_root, args.probe, blender_exe)


if __name__ == "__main__":
    sys.exit(main())
