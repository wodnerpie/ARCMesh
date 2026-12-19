#!/usr/bin/env python
"""W104 evaluator: independent overlap oracle + frozen decision rules +
W88-style freeze -> preflight -> single paired confirmation -> strict
finalization.

Independent oracle: every layout exported by w104_probe is re-tested here
from the emitted float32 UVs alone. Coordinates are exact Fractions
(Fraction(float32-as-double) * atlas side), candidate pairs come from a
bounding-box grid (verified against brute force in oracle-selftest), and
positive-area intersection is decided by exact rational Sutherland-Hodgman
clipping. This shares no code with the C++ detector in the atlas.cpp
overlay (different language, different algorithm: clipping area vs
orient-sign classification).

Modes:
  oracle-selftest
  check-controls <base-controls.json> <cand-controls.json> <summary-out.json>
  check-atlas <atlas.json> <summary-out.json>
  compare-atlas <base-atlas.json> <cand-atlas.json> <summary-out.json>
  check-bake-pair <base-bake.json> <cand-bake.json> <summary-out.json>
  trace <summary-out.json> <label=atlas.json> [...]
  freeze <root> <base-exe> <cand-exe> <ply-thin-gap> <gates.json>
  preflight <preregistration.json>                (zero launches, exit 2)
  confirm <preregistration.json> <base-exe> <cand-exe> <ply> <results-dir>
      internal preflight first (exit 2, zero launches, on mismatch), then
      exactly one paired confirmation: one bake launch of each frozen
      executable on the disjoint thin-gap PLY, oracle + frozen gates,
      then LF SHA256SUMS strict finalization verified in-process.
      The external `sha256sum -c` re-verification is run by the caller.
"""

import hashlib
import json
import math
import random
import subprocess
import sys
import time
from fractions import Fraction
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RULES_VERSION = "w104-rules-v1"
ATLAS_SIZE = 1024
EXPECTED_PLY_SHA256 = {
    "ordinary": "617cf2faeef7205d66ccbc033f09fb8605d59ead68fef805aa4b1d487cc2e22d",
    "thin-gap": "abdf296e3ecc63724f3eadb90f04e4d70bb3ac6e15fccc1448b75937d96d22b4",
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_lf(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)


def load_json(path: Path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


# --------------------------------------------------------- Fraction oracle

def tri_signed_area2(tri):
    (x0, y0), (x1, y1), (x2, y2) = tri
    return (x1 - x0) * (y2 - y0) - (y1 - y0) * (x2 - x0)


def tri_bbox(tri):
    xs = [p[0] for p in tri]
    ys = [p[1] for p in tri]
    return (min(xs), min(ys), max(xs), max(ys))


def bbox_touch_or_disjoint(a, b):
    return a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1]


def bbox_overlap_inclusive(a, b):
    return a[2] >= b[0] and b[2] >= a[0] and a[3] >= b[1] and b[3] >= a[1]


def candidate_pairs_brute(tris):
    boxes = [tri_bbox(t) for t in tris]
    out = set()
    for i in range(len(tris)):
        for j in range(i + 1, len(tris)):
            if bbox_overlap_inclusive(boxes[i], boxes[j]):
                out.add((i, j))
    return out


def candidate_pairs_grid(tris):
    """Bounding-box candidate pairs via a uniform grid with exact Fraction
    cell indices. Each pair is emitted once, in the cell holding the
    lower-left corner of the boxes' overlap. Chart-spanning triangles
    (more than 1024 cells) are tested against all others separately."""
    n = len(tris)
    boxes = [tri_bbox(t) for t in tris]
    members = [i for i in range(n) if tri_signed_area2(tris[i]) != 0]
    if len(members) < 2:
        return set()
    areas = []
    for i in members:
        w = float(boxes[i][2] - boxes[i][0])
        h = float(boxes[i][3] - boxes[i][1])
        if w > 0 and h > 0:
            areas.append(w * h)
    if areas:
        areas.sort()
        cell_float = math.sqrt(areas[len(areas) // 2])
    else:
        cell_float = 1.0
    if not (cell_float > 0) or not math.isfinite(cell_float):
        cell_float = 1.0
    ox = min(boxes[i][0] for i in members)
    oy = min(boxes[i][1] for i in members)

    large = set()
    ranges = {}
    cell = Fraction(cell_float)
    for _attempt in range(24):
        ranges = {}
        large = set()
        total = 0
        for i in members:
            x0 = (boxes[i][0] - ox) // cell
            x1 = (boxes[i][2] - ox) // cell
            y0 = (boxes[i][1] - oy) // cell
            y1 = (boxes[i][3] - oy) // cell
            span = (x1 - x0 + 1) * (y1 - y0 + 1)
            if span > 1024:
                large.add(i)
            else:
                ranges[i] = (x0, x1, y0, y1)
                total += int(span)
        if total <= 24 * len(members):
            break
        cell *= 2

    grid = {}
    for i, (x0, x1, y0, y1) in ranges.items():
        for cy in range(int(y0), int(y1) + 1):
            for cx in range(int(x0), int(x1) + 1):
                grid.setdefault((cx, cy), []).append(i)

    out = set()
    for (cx, cy), here in grid.items():
        here = sorted(set(here))
        for a_pos in range(len(here)):
            for b_pos in range(a_pos + 1, len(here)):
                i, j = here[a_pos], here[b_pos]
                if i == j:
                    continue
                canx = (max(boxes[i][0], boxes[j][0]) - ox) // cell
                cany = (max(boxes[i][1], boxes[j][1]) - oy) // cell
                if (int(canx), int(cany)) != (cx, cy):
                    continue
                out.add((min(i, j), max(i, j)))
    for i in large:
        for j in members:
            if j == i or (j in large and j < i):
                continue
            out.add((min(i, j), max(i, j)))
    return out


def clip_polygon(subject, clip):
    """Exact Sutherland-Hodgman clip of a convex subject triangle against a
    convex clip triangle. Returns (signed area2, polygon)."""
    if tri_signed_area2(clip) < 0:
        clip = [clip[0], clip[2], clip[1]]
    polygon = list(subject)
    for e in range(3):
        ax, ay = clip[e]
        bx, by = clip[(e + 1) % 3]
        ex, ey = bx - ax, by - ay

        def value(p):
            return ex * (p[1] - ay) - ey * (p[0] - ax)

        if not polygon:
            break
        clipped = []
        for idx in range(len(polygon)):
            current = polygon[idx]
            previous = polygon[idx - 1]
            vc = value(current)
            vp = value(previous)
            if vc >= 0:
                if vp < 0:
                    t = vp / (vp - vc)
                    clipped.append((previous[0] + t * (current[0] - previous[0]),
                                    previous[1] + t * (current[1] - previous[1])))
                clipped.append(current)
            elif vp >= 0:
                t = vp / (vp - vc)
                clipped.append((previous[0] + t * (current[0] - previous[0]),
                                previous[1] + t * (current[1] - previous[1])))
        polygon = clipped
    area2 = Fraction(0)
    for i in range(len(polygon)):
        x0, y0 = polygon[i]
        x1, y1 = polygon[(i + 1) % len(polygon)] if polygon else (0, 0)
        area2 += x0 * y1 - x1 * y0
    return area2, polygon


def point_in_convex(poly, p):
    """Closed point-in-convex-polygon via exact orientation signs."""
    if len(poly) < 3:
        return False
    signs = set()
    for i in range(len(poly)):
        a = poly[i]
        b = poly[(i + 1) % len(poly)]
        cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        if cross > 0:
            signs.add(1)
        elif cross < 0:
            signs.add(-1)
        if len(signs) > 1:
            return False
    return True


def texel_centres_in_polygon(poly):
    if len(poly) < 3:
        return []
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    x_lo = math.ceil(min(xs) - Fraction(1, 2))
    x_hi = math.floor(max(xs) - Fraction(1, 2))
    y_lo = math.ceil(min(ys) - Fraction(1, 2))
    y_hi = math.floor(max(ys) - Fraction(1, 2))
    if (x_hi - x_lo + 1) * (y_hi - y_lo + 1) > 4_000_000:
        return None  # uncounted; flagged by caller (not expected here)
    out = []
    half = Fraction(1, 2)
    for y in range(y_lo, y_hi + 1):
        for x in range(x_lo, x_hi + 1):
            if point_in_convex(poly, (Fraction(x) + half, Fraction(y) + half)):
                out.append([x, y])
    return out


def overlap_records(tris):
    """All positive-area overlapping pairs in a same-chart triangle list."""
    records = []
    for (i, j) in sorted(candidate_pairs_grid(tris)):
        a, b = tris[i], tris[j]
        if tri_signed_area2(a) == 0 or tri_signed_area2(b) == 0:
            continue
        if bbox_touch_or_disjoint(tri_bbox(a), tri_bbox(b)):
            continue
        area2, poly = clip_polygon(a, b)
        if area2 == 0:
            continue
        area = abs(area2) / 2
        centres = texel_centres_in_polygon(poly)
        records.append({
            "i": i,
            "j": j,
            "area": float(area),
            "minTriArea": float(min(abs(tri_signed_area2(a)), abs(tri_signed_area2(b))) / 2),
            "centres": centres,
        })
    return records


def layout_summary(layout):
    ch = layout.get("charting", {})
    return {
        "width": layout.get("width"),
        "height": layout.get("height"),
        "charts": len(layout.get("charts", [])),
        "slots": len(layout.get("triangles", [])),
        "vertices": len(layout.get("vertices", [])),
        "texelsPerUnit": layout.get("texelsPerUnit"),
        "coverage": layout.get("coverage"),
        "maxDistortion": layout.get("maxDistortion"),
        "meanDistortion": layout.get("meanDistortion"),
        "flippedTriangles": layout.get("flippedTriangles"),
        "duplicateVertices": layout.get("duplicateVertices"),
        "charting": ch,
    }


def oracle_layout(layout):
    """Independent strict overlap census of one chart set (emitted UVs)."""
    width = layout["width"]
    height = layout["height"]
    verts = layout["vertices"]
    texel_pts = []
    for (_src, u, v) in verts:
        texel_pts.append((Fraction(u) * width, Fraction(v) * height))
    slot_tris = []
    for tri in layout["triangles"]:
        slot_tris.append(tuple(texel_pts[k] for k in tri))

    pairs = []
    centre_set = set()
    uncounted = 0
    for chart_index, chart in enumerate(layout["charts"]):
        first = chart["firstTriangle"]
        count = chart["triangleCount"]
        local = slot_tris[first:first + count]
        for rec in overlap_records(local):
            ga = first + rec["i"]
            gb = first + rec["j"]
            if rec["centres"] is None:
                uncounted += 1
                centres = None
            else:
                centres = rec["centres"]
                for c in centres:
                    centre_set.add((c[0], c[1]))
            sa = layout["chartTriangles"][ga]
            sb = layout["chartTriangles"][gb]
            pairs.append({
                "chart": chart_index,
                "slotA": ga,
                "slotB": gb,
                "srcA": sa,
                "srcB": sb,
                "srcPair": [min(sa, sb), max(sa, sb)],
                "areaTexels2": rec["area"],
                "minTriAreaTexels2": rec["minTriArea"],
                "texelCentres": None if centres is None else len(centres),
            })
    pairs.sort(key=lambda p: (p["srcPair"][0], p["srcPair"][1], p["slotA"], p["slotB"]))
    return {
        "pairCount": len(pairs),
        "distinctSrcPairs": sorted({tuple(p["srcPair"]) for p in pairs}),
        "srcPairs": [list(p["srcPair"]) for p in pairs],
        "distinctTexelCentres": len(centre_set),
        "pairTexelCentres": sum(p["texelCentres"] or 0 for p in pairs),
        "uncountedPairs": uncounted,
        "subtexelPairs": sum(1 for p in pairs if p["areaTexels2"] < 1.0),
        "maxAreaTexels2": max((p["areaTexels2"] for p in pairs), default=0.0),
        "pairs": pairs,
    }


def oracle_summary_only(oracle):
    return {k: oracle[k] for k in
            ("pairCount", "distinctTexelCentres", "pairTexelCentres",
             "uncountedPairs", "subtexelPairs", "maxAreaTexels2")}


# ------------------------------------------------------------ self-test

def random_tri(rng, hi=20):
    pts = []
    for _ in range(3):
        pts.append((Fraction(rng.randint(0, hi), rng.choice([1, 1, 2])),
                    Fraction(rng.randint(0, hi), rng.choice([1, 1, 2]))))
    return tuple(pts)


def mode_oracle_selftest(_args):
    rng = random.Random(104)
    checks = []

    def record(name, ok, detail):
        checks.append({"case": name, "pass": bool(ok), "detail": detail})

    # Grid candidate generation equals brute force on random sets.
    grid_ok = True
    overlap_ok = True
    for _round in range(200):
        tris = [random_tri(rng) for _ in range(8)]
        # The grid may emit same-cell pairs whose boxes are disjoint (the
        # exact pair test filters them); it must never miss a brute-force
        # bbox-overlapping live pair.
        live = {i for i, t in enumerate(tris) if tri_signed_area2(t) != 0}
        brute_live = {(i, j) for (i, j) in candidate_pairs_brute(tris)
                      if i in live and j in live}
        grid = candidate_pairs_grid(tris)
        if not brute_live <= grid:
            grid_ok = False
        boxes = [tri_bbox(t) for t in tris]
        for (i, j) in grid - brute_live:
            if bbox_overlap_inclusive(boxes[i], boxes[j]):
                grid_ok = False
        via_grid = {(r["i"], r["j"]): r["area"] for r in overlap_records(tris)}
        via_brute = {}
        for (i, j) in sorted(candidate_pairs_brute(tris)):
            a, b = tris[i], tris[j]
            if tri_signed_area2(a) == 0 or tri_signed_area2(b) == 0:
                continue
            if bbox_touch_or_disjoint(tri_bbox(a), tri_bbox(b)):
                continue
            area2, _poly = clip_polygon(a, b)
            if area2 != 0:
                via_brute[(i, j)] = float(abs(area2) / 2)
        if via_grid != via_brute:
            overlap_ok = False
    record("grid-vs-brute candidates (200 random sets)", grid_ok, "exact set equality on live triangles")
    record("grid-vs-brute overlap areas (200 random sets)", overlap_ok, "exact Fraction areas")

    F = Fraction
    known = [
        ("identical",
         ((F(8), F(8)), (F(32), F(8)), (F(8), F(32))),
         ((F(8), F(8)), (F(32), F(8)), (F(8), F(32))), F(288)),
        ("nested",
         ((F(8), F(8)), (F(40), F(8)), (F(8), F(40))),
         ((F(16), F(16)), (F(24), F(16)), (F(16), F(24))), F(32)),
        ("vertex-on-edge degenerate (H08 scaled x8)",
         ((F(8), F(8)), (F(40), F(8)), (F(8), F(40))),
         ((F(16), F(16)), (F(64), F(0)), (F(0), F(64))), F(256)),
        ("shared edge",
         ((F(8), F(8)), (F(24), F(8)), (F(8), F(24))),
         ((F(24), F(8)), (F(24), F(24)), (F(8), F(24))), F(0)),
        ("vertex touch",
         ((F(8), F(8)), (F(20), F(8)), (F(8), F(20))),
         ((F(20), F(8)), (F(32), F(20)), (F(20), F(20))), F(0)),
        ("partial edge opposite",
         ((F(8), F(8)), (F(24), F(8)), (F(8), F(24))),
         ((F(16), F(8)), (F(20), F(2)), (F(24), F(8))), F(0)),
        ("partial edge same side",
         ((F(8), F(8)), (F(32), F(8)), (F(8), F(32))),
         ((F(16), F(8)), (F(40), F(8)), (F(16), F(24))), None),
    ]
    for name, a, b, expected in known:
        area2, _poly = clip_polygon(a, b)
        area = abs(area2) / 2
        ok = (area > 0) if expected is None else (area == expected)
        record(f"known:{name}", ok, f"area={area} expected={expected if expected is not None else '>0'}")

    passed = all(c["pass"] for c in checks)
    for c in checks:
        print(f"{'PASS' if c['pass'] else 'FAIL'} oracle-selftest {c['case']}: {c['detail']}")
    return 0 if passed else 1


# ------------------------------------------------------------------ checks

def layouts_noop_equal(a, b):
    """Exact equality of the quality-relevant summary (not raw vertex order
    beyond counts): a no-op candidate reproduces the baseline summary."""
    keys = ("width", "height", "charts", "slots", "vertices", "texelsPerUnit",
            "coverage", "maxDistortion", "meanDistortion", "flippedTriangles",
            "duplicateVertices")
    sa, sb = layout_summary(a), layout_summary(b)
    diffs = [k for k in keys if sa[k] != sb[k]]
    if sa["charting"] != sb["charting"]:
        diffs.append("charting")
    return diffs


def mode_check_controls(args):
    base = {c["name"]: c for c in load_json(Path(args[0]))["cases"]}
    cand = {c["name"]: c for c in load_json(Path(args[1]))["cases"]}
    checks = []

    def record(case, rule, passed, detail):
        checks.append({"case": case, "rule": rule, "pass": bool(passed), "detail": detail})

    details = {}
    for name in sorted(set(base) | set(cand)):
        b = base.get(name)
        c = cand.get(name)
        if b is None or c is None:
            record(name, "present in both executables", False, f"base={b is not None} cand={c is not None}")
            continue
        kind = c.get("kind")
        expectation = c.get("expectation", "")
        if kind == "visibility":
            ok = (b == c and c["cleanLeaked"] == 0 and c["cleanObserved"] > 0
                  and c["backLeaked"] == c["backObserved"] == c["cleanObserved"]
                  and c["backLeakedFromOcclusion"] == 0
                  and c["missingLeaked"] == c["missingObserved"] == c["cleanObserved"])
            details[name] = {k: c[k] for k in c if k not in ("name", "kind")}
            record(name, "visibility-positive controls (clean 0; back-view and missing-source leak everywhere)",
                   ok, f"valid={c['validTexels']} clean={c['cleanLeaked']} back={c['backLeaked']} missing={c['missingLeaked']}")
            continue

        # Malformed-other layouts (bad index, UV outside, flipped, rect
        # overlap) are verdicts about structural rules, not about area:
        # the oracle is not run on them (their indices may not even be
        # usable as geometry).
        malformed_other = kind == "hand" and expectation == "malformed"
        ob = None if malformed_other else oracle_layout(b["layout"])
        oc = None if malformed_other else oracle_layout(c["layout"])
        details[name] = {
            "expectation": expectation,
            "baseValidate": b["validatePass"],
            "candValidate": c["validatePass"],
            "candError": c.get("validateError", ""),
            "baseOracle": None if ob is None else oracle_summary_only(ob),
            "candOracle": None if oc is None else oracle_summary_only(oc),
            "baseSummary": layout_summary(b["layout"]),
            "candSummary": layout_summary(c["layout"]),
        }
        if kind == "hand":
            if expectation == "clean":
                record(name, "clean touch/shared-edge/separated: both validate, oracle 0",
                       b["validatePass"] and c["validatePass"]
                       and ob["pairCount"] == 0 and oc["pairCount"] == 0,
                       f"baseValid={b['validatePass']} candValid={c['validatePass']} "
                       f"oracleBase={ob['pairCount']} OracleCand={oc['pairCount']}")
            elif expectation == "overlap":
                same_pairs = ([p["srcPair"] for p in ob["pairs"]] ==
                              [p["srcPair"] for p in oc["pairs"]])
                record(name, "genuine overlap: oracle >0 both, baseline validates (old rules), candidate rejects naming overlap",
                       b["validatePass"] and not c["validatePass"]
                       and "overlap" in c.get("validateError", "")
                       and ob["pairCount"] > 0 and oc["pairCount"] == ob["pairCount"]
                       and same_pairs,
                       f"oracle={ob['pairCount']} candErr={c.get('validateError')}")
            elif expectation == "malformed":
                record(name, "malformed layout rejected by both validators",
                       not b["validatePass"] and not c["validatePass"],
                       f"baseErr={b.get('validateError')} candErr={c.get('validateError')}")
            elif expectation == "oracle":
                expected_pass = oc["pairCount"] == 0
                ok = (b["validatePass"] and ob["pairCount"] == oc["pairCount"]
                      and c["validatePass"] == expected_pass
                      and (expected_pass or "overlap" in c.get("validateError", "")))
                record(name, "random layout: candidate verdict equals independent oracle",
                       ok, f"oracle={oc['pairCount']} candValid={c['validatePass']} candErr={c.get('validateError')}")
        elif kind == "mesh":
            details[name]["buildMsBase"] = b.get("buildMs")
            details[name]["buildMsCand"] = c.get("buildMs")
            if expectation == "clean-noop":
                diffs = layouts_noop_equal(b["layout"], c["layout"])
                record(name, "clean synthetic mesh is an exact no-op (summary equality, oracle 0, both validate)",
                       b["validatePass"] and c["validatePass"] and not diffs
                       and ob["pairCount"] == 0 and oc["pairCount"] == 0,
                       f"diffs={diffs} oracleBase={ob['pairCount']} oracleCand={oc['pairCount']} "
                       f"buildMs base={b.get('buildMs')} cand={c.get('buildMs')}")
            elif expectation == "fold":
                record(name, "folded projection: baseline atlas contains oracle overlaps, candidate atlas clean and valid",
                       b["validatePass"] and c["validatePass"]
                       and ob["pairCount"] > 0 and oc["pairCount"] == 0,
                       f"oracleBase={ob['pairCount']} oracleCand={oc['pairCount']} "
                       f"charts base={len(b['layout']['charts'])} cand={len(c['layout']['charts'])} "
                       f"buildMs base={b.get('buildMs')} cand={c.get('buildMs')}")
            elif expectation == "candidate-clean":
                record(name, "non-manifold fan: candidate finishes, validates, oracle 0",
                       b["validatePass"] and c["validatePass"] and oc["pairCount"] == 0,
                       f"oracleBase={ob['pairCount']} oracleCand={oc['pairCount']} "
                       f"candErr={c.get('validateError')}")
            else:
                record(name, f"unknown mesh expectation {expectation}", False, "")

    summary = {"mode": "check-controls", "rulesVersion": RULES_VERSION,
               "pass": all(ch["pass"] for ch in checks), "checks": checks, "details": details}
    write_lf(Path(args[2]), json.dumps(summary, indent=2) + "\n")
    print(f"controls: {'PASS' if summary['pass'] else 'FAIL'} "
          f"({sum(ch['pass'] for ch in checks)}/{len(checks)} checks)")
    for ch in checks:
        if not ch["pass"]:
            print(f"  FAIL {ch['case']}: {ch['rule']} :: {ch['detail']}")
    return 0 if summary["pass"] else 1


def atlas_check_payload(data):
    oracle = oracle_layout(data["layout"])
    return {
        "mode": data.get("mode"),
        "ply": data.get("ply"),
        "options": data.get("options"),
        "meshVertices": data.get("meshVertices"),
        "meshTriangles": data.get("meshTriangles"),
        "buildMs": data.get("buildMs"),
        "validatePass": data.get("validatePass"),
        "validateError": data.get("validateError"),
        "peakRssMb": data.get("peakRssMb"),
        "summary": layout_summary(data["layout"]),
        "oracle": oracle_summary_only(oracle),
        "srcPairs": oracle["srcPairs"],
        "pairs": oracle["pairs"],
    }


def mode_check_atlas(args):
    data = load_json(Path(args[0]))
    payload = atlas_check_payload(data)
    write_lf(Path(args[1]), json.dumps(payload, indent=2) + "\n")
    print(f"atlas: validate={payload['validatePass']} oraclePairs={payload['oracle']['pairCount']} "
          f"distinctSrcPairs={len(set(map(tuple, payload['srcPairs'])))} charts={payload['summary']['charts']} "
          f"buildMs={payload['buildMs']}")
    return 0


def compare_payloads(base_data, cand_data):
    ob = oracle_layout(base_data["layout"])
    oc = oracle_layout(cand_data["layout"])
    sb = layout_summary(base_data["layout"])
    sc = layout_summary(cand_data["layout"])
    return {
        "base": {"validatePass": base_data.get("validatePass"),
                 "validateError": base_data.get("validateError"),
                 "buildMs": base_data.get("buildMs"), "peakRssMb": base_data.get("peakRssMb"),
                 "summary": sb, "oracle": oracle_summary_only(ob),
                 "srcPairs": ob["srcPairs"], "pairs": ob["pairs"]},
        "candidate": {"validatePass": cand_data.get("validatePass"),
                      "validateError": cand_data.get("validateError"),
                      "buildMs": cand_data.get("buildMs"), "peakRssMb": cand_data.get("peakRssMb"),
                      "summary": sc, "oracle": oracle_summary_only(oc),
                      "srcPairs": oc["srcPairs"], "pairs": oc["pairs"]},
    }


def ratio(a, b):
    if a is None or b is None or b == 0:
        return None
    return a / b


def mode_compare_atlas(args):
    base = load_json(Path(args[0]))
    cand = load_json(Path(args[1]))
    comp = compare_payloads(base, cand)
    sb, sc = comp["base"]["summary"], comp["candidate"]["summary"]
    comp["ratios"] = {
        "charts": ratio(sc["charts"], sb["charts"]),
        "vertices": ratio(sc["vertices"], sb["vertices"]),
        "texelsPerUnit": ratio(sc["texelsPerUnit"], sb["texelsPerUnit"]),
        "coverage": ratio(sc["coverage"], sb["coverage"]),
        "duplicateVertices": ratio(sc["duplicateVertices"], sb["duplicateVertices"]),
        "buildMs": ratio(cand.get("buildMs"), base.get("buildMs")),
    }
    comp["passBasic"] = bool(comp["candidate"]["validatePass"]
                             and comp["candidate"]["oracle"]["pairCount"] == 0)
    write_lf(Path(args[2]), json.dumps(comp, indent=2) + "\n")
    print(f"compare-atlas: candValidate={comp['candidate']['validatePass']} "
          f"oracle base={comp['base']['oracle']['pairCount']} cand={comp['candidate']['oracle']['pairCount']} "
          f"charts {sb['charts']}->{sc['charts']} densityRatio={comp['ratios']['texelsPerUnit']} "
          f"buildMs {base.get('buildMs')}->{cand.get('buildMs')}")
    return 0 if comp["passBasic"] else 1


def bake_pair_payload(base_data, cand_data):
    comp = compare_payloads(base_data, cand_data)
    for key, data in (("base", base_data), ("candidate", cand_data)):
        comp[key]["metrics"] = data.get("metrics")
        comp[key]["bakeStats"] = data.get("bakeStats")
        comp[key]["atlasBuildMs"] = data.get("atlasBuildMs")
        comp[key]["bakeMs"] = data.get("bakeMs")
        comp[key]["evaluateMs"] = data.get("evaluateMs")
        comp[key]["visibilityMs"] = data.get("visibilityMs")
        comp[key]["totalMs"] = data.get("totalMs")
        comp[key]["visibilityStride"] = data.get("visibilityStride")
        comp[key]["visibilityChosenButHidden"] = data.get("visibilityChosenButHidden")
        comp[key]["perViewChosenButHidden"] = data.get("perViewChosenButHidden")
    sb, sc = comp["base"]["summary"], comp["candidate"]["summary"]
    mb, mc = comp["base"]["metrics"], comp["candidate"]["metrics"]
    comp["ratios"] = {
        "charts": ratio(sc["charts"], sb["charts"]),
        "vertices": ratio(sc["vertices"], sb["vertices"]),
        "texelsPerUnit": ratio(sc["texelsPerUnit"], sb["texelsPerUnit"]),
        "coverage": ratio(sc["coverage"], sb["coverage"]),
        "duplicateVertices": ratio(sc["duplicateVertices"], sb["duplicateVertices"]),
        "atlasBuildMs": ratio(cand_data.get("atlasBuildMs"), base_data.get("atlasBuildMs")),
        "totalMs": ratio(cand_data.get("totalMs"), base_data.get("totalMs")),
        "seamErrorMean": ratio(mc["seamErrorMean"], mb["seamErrorMean"]) if mc and mb else None,
    }
    return comp


def bake_basic_checks(comp):
    checks = []

    def record(rule, passed, detail):
        checks.append({"rule": rule, "pass": bool(passed), "detail": detail})

    record("candidate atlas validates under overlay validateAtlas",
           comp["candidate"]["validatePass"] is True,
           f"err={comp['candidate'].get('validateError')}")
    record("baseline atlas validates under production validateAtlas",
           comp["base"]["validatePass"] is True,
           f"err={comp['base'].get('validateError')}")
    record("candidate emitted atlas has zero oracle overlap pairs",
           comp["candidate"]["oracle"]["pairCount"] == 0,
           f"cand={comp['candidate']['oracle']['pairCount']} base={comp['base']['oracle']['pairCount']}")
    for key in ("base", "candidate"):
        m = comp[key]["metrics"]
        record(f"{key} visibility corroboration (chosenButHidden == leaked at stride 1)",
               comp[key].get("visibilityStride") == 1
               and comp[key].get("visibilityChosenButHidden") == (m or {}).get("leakedTexels"),
               f"hidden={comp[key].get('visibilityChosenButHidden')} leaked={(m or {}).get('leakedTexels')} stride={comp[key].get('visibilityStride')}")
    return checks


def mode_check_bake_pair(args):
    base = load_json(Path(args[0]))
    cand = load_json(Path(args[1]))
    comp = bake_pair_payload(base, cand)
    checks = bake_basic_checks(comp)
    comp["checks"] = checks
    comp["passBasic"] = all(c["pass"] for c in checks)
    write_lf(Path(args[2]), json.dumps(comp, indent=2) + "\n")
    mb, mc = comp["base"]["metrics"], comp["candidate"]["metrics"]
    print(f"bake-pair: oracle base={comp['base']['oracle']['pairCount']} cand={comp['candidate']['oracle']['pairCount']} "
          f"leaked base={mb['leakedTexels']}(occ {mb['leakedTexelsFromOcclusion']}) "
          f"cand={mc['leakedTexels']}(occ {mc['leakedTexelsFromOcclusion']}) "
          f"charts {comp['base']['summary']['charts']}->{comp['candidate']['summary']['charts']}")
    return 0 if comp["passBasic"] else 1


def mode_trace(args):
    out_path = Path(args[0])
    result = {}
    for spec in args[1:]:
        label, _, path = spec.partition("=")
        data = load_json(Path(path))
        payload = atlas_check_payload(data)
        payload.pop("pairs", None)
        result[label] = payload
    write_lf(out_path, json.dumps(result, indent=2) + "\n")
    for label, payload in result.items():
        print(f"trace {label}: oraclePairs={payload['oracle']['pairCount']} "
              f"distinctSrcPairs={len(set(map(tuple, payload['srcPairs'])))} "
              f"validate={payload['validatePass']} charts={payload['summary']['charts']}")
    return 0


# ------------------------------------------------------------- freeze logic

def freeze_file_list(base_exe: Path, cand_exe: Path, ply_thin: Path, gates_path: Path):
    files = []

    def add(p: Path, label=None):
        p = p.resolve()
        files.append({"path": str(p), "label": label or p.name,
                      "bytes": p.stat().st_size, "sha256": sha256_file(p)})

    add(REPO / "tools/w104_integration/CMakeLists.txt")
    add(REPO / "tools/w104_integration/w104_probe.cpp")
    add(REPO / "tools/w104_evaluate.py")
    add(REPO / "tools/w104_overlay/geometry/atlas.cpp", "W104 overlay atlas.cpp")
    add(REPO / "src/geometry/atlas.cpp", "production atlas.cpp (baseline)")
    add(REPO / "src/geometry/atlas.h")
    for pat in ("src/geometry/*.cpp", "src/geometry/*.h", "src/image/*.cpp", "src/image/*.h"):
        for p in sorted(REPO.glob(pat)):
            if p.name in ("atlas.cpp", "atlas.h"):
                continue
            add(p)
    add(gates_path.resolve(), "frozen gates json")
    add(base_exe.resolve(), "w104_probe_base.exe (prospective build)")
    add(cand_exe.resolve(), "w104_probe_cand.exe (prospective build)")
    add(ply_thin.resolve(), "thin-gap PLY (W66 diag dev-eval1, W54 hash)")
    return files


HYPOTHESES = [
    "H1 (origin, traced on the dev ordinary PLY before this freeze; the single confirmation launch does not re-trace it): within-chart positive-area UV overlap in production atlases is introduced by exactly one of initial chart acceptance (grow+refine), mergeSmallCharts, fragment grouping/packing, or float32 quantisation. Dev test: baseline atlas variants -- default vs minChartTriangles=0 (no merge, no grouping), target sizes 512/1024/2048 (charting is size-independent, so any source-pair-set change is quantisation), and a single-triangle-chart control (maxChartAngleDegrees=0, minChartTriangles=0). Dev outcome recorded in the W104 report: all overlap pairs involve a <32-triangle fragment merged onto a target chart (merge origin), the pair set is identical across sizes (no quantisation effect on this mesh), and the no-merge and single-triangle atlases are overlap-free; the overlay therefore checks merge as well as acceptance so the fix does not depend on which stage a given mesh exercises.",
    "H2 (fix): rejecting charts with positive-area plane-projection overlap in refine acceptance and in mergeSmallCharts (existing split machinery, no epsilon, no triangle removal, no policy change) plus the same test in validateAtlas on emitted float32 UVs yields atlases with exactly zero oracle overlap pairs on both retained meshes.",
    "H3 (leakage): with production bake/evaluate unchanged, the candidate atlas leaks zero texels under the fresh 18-camera procedural bake on the confirmation mesh (zero gate preserved), while the paired baseline atlas leaks a positive number, all non-occlusion owner-overlap texels if the W103 mechanism is the whole story; any residual candidate leak is reported by verdict class, not relabelled.",
    "H4 (cost): the candidate atlas pays a bounded quality cost: chart count, duplicate vertices, distortion, coverage and density stay inside the frozen gates in the preregistration (derived from the dev ordinary run before the freeze), and atlas build / total bake wall time and peak RSS stay inside the frozen overhead gates.",
    "H5 (float32): on the retained meshes the candidate's emitted float32 layouts are overlap-free and the overlay post-pack safety net never fires (candidate charting inversionSplits stay at the baseline value on dev ordinary); near-touching synthetic geometry can still flip under quantisation in principle, which is why validateAtlas tests the emitted float32 coordinates exactly and the builder re-tests after packing.",
]


def build_prereg(base_exe: Path, cand_exe: Path, ply_thin: Path, gates_path: Path):
    thin_hash = sha256_file(ply_thin.resolve())
    gates = load_json(gates_path.resolve())
    return {
        "initiative": "W104 isolated CPU atlas correctness experiment (within-chart UV overlap)",
        "rulesVersion": RULES_VERSION,
        "atlasSize": ATLAS_SIZE,
        "hypotheses": HYPOTHESES,
        "gates": gates,
        "gatesFile": str(gates_path.resolve()),
        "expectedPlySha256": EXPECTED_PLY_SHA256,
        "thinGapPlySha256AtFreeze": thin_hash,
        "thinGapHashMatchesExpected": thin_hash == EXPECTED_PLY_SHA256["thin-gap"],
        "confirmation": {
            "description": "exactly one paired confirmation on the disjoint thin-gap PLY: one bake launch of each frozen executable at atlas 1024 with the frozen fresh-camera recipe built into w104_probe.cpp, then the independent Fraction oracle and the frozen gates above",
            "baseCommand": "w104_probe_base.exe bake <thin-gap PLY> base-bake.json 1024",
            "candidateCommand": "w104_probe_cand.exe bake <thin-gap PLY> cand-bake.json 1024",
            "launches": 2,
            "note": "two executable launches, one dataset: the baseline launch is the paired control, not a second confirmation sample",
        },
        "files": freeze_file_list(base_exe, cand_exe, ply_thin, gates_path),
    }


def verify_prereg(prereg):
    mismatches = []
    for entry in prereg.get("files", []):
        p = Path(entry["path"])
        if not p.is_file():
            mismatches.append(f"MISSING {entry['path']}")
            continue
        actual = sha256_file(p)
        if actual != entry["sha256"]:
            mismatches.append(f"HASH {entry['path']}: expected {entry['sha256']} got {actual}")
    thin = EXPECTED_PLY_SHA256["thin-gap"]
    for entry in prereg.get("files", []):
        if entry["label"].startswith("thin-gap PLY") and entry["sha256"] != thin:
            mismatches.append(f"PLY hash {entry['sha256']} != expected {thin}")
    return (not mismatches), mismatches


def apply_gates(comp, gates):
    checks = bake_basic_checks(comp)
    mb = comp["base"]["metrics"]
    mc = comp["candidate"]["metrics"]
    sb = comp["base"]["summary"]
    sc = comp["candidate"]["summary"]
    r = comp["ratios"]

    def record(rule, passed, detail):
        checks.append({"rule": rule, "pass": bool(passed), "detail": detail})

    def gate(key):
        return gates[key]

    record("G1 baseline confirmation atlas exhibits the defect (oracle pairs >= gate)",
           comp["base"]["oracle"]["pairCount"] >= gate("baseOraclePairsMin"),
           f"base={comp['base']['oracle']['pairCount']} gate={gate('baseOraclePairsMin')}")
    record("G2 candidate leaked texels == 0 (zero gate preserved)",
           mc["leakedTexels"] <= gate("candidateLeakedMax"),
           f"cand={mc['leakedTexels']} gate={gate('candidateLeakedMax')}")
    record("G3 candidate leaked-from-occlusion == 0",
           mc["leakedTexelsFromOcclusion"] <= gate("candidateLeakedFromOcclusionMax"),
           f"cand={mc['leakedTexelsFromOcclusion']} gate={gate('candidateLeakedFromOcclusionMax')}")
    record("G4 chart-count ratio within gate",
           r["charts"] is not None and r["charts"] <= gate("chartCountRatioMax"),
           f"ratio={r['charts']} base={sb['charts']} cand={sc['charts']} gate={gate('chartCountRatioMax')}")
    record("G5 duplicate-vertex ratio within gate",
           (sb["duplicateVertices"] == 0 and sc["duplicateVertices"] == 0) or
           (r["duplicateVertices"] is not None and r["duplicateVertices"] <= gate("duplicateVerticesRatioMax")),
           f"ratio={r['duplicateVertices']} base={sb['duplicateVertices']} cand={sc['duplicateVertices']} gate={gate('duplicateVerticesRatioMax')}")
    record("G6 candidate maxDistortion within gate",
           sc["maxDistortion"] is not None and sc["maxDistortion"] <= gate("candidateMaxDistortionMax"),
           f"cand={sc['maxDistortion']} base={sb['maxDistortion']} gate={gate('candidateMaxDistortionMax')}")
    record("G7 density (texelsPerUnit) ratio within gate",
           r["texelsPerUnit"] is not None and r["texelsPerUnit"] >= gate("densityRatioMin"),
           f"ratio={r['texelsPerUnit']} gate={gate('densityRatioMin')}")
    record("G8 coverage ratio within gate",
           r["coverage"] is not None and r["coverage"] >= gate("coverageRatioMin"),
           f"ratio={r['coverage']} gate={gate('coverageRatioMin')}")
    record("G9 atlas build wall-time ratio within gate (probe-internal)",
           r["atlasBuildMs"] is not None and r["atlasBuildMs"] <= gate("atlasBuildMsRatioMax"),
           f"ratio={r['atlasBuildMs']} base={comp['base'].get('atlasBuildMs')} cand={comp['candidate'].get('atlasBuildMs')} gate={gate('atlasBuildMsRatioMax')}")
    record("G10 total bake+evaluate wall-time ratio within gate (probe-internal)",
           r["totalMs"] is not None and r["totalMs"] <= gate("totalMsRatioMax"),
           f"ratio={r['totalMs']} gate={gate('totalMsRatioMax')}")
    record("G11 peak RSS delta within gate",
           comp["candidate"].get("peakRssMb") is not None and comp["base"].get("peakRssMb") is not None
           and (comp["candidate"]["peakRssMb"] - comp["base"]["peakRssMb"]) <= gate("peakRssMbDeltaMax"),
           f"base={comp['base'].get('peakRssMb')} cand={comp['candidate'].get('peakRssMb')} gate={gate('peakRssMbDeltaMax')}")
    return checks


def mode_freeze(args):
    root, base_exe, cand_exe, ply, gates_path = (Path(args[0]), Path(args[1]), Path(args[2]),
                                                 Path(args[3]), Path(args[4]))
    prereg = build_prereg(base_exe, cand_exe, ply, gates_path)
    out = root / "preregistration.json"
    write_lf(out, json.dumps(prereg, indent=2) + "\n")
    print(f"freeze: {len(prereg['files'])} files -> {out} "
          f"(thinGapHashMatchesExpected={prereg['thinGapHashMatchesExpected']})")
    return 0 if prereg["thinGapHashMatchesExpected"] else 1


def mode_preflight(args):
    prereg = load_json(Path(args[0]))
    ok, mismatches = verify_prereg(prereg)
    if ok:
        print(f"preflight PASS ({len(prereg['files'])} files, zero launches)")
        return 0
    print("preflight FAIL (zero launches):")
    for m in mismatches:
        print(f"  {m}")
    return 2


def mode_confirm(args):
    prereg_path, base_exe, cand_exe, ply, results_dir = (Path(args[0]), Path(args[1]),
                                                         Path(args[2]), Path(args[3]),
                                                         Path(args[4]))
    results_dir.mkdir(parents=True, exist_ok=True)
    prereg = load_json(prereg_path)
    ok, mismatches = verify_prereg(prereg)
    if not ok:
        print("confirm ABORTED by internal preflight (zero launches):")
        for m in mismatches:
            print(f"  {m}")
        return 2
    print(f"internal preflight PASS ({len(prereg['files'])} files); launching paired confirmation once")
    gates = prereg["gates"]
    logs = []
    outputs = {}
    for tag, exe in (("base", base_exe), ("candidate", cand_exe)):
        out_json = results_dir / f"{tag}-bake.json"
        cmd = [str(exe.resolve()), "bake", str(ply.resolve()), str(out_json), str(ATLAS_SIZE)]
        t0 = time.perf_counter()
        proc = subprocess.run(cmd, capture_output=True, text=True)
        elapsed = time.perf_counter() - t0
        logs.append(f"[{tag}] rc={proc.returncode} wallSeconds={elapsed:.3f} cmd={' '.join(cmd)}\n"
                    f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}")
        if proc.returncode != 0:
            write_lf(results_dir / "confirm-probe.log", "\n".join(logs))
            print(f"confirm {tag} probe FAILED rc={proc.returncode} wall={elapsed:.3f}s (see confirm-probe.log)")
            return 1
        outputs[tag] = load_json(out_json)
        outputs[tag]["_wallSeconds"] = round(elapsed, 3)
    write_lf(results_dir / "confirm-probe.log", "\n".join(logs))
    write_lf(results_dir / "commands.txt",
             (f"python tools/w104_evaluate.py preflight {prereg_path}\n"
              f"python tools/w104_evaluate.py confirm {prereg_path} {base_exe} {cand_exe} {ply} {results_dir}\n"
              f"base: {' '.join([str(base_exe.resolve()), 'bake', str(ply.resolve()), 'base-bake.json', str(ATLAS_SIZE)])}\n"
              f"candidate: {' '.join([str(cand_exe.resolve()), 'bake', str(ply.resolve()), 'cand-bake.json', str(ATLAS_SIZE)])}\n"
              f"freeze rules: {RULES_VERSION}\n"))

    comp = bake_pair_payload(outputs["base"], outputs["candidate"])
    comp["base"]["wallSeconds"] = outputs["base"]["_wallSeconds"]
    comp["candidate"]["wallSeconds"] = outputs["candidate"]["_wallSeconds"]
    checks = apply_gates(comp, gates)
    comp["checks"] = checks
    comp["gates"] = gates
    comp["pass"] = all(c["pass"] for c in checks)
    comp["mode"] = "confirmation"
    comp["rulesVersion"] = RULES_VERSION
    # bake_pair_payload embedded the full layouts via compare_payloads ->
    # summaries only; drop nothing else large.
    write_lf(results_dir / "summary.json", json.dumps(comp, indent=2) + "\n")
    write_lf(results_dir / "preregistration.json", json.dumps(prereg, indent=2) + "\n")
    mb, mc = comp["base"]["metrics"], comp["candidate"]["metrics"]
    print(f"confirm: {'PASS' if comp['pass'] else 'FAIL'} "
          f"oracle base={comp['base']['oracle']['pairCount']} cand={comp['candidate']['oracle']['pairCount']} "
          f"leaked base={mb['leakedTexels']} cand={mc['leakedTexels']} "
          f"charts {comp['base']['summary']['charts']}->{comp['candidate']['summary']['charts']}")
    for c in checks:
        if not c["pass"]:
            print(f"  FAIL {c['rule']} :: {c['detail']}")

    members = ["base-bake.json", "candidate-bake.json", "commands.txt", "confirm-probe.log",
               "preregistration.json", "summary.json"]
    lines = []
    for name in members:
        lines.append(f"{sha256_file(results_dir / name)}  {name}")
    sums_path = results_dir / "SHA256SUMS"
    write_lf(sums_path, "\n".join(lines) + "\n")
    bad = []
    for line in lines:
        digest, name = line.split("  ", 1)
        if sha256_file(results_dir / name) != digest:
            bad.append(name)
    raw = sums_path.read_bytes()
    if bad or b"\r" in raw:
        print(f"finalization VERIFY FAILED bad={bad} crBytes={raw.count(bytes([13]))}")
        return 1
    print(f"finalization OK: {sums_path} ({len(members)} entries, 0 CR bytes, in-process verify clean)")
    return 0 if comp["pass"] else 1


def main(argv):
    if len(argv) < 2:
        print(__doc__)
        return 64
    mode, args = argv[1], argv[2:]
    if mode == "oracle-selftest" and len(args) == 0:
        return mode_oracle_selftest(args)
    if mode == "check-controls" and len(args) == 3:
        return mode_check_controls(args)
    if mode == "check-atlas" and len(args) == 2:
        return mode_check_atlas(args)
    if mode == "compare-atlas" and len(args) == 3:
        return mode_compare_atlas(args)
    if mode == "check-bake-pair" and len(args) == 3:
        return mode_check_bake_pair(args)
    if mode == "trace" and len(args) >= 2:
        return mode_trace(args)
    if mode == "freeze" and len(args) == 5:
        return mode_freeze(args)
    if mode == "preflight" and len(args) == 1:
        return mode_preflight(args)
    if mode == "confirm" and len(args) == 5:
        return mode_confirm(args)
    print(__doc__)
    return 64


if __name__ == "__main__":
    sys.exit(main(sys.argv))
