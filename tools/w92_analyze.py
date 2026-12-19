#!/usr/bin/env python3
"""W92 independent baseline-vs-candidate GLB analyzer (evaluation only).

Parses, from scratch and with no production code (parsers/predicates are
imported BY REFERENCE from tools/w91_analyze.py, unedited):
  * the input PLY and the W92 probe JSON (raw/oriented facts, atlas chain,
    flippedFaceMask per source face, baseline/candidate outcomes),
  * the packed baseline GLB (production exportGlbChecked) and the packed
    candidate GLB (isolated w92 overlay + unchanged writeGlb),
  * both Blender import dumps (tools/w91_blender_check.py).

Corrected W91 gates implemented here:
  * GLB-vs-atlas comparison applies the production slot swap (corners
    1<->2) to atlas triangles of flipped source faces before comparing.
  * Native validateGlb expectations are computed precisely from the
    full scan: ok iff no nondegenerate sum-failing slot exists among the
    first 64 slots; otherwise the exact winding error for the first such
    slot. The validator's first-64 blind spot is reported explicitly.
  * Both predicates (strict sum, Blender majority) are evaluated on a
    matched nondegenerate denominator (slots nondegenerate in BOTH
    packed GLBs) for baseline and candidate alike, plus the W91 common
    denominator (raw+oriented+GLB nondegenerate, Blender-matched,
    Blender area > 1e-12) for preserved baseline attribution.

Usage:
  python tools/w92_analyze.py --label N --ply P --probe J \
      --baseline-glb B --candidate-glb C \
      --baseline-blender BB --candidate-blender CB --json OUT \
      [--watch-faces 0,2,3]
"""

import argparse
import json
import math
import sys
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w91_analyze import (  # noqa: E402  (reused by reference, unedited)
    _apply, classify_primary, edge_audit, fit_axis_transform, load_json_strict,
    parse_glb, parse_ply, weld_by_position,
)


# --------------------------------------------------------------------------
# Vectorized slot scans (same arithmetic order as w91_analyze.face_predicate)
# --------------------------------------------------------------------------

def scan_triangles(pos_tri, nor_tri):
    """pos_tri/nor_tri: (N,3,3). Returns packed-precision predicate arrays."""
    p = np.asarray(pos_tri, dtype=np.float64)
    n = np.asarray(nor_tri, dtype=np.float64)
    if len(p) == 0:
        z = np.zeros((0, 3))
        return {"cross": z, "area2": np.zeros(0), "nondeg": np.zeros(0, bool),
                "gu": z, "dots": z, "sum": np.zeros(0), "agree": np.zeros(0, int)}
    e1 = p[:, 1] - p[:, 0]
    e2 = p[:, 2] - p[:, 0]
    cross = np.cross(e1, e2)
    area2 = np.linalg.norm(cross, axis=1)
    nondeg = area2 > 0.0
    gu = np.zeros_like(cross)
    gu[nondeg] = cross[nondeg] / area2[nondeg, None]
    dots = np.einsum("ij,ikj->ik", gu, n)
    return {"cross": cross, "area2": area2, "nondeg": nondeg, "gu": gu,
            "dots": dots, "sum": np.sum(dots, axis=1),
            "agree": np.sum(dots > 0.0, axis=1)}


def scan_glb(path):
    glb = parse_glb(path)
    if len(glb["prims"]) != 1:
        raise ValueError(f"expected 1 GLB primitive in {path}, got {len(glb['prims'])}")
    prim = glb["prims"][0]
    gpos = np.ascontiguousarray(prim["attributes"]["POSITION"], dtype=np.float32)
    gnor = np.ascontiguousarray(prim["attributes"]["NORMAL"], dtype=np.float32)
    guv = np.ascontiguousarray(prim["attributes"]["TEXCOORD_0"], dtype=np.float32)
    gidx = prim["indices"].astype(np.int64).reshape(-1, 3)
    scan = scan_triangles(gpos[gidx], gnor[gidx])
    maj_fail = scan["nondeg"] & (scan["agree"] < 2)
    sum_fail = scan["nondeg"] & ~(scan["sum"] > 0.0)
    acc_idx = glb["json"]["meshes"][0]["primitives"][0].get("indices")
    comp = None
    if acc_idx is not None:
        comp = glb["json"]["accessors"][acc_idx]["componentType"]
    return {"glb": glb, "pos": gpos, "nor": gnor, "uv": guv, "idx": gidx,
            "scan": scan, "majFail": maj_fail, "sumFail": sum_fail,
            "failing": maj_fail | sum_fail, "indexComponentType": comp}


def first64_sum_failure(scan):
    n = min(64, len(scan["sum"]))
    for i in range(n):
        if scan["nondeg"][i] and not (scan["sum"][i] > 0.0):
            return i
    return None


def expected_validation(scan):
    bad = first64_sum_failure(scan)
    if bad is None:
        return {"ok": True, "errors": []}
    return {"ok": False,
            "errors": [f"triangle {bad} winds against its vertex normals"]}


def sensitivity(dots, sums):
    if dots is None or len(dots) == 0:
        return np.zeros(0, bool)
    return (np.min(np.abs(dots), axis=1) <= 1e-6) | (np.abs(sums) <= 1e-6)


# --------------------------------------------------------------------------
# Blender dump analysis for one GLB (baseline or candidate)
# --------------------------------------------------------------------------

def analyze_blender_side(data, blender_path):
    glb = data["glb"]
    gpos, gnor, guv, gidx = data["pos"], data["nor"], data["uv"], data["idx"]
    blender = load_json_strict(blender_path)
    b_objs = [o for o in blender["objects"] if o.get("type") == "MESH"]
    if len(b_objs) != 1:
        raise ValueError(f"expected 1 Blender mesh object, got {len(b_objs)}")
    bobj = b_objs[0]
    bpos = np.asarray(bobj["positions"], dtype=np.float64)
    b_loop_nor = np.asarray(bobj["loop_normal"], dtype=np.float64)
    b_loop_uv = (np.asarray(bobj["loop_uv"], dtype=np.float64)
                 if bobj["loop_uv"] else np.zeros((0, 2)))
    b_polys = bobj["polygons_detail"]
    S = len(gidx)
    P = len(b_polys)

    fit = fit_axis_transform(gpos, gnor, gidx, guv, bpos, b_polys,
                             b_loop_nor.tolist(), b_loop_uv.tolist())
    best = fit["best"]
    fit_ok = best is not None and fit["samples"] > 0 and best["posMatch"] == fit["samples"]
    if fit_ok:
        mat = np.asarray(best["matrix"], dtype=np.float64)
        det = int(best["det"])
    else:
        mat = np.eye(3)
        det = 1
    inv_mat = mat.T

    # Per-polygon corner positions transformed back to the glTF frame.
    poly_verts = np.array([p["vertices"] for p in b_polys], dtype=np.int64) if P else np.zeros((0, 3), int)
    poly_loops = np.array([p["loop_indices"] for p in b_polys], dtype=np.int64) if P else np.zeros((0, 3), int)
    if P and poly_verts.shape[1] == 3:
        btri_local = bpos[poly_verts]
        btri_glb = _apply(inv_mat, btri_local.reshape(-1, 3)).reshape(P, 3, 3).astype("<f4")
    else:
        btri_glb = np.zeros((P, 3, 3), dtype="<f4")
    gtri_pos = gpos[gidx] if S else np.zeros((0, 3, 3), dtype=np.float32)
    n_cmp = min(S, P)
    if n_cmp and btri_glb.shape[1] == 3 and gtri_pos.shape[1] == 3:
        order_match = int(np.sum(np.all(btri_glb[:n_cmp].view(np.uint32) ==
                                        gtri_pos[:n_cmp].view(np.uint32), axis=(1, 2))))
    else:
        order_match = 0

    blender_slot = {}
    ambiguous = 0
    if P == S and order_match == S:
        for pi in range(P):
            blender_slot[pi] = pi
    else:
        slot_by_key = {}
        for s in range(S):
            key = tuple(gtri_pos[s, k].tobytes() for k in range(3))
            slot_by_key.setdefault(key, []).append(s)
        for pi in range(P):
            if btri_glb.shape[1] != 3:
                continue
            key = tuple(btri_glb[pi, k].tobytes() for k in range(3))
            cands = slot_by_key.get(key, [])
            if len(cands) == 1:
                blender_slot[pi] = cands[0]
            elif len(cands) > 1:
                ambiguous += 1
                if pi in cands:
                    blender_slot[pi] = pi
    slot_to_poly = {}
    for pi, s in blender_slot.items():
        slot_to_poly.setdefault(s, pi)

    poly_dots = np.full((P, 3), np.nan)
    poly_area = np.zeros(P)
    poly_normal = np.zeros((P, 3))
    for pi, poly in enumerate(b_polys):
        if len(poly.get("dots", [])) == 3:
            poly_dots[pi] = poly["dots"]
        poly_area[pi] = poly.get("area", 0.0)
        poly_normal[pi] = poly.get("normal", [0.0, 0.0, 0.0])

    # Per-slot arrays (indexed by GLB slot, NaN/unmatched where absent).
    slot_dots = np.full((S, 3), np.nan)
    slot_area = np.zeros(S)
    slot_loop_maxdiff = np.full(S, np.nan)
    if P and poly_loops.shape[1] == 3 and len(b_loop_nor):
        loop_nor_local = b_loop_nor[poly_loops]                      # (P,3,3)
        loop_nor_glb = _apply(inv_mat, loop_nor_local.reshape(-1, 3)).reshape(P, 3, 3)
        exp_nor = gnor[gidx].astype(np.float64) if S else np.zeros((0, 3, 3))
        for pi, s in blender_slot.items():
            slot_dots[s] = poly_dots[pi]
            slot_area[s] = poly_area[pi]
            slot_loop_maxdiff[s] = float(np.max(np.abs(loop_nor_glb[pi] - exp_nor[s])))

    scan = data["scan"]
    matched = np.zeros(S, bool)
    for s in slot_to_poly:
        matched[s] = True
    denom = matched & scan["nondeg"] & (slot_area > 1e-12)
    blender_agree = np.sum(slot_dots > 0.0, axis=1)
    blender_sum = np.nansum(slot_dots, axis=1)
    maj_fail_slots = [int(s) for s in np.nonzero(denom & (blender_agree < 2))[0]]
    sum_fail_slots = [int(s) for s in np.nonzero(denom & ~(blender_sum > 0.0))[0]]
    return {
        "fitSamples": fit["samples"], "fitPosMatch": (best["posMatch"] if best else 0),
        "fitOk": bool(fit_ok), "determinant": det, "matrix": mat.tolist(),
        "blenderPolygons": P, "glbSlots": S, "matchedPolygons": len(blender_slot),
        "matchedSlots": int(np.sum(matched)), "orderMatches": order_match,
        "ambiguousKeys": ambiguous,
        "denominator": int(np.sum(denom)),
        "majorityFail": len(maj_fail_slots), "sumFail": len(sum_fail_slots),
        "majorityFailSlots": maj_fail_slots, "sumFailSlots": sum_fail_slots,
        "maxLoopMaxDiffMatched": (float(np.nanmax(slot_loop_maxdiff))
                                  if np.any(~np.isnan(slot_loop_maxdiff)) else 0.0),
        "_slotDots": slot_dots, "_slotArea": slot_area,
        "_slotToPoly": slot_to_poly, "_polyNormal": poly_normal,
        "_polyArea": poly_area, "_matched": matched,
        "_slotLoopMaxDiff": slot_loop_maxdiff,
    }


def public_blender(summary):
    return {k: v for k, v in summary.items() if not k.startswith("_")}


# --------------------------------------------------------------------------
# Main pair analysis
# --------------------------------------------------------------------------

def analyze_pair(label, ply_path, probe_path, baseline_glb_path, candidate_glb_path,
                 baseline_blender_path, candidate_blender_path, watch_faces=()):
    probe = load_json_strict(probe_path)
    ply_pos, ply_nor, ply_faces = parse_ply(ply_path)
    base = scan_glb(baseline_glb_path)
    cand = scan_glb(candidate_glb_path)
    scan_b, scan_c = base["scan"], cand["scan"]
    Sb, Sc = len(base["idx"]), len(cand["idx"])

    pverts = probe["vertices"]
    probe_pos = np.array([v["p"] for v in pverts], dtype=np.float64)
    probe_raw_nor = np.array([v["rawN"] for v in pverts], dtype=np.float64)
    probe_ori_nor = np.array([v["oriN"] for v in pverts], dtype=np.float64)
    probe_faces = probe["faces"]
    atlas_tris = probe["atlasTriangles"]
    chart_tris = probe["chartTriangles"]
    atlas_verts = probe["atlasVertices"]

    summary = {"label": label, "ply": str(ply_path), "probe": str(probe_path),
               "errors": []}
    summary["probeVsPly"] = {
        "vertices": len(pverts), "plyVertices": int(len(ply_pos)),
        "maxPosDiff": float(np.max(np.abs(probe_pos - ply_pos.astype(np.float64))))
        if len(pverts) == len(ply_pos) and len(pverts) else None,
        "maxRawNorDiff": float(np.max(np.abs(probe_raw_nor - ply_nor.astype(np.float64))))
        if len(pverts) == len(ply_pos) and len(pverts) else None,
        "facesEqual": all(tuple(f["raw"]) == tuple(ply_faces[i])
                          for i, f in enumerate(probe_faces))
        if len(probe_faces) == len(ply_faces) else False,
    }
    summary["probeMeta"] = {
        "raw": probe["raw"], "orientation": probe["orientation"],
        "atlas": {k: probe["atlas"][k] for k in
                  ("width", "height", "vertices", "triangles", "duplicateVertices",
                   "charts", "texelsPerUnit", "valid")},
        "options": probe["options"], "timings": probe["timings"],
        "baseline": probe["baseline"], "candidate": probe["candidate"],
        "candidateOutcome": probe.get("candidateOutcome", {}),
        "callerUnchanged": probe.get("callerUnchanged", {}),
        "overlayStats": {k: v for k, v in probe.get("overlay", {}).items() if k != "splits"},
    }
    def glb_info(data, path):
        return {"path": str(path), "bytes": data["glb"]["bytes"],
                "sha256": data["glb"]["sha256"], "vertices": int(len(data["pos"])),
                "triangles": int(len(data["idx"])),
                "pngSha256": data["glb"]["images"][0]["sha256"] if data["glb"]["images"] else None,
                "pngBytes": data["glb"]["images"][0]["bytes"] if data["glb"]["images"] else 0,
                "indexComponentType": data["indexComponentType"],
                "indicesUint16": data["indexComponentType"] == 5123}
    summary["glbBaseline"] = glb_info(base, baseline_glb_path)
    summary["glbCandidate"] = glb_info(cand, candidate_glb_path)

    # --- slot -> source face chain, corrected expected atlas order
    slot_of_face = {}
    for slot, src in enumerate(chart_tris):
        slot_of_face.setdefault(int(src), []).append(slot)
    summary["slotCountsPerFace"] = dict(Counter(len(v) for v in slot_of_face.values()))
    summary["slotsPerFaceAllOne"] = all(len(v) == 1 for v in slot_of_face.values()) \
        and len(slot_of_face) == len(probe_faces)
    src_counter = Counter(int(av["src"]) for av in atlas_verts)
    summary["atlasDuplicatedSourceVertices"] = \
        sum(1 for c in src_counter.values() if c > 1)
    flipped_by_face = {i: bool(f["flipped"]) for i, f in enumerate(probe_faces)}
    # Expected (post-swap) atlas vertex index per slot corner.
    exp_atlas = []
    for slot, stri in enumerate(atlas_tris):
        src = int(chart_tris[slot]) if slot < len(chart_tris) else -1
        if src >= 0 and flipped_by_face.get(src, False) and len(stri) == 3:
            exp_atlas.append([stri[0], stri[2], stri[1]])
        else:
            exp_atlas.append(list(stri))
    exp_atlas = np.array(exp_atlas, dtype=np.int64) if exp_atlas else np.zeros((0, 3), int)
    atlas_src = np.array([int(av["src"]) for av in atlas_verts], dtype=np.int64)
    atlas_uv = np.array([[av["uv"][0], av["uv"][1]] for av in atlas_verts], dtype=np.float64) \
        if atlas_verts else np.zeros((0, 2))

    def u32(arr):
        return np.ascontiguousarray(arr, dtype="<f4").view(np.uint32)

    # Baseline GLB vs corrected atlas (positions/UV/normals byte-exact).
    ori_norm_len = np.linalg.norm(probe_ori_nor, axis=1)
    exp_nor_src = np.zeros_like(probe_ori_nor)
    nz = ori_norm_len > 0
    exp_nor_src[nz] = probe_ori_nor[nz] / ori_norm_len[nz, None]
    exp_nor_src_f32 = exp_nor_src.astype("<f4")
    base_atlas = {"slotsChecked": 0, "positionByteMismatches": None,
                  "uvByteMismatches": None, "normalByteMismatches": None}
    cand_atlas = {"slotsChecked": 0, "positionByteMismatches": None,
                  "uvByteMismatches": None, "normalByteMismatchesVsExpected": None}
    split_set = set()
    expected_splits = []
    exp_cand_nor = None
    src_per_corner = None
    if len(exp_atlas) and Sb == len(exp_atlas) and Sc == len(exp_atlas):
        base_atlas["slotsChecked"] = Sb
        cand_atlas["slotsChecked"] = Sc
        src_per_corner = atlas_src[exp_atlas]                       # (S,3)
        exp_pos = probe_pos[src_per_corner].astype("<f4")
        exp_uv = atlas_uv[exp_atlas].astype("<f4")
        exp_nor_base = exp_nor_src_f32[src_per_corner]              # (S,3,3)
        bpos_tri = base["pos"][base["idx"]]
        cpos_tri = cand["pos"][cand["idx"]]
        buv_tri = base["uv"][base["idx"]]
        cuv_tri = cand["uv"][cand["idx"]]
        bnor_tri = base["nor"][base["idx"]]
        cnor_tri = cand["nor"][cand["idx"]]
        base_atlas["positionByteMismatches"] = int(np.sum(u32(bpos_tri) != u32(exp_pos)))
        base_atlas["uvByteMismatches"] = int(np.sum(u32(buv_tri) != u32(exp_uv)))
        base_atlas["normalByteMismatches"] = int(np.sum(u32(bnor_tri) != u32(exp_nor_base)))
        cand_atlas["positionByteMismatches"] = int(np.sum(u32(cpos_tri) != u32(exp_pos)))
        cand_atlas["uvByteMismatches"] = int(np.sum(u32(cuv_tri) != u32(exp_uv)))

        # Independent expected splits from the baseline packed scan.
        fail_b = base["failing"]
        for slot in np.nonzero(fail_b)[0]:
            for corner in range(3):
                if not (scan_b["dots"][slot, corner] > 0.0):
                    expected_splits.append([int(slot), int(corner)])
                    split_set.add((int(slot), int(corner)))
        # Writer-mimicking candidate normals for split corners: gu
        # renormalized in double, then cast to float32.
        exp_cand_nor = exp_nor_base.copy()
        for slot, corner in expected_splits:
            gu = scan_b["gu"][slot].copy()
            ln = float(np.linalg.norm(gu))
            if ln > 0:
                gu = gu / ln
            exp_cand_nor[slot, corner] = gu.astype("<f4")
        cand_atlas["normalByteMismatchesVsExpected"] = int(
            np.sum(u32(cnor_tri) != u32(exp_cand_nor)))

        summary["perCorner"] = {
            "positionByteMismatches": int(np.sum(u32(bpos_tri) != u32(cpos_tri))),
            "uvByteMismatches": int(np.sum(u32(buv_tri) != u32(cuv_tri))),
            "pngEqual": summary["glbBaseline"]["pngSha256"] ==
                        summary["glbCandidate"]["pngSha256"],
            "pngShaBaseline": summary["glbBaseline"]["pngSha256"],
            "pngShaCandidate": summary["glbCandidate"]["pngSha256"],
        }
        # Unaffected normals: candidate bytes must equal baseline bytes.
        mask_split = np.zeros((Sb, 3), bool)
        for slot, corner in expected_splits:
            mask_split[slot, corner] = True
        nor_diff = u32(bnor_tri) != u32(cnor_tri)
        summary["unaffectedNormals"] = {
            "checkedCorners": int(np.sum(~mask_split)),
            "mismatchCount": int(np.sum(nor_diff & ~mask_split[:, :, None])),
        }
        summary["splitNormals"] = {
            "checkedSplits": int(np.sum(mask_split)),
            "mismatchVsGeoFloat32": int(np.sum((u32(cnor_tri) != u32(exp_cand_nor)) &
                                                mask_split[:, :, None]))
            if exp_cand_nor is not None else None,
        }
    else:
        summary["errors"].append(
            f"slot/atlas count mismatch slots={Sb}/{Sc} atlasSlots={len(exp_atlas)}")
        summary["perCorner"] = {"positionByteMismatches": None, "uvByteMismatches": None,
                                "pngEqual": False}
        summary["unaffectedNormals"] = {"checkedCorners": 0, "mismatchCount": None}
        summary["splitNormals"] = {"checkedSplits": 0, "mismatchVsGeoFloat32": None}
        fail_b = base["failing"]
        for slot in np.nonzero(fail_b)[0]:
            for corner in range(3):
                if not (scan_b["dots"][slot, corner] > 0.0):
                    expected_splits.append([int(slot), int(corner)])
                    split_set.add((int(slot), int(corner)))
    summary["baselineAtlasBytesCorrected"] = base_atlas
    summary["candidateAtlasBytes"] = cand_atlas

    # --- splits comparison (probe vs independent expectation)
    probe_splits = probe.get("overlay", {}).get("splits", []) or []
    probe_split_set = {(int(s["slot"]), int(s["corner"])) for s in probe_splits}
    dot_diffs = []
    for s in probe_splits:
        slot, corner = int(s["slot"]), int(s["corner"])
        if 0 <= slot < Sb:
            dot_diffs.append(abs(float(s["originalDot"]) - float(scan_b["dots"][slot, corner])))
    ov = probe.get("overlay", {})
    summary["splitsComparison"] = {
        "probeCount": len(probe_splits), "expectedCount": len(expected_splits),
        "setsEqual": probe_split_set == split_set,
        "missingFromProbe": sorted([list(x) for x in (split_set - probe_split_set)])[:20],
        "extraInProbe": sorted([list(x) for x in (probe_split_set - split_set)])[:20],
        "maxProbeDotDiff": max(dot_diffs) if dot_diffs else 0.0,
        "probeStats": {k: ov.get(k) for k in
                       ("slotsTotal", "degenerateSlots", "invalidSlots", "failingSlots",
                        "failingMajority", "failingSum", "failingBoth",
                        "failingMajorityOnly", "failingSumOnly", "splitsCount")},
        "independentStats": {
            "slotsTotal": Sb,
            "degenerateSlots": int(np.sum(~scan_b["nondeg"])),
            "failingSlots": int(np.sum(base["failing"])),
            "failingMajority": int(np.sum(base["majFail"])),
            "failingSum": int(np.sum(base["sumFail"])),
            "failingBoth": int(np.sum(base["majFail"] & base["sumFail"])),
            "failingMajorityOnly": int(np.sum(base["majFail"] & ~base["sumFail"])),
            "failingSumOnly": int(np.sum(base["sumFail"] & ~base["majFail"])),
            "splitsCount": len(expected_splits),
        },
    }
    pc = summary["splitsComparison"]["probeStats"]
    ic = summary["splitsComparison"]["independentStats"]
    summary["splitsComparison"]["statsMatch"] = all(
        pc.get(k) == ic[k] for k in
        ("degenerateSlots", "failingSlots", "failingMajority", "failingSum",
         "failingBoth", "failingMajorityOnly", "failingSumOnly", "splitsCount"))

    # --- matched-denominator full scans
    both_nondeg = scan_b["nondeg"] & scan_c["nondeg"] if Sb == Sc else \
        np.zeros(0, bool)
    def scan_counts(scan, fail_maj, fail_sum, mask):
        idxs = np.nonzero(mask)[0]
        return {"n": int(len(idxs)),
                "majorityFail": int(np.sum(fail_maj[idxs])) if len(idxs) else 0,
                "sumFail": int(np.sum(fail_sum[idxs])) if len(idxs) else 0,
                "bothFail": int(np.sum(fail_maj[idxs] & fail_sum[idxs])) if len(idxs) else 0,
                "majorityOnlyFail": int(np.sum(fail_maj[idxs] & ~fail_sum[idxs])) if len(idxs) else 0,
                "sumOnlyFail": int(np.sum(fail_sum[idxs] & ~fail_maj[idxs])) if len(idxs) else 0,
                "failingSlots": [int(x) for x in idxs if (fail_maj[x] or fail_sum[x])][:1000],
                "failingCount": int(np.sum(fail_maj[idxs] | fail_sum[idxs])) if len(idxs) else 0}
    base_counts = scan_counts(scan_b, base["majFail"], base["sumFail"], both_nondeg)
    cand_counts = scan_counts(scan_c, cand["majFail"], cand["sumFail"], both_nondeg)
    base_fail_slots = [int(x) for x in np.nonzero(both_nondeg & base["failing"])[0]] \
        if Sb == Sc else []
    cand_fail_slots = [int(x) for x in np.nonzero(both_nondeg & cand["failing"])[0]] \
        if Sb == Sc else []
    summary["scans"] = {
        "matchedNondegenerate": int(np.sum(both_nondeg)),
        "baselineNondegenerate": int(np.sum(scan_b["nondeg"])),
        "candidateNondegenerate": int(np.sum(scan_c["nondeg"])),
        "baseline": base_counts, "candidate": cand_counts,
        "baselineFailingSlots": base_fail_slots,
        "candidateFailingSlots": cand_fail_slots,
        "baselineFailingAllAtOrAfter64": bool(base_fail_slots) and min(base_fail_slots) >= 64,
        "baselineFirst64SumFailSlot": first64_sum_failure(scan_b),
        "candidateFirst64SumFailSlot": first64_sum_failure(scan_c),
    }
    summary["expectedNativeValidation"] = {
        "baseline": expected_validation(scan_b),
        "candidate": expected_validation(scan_c),
    }

    # --- sizes
    def index_width(comp):
        return 4 if comp == 5125 else 2
    base_idx_bytes = Sb * 3 * index_width(base["indexComponentType"])
    cand_idx_bytes = Sc * 3 * index_width(cand["indexComponentType"])
    vertex_delta = int(len(cand["pos"]) - len(base["pos"]))
    core_delta = 32 * vertex_delta + (cand_idx_bytes - base_idx_bytes)
    summary["sizes"] = {
        "baselineBytes": summary["glbBaseline"]["bytes"],
        "candidateBytes": summary["glbCandidate"]["bytes"],
        "byteDelta": summary["glbCandidate"]["bytes"] - summary["glbBaseline"]["bytes"],
        "vertexDelta": vertex_delta, "splitsCount": len(expected_splits),
        "indexWidthDeltaBytes": cand_idx_bytes - base_idx_bytes,
        "coreDeltaBytes": core_delta,
        "byteParity": summary["glbBaseline"]["sha256"] == summary["glbCandidate"]["sha256"],
    }

    # --- welded topology
    if Sb == Sc:
        weld_b, _ = weld_by_position(base["pos"])
        weld_c, _ = weld_by_position(cand["pos"])
        tri_w_b = weld_b[base["idx"]]
        tri_w_c = weld_c[cand["idx"]]
        mismatch_slots = int(np.sum(np.any(tri_w_b != tri_w_c, axis=1)))
        audit_b = edge_audit(tri_w_b)
        audit_c = edge_audit(tri_w_c)
        def audit_public(a):
            return {k: v for k, v in a.items() if k != "badFacesProduction"}
        summary["welded"] = {
            "triplesMismatchSlots": mismatch_slots,
            "baselineAudit": audit_public(audit_b),
            "candidateAudit": audit_public(audit_c),
            "auditsEqual": audit_public(audit_b) == audit_public(audit_c),
        }
    else:
        summary["welded"] = {"triplesMismatchSlots": None, "auditsEqual": False}
        summary["errors"].append("slot count mismatch prevents welded comparison")

    # --- Blender sides
    bb = analyze_blender_side(base, baseline_blender_path)
    bc = analyze_blender_side(cand, candidate_blender_path)
    summary["blenderBaseline"] = public_blender(bb)
    summary["blenderCandidate"] = public_blender(bc)
    if not bb["fitOk"]:
        summary["errors"].append("baseline Blender axis fit failed")
    if not bc["fitOk"]:
        summary["errors"].append("candidate Blender axis fit failed")

    # Candidate material flips outside the candidate sensitive tier.
    cand_sensitive_slots = sensitivity(scan_c["dots"], scan_c["sum"]) & scan_c["nondeg"]
    cand_blender_dots = bc["_slotDots"]
    material_outside = []
    if Sc:
        for s in np.nonzero(bc["_matched"] & scan_c["nondeg"] &
                            (bc["_slotArea"] > 1e-12))[0]:
            bd = cand_blender_dots[s]
            if np.any(np.isnan(bd)):
                continue
            gd = scan_c["dots"][s]
            if any((bd[k] > 0.0) != (gd[k] > 0.0) for k in range(3)) \
                    and not cand_sensitive_slots[s]:
                material_outside.append(int(s))
    summary["candidateSensitiveSlots"] = [int(x) for x in np.nonzero(cand_sensitive_slots)[0]]
    summary["baselineSensitiveSlots"] = [int(x) for x in np.nonzero(
        sensitivity(scan_b["dots"], scan_b["sum"]) & scan_b["nondeg"])[0]] if Sb else []
    summary["candidateBlenderMaterialOutsideSensitive"] = material_outside
    summary["candidateBlenderMajFailSlots"] = bc["majorityFailSlots"]
    summary["baselineBlenderMajFailSlots"] = bb["majorityFailSlots"]

    # --- W91 attribution on the baseline (common denominator)
    F = len(probe_faces)
    raw_tri = np.array([f["raw"] for f in probe_faces], dtype=np.int64) if F else np.zeros((0, 3), int)
    ori_tri = np.array([f["ori"] for f in probe_faces], dtype=np.int64) if F else np.zeros((0, 3), int)
    if F:
        scan_raw = scan_triangles(probe_pos[raw_tri], probe_raw_nor[raw_tri])
        scan_ori = scan_triangles(probe_pos[ori_tri], probe_ori_nor[ori_tri])
    else:
        scan_raw = scan_ori = scan_triangles(np.zeros((0, 3, 3)), np.zeros((0, 3, 3)))
    slot_of_face_arr = np.full(F, -1, dtype=np.int64)
    for face, slots in slot_of_face.items():
        if len(slots) == 1 and 0 <= face < F:
            slot_of_face_arr[face] = slots[0]
    has_slot = slot_of_face_arr >= 0
    glb_dots_face = np.full((F, 3), np.nan)
    glb_maj_face = np.zeros(F, bool)
    glb_sum_face = np.zeros(F, bool)
    if np.any(has_slot):
        sl = slot_of_face_arr[has_slot]
        glb_dots_face[has_slot] = scan_b["dots"][sl]
        glb_maj_face[has_slot] = scan_b["agree"][sl] >= 2
        glb_sum_face[has_slot] = scan_b["sum"][sl] > 0.0
    bb_dots_face = np.full((F, 3), np.nan)
    bb_area_face = np.zeros(F)
    if np.any(has_slot):
        sl = slot_of_face_arr[has_slot]
        bb_dots_face[has_slot] = bb["_slotDots"][sl]
        bb_area_face[has_slot] = bb["_slotArea"][sl]
    common = (scan_raw["nondeg"] & scan_ori["nondeg"] &
              (has_slot & scan_b["nondeg"][np.clip(slot_of_face_arr, 0, max(Sb - 1, 0))])
              if Sb else np.zeros(F, bool))
    common = common & ~np.isnan(bb_dots_face[:, 0]) & (bb_area_face > 1e-12)
    def rep_counts(pass_maj, pass_sum, mask):
        return {"n": int(np.sum(mask)),
                "majorityFail": int(np.sum(mask & ~pass_maj)),
                "sumFail": int(np.sum(mask & ~pass_sum))}
    sensitive_face = np.zeros(F, bool)
    sensitive_face[common] = (np.min(np.abs(glb_dots_face[common]), axis=1) <= 1e-6) | \
        (np.abs(np.sum(glb_dots_face[common], axis=1)) <= 1e-6)
    loop_div_face = np.zeros(F, bool)
    if np.any(common):
        loop_div_face[common] = np.any((bb_dots_face[common] > 0.0) !=
                                       (glb_dots_face[common] > 0.0), axis=1)
    mat_b = np.asarray(bb["matrix"], dtype=np.float64)
    primaries = Counter()
    primary_by_face = {}
    blender_maj_pass_face = np.sum(bb_dots_face > 0.0, axis=1) >= 2
    for face in np.nonzero(common & ~blender_maj_pass_face)[0]:
        slot = int(slot_of_face_arr[face])
        poly = bb["_slotToPoly"].get(slot)
        geo_flip = False
        if poly is not None and Sb:
            pn = bb["_polyNormal"][poly]
            exp_g = _apply(mat_b, scan_b["gu"][slot][None, :])[0]
            geo_flip = bool(float(pn @ exp_g) <= 0.0)
        flags = {"blenderMajPass": False,
                 "glbMajPass": bool(glb_maj_face[face]),
                 "glbSumPass": bool(glb_sum_face[face]),
                 "oriMajPass": bool(scan_ori["agree"][face] >= 2),
                 "loopDivergent": bool(loop_div_face[face]),
                 "geoFlip": geo_flip, "sensitive": bool(sensitive_face[face])}
        primary = classify_primary(flags)
        primary_by_face[int(face)] = primary
        primaries[primary] += 1
    summary["denominators"] = {
        "faces": F, "rawNondegenerate": int(np.sum(scan_raw["nondeg"])),
        "oriNondegenerate": int(np.sum(scan_ori["nondeg"])),
        "baselineNondegenerate": int(np.sum(scan_b["nondeg"])),
        "candidateNondegenerate": int(np.sum(scan_c["nondeg"])),
        "bothNondegenerateSlots": int(np.sum(both_nondeg)),
        "commonW91Baseline": int(np.sum(common)),
        "blenderBaselineAreaGt": int(np.sum(bb["_slotArea"] > 1e-12)) if Sb else 0,
        "blenderCandidateAreaGt": int(np.sum(bc["_slotArea"] > 1e-12)) if Sc else 0,
    }
    summary["attributionBaseline"] = {
        "commonCounts": {
            "raw": rep_counts(scan_raw["agree"] >= 2, scan_raw["sum"] > 0.0, common),
            "ori": rep_counts(scan_ori["agree"] >= 2, scan_ori["sum"] > 0.0, common),
            "glb": rep_counts(glb_maj_face, glb_sum_face, common),
            "blender": rep_counts(blender_maj_pass_face,
                                   np.nansum(bb_dots_face, axis=1) > 0.0, common),
        },
        "blenderMajorityFailPrimary": dict(primaries),
        "blenderMajorityFailFacesCommon": [int(x) for x in
                                           np.nonzero(common & ~blender_maj_pass_face)[0]],
        "loopDivergentCommonFaces": int(np.sum(common & loop_div_face)),
        "sensitiveCommonFaces": int(np.sum(common & sensitive_face)),
    }

    # --- interesting / watch faces
    cand_dots_face = np.full((F, 3), np.nan)
    bc_dots_face = np.full((F, 3), np.nan)
    if np.any(has_slot) and Sc:
        sl = slot_of_face_arr[has_slot]
        sl = np.clip(sl, 0, Sc - 1)
        cand_dots_face[has_slot] = scan_c["dots"][sl]
        bc_dots_face[has_slot] = bc["_slotDots"][sl]
    watch = set(int(x) for x in watch_faces)
    interesting_idx = set(watch)
    interesting_idx.update(int(x) for x in np.nonzero(
        common & (~glb_maj_face | ~glb_sum_face | ~blender_maj_pass_face))[0])
    entries = []
    for face in sorted(interesting_idx):
        if face < 0 or face >= F:
            continue
        slot = int(slot_of_face_arr[face]) if has_slot[face] else None
        def clean(arr):
            return [float(x) if np.isfinite(x) else None for x in arr]
        entry = {
            "face": int(face), "slot": slot,
            "flipped": bool(flipped_by_face.get(face, False)),
            "rawDots": clean(scan_raw["dots"][face]) if scan_raw["nondeg"][face] else None,
            "oriDots": clean(scan_ori["dots"][face]) if scan_ori["nondeg"][face] else None,
            "glbBaseDots": clean(glb_dots_face[face]) if slot is not None else None,
            "glbBaseSum": float(np.sum(glb_dots_face[face])) if slot is not None else None,
            "glbCandDots": clean(cand_dots_face[face]) if slot is not None else None,
            "glbCandSum": float(np.sum(cand_dots_face[face])) if slot is not None else None,
            "blenderBaseDots": clean(bb_dots_face[face]) if slot is not None else None,
            "blenderCandDots": clean(bc_dots_face[face]) if slot is not None else None,
            "glbBaseMajPass": bool(glb_maj_face[face]) if slot is not None else None,
            "glbBaseSumPass": bool(glb_sum_face[face]) if slot is not None else None,
            "glbCandMajPass": (bool(scan_c["agree"][slot] >= 2)
                               if slot is not None and Sc else None),
            "glbCandSumPass": (bool(scan_c["sum"][slot] > 0.0)
                               if slot is not None and Sc else None),
            "blenderBaseMajPass": bool(blender_maj_pass_face[face])
            if slot is not None else None,
            "sensitiveBase": bool(sensitive_face[face]),
            "sensitiveCand": bool(min(abs(x) for x in cand_dots_face[face]) <= 1e-6 or
                                  abs(float(np.sum(cand_dots_face[face]))) <= 1e-6)
            if slot is not None and np.all(np.isfinite(cand_dots_face[face])) else None,
            "primaryBaseline": primary_by_face.get(int(face)),
            "inCommon": bool(common[face]),
        }
        entries.append(entry)
    summary["interestingFaces"] = entries[:5000]

    # --- shading discontinuity metrics for split corners
    shading = {"splitCount": len(expected_splits), "splitFaces": sorted({s for s, _ in expected_splits}),
               "angleDegMin": None, "angleDegMean": None, "angleDegMax": None,
               "originalDotMin": None, "originalDotMax": None,
               "neighborDiscontinuityMaxDeg": None}
    if expected_splits and Sb == Sc:
        angles = []
        orig_dots = []
        bnor_tri = base["nor"][base["idx"]].astype(np.float64)
        cnor_tri = cand["nor"][cand["idx"]].astype(np.float64)
        for slot, corner in expected_splits:
            bn = bnor_tri[slot, corner]
            cn = cnor_tri[slot, corner]
            cosang = float(np.clip(bn @ cn, -1.0, 1.0))
            angles.append(math.degrees(math.acos(cosang)))
            orig_dots.append(float(scan_b["dots"][slot, corner]))
        if angles:
            shading["angleDegMin"] = float(min(angles))
            shading["angleDegMean"] = float(sum(angles) / len(angles))
            shading["angleDegMax"] = float(max(angles))
            shading["originalDotMin"] = float(min(orig_dots))
            shading["originalDotMax"] = float(max(orig_dots))
        # Neighbor discontinuity: at each split welded position, the largest
        # angle between the split corner's new normal and any other
        # candidate corner normal at the same packed position.
        cpos_tri = cand["pos"][cand["idx"]].reshape(-1, 3)
        cnor_flat = cnor_tri.reshape(-1, 3)
        keys = np.ascontiguousarray(cpos_tri, dtype="<f4").view(np.uint8).reshape(len(cpos_tri), 12)
        _uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
        max_neighbor = 0.0
        for slot, corner in expected_splits:
            flat = slot * 3 + corner
            members = np.nonzero(inverse == inverse[flat])[0]
            cn = cnor_flat[flat]
            for m in members:
                if m == flat:
                    continue
                cosang = float(np.clip(cn @ cnor_flat[m], -1.0, 1.0))
                max_neighbor = max(max_neighbor, math.degrees(math.acos(cosang)))
        shading["neighborDiscontinuityMaxDeg"] = float(max_neighbor)
    summary["shading"] = shading
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--baseline-glb", required=True)
    ap.add_argument("--candidate-glb", required=True)
    ap.add_argument("--baseline-blender", required=True)
    ap.add_argument("--candidate-blender", required=True)
    ap.add_argument("--json", required=True)
    ap.add_argument("--watch-faces", default="")
    args = ap.parse_args()
    watch = [int(x) for x in args.watch_faces.split(",") if x.strip()] \
        if args.watch_faces.strip() else []
    result = analyze_pair(args.label, args.ply, args.probe, args.baseline_glb,
                          args.candidate_glb, args.baseline_blender,
                          args.candidate_blender, watch)
    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=1, sort_keys=True, allow_nan=False) + "\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    sc = result["scans"]
    print(f"W92ANALYZE {args.label} matched={sc['matchedNondegenerate']} "
          f"baseMajFail={sc['baseline']['majorityFail']} baseSumFail={sc['baseline']['sumFail']} "
          f"candMajFail={sc['candidate']['majorityFail']} candSumFail={sc['candidate']['sumFail']} "
          f"splits={result['splitsComparison']['expectedCount']} errors={result['errors']}")
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
