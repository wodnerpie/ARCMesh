#!/usr/bin/env python3
"""W95 independent GLB analyzer (evaluation only).

Parsers and packed slot scans are imported BY REFERENCE from
tools/w93_analyze.py (which chains w91_analyze.parse_glb and
w92_analyze.scan_triangles, unedited). This module adds the W95
production-path expectations: both baseline (preserved surface_export)
and candidate (current surface_export) share the W94 production
writer/validator, so index width follows the referenced maximum
(< 65535 -> UINT16) on both files, and the validator expectation is
reserved/range over every element plus the first-64 sum winding check.
Split expectations are derived independently from the baseline packed
full scan; actual splits are the candidate corners repointed to appended
atlas vertices (index >= baseline vertex count).
"""

import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w91_analyze import edge_audit, weld_by_position  # noqa: E402
from w93_analyze import blender_prim0_side, blender_watertight_side, scan_prim  # noqa: E402
from w95_make_controls import float32_denominators, load_spec  # noqa: E402

UINT16 = 5123
UINT32 = 5125


def first64_sum_failure(scan):
    n = min(64, len(scan["sum"]))
    for i in range(n):
        if scan["nondeg"][i] and not (scan["sum"][i] > 0.0):
            return i
    return None


def range_error(flat, vertex_count):
    bad = np.nonzero(flat >= vertex_count)[0]
    if len(bad) == 0:
        return None
    i = int(bad[0])
    return f"index {int(flat[i])} at element {i} is out of range for {vertex_count} vertices"


def expected_production_validation(data):
    vc = int(len(data["pos"]))
    flat = data["flat"]
    comp = data["componentType"]
    for i, v in enumerate(flat.tolist()):
        if comp == UINT16 and v == 65535:
            return {"ok": False, "errors": [
                f"index 65535 at element {i} is the reserved UINT16 primitive-restart "
                f"value (glTF indices accessors MUST NOT contain 65535)"]}
        if comp == UINT32 and v == 4294967295:
            return {"ok": False, "errors": [
                f"index 4294967295 at element {i} is the reserved UINT32 primitive-restart "
                f"value (glTF indices accessors MUST NOT contain 4294967295)"]}
        if v >= vc:
            return {"ok": False, "errors": [range_error(flat, vc)]}
    bad = first64_sum_failure(data["scan"])
    if bad is None:
        return {"ok": True, "errors": []}
    return {"ok": False,
            "errors": [f"triangle {bad} winds against its vertex normals"]}


def _u32(arr):
    return np.ascontiguousarray(arr, dtype="<f4").view(np.uint32)


def analyze_pair_core(label, baseline_glb_path, candidate_glb_path, spec_dens=None):
    base = scan_prim(baseline_glb_path)
    cand = scan_prim(candidate_glb_path)
    Sb, Sc = len(base["idx"]), len(cand["idx"])
    scan_b, scan_c = base["scan"], cand["scan"]
    base_vertex_count = int(len(base["pos"]))

    expected_splits = []
    for slot in np.nonzero(base["failing"])[0]:
        for corner in range(3):
            if not (scan_b["dots"][slot, corner] > 0.0):
                expected_splits.append([int(slot), int(corner)])
    expected_set = {(s, c) for s, c in expected_splits}
    actual_splits = []
    if Sc == Sb:
        repointed = cand["idx"] >= base_vertex_count
        for slot in range(Sc):
            for corner in range(3):
                if repointed[slot, corner]:
                    actual_splits.append([int(slot), int(corner)])
    actual_set = {(s, c) for s, c in actual_splits}

    summary = {"label": label, "errors": [], "specDenominatorsFloat32": spec_dens}

    def side(data):
        return {"bytes": data["glb"]["bytes"], "sha256": data["glb"]["sha256"],
                "vertices": int(len(data["pos"])),
                "triangles": int(len(data["idx"])),
                "componentType": data["componentType"],
                "indicesUint16": data["componentType"] == UINT16,
                "referencedMax": data["referencedMax"],
                "reservedCount": data["reservedCount"],
                "reservedFirstElement": data["reservedFirstElement"],
                "pngSha256": data["glb"]["images"][0]["sha256"] if data["glb"]["images"] else None}

    summary["glbBaseline"] = side(base)
    summary["glbCandidate"] = side(cand)

    if Sb == Sc and Sb > 0:
        bpos, cpos = base["pos"][base["idx"]], cand["pos"][cand["idx"]]
        buv, cuv = base["uv"][base["idx"]], cand["uv"][cand["idx"]]
        bnor, cnor = base["nor"][base["idx"]], cand["nor"][cand["idx"]]
        exp_cand_nor = bnor.copy()
        for slot, corner in expected_splits:
            gu = scan_b["gu"][slot].copy()
            ln = float(np.linalg.norm(gu))
            if ln > 0:
                gu = gu / ln
            exp_cand_nor[slot, corner] = gu.astype("<f4")
        mask = np.zeros((Sb, 3), bool)
        for s, c in expected_splits:
            mask[s, c] = True
        nor_diff = _u32(bnor) != _u32(cnor)
        summary["perCorner"] = {
            "positionByteMismatches": int(np.sum(_u32(bpos) != _u32(cpos))),
            "uvByteMismatches": int(np.sum(_u32(buv) != _u32(cuv))),
            "pngEqual": summary["glbBaseline"]["pngSha256"] == summary["glbCandidate"]["pngSha256"],
        }
        summary["unaffectedNormals"] = {
            "checkedCorners": int(np.sum(~mask)),
            "mismatchCount": int(np.sum(nor_diff & ~mask[:, :, None])),
        }
        summary["splitNormals"] = {
            "checkedSplits": int(np.sum(mask)),
            "mismatchVsGeoFloat32": int(np.sum((_u32(cnor) != _u32(exp_cand_nor)) & mask[:, :, None])),
        }
        weld_b, _ = weld_by_position(base["pos"])
        weld_c, _ = weld_by_position(cand["pos"])
        tri_b, tri_c = weld_b[base["idx"]], weld_c[cand["idx"]]
        audit_b, audit_c = edge_audit(tri_b), edge_audit(tri_c)

        def audit_public(a):
            return {k: v for k, v in a.items() if k != "badFacesProduction"}

        summary["welded"] = {
            "triplesMismatchSlots": int(np.sum(np.any(tri_b != tri_c, axis=1))),
            "auditsEqual": audit_public(audit_b) == audit_public(audit_c),
            "baselineAudit": audit_public(audit_b),
            "candidateAudit": audit_public(audit_c),
        }
        shading = {"splitCount": len(expected_splits), "angleDegMin": None,
                   "angleDegMean": None, "angleDegMax": None,
                   "neighborDiscontinuityMaxDeg": None}
        if expected_splits:
            angles = []
            bnor64 = bnor.astype(np.float64)
            cnor64 = cnor.astype(np.float64)
            for slot, corner in expected_splits:
                cosang = float(np.clip(bnor64[slot, corner] @ cnor64[slot, corner], -1.0, 1.0))
                angles.append(math.degrees(math.acos(cosang)))
            shading["angleDegMin"] = float(min(angles))
            shading["angleDegMean"] = float(sum(angles) / len(angles))
            shading["angleDegMax"] = float(max(angles))
            cpos_flat = cpos.reshape(-1, 3)
            cnor_flat = cnor64.reshape(-1, 3)
            keys = np.ascontiguousarray(cpos_flat, dtype="<f4").view(np.uint8).reshape(len(cpos_flat), 12)
            _uniq, inverse = np.unique(keys, axis=0, return_inverse=True)
            max_neighbor = 0.0
            for slot, corner in expected_splits:
                flat_i = slot * 3 + corner
                members = np.nonzero(inverse == inverse[flat_i])[0]
                cn = cnor_flat[flat_i]
                for mm in members:
                    if mm == flat_i:
                        continue
                    cosang = float(np.clip(cn @ cnor_flat[mm], -1.0, 1.0))
                    max_neighbor = max(max_neighbor, math.degrees(math.acos(cosang)))
            shading["neighborDiscontinuityMaxDeg"] = float(max_neighbor)
        summary["shading"] = shading
    else:
        summary["perCorner"] = {"positionByteMismatches": None, "uvByteMismatches": None,
                                "pngEqual": False}
        summary["unaffectedNormals"] = {"checkedCorners": 0, "mismatchCount": None}
        summary["splitNormals"] = {"checkedSplits": 0, "mismatchVsGeoFloat32": None}
        summary["welded"] = {"triplesMismatchSlots": None, "auditsEqual": False}
        summary["shading"] = {"splitCount": len(expected_splits)}
        summary["errors"].append(f"slot count mismatch Sb={Sb} Sc={Sc}")

    summary["splitsComparison"] = {
        "expectedCount": len(expected_splits), "expected": expected_splits,
        "actualCount": len(actual_splits), "actual": actual_splits,
        "setsEqual": actual_set == expected_set,
        "missingFromCandidate": sorted([list(x) for x in (expected_set - actual_set)])[:20],
        "extraInCandidate": sorted([list(x) for x in (actual_set - expected_set)])[:20],
    }

    both_nondeg = (scan_b["nondeg"] & scan_c["nondeg"]) if Sb == Sc else np.zeros(0, bool)

    def counts(fail_maj, fail_sum, mask):
        idxs = np.nonzero(mask)[0]
        return {"n": int(len(idxs)),
                "majorityFail": int(np.sum(fail_maj[idxs])) if len(idxs) else 0,
                "sumFail": int(np.sum(fail_sum[idxs])) if len(idxs) else 0,
                "failingCount": int(np.sum(fail_maj[idxs] | fail_sum[idxs])) if len(idxs) else 0,
                "failingSlots": [int(x) for x in idxs if (fail_maj[x] or fail_sum[x])][:1000]}

    summary["scans"] = {
        "matchedNondegenerate": int(np.sum(both_nondeg)),
        "baselineNondegenerate": int(np.sum(scan_b["nondeg"])),
        "candidateNondegenerate": int(np.sum(scan_c["nondeg"])),
        "baseline": counts(base["majFail"], base["sumFail"], both_nondeg),
        "candidate": counts(cand["majFail"], cand["sumFail"], both_nondeg),
    }
    summary["denominators"] = {
        "specFloat32": spec_dens,
        "baselineGlbNondegenerate": int(np.sum(scan_b["nondeg"])),
        "candidateGlbNondegenerate": int(np.sum(scan_c["nondeg"])),
        "matchedNondegenerate": int(np.sum(both_nondeg)),
    }

    def sensitive(scan):
        if len(scan["sum"]) == 0:
            return []
        m = scan["nondeg"] & ((np.min(np.abs(scan["dots"]), axis=1) <= 1e-6) |
                              (np.abs(scan["sum"]) <= 1e-6))
        return [int(x) for x in np.nonzero(m)[0]]

    summary["sensitiveSlotsBaseline"] = sensitive(scan_b)
    summary["sensitiveSlotsCandidate"] = sensitive(scan_c)

    def idx_bytes(data):
        width = 2 if data["componentType"] == UINT16 else 4
        return int(len(data["idx"]) * 3 * width)

    vertex_delta = int(len(cand["pos"]) - len(base["pos"]))
    idx_delta = idx_bytes(cand) - idx_bytes(base)
    core = 32 * vertex_delta + idx_delta
    summary["sizes"] = {
        "baselineBytes": summary["glbBaseline"]["bytes"],
        "candidateBytes": summary["glbCandidate"]["bytes"],
        "byteDelta": summary["glbCandidate"]["bytes"] - summary["glbBaseline"]["bytes"],
        "vertexDelta": vertex_delta,
        "splitsCount": len(actual_splits),
        "expectedSplitsCount": len(expected_splits),
        "indexWidthDeltaBytes": idx_delta,
        "coreDeltaBytes": core,
        "byteParity": summary["glbBaseline"]["sha256"] == summary["glbCandidate"]["sha256"],
        "baselineIndexBytes": idx_bytes(base),
        "candidateIndexBytes": idx_bytes(cand),
    }

    summary["expectedWidths"] = {
        "baselineUint16": bool(base["referencedMax"] < 65535),
        "candidateUint16": bool(cand["referencedMax"] < 65535),
    }
    summary["expectedValidation"] = {
        "baseline": expected_production_validation(base),
        "candidate": expected_production_validation(cand),
    }

    fill = {"baselinePresent": len(base["glb"]["prims"]) > 1,
            "candidatePresent": len(cand["glb"]["prims"]) > 1}
    if fill["baselinePresent"] or fill["candidatePresent"]:
        def fill_data(data):
            prim = data["glb"]["prims"][1]
            return {"pos": prim["attributes"]["POSITION"],
                    "nor": prim["attributes"]["NORMAL"],
                    "idx": prim["indices"].astype(np.int64),
                    "material": prim.get("material"), "mode": prim.get("mode", 4)}

        if fill["baselinePresent"] and fill["candidatePresent"]:
            fb, fc = fill_data(base), fill_data(cand)
            fill["posBytesEqual"] = bool(np.array_equal(_u32(fb["pos"]), _u32(fc["pos"])))
            fill["norBytesEqual"] = bool(np.array_equal(_u32(fb["nor"]), _u32(fc["nor"])))
            fill["indicesEqual"] = bool(np.array_equal(fb["idx"], fc["idx"]))
            fill["baselineVertices"] = int(len(fb["pos"]))
            fill["candidateVertices"] = int(len(fc["pos"]))
            fill["baselineTriangles"] = int(len(fb["idx"]) // 3)
            fill["candidateTriangles"] = int(len(fc["idx"]) // 3)
            fill["materialBaseline"] = fb["material"]
            fill["materialCandidate"] = fc["material"]
            fill["materialsJsonEqual"] = base["glb"]["json"].get("materials") == \
                cand["glb"]["json"].get("materials")
            fill["modeEqual"] = fb["mode"] == fc["mode"]
        extras_b = ((base["glb"]["json"].get("asset") or {}).get("extras") or {})
        extras_c = ((cand["glb"]["json"].get("asset") or {}).get("extras") or {})
        fill["inferredFacesBaseline"] = extras_b.get("inferredFaces")
        fill["inferredFacesCandidate"] = extras_c.get("inferredFaces")
    summary["fill"] = fill
    return summary


def analyze_spec_pair(label, spec_path, baseline_glb_path, candidate_glb_path,
                      baseline_probe, candidate_probe):
    spec = load_spec(spec_path)
    dens = float32_denominators(spec)
    summary = analyze_pair_core(label, baseline_glb_path, candidate_glb_path, spec_dens=dens)
    summary["probeBaseline"] = baseline_probe.get("result", {})
    summary["probeCandidate"] = candidate_probe.get("result", {})
    summary["probeBaselineMeta"] = {
        "variant": baseline_probe.get("variant"),
        "fill": baseline_probe.get("fill", {}),
        "callerUnchanged": baseline_probe.get("callerUnchanged", {}),
        "input": baseline_probe.get("input", {}),
    }
    summary["probeCandidateMeta"] = {
        "variant": candidate_probe.get("variant"),
        "fill": candidate_probe.get("fill", {}),
        "callerUnchanged": candidate_probe.get("callerUnchanged", {}),
        "input": candidate_probe.get("input", {}),
    }
    return summary


def analyze_ply_pair(label, baseline_glb_path, candidate_glb_path,
                     baseline_probe, candidate_probe):
    summary = analyze_pair_core(label, baseline_glb_path, candidate_glb_path, spec_dens=None)
    summary["probeBaseline"] = baseline_probe.get("result", {})
    summary["probeCandidate"] = candidate_probe.get("result", {})
    summary["probeBaselineMeta"] = {
        "variant": baseline_probe.get("variant"),
        "input": baseline_probe.get("input", {}),
        "atlas": baseline_probe.get("atlas", {}),
        "callerUnchanged": baseline_probe.get("callerUnchanged", {}),
    }
    summary["probeCandidateMeta"] = {
        "variant": candidate_probe.get("variant"),
        "input": candidate_probe.get("input", {}),
        "atlas": candidate_probe.get("atlas", {}),
        "callerUnchanged": candidate_probe.get("callerUnchanged", {}),
    }
    return summary
