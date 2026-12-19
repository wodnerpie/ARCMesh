#!/usr/bin/env python3
"""W93 independent GLB analyzer (evaluation only).

Parses baseline/candidate GLBs from scratch (parsers imported BY
REFERENCE from tools/w91_analyze.py; slot predicate scan from
tools/w92_analyze.py), and checks, per fixture:

  * prim0 per-corner position/UV byte equality and PNG equality;
  * unaffected corner normals byte-exact, split corner normals equal
    to float32(renormalized packed geometric unit) recomputed here,
    split set equal to the independently computed baseline failing set;
  * welded topology identical (slot triples + edge audit counts);
  * index component types, actual referenced maxima, reserved-value
    counts (UINT16 65535 / UINT32 4294967295), and the index-width
    size decomposition (core = 32*vertexDelta + indexByteDelta);
  * full-scan (all slots) sum+majority predicates on the matched
    nondegenerate denominator for both files;
  * prim1 inferred-fill equality when present (position/normal bytes,
    indices, counts, material index, extras.inferredFaces) -- offsets
    in the BIN chunk may move, extracted accessor data may not;
  * precise native-validator expectations for BOTH validator variants
    on BOTH files (production: capacity >65536 rejection, index range,
    first-64 winding; candidate: all-element reserved scan instead of
    the capacity rejection, same first-64 winding blind spot);
  * shading discontinuity at split corners;
  * float32 spec denominators (recomputed from the binary spec).

Also provides the handcrafted-GLB patch helper (rewrite one prim0
index element's bytes in a copy) and Blender-side helpers (prim0
majority via tools/w92_analyze.analyze_blender_side by reference;
watertight polygon-count check via the tools/w91_blender_check.py dump).
"""

import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w91_analyze import edge_audit, load_json_strict, parse_glb, weld_by_position  # noqa: E402
from w92_analyze import analyze_blender_side, public_blender, scan_glb, scan_triangles  # noqa: E402
from w93_make_controls import float32_denominators, load_spec  # noqa: E402

UINT16 = 5123
UINT32 = 5125


def prim_info(glb, prim_index=0):
    prim = glb["prims"][prim_index]
    acc_idx = glb["json"]["meshes"][0]["primitives"][prim_index].get("indices")
    comp = glb["json"]["accessors"][acc_idx]["componentType"] if acc_idx is not None else None
    return prim, comp


def scan_prim(glb_path):
    glb = parse_glb(glb_path)
    prim, comp = prim_info(glb, 0)
    pos = np.ascontiguousarray(prim["attributes"]["POSITION"], dtype=np.float32)
    nor = np.ascontiguousarray(prim["attributes"]["NORMAL"], dtype=np.float32)
    uv = np.ascontiguousarray(prim["attributes"]["TEXCOORD_0"], dtype=np.float32)
    idx = prim["indices"].astype(np.int64).reshape(-1, 3)
    scan = scan_triangles(pos[idx], nor[idx]) if len(idx) else scan_triangles(
        np.zeros((0, 3, 3)), np.zeros((0, 3, 3)))
    maj = scan["nondeg"] & (scan["agree"] < 2)
    summ = scan["nondeg"] & ~(scan["sum"] > 0.0)
    flat = prim["indices"].astype(np.int64)
    reserved_value = 65535 if comp == UINT16 else (4294967295 if comp == UINT32 else None)
    reserved_positions = [int(i) for i in np.nonzero(flat == reserved_value)[0]] \
        if reserved_value is not None else []
    return {"glb": glb, "pos": pos, "nor": nor, "uv": uv, "idx": idx, "flat": flat,
            "scan": scan, "majFail": maj, "sumFail": summ, "failing": maj | summ,
            "componentType": comp,
            "referencedMax": int(flat.max()) if len(flat) else -1,
            "reservedCount": len(reserved_positions),
            "reservedFirstElement": reserved_positions[0] if reserved_positions else None}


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


def winding_error(scan):
    bad = first64_sum_failure(scan)
    if bad is None:
        return None
    return f"triangle {bad} winds against its vertex normals"


def expected_prod_validation(data):
    """Production validateGlb fragment expectation (capacity+range+winding64)."""
    vc = int(len(data["pos"]))
    if data["componentType"] == UINT16 and vc > 65536:
        return {"ok": False, "errors": [f"UINT16 indices cannot address {vc} vertices"]}
    err = range_error(data["flat"], vc)
    if err is None:
        err = winding_error(data["scan"])
    if err is None:
        return {"ok": True, "errors": []}
    return {"ok": False, "errors": [err]}


def expected_cand_validation(data):
    """Candidate (W93 overlay) validator expectation: all-element reserved scan."""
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
    err = winding_error(data["scan"])
    if err is None:
        return {"ok": True, "errors": []}
    return {"ok": False, "errors": [err]}


def _u32(arr):
    return np.ascontiguousarray(arr, dtype="<f4").view(np.uint32)


def analyze_pair(label, spec_path, baseline_glb_path, candidate_glb_path,
                 baseline_probe, candidate_probe):
    spec = load_spec(spec_path)
    dens_spec = float32_denominators(spec)
    base = scan_prim(baseline_glb_path)
    cand = scan_prim(candidate_glb_path)
    Sb, Sc = len(base["idx"]), len(cand["idx"])
    scan_b, scan_c = base["scan"], cand["scan"]

    # independent expected splits from the baseline packed scan
    expected_splits = []
    for slot in np.nonzero(base["failing"])[0]:
        for corner in range(3):
            if not (scan_b["dots"][slot, corner] > 0.0):
                expected_splits.append([int(slot), int(corner)])
    split_set = {(s, c) for s, c in expected_splits}

    summary = {"label": label, "errors": [], "specDenominatorsFloat32": dens_spec}
    summary["glbBaseline"] = {"bytes": base["glb"]["bytes"], "sha256": base["glb"]["sha256"],
                              "vertices": int(len(base["pos"])), "triangles": int(Sb),
                              "componentType": base["componentType"],
                              "indicesUint16": base["componentType"] == UINT16,
                              "referencedMax": base["referencedMax"],
                              "reservedCount": base["reservedCount"],
                              "reservedFirstElement": base["reservedFirstElement"],
                              "pngSha256": base["glb"]["images"][0]["sha256"] if base["glb"]["images"] else None}
    summary["glbCandidate"] = {"bytes": cand["glb"]["bytes"], "sha256": cand["glb"]["sha256"],
                               "vertices": int(len(cand["pos"])), "triangles": int(Sc),
                               "componentType": cand["componentType"],
                               "indicesUint16": cand["componentType"] == UINT16,
                               "referencedMax": cand["referencedMax"],
                               "reservedCount": cand["reservedCount"],
                               "reservedFirstElement": cand["reservedFirstElement"],
                               "pngSha256": cand["glb"]["images"][0]["sha256"] if cand["glb"]["images"] else None}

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
        # welded topology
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
        # shading discontinuity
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

    # probe split comparison (candidate probe only)
    probe_splits = (candidate_probe.get("overlay", {}) or {}).get("splits", []) or []
    probe_set = {(int(s["slot"]), int(s["corner"])) for s in probe_splits}
    summary["splitsComparison"] = {
        "expectedCount": len(expected_splits), "expected": expected_splits,
        "probeCount": len(probe_splits), "setsEqual": probe_set == split_set,
        "missingFromProbe": sorted([list(x) for x in (split_set - probe_set)])[:20],
        "extraInProbe": sorted([list(x) for x in (probe_set - split_set)])[:20],
    }

    # matched-denominator full scans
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
        "specFloat32": dens_spec,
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

    # sizes / index-width decomposition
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
        "splitsCount": len(expected_splits),
        "indexWidthDeltaBytes": idx_delta,
        "coreDeltaBytes": core,
        "byteParity": summary["glbBaseline"]["sha256"] == summary["glbCandidate"]["sha256"],
        "baselineIndexBytes": idx_bytes(base),
        "candidateIndexBytes": idx_bytes(cand),
    }

    # expected writer widths: production (count<=65536) vs candidate (maxRef<65535)
    summary["expectedWidths"] = {
        "prodBaselineUint16": bool(len(base["pos"]) <= 65536),
        "candCandidateUint16": bool(cand["referencedMax"] < 65535),
        "prodRuleOnCandidateCount": bool(len(cand["pos"]) <= 65536),
    }

    # validator expectations (both variants on both files)
    summary["expectedValidation"] = {
        "prodOnBaseline": expected_prod_validation(base),
        "candOnBaseline": expected_cand_validation(base),
        "prodOnCandidate": expected_prod_validation(cand),
        "candOnCandidate": expected_cand_validation(cand),
    }

    # fill primitive comparison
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

    # probe caller checksums (candidate) + variant records
    summary["probeBaseline"] = baseline_probe.get("result", {})
    summary["probeCandidate"] = candidate_probe.get("result", {})
    summary["probeCandidateMeta"] = {
        "variant": candidate_probe.get("variant"),
        "overlay": {k: v for k, v in (candidate_probe.get("overlay", {}) or {}).items()
                    if k != "splits"},
        "fill": candidate_probe.get("fill", {}),
        "callerUnchanged": candidate_probe.get("callerUnchanged", {}),
        "input": candidate_probe.get("input", {}),
    }
    summary["probeBaselineMeta"] = {
        "variant": baseline_probe.get("variant"),
        "fill": baseline_probe.get("fill", {}),
        "callerUnchanged": baseline_probe.get("callerUnchanged", {}),
        "input": baseline_probe.get("input", {}),
    }
    return summary


# ------------------------------------------------------------ GLB patching

def _index_accessor_file_offset(data):
    """Offset (in the GLB file) of prim0 index element 0, plus component type."""
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError("not a GLB")
    off = 12
    js = None
    bin_start = None
    while off < len(data):
        clen, ctype = struct.unpack_from("<I4s", data, off)
        payload_start = off + 8
        if ctype == b"JSON":
            js = json.loads(data[payload_start:payload_start + clen].decode("utf-8"))
        elif ctype == b"BIN\x00":
            bin_start = payload_start
        off = payload_start + clen
    if js is None or bin_start is None:
        raise ValueError("missing JSON/BIN chunk")
    acc_idx = js["meshes"][0]["primitives"][0]["indices"]
    acc = js["accessors"][acc_idx]
    bv = js["bufferViews"][acc["bufferView"]]
    rel = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
    return bin_start + rel, acc["componentType"], acc["count"]


def patch_index(glb_in, glb_out, element_index, value):
    """Copy glb_in to glb_out with prim0 flat index element rewritten."""
    data = bytearray(Path(glb_in).read_bytes())
    base_off, comp, count = _index_accessor_file_offset(bytes(data))
    if not (0 <= element_index < count):
        raise ValueError(f"element {element_index} outside index count {count}")
    if comp == UINT16:
        if not (0 <= value <= 65535):
            raise ValueError("uint16 patch value out of range")
        elem = struct.pack("<H", value)
    elif comp == UINT32:
        elem = struct.pack("<I", value)
    else:
        raise ValueError(f"unexpected index componentType {comp}")
    pos = base_off + element_index * len(elem)
    old = struct.unpack_from("<H" if comp == UINT16 else "<I", bytes(data), pos)[0]
    data[pos:pos + len(elem)] = elem
    out = Path(glb_out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(bytes(data))
    return {"offset": int(pos), "componentType": int(comp), "count": int(count),
            "element": int(element_index), "oldValue": int(old), "newValue": int(value)}


# ------------------------------------------------------------ Blender sides

def blender_prim0_side(glb_path, blender_json_path):
    """Majority-predicate Blender side for single-primitive GLBs (by reference)."""
    data = scan_glb(str(glb_path))
    side = analyze_blender_side(data, str(blender_json_path))
    return public_blender(side)


def blender_watertight_side(glb_path, blender_json_path):
    """Polygon-count Blender check for two-primitive (fill) GLBs."""
    glb = parse_glb(glb_path)
    total_tris = sum(len(p["indices"]) // 3 for p in glb["prims"])
    dump = load_json_strict(blender_json_path)
    meshes = [o for o in dump["objects"] if o.get("type") == "MESH"]
    polys = sum(int(o.get("polygons", 0)) for o in meshes)
    finite_loops = 0
    total_loops = 0
    for o in meshes:
        for poly in o.get("polygons_detail", []):
            total_loops += len(poly.get("dots", []))
            finite_loops += sum(1 for d in poly.get("dots", []) if math.isfinite(float(d)))
    return {"passed": bool(dump.get("passed")), "errors": dump.get("errors", []),
            "meshObjects": len(meshes), "glbTrianglesTotal": int(total_tris),
            "blenderPolygons": int(polys), "finiteLoopDots": int(finite_loops),
            "totalLoopDots": int(total_loops),
            "glbVerticesPrim0": int(len(glb["prims"][0]["attributes"]["POSITION"])),
            "blenderVertices": int(meshes[0]["vertices"]) if len(meshes) == 1 else None}
