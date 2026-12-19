#!/usr/bin/env python3
"""W96 independent GLB analyzer / oracle (evaluation only).

Parsers are imported BY REFERENCE from tools/w91_analyze.py and the
packed slot scan from tools/w92_analyze.py (same arithmetic order as
the W95 production repair: float32 positions widened to double, unit
geometric normal in double, dots against double(float32 normals)).
Nothing here calls production code.

Expectations computed here, from the GLB bytes alone:

* new validator (the W96 production contract): triangle-list count is
  a resolveMesh check (count % 3, non-empty) reported before any
  index-value error; then reserved/range index errors in element
  order (W94); then summed winding over ALL nondegenerate primary
  triangles (first failing slot, original error string); majority-only
  triangles (agree < 2, sum > 0) are counted over the whole scan and
  are not errors. Degenerate triangles are skipped by both predicates.
* old validator (pre-W96): same reserved/range scan, then summed
  winding only over the first min(64, slots) triangles. Used only to
  state the frozen blind-spot relationship (slot >= 64 and
  majority-only invisibility); raw fixtures carry clear margins
  (no sensitive slot), where the packed summed sign and the old
  unnormalized summed sign agree.

Also provides the malformed-count patch helper (rewrite the primary
index accessor count, optionally the first index value, in a copy,
with valid GLB reframing) used by the evaluator for the derived
corruption cases.
"""

import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w91_analyze import edge_audit, parse_glb, weld_by_position  # noqa: E402
from w92_analyze import scan_triangles  # noqa: E402

UINT16 = 5123
UINT32 = 5125


def scan_prim(path):
    glb = parse_glb(path)
    prim = glb["prims"][0]
    acc_idx = glb["json"]["meshes"][0]["primitives"][0].get("indices")
    comp = glb["json"]["accessors"][acc_idx]["componentType"] if acc_idx is not None else None
    pos = np.ascontiguousarray(prim["attributes"]["POSITION"], dtype=np.float32)
    nor = np.ascontiguousarray(prim["attributes"]["NORMAL"], dtype=np.float32)
    uv = np.ascontiguousarray(prim["attributes"]["TEXCOORD_0"], dtype=np.float32)
    flat = prim["indices"].astype(np.int64)
    if len(flat) % 3 != 0:
        raise ValueError("flat index count is not a multiple of 3")
    idx = flat.reshape(-1, 3)
    scan = scan_triangles(pos[idx], nor[idx]) if len(idx) else scan_triangles(
        np.zeros((0, 3, 3)), np.zeros((0, 3, 3)))
    maj = scan["nondeg"] & (scan["agree"] < 2)
    summ = scan["nondeg"] & ~(scan["sum"] > 0.0)
    reserved_value = 65535 if comp == UINT16 else (4294967295 if comp == UINT32 else None)
    reserved_positions = [int(i) for i in np.nonzero(flat == reserved_value)[0]] \
        if reserved_value is not None else []
    return {"glb": glb, "pos": pos, "nor": nor, "uv": uv, "idx": idx, "flat": flat,
            "scan": scan, "majFail": maj, "sumFail": summ, "failing": maj | summ,
            "componentType": comp,
            "referencedMax": int(flat.max()) if len(flat) else -1,
            "reservedCount": len(reserved_positions),
            "reservedFirstElement": reserved_positions[0] if reserved_positions else None}


def _index_value_error(data):
    """First reserved/range error in element order, or None (W94 strings)."""
    vc = int(len(data["pos"]))
    comp = data["componentType"]
    for i, v in enumerate(data["flat"].tolist()):
        if comp == UINT16 and v == 65535:
            return (f"index 65535 at element {i} is the reserved UINT16 primitive-restart "
                    f"value (glTF indices accessors MUST NOT contain 65535)")
        if comp == UINT32 and v == 4294967295:
            return (f"index 4294967295 at element {i} is the reserved UINT32 "
                    f"primitive-restart value (glTF indices accessors MUST NOT "
                    f"contain 4294967295)")
        if v >= vc:
            return f"index {int(v)} at element {i} is out of range for {vc} vertices"
    return None


def _first_sum_failure(scan, limit):
    n = min(limit, len(scan["sum"])) if limit is not None else len(scan["sum"])
    for i in range(n):
        if scan["nondeg"][i] and not (scan["sum"][i] > 0.0):
            return i
    return None


def majority_only_count(data):
    scan = data["scan"]
    return int(np.sum(scan["nondeg"] & (scan["agree"] < 2) & (scan["sum"] > 0.0)))


def expected_new_validation(data):
    err = _index_value_error(data)
    if err is not None:
        return {"ok": False, "errors": [err], "majorityOnlyTriangles": 0,
                "countCheckedBeforeScan": False}
    bad = _first_sum_failure(data["scan"], None)
    count = majority_only_count(data)
    if bad is None:
        return {"ok": True, "errors": [], "majorityOnlyTriangles": count,
                "countCheckedBeforeScan": True}
    return {"ok": False,
            "errors": [f"triangle {bad} winds against its vertex normals"],
            "majorityOnlyTriangles": count, "countCheckedBeforeScan": True}


def expected_old_validation(data):
    err = _index_value_error(data)
    if err is not None:
        return {"ok": False, "errors": [err]}
    bad = _first_sum_failure(data["scan"], 64)
    if bad is None:
        return {"ok": True, "errors": []}
    return {"ok": False,
            "errors": [f"triangle {bad} winds against its vertex normals"]}


def sensitive_slots(data):
    scan = data["scan"]
    if len(scan["sum"]) == 0:
        return []
    m = scan["nondeg"] & ((np.min(np.abs(scan["dots"]), axis=1) <= 1e-6) |
                          (np.abs(scan["sum"]) <= 1e-6))
    return [int(x) for x in np.nonzero(m)[0]]


def flat_index_count(path):
    glb = parse_glb(path)
    return int(len(glb["prims"][0]["indices"]))


def primary_index_count_from_json(path):
    glb = parse_glb(path)
    acc_idx = glb["json"]["meshes"][0]["primitives"][0].get("indices")
    return int(glb["json"]["accessors"][acc_idx]["count"])


def _u32(arr):
    return np.ascontiguousarray(arr, dtype="<f4").view(np.uint32)


def pair_equality(base, cand):
    """Per-corner position/UV equality, PNG equality, welded triples."""
    out = {"slotsEqual": bool(len(base["idx"]) == len(cand["idx"])),
           "pngEqual": False, "positionByteMismatches": None,
           "uvByteMismatches": None, "weldedTriplesMismatchSlots": None,
           "edgeAuditsEqual": False}
    if not out["slotsEqual"] or len(base["idx"]) == 0:
        return out
    bpos, cpos = base["pos"][base["idx"]], cand["pos"][cand["idx"]]
    buv, cuv = base["uv"][base["idx"]], cand["uv"][cand["idx"]]
    out["positionByteMismatches"] = int(np.sum(_u32(bpos) != _u32(cpos)))
    out["uvByteMismatches"] = int(np.sum(_u32(buv) != _u32(cuv)))
    bimg = base["glb"]["images"][0]["sha256"] if base["glb"]["images"] else None
    cimg = cand["glb"]["images"][0]["sha256"] if cand["glb"]["images"] else None
    out["pngEqual"] = bool(bimg == cimg and bimg is not None)
    weld_b, _ = weld_by_position(base["pos"])
    weld_c, _ = weld_by_position(cand["pos"])
    tri_b, tri_c = weld_b[base["idx"]], weld_c[cand["idx"]]
    out["weldedTriplesMismatchSlots"] = int(np.sum(np.any(tri_b != tri_c, axis=1)))
    audit_b, audit_c = edge_audit(tri_b), edge_audit(tri_c)
    keep = lambda a: {k: v for k, v in a.items() if k != "badFacesProduction"}
    out["edgeAuditsEqual"] = bool(keep(audit_b) == keep(audit_c))
    return out


def fill_equality(base, cand):
    """Inferred-fill primitive equality (data, counts, material)."""
    out = {"presentBoth": bool(len(base["glb"]["prims"]) > 1 and len(cand["glb"]["prims"]) > 1)}
    if not out["presentBoth"]:
        return out

    def fill_data(data):
        prim = data["glb"]["prims"][1]
        return {"pos": prim["attributes"]["POSITION"],
                "nor": prim["attributes"]["NORMAL"],
                "idx": prim["indices"].astype(np.int64),
                "material": prim.get("material"), "mode": prim.get("mode", 4)}

    fb, fc = fill_data(base), fill_data(cand)
    out["posBytesEqual"] = bool(np.array_equal(_u32(fb["pos"]), _u32(fc["pos"])))
    out["norBytesEqual"] = bool(np.array_equal(_u32(fb["nor"]), _u32(fc["nor"])))
    out["indicesEqual"] = bool(np.array_equal(fb["idx"], fc["idx"]))
    out["baselineTriangles"] = int(len(fb["idx"]) // 3)
    out["candidateTriangles"] = int(len(fc["idx"]) // 3)
    out["materialsJsonEqual"] = bool(base["glb"]["json"].get("materials") ==
                                     cand["glb"]["json"].get("materials"))
    extras_b = ((base["glb"]["json"].get("asset") or {}).get("extras") or {})
    extras_c = ((cand["glb"]["json"].get("asset") or {}).get("extras") or {})
    out["inferredFacesBaseline"] = extras_b.get("inferredFaces")
    out["inferredFacesCandidate"] = extras_c.get("inferredFaces")
    return out


# ---------------------------------------------------------- GLB patching

def _split_glb_bytes(data):
    if data[:4] != b"glTF":
        raise ValueError("bad magic")
    json_len = struct.unpack_from("<I", data, 12)[0]
    json_text = data[20:20 + json_len].decode("utf-8")
    while json_text.endswith(" "):
        json_text = json_text[:-1]
    bin_header = 20 + json_len
    bin_len = struct.unpack_from("<I", data, bin_header)[0]
    bin_bytes = bytearray(data[bin_header + 8:bin_header + 8 + bin_len])
    return json_text, bin_bytes


def _frame_glb(json_text, bin_bytes):
    json_bytes = json_text.encode("utf-8")
    json_padded = (len(json_bytes) + 3) & ~3
    bin_padded = (len(bin_bytes) + 3) & ~3
    out = bytearray()
    out += struct.pack("<4sII", b"glTF", 2, 12 + 8 + json_padded + 8 + bin_padded)
    out += struct.pack("<I4s", json_padded, b"JSON")
    out += json_bytes
    out += b" " * (json_padded - len(json_bytes))
    out += struct.pack("<I4s", bin_padded, b"BIN\x00")
    out += bin_bytes
    out += b"\x00" * (bin_padded - len(bin_bytes))
    return bytes(out)


def patch_primary_count(source_path, out_path, new_count, patch_first_bad=False):
    """Rewrite the primary index accessor count in a copy of a GLB.

    The BIN payload is unchanged (the accessor simply declares fewer or
    zero elements, all inside its bufferView), except optionally the
    first uint16 index element, which is set to the out-of-range value
    200 to exercise count-before-value precedence. The source must use
    a uint16 index accessor when patch_first_bad is set.
    """
    data = Path(source_path).read_bytes()
    json_text, bin_bytes = _split_glb_bytes(data)
    needle = '{"bufferView":4,"componentType":'
    at = json_text.find(needle)
    if at < 0:
        raise ValueError("primary index accessor not found")
    count_at = json_text.find('"count":', at)
    if count_at < 0:
        raise ValueError("primary index count not found")
    value_at = count_at + len('"count":')
    end = value_at
    while end < len(json_text) and json_text[end].isdigit():
        end += 1
    json_text = json_text[:value_at] + str(int(new_count)) + json_text[end:]
    if patch_first_bad:
        target = json_text.find('"target":34963')
        if target < 0:
            raise ValueError("index bufferView target not found")
        off_at = json_text.rfind('"byteOffset":', 0, target)
        if off_at < 0:
            raise ValueError("index bufferView byteOffset not found")
        value_at = off_at + len('"byteOffset":')
        end = value_at
        while end < len(json_text) and json_text[end].isdigit():
            end += 1
        offset = int(json_text[value_at:end])
        if offset + 2 > len(bin_bytes):
            raise ValueError("first index element outside BIN")
        bin_bytes[offset + 0] = 200
        bin_bytes[offset + 1] = 0
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(_frame_glb(json_text, bytes(bin_bytes)))
    return out
