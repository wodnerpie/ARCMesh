#!/usr/bin/env python3
"""W91 independent GLB normal attribution analyzer (evaluation only).

Parses, from scratch and with no production code:
  * the input PLY (float32 positions/normals/faces),
  * the production probe JSON (raw + oriented-double vertex facts and the
    atlas slot -> source-face chain from tools/w91_integration),
  * the packed GLB prim0 (float32 positions/normals/UVs/indices),
  * the Blender import dump (tools/w91_blender_check.py),
and evaluates both W72 predicates on every matched face identity:

  * strict sum predicate (w72_glb_strict.py:267-277): dot(geometric,
    sum of the three corner normals) > 0;
  * Blender majority predicate (w72_blender_check.py:99-107): the face is
    a mismatch when at most one of three loop normals has a positive dot
    with the (unit) polygon normal, restricted to polygon area > 1e-12.

Both predicates are tracked on a common nondegenerate denominator, with
raw corner dots, margins, edge-orientation audits per representation,
position/UV/normal correspondence checks, the fitted glTF->Blender axis
transform, and ambiguous-key accounting. No geometry is modified and no
threshold is retuned: classification categories are defined in
Docs/07_validation/w91_preregistration.md.

Usage:
  python tools/w91_analyze.py --label NAME --ply P --probe J --glb G
                              --blender B --json OUT.json
"""

import argparse
import hashlib
import itertools
import json
import math
import struct
import sys
from collections import Counter
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------
# Independent parsers
# --------------------------------------------------------------------------

def parse_ply(path):
    data = Path(path).read_bytes()
    end = data.find(b"end_header") + len(b"end_header") + 1
    header = data[:end].decode("ascii")
    props = []
    nv = nf = 0
    in_vertex = False
    for line in header.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "element":
            in_vertex = t[1] == "vertex"
            if t[1] == "vertex":
                nv = int(t[2])
            elif t[1] == "face":
                nf = int(t[2])
        elif t[0] == "property" and in_vertex:
            props.append(t[2])
    ix = {name: i for i, name in enumerate(props)}
    stride = len(props)
    verts = np.frombuffer(data, dtype="<f4", count=nv * stride,
                          offset=end).reshape(nv, stride)
    pos = np.ascontiguousarray(verts[:, [ix["x"], ix["y"], ix["z"]]])
    nor = np.ascontiguousarray(verts[:, [ix["nx"], ix["ny"], ix["nz"]]])
    off = end + nv * stride * 4
    faces = []
    for _ in range(nf):
        c = data[off]
        off += 1
        faces.append(struct.unpack_from("<%dI" % c, data, off))
        off += 4 * c
    return pos, nor, faces


def parse_glb(path):
    data = Path(path).read_bytes()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError("not a GLB")
    version, total = struct.unpack_from("<II", data, 4)
    if version != 2 or total != len(data):
        raise ValueError(f"bad GLB header version={version} total={total} len={len(data)}")
    off = 12
    js = None
    chunk = None
    while off < len(data):
        clen, ctype = struct.unpack_from("<I4s", data, off)
        off += 8
        payload = data[off:off + clen]
        if ctype == b"JSON":
            js = json.loads(payload.decode("utf-8"))
        elif ctype == b"BIN\x00":
            chunk = payload
        off += clen
    if js is None or chunk is None:
        raise ValueError("missing JSON or BIN chunk")

    def accessor(index):
        acc = js["accessors"][index]
        bv = js["bufferViews"][acc["bufferView"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[acc["type"]]
        dtype = {5126: np.float32, 5123: np.uint16, 5125: np.uint32,
                 5121: np.uint8}[acc["componentType"]]
        count = acc["count"]
        itemsize = np.dtype(dtype).itemsize * ncomp
        stride = bv.get("byteStride", itemsize)
        if stride == itemsize:
            arr = np.frombuffer(chunk, dtype=dtype, count=count * ncomp, offset=start)
            return arr.reshape(count, ncomp) if ncomp > 1 else arr.reshape(count)
        rows = [np.frombuffer(chunk, dtype=dtype, count=ncomp, offset=start + i * stride)
                for i in range(count)]
        arr = np.stack(rows) if rows else np.zeros((0, ncomp), dtype=dtype)
        return arr if ncomp > 1 else arr.reshape(count)

    prims = []
    for mesh in js.get("meshes", []):
        for prim in mesh.get("primitives", []):
            entry = {"attributes": {}}
            for key, ai in prim.get("attributes", {}).items():
                entry["attributes"][key] = accessor(ai)
            if "indices" in prim:
                entry["indices"] = accessor(prim["indices"]).astype(np.int64)
            entry["material"] = prim.get("material")
            entry["mode"] = prim.get("mode", 4)
            prims.append(entry)
    images = []
    for img in js.get("images", []):
        bv = js["bufferViews"][img["bufferView"]]
        start = bv.get("byteOffset", 0)
        payload = chunk[start:start + bv["byteLength"]]
        images.append({"mimeType": img.get("mimeType"),
                       "sha256": hashlib.sha256(payload).hexdigest(),
                       "bytes": len(payload)})
    nodes = js.get("nodes", [])
    scenes = js.get("scenes", [])
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
            "json": js, "prims": prims, "images": images,
            "nodes": nodes, "scenes": scenes}


# --------------------------------------------------------------------------
# Predicates (pure; unit-tested by tools/w91_test.py)
# --------------------------------------------------------------------------

def face_predicate(pos_tri, nor_tri):
    """pos_tri/nor_tri: (3,3) float64. Returns dict with geometric cross,
    unit geometric normal, per-corner dots against the unit geometric
    normal, agreement count, and both predicate outcomes."""
    p = np.asarray(pos_tri, dtype=np.float64)
    n = np.asarray(nor_tri, dtype=np.float64)
    g = np.cross(p[1] - p[0], p[2] - p[0])
    glen = float(np.linalg.norm(g))
    if glen == 0.0:
        return {"geo": [0.0, 0.0, 0.0], "geoUnit": None, "area2": 0.0,
                "dots": None, "agree": None, "sumDots": None,
                "sumPass": None, "majorityPass": None, "degenerate": True}
    gu = g / glen
    dots = n @ gu
    agree = int(np.sum(dots > 0.0))
    sum_dots = float(np.sum(dots))
    return {"geo": [float(x) for x in g], "geoUnit": [float(x) for x in gu],
            "area2": glen, "area": 0.5 * glen,
            "dots": [float(x) for x in dots], "agree": agree,
            "sumDots": sum_dots, "sumPass": bool(sum_dots > 0.0),
            "majorityPass": bool(agree >= 2), "degenerate": False}


def edge_audit(tris_welded):
    """W72 topology definitions on welded-vertex triangles (n,3 ints)."""
    tris = np.asarray(tris_welded, dtype=np.int64).reshape(-1, 3)
    undirected = Counter()
    directed = Counter()
    for a, b, c in tris.tolist():
        for x, y in ((a, b), (b, c), (c, a)):
            undirected[(x, y) if x < y else (y, x)] += 1
            directed[(x, y)] += 1
    boundary = sum(1 for v in undirected.values() if v == 1)
    nonmanifold = sum(1 for v in undirected.values() if v > 2)
    # W72 misoriented: for each undirected edge traversed x->y (x<y) more
    # than once, excess traversals.
    misoriented_w72 = 0
    misoriented_prod = 0
    for (x, y), cnt in undirected.items():
        fwd = directed.get((x, y), 0)
        rev = directed.get((y, x), 0)
        if fwd > 1:
            misoriented_w72 += fwd - 1
        if rev > 1:
            misoriented_w72 += rev - 1
        if cnt == 2 and fwd == 2:
            # both faces traverse x->y: wait, fwd counts x->y traversals;
            # cnt==2 and fwd==2 means same direction twice (fwd==rev==1 is
            # consistent).
            misoriented_prod += 1
        if cnt == 2 and rev == 2:
            misoriented_prod += 1
    # faces incident to a production-misoriented (2-face, same-direction) edge
    bad_faces = set()
    edge_faces = {}
    for fi, (a, b, c) in enumerate(tris.tolist()):
        for x, y in ((a, b), (b, c), (c, a)):
            key = (x, y) if x < y else (y, x)
            edge_faces.setdefault(key, []).append((fi, x < y))
    for key, inc in edge_faces.items():
        if len(inc) == 2 and inc[0][1] == inc[1][1]:
            bad_faces.add(inc[0][0])
            bad_faces.add(inc[1][0])
    return {"edges": len(undirected), "boundary": boundary,
            "nonManifold": nonmanifold, "misorientedW72": misoriented_w72,
            "misorientedProduction": misoriented_prod,
            "badFacesProduction": bad_faces}


def weld_by_position(pos_f32):
    """Map each vertex row to a welded id by exact float32 bytes."""
    keys = np.ascontiguousarray(pos_f32, dtype="<f4").view(np.uint8).reshape(len(pos_f32), 12)
    _uniq, weld = np.unique(keys, axis=0, return_inverse=True)
    return weld.astype(np.int64), keys


def classify_primary(flags):
    """Primary cause for a Blender-majority-failing face on the common
    denominator. flags keys: blenderMajPass, glbMajPass, glbSumPass,
    oriMajPass, loopDivergent, geoFlip, sensitive (bool).

    Precedence (frozen in the W91 preregistration): the sensitive margin
    tier (|corner dot| or |sum of dots| <= 1e-6 on GLB data) is checked
    first -- within that tier, float32 serialization, Blender INT16
    custom-normal quantization and Blender's float polygon-normal
    computation are each sufficient to flip a sign, so no stronger
    attribution is made; the material-flip flag is still recorded."""
    if flags.get("sensitive"):
        return "float32_flip"
    if not flags.get("loopDivergent") and flags.get("blenderMajPass") != flags.get("glbMajPass"):
        # Blender majority differs from the GLB-data majority without a
        # loop-normal divergence flag: the geometric normal computation
        # itself diverged (geoFlip) or margins are in the sensitive tier.
        if flags.get("geoFlip"):
            return "blender_import_divergence"
    if flags.get("loopDivergent") and flags.get("blenderMajPass") != flags.get("glbMajPass"):
        return "blender_import_divergence"
    if flags.get("glbMajPass") != flags.get("oriMajPass"):
        return "float32_flip"
    if flags.get("oriMajPass") is False and flags.get("glbSumPass"):
        return "definition_only"
    if flags.get("oriMajPass") is False and not flags.get("glbSumPass"):
        return "both_fail_genuine"
    # Blender majority fails but GLB majority (as stored) passes and
    # oriented agrees with GLB: residual divergence in Blender's own
    # geometric normal / loop handling within sensitive margins.
    if flags.get("sensitive"):
        return "float32_flip"
    return "unclassified"


# --------------------------------------------------------------------------
# Axis transform fitting (glTF -> Blender local)
# --------------------------------------------------------------------------

def _signed_permutations():
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product([1, -1], repeat=3):
            mat = np.zeros((3, 3), dtype=np.int64)
            for i in range(3):
                mat[i, perm[i]] = signs[i]
            det = int(round(np.linalg.det(mat.astype(np.float64))))
            out.append((perm, signs, mat, det))
    return out


def _apply(mat, vecs):
    return np.asarray(vecs, dtype=np.float64) @ mat.T


def fit_axis_transform(glb_pos, glb_nor, glb_tris, glb_uv,
                       b_pos, b_polys, b_loop_nor, b_loop_uv):
    """Try signed permutations R (glTF->Blender). Primary evidence:
    polygon-order correspondence on sampled polygons (ordered position
    triples after inverse transform + loop normals after R)."""
    n_poly = len(b_polys)
    n_slot = len(glb_tris)
    samples = []
    if n_poly and n_slot:
        idxs = sorted(set([0, n_poly - 1, n_slot - 1] +
                          [int(x) for x in np.linspace(0, min(n_poly, n_slot) - 1,
                                                       min(48, min(n_poly, n_slot)))]))
        idxs = [i for i in idxs if i < n_poly and i < n_slot]
        samples = idxs
    results = []
    for perm, signs, mat, det in _signed_permutations():
        inv = mat.T  # signed permutation inverse = transpose
        pos_ok = 0
        nor_ok = 0
        total = 0
        for si in samples:
            poly = b_polys[si]
            btri = np.asarray([b_pos[v] for v in poly["vertices"]], dtype=np.float64)
            gtri_b = _apply(inv, btri)
            gtri = np.asarray(glb_pos, dtype=np.float64)[glb_tris[si]]
            total += 1
            if np.array_equal(gtri_b.astype("<f4"), gtri.astype("<f4")):
                pos_ok += 1
                # loop normals for this polygon vs R @ glb normals
                exp_n = _apply(mat, np.asarray(glb_nor, dtype=np.float64)[glb_tris[si]])
                got_n = np.asarray([b_loop_nor[li] for li in poly["loop_indices"]],
                                   dtype=np.float64)
                if np.max(np.abs(exp_n - got_n)) <= 1e-4:
                    nor_ok += 1
        results.append({"perm": list(perm), "signs": list(signs),
                        "det": det, "matrix": mat.tolist(),
                        "posMatch": pos_ok, "norMatch": nor_ok,
                        "total": total})
    results.sort(key=lambda r: (r["posMatch"], r["norMatch"]), reverse=True)
    best = results[0] if results else None
    return {"method": "polygon_order_sample",
            "samples": len(samples),
            "candidates": results[:4],
            "best": best}


# --------------------------------------------------------------------------
# Main analysis
# --------------------------------------------------------------------------

def load_json_strict(path):
    text = Path(path).read_text(encoding="utf-8")
    def reject(tok):
        raise ValueError(f"non-strict JSON constant {tok}")
    def no_dupes(pairs):
        out = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"duplicate key {k}")
            out[k] = v
        return out
    return json.loads(text, parse_constant=reject, object_pairs_hook=no_dupes)


def analyze(label, ply_path, probe_path, glb_path, blender_path):
    probe = load_json_strict(probe_path)
    ply_pos, ply_nor, ply_faces = parse_ply(ply_path)
    glb = parse_glb(glb_path)
    blender = load_json_strict(blender_path)

    prims = glb["prims"]
    if len(prims) != 1:
        raise ValueError(f"expected 1 GLB primitive, got {len(prims)}")
    prim = prims[0]
    gpos = np.ascontiguousarray(prim["attributes"]["POSITION"], dtype=np.float32)
    gnor = np.ascontiguousarray(prim["attributes"]["NORMAL"], dtype=np.float32)
    guv = np.ascontiguousarray(prim["attributes"]["TEXCOORD_0"], dtype=np.float32)
    gidx = prim["indices"].astype(np.int64).reshape(-1, 3)

    b_objs = [o for o in blender["objects"] if o.get("type") == "MESH"]
    if len(b_objs) != 1:
        raise ValueError(f"expected 1 Blender mesh object, got {len(b_objs)}")
    bobj = b_objs[0]
    bpos = np.asarray(bobj["positions"], dtype=np.float64)
    b_loop_nor = np.asarray(bobj["loop_normal"], dtype=np.float64)
    b_loop_uv = (np.asarray(bobj["loop_uv"], dtype=np.float64)
                 if bobj["loop_uv"] else np.zeros((0, 2)))
    b_polys = bobj["polygons_detail"]

    pverts = probe["vertices"]
    probe_pos = np.array([v["p"] for v in pverts], dtype=np.float64)
    probe_raw_nor = np.array([v["rawN"] for v in pverts], dtype=np.float64)
    probe_ori_nor = np.array([v["oriN"] for v in pverts], dtype=np.float64)
    probe_faces = probe["faces"]
    atlas_tris = probe["atlasTriangles"]
    chart_tris = probe["chartTriangles"]
    atlas_verts = probe["atlasVertices"]

    summary = {"label": label, "ply": str(ply_path), "glb": str(glb_path),
               "probe": str(probe_path), "blender": str(blender_path),
               "errors": []}

    # --- probe vs independent PLY correspondence
    summary["probeVsPly"] = {
        "vertices": len(pverts),
        "plyVertices": int(len(ply_pos)),
        "maxPosDiff": float(np.max(np.abs(probe_pos - ply_pos.astype(np.float64))))
        if len(pverts) == len(ply_pos) else None,
        "maxRawNorDiff": float(np.max(np.abs(probe_raw_nor - ply_nor.astype(np.float64))))
        if len(pverts) == len(ply_pos) else None,
        "facesEqual": all(tuple(f["raw"]) == tuple(ply_faces[i])
                          for i, f in enumerate(probe_faces))
        if len(probe_faces) == len(ply_faces) else False,
    }
    summary["probe"] = {
        "raw": probe["raw"], "orientation": probe["orientation"],
        "atlas": {k: probe["atlas"][k] for k in
                  ("width", "height", "vertices", "triangles",
                   "duplicateVertices", "charts", "texelsPerUnit", "valid")},
        "export": probe["export"], "validation": probe["validation"],
        "options": probe["options"], "timings": probe["timings"],
    }
    summary["glb"] = {"bytes": glb["bytes"], "sha256": glb["sha256"],
                      "primitives": len(prims),
                      "prim0Vertices": int(len(gpos)),
                      "prim0Triangles": int(len(gidx)),
                      "images": glb["images"]}

    # --- atlas slot -> source face chain
    slot_of_face = {}
    for slot, src in enumerate(chart_tris):
        slot_of_face.setdefault(int(src), []).append(slot)
    summary["slotCounts"] = dict(Counter(len(v) for v in slot_of_face.values()))
    # duplicate source vertices in atlas (seam copies)
    src_counter = Counter(int(av["src"]) for av in atlas_verts)
    duplicated_src = {s for s, c in src_counter.items() if c > 1}
    summary["atlasDuplicatedSourceVertices"] = len(duplicated_src)

    # --- GLB slot correspondence vs probe atlas (float32 bytes)
    glb_slot_pos_mismatch = 0
    glb_slot_uv_mismatch = 0
    glb_slot_nor_mismatch = 0
    glb_slot_order_checked = 0
    expected_nor_f32 = np.zeros_like(gnor, dtype=np.float32)
    for ai, av in enumerate(atlas_verts):
        src = int(av["src"])
        n = probe_ori_nor[src]
        ln = float(np.linalg.norm(n))
        if ln > 0:
            expected_nor_f32[ai] = (n / ln).astype("<f4")
    for slot, stri in enumerate(atlas_tris):
        if slot >= len(gidx):
            break
        glb_slot_order_checked += 1
        for corner in range(3):
            pidx = int(gidx[slot][corner])
            aidx = int(stri[corner])
            if gpos[pidx].tobytes() != probe_pos[int(atlas_verts[aidx]["src"])].astype("<f4").tobytes():
                glb_slot_pos_mismatch += 1
            if guv[pidx].tobytes() != np.array(atlas_verts[aidx]["uv"], dtype=np.float64).astype("<f4").tobytes():
                glb_slot_uv_mismatch += 1
            if gnor[pidx].tobytes() != expected_nor_f32[aidx].tobytes():
                glb_slot_nor_mismatch += 1
    summary["glbVsAtlas"] = {
        "slotsChecked": glb_slot_order_checked,
        "positionByteMismatches": glb_slot_pos_mismatch,
        "uvByteMismatches": glb_slot_uv_mismatch,
        "normalByteMismatchesVsOrientedDouble": glb_slot_nor_mismatch,
    }

    # --- Blender axis fit + matching
    fit = fit_axis_transform(gpos, gnor, gidx, guv, bpos, b_polys,
                             b_loop_nor.tolist(), b_loop_uv.tolist())
    summary["axisFit"] = fit
    best = fit["best"]
    if best is None or fit["samples"] == 0 or best["posMatch"] != fit["samples"]:
        summary["errors"].append("axis fit failed on polygon-order samples")
        mat = np.eye(3)
        det = 1
    else:
        mat = np.asarray(best["matrix"], dtype=np.float64)
        det = best["det"]
    summary["axisTransform"] = {"matrixGlbToBlenderLocal": mat.tolist(),
                                "determinant": int(det),
                                "blenderMatrixWorld": bobj.get("matrix_world"),
                                "blenderMatrixWorldDeterminant":
                                    bobj.get("matrix_world_determinant")}
    inv_mat = mat.T

    def to_glb_frame(vecs_local):
        return _apply(inv_mat, np.asarray(vecs_local, dtype=np.float64))

    # Blender polygon -> GLB slot matching by ordered position triple key
    def glb_slot_key(slot):
        pts = gpos[gidx[slot]].astype("<f4")
        return tuple(pts[i].tobytes() for i in range(3))

    def blender_poly_key(poly):
        pts = to_glb_frame(np.asarray([bpos[v] for v in poly["vertices"]],
                                      dtype=np.float64)).astype("<f4")
        return tuple(pts[i].tobytes() for i in range(3))

    slot_keys = [glb_slot_key(s) for s in range(len(gidx))]
    slot_by_key = {}
    for s, k in enumerate(slot_keys):
        slot_by_key.setdefault(k, []).append(s)
    blender_slot = {}          # blender polygon index -> glb slot
    blender_key_ambiguous = 0
    blender_keys = [blender_poly_key(p) for p in b_polys]
    order_match = 0
    for pi in range(len(b_polys)):
        if pi < len(slot_keys) and blender_keys[pi] == slot_keys[pi]:
            order_match += 1
    for pi, poly in enumerate(b_polys):
        k = blender_keys[pi]
        cands = slot_by_key.get(k, [])
        if len(cands) == 1:
            blender_slot[pi] = cands[0]
        elif len(cands) > 1:
            blender_key_ambiguous += 1
            if pi in cands:
                blender_slot[pi] = pi
    # duplicate ordered-triple keys per representation
    def dup_key_stats(keys):
        c = Counter(keys)
        return {"distinct": len(c),
                "duplicateKeys": int(sum(1 for v in c.values() if v > 1)),
                "facesInDuplicateKeys": int(sum(v for v in c.values() if v > 1))}
    summary["blenderMatching"] = {
        "blenderPolygons": len(b_polys),
        "glbSlots": len(gidx),
        "polygonOrderMatchesSlotOrder": order_match,
        "ambiguousPolygonKeys": blender_key_ambiguous,
        "matchedPolygons": len(blender_slot),
        "glbSlotKeyStats": dup_key_stats(slot_keys),
        "blenderPolyKeyStats": dup_key_stats(blender_keys),
    }
    # slot -> blender polygon (inverse; first wins, duplicates recorded)
    slot_to_blender = {}
    for pi, s in blender_slot.items():
        slot_to_blender.setdefault(s, pi)

    # --- per-face records (source face identity via probe chain)
    records = []
    for fi, pf in enumerate(probe_faces):
        slots = slot_of_face.get(fi, [])
        rec = {"face": fi, "rawTri": pf["raw"], "oriTri": pf["ori"],
               "flipped": pf["flipped"], "slots": slots}
        raw_pos = probe_pos[np.asarray(pf["raw"])]
        raw_nor = probe_raw_nor[np.asarray(pf["raw"])]
        ori_pos = probe_pos[np.asarray(pf["ori"])]
        ori_nor = probe_ori_nor[np.asarray(pf["ori"])]
        rec["raw"] = face_predicate(raw_pos, raw_nor)
        rec["ori"] = face_predicate(ori_pos, ori_nor)
        if len(slots) == 1:
            slot = slots[0]
            rec["slot"] = slot
            gtri_idx = gidx[slot]
            rec["glb"] = face_predicate(gpos[gtri_idx].astype(np.float64),
                                        gnor[gtri_idx].astype(np.float64))
            bi = slot_to_blender.get(slot)
            rec["blenderPoly"] = bi
            if bi is not None:
                poly = b_polys[bi]
                btri_pos = bpos[np.asarray(poly["vertices"])]
                btri_nor = b_loop_nor[np.asarray(poly["loop_indices"])]
                bp = face_predicate(btri_pos, btri_nor)
                # Blender's own polygon normal dots (W72 predicate inputs)
                pn = np.asarray(poly["normal"], dtype=np.float64)
                bdots = [float(pn @ btri_nor[k]) for k in range(3)]
                bagree = sum(1 for d in bdots if d > 0.0)
                bp2 = dict(bp)
                bp2["polyNormalDots"] = bdots
                bp2["polyNormalAgree"] = bagree
                bp2["polyNormalArea"] = poly["area"]
                bp2["useSmooth"] = poly.get("use_smooth")
                rec["blender"] = bp2
                # loop divergence vs R @ GLB normals (corner order: Blender
                # polygon corner k corresponds to GLB slot corner k when the
                # ordered position triples match)
                exp_n = _apply(mat, gnor[gtri_idx].astype(np.float64))
                loop_diff = np.max(np.abs(btri_nor - exp_n)) if len(btri_nor) else 0.0
                rec["loopMaxAbsDiff"] = float(loop_diff)
                # geometric sign check: Blender poly normal vs R @ GLB geo unit
                if rec["glb"]["geoUnit"] is not None:
                    exp_g = _apply(mat, np.asarray([rec["glb"]["geoUnit"]]))
                    rec["blenderGeoDotExpected"] = float(pn @ exp_g[0])
                # UV correspondence: Blender uv vs (u, 1-v) of GLB corners
                if len(b_loop_uv) == len(bobj["loop_normal"]):
                    buv = b_loop_uv[np.asarray(poly["loop_indices"])]
                    guv_tri = guv[gtri_idx].astype(np.float64)
                    exp_uv = np.column_stack([guv_tri[:, 0], 1.0 - guv_tri[:, 1]])
                    rec["uvMaxAbsDiff"] = float(np.max(np.abs(buv - exp_uv)))
        # retained-normal corner (oriented == raw exactly at a corner vertex)
        rec["retainedNormalCorners"] = [
            int(pf["ori"][k]) for k in range(3)
            if np.array_equal(probe_ori_nor[pf["ori"][k]], probe_raw_nor[pf["ori"][k]])]
        rec["seamCorners"] = [int(pf["ori"][k]) for k in range(3)
                              if int(pf["ori"][k]) in duplicated_src]
        records.append(rec)

    # --- denominators and predicate counts
    def nondeg(rep_name):
        return [r for r in records
                if r.get(rep_name) is not None and not r[rep_name]["degenerate"]]

    common = []
    for r in records:
        if (r.get("raw") and not r["raw"]["degenerate"]
                and r.get("ori") and not r["ori"]["degenerate"]
                and r.get("glb") and not r["glb"]["degenerate"]
                and r.get("blender") is not None
                and r["blender"].get("polyNormalArea", 0.0) > 1e-12):
            common.append(r)
    summary["denominators"] = {
        "faces": len(records),
        "rawNondegenerate": len(nondeg("raw")),
        "oriNondegenerate": len(nondeg("ori")),
        "glbNondegenerate": len(nondeg("glb")),
        "blenderAreaGt1e12": sum(1 for r in records
                                 if r.get("blender") is not None
                                 and r["blender"].get("polyNormalArea", 0.0) > 1e-12),
        "commonNondegenerate": len(common),
    }

    def fail_counts(recs, rep):
        out = {"n": len(recs)}
        if rep == "blender":
            out["majorityFail"] = sum(1 for r in recs
                                      if r["blender"]["polyNormalAgree"] < 2)
            out["sumFail"] = sum(1 for r in recs
                                 if sum(r["blender"]["polyNormalDots"]) <= 0.0)
        else:
            out["majorityFail"] = sum(1 for r in recs if not r[rep]["majorityPass"])
            out["sumFail"] = sum(1 for r in recs if not r[rep]["sumPass"])
        return out

    summary["predicateCounts"] = {}
    for rep in ("raw", "ori", "glb"):
        own = nondeg(rep)
        summary["predicateCounts"][rep + "Own"] = fail_counts(own, rep)
        summary["predicateCounts"][rep + "Common"] = fail_counts(
            [r for r in common if not r[rep]["degenerate"]], rep) if common else {"n": 0}
    summary["predicateCounts"]["blenderCommon"] = fail_counts(common, "blender") if common else {"n": 0}
    # W72 legacy denominators for reference
    legacy_blender_mismatch = bobj.get("w72_mismatch_faces")
    summary["w72Legacy"] = {
        "blenderMajorityMismatchFacesAllPolygons": legacy_blender_mismatch,
        "blenderSkippedAreaFaces": bobj.get("w72_skipped_area_faces"),
        "blenderPolygons": bobj.get("polygons"),
    }
    # strict legacy winding (degenerate counts as pass, all GLB slots)
    if len(gidx):
        p0 = gpos[gidx[:, 0]].astype(np.float64)
        p1 = gpos[gidx[:, 1]].astype(np.float64)
        p2 = gpos[gidx[:, 2]].astype(np.float64)
        gn = np.cross(p1 - p0, p2 - p0)
        mn = (gnor[gidx[:, 0]].astype(np.float64) + gnor[gidx[:, 1]].astype(np.float64)
              + gnor[gidx[:, 2]].astype(np.float64))
        dot = np.einsum("ij,ij->i", gn, mn)
        area = np.linalg.norm(gn, axis=1)
        ok = (dot > 0) | (area == 0)
        summary["w72Legacy"]["strictWindingAgreementGLB"] = float(np.mean(ok))
        summary["w72Legacy"]["strictDegenerateSlots"] = int(np.sum(area == 0))

    # --- cross-tab on common denominator + primary classification
    crosstab = Counter()
    primaries = Counter()
    interesting = []
    bad_ori_faces = set()
    # edge audit (oriented welded) is computed below; second pass adds flags
    for r in common:
        key = (bool(r["ori"]["majorityPass"]), bool(r["ori"]["sumPass"]),
               bool(r["glb"]["majorityPass"]), bool(r["glb"]["sumPass"]),
               bool(r["blender"]["polyNormalAgree"] >= 2),
               bool(sum(r["blender"]["polyNormalDots"]) > 0.0))
        crosstab[key] += 1
    summary["crosstabOriMajOriSumGlbMajGlbSumBlMajBlSum"] = {
        str(k): v for k, v in sorted(crosstab.items())}

    # edge audits per representation (welded by exact float32 positions)
    audits = {}
    raw_weld, _ = weld_by_position(ply_pos)
    raw_tris_w = np.array([[raw_weld[v] for v in f["raw"]] for f in probe_faces],
                          dtype=np.int64).reshape(-1, 3) if probe_faces else np.zeros((0, 3), dtype=np.int64)
    ori_tris_w = np.array([[raw_weld[v] for v in f["ori"]] for f in probe_faces],
                          dtype=np.int64).reshape(-1, 3) if probe_faces else np.zeros((0, 3), dtype=np.int64)
    audits["raw"] = edge_audit(raw_tris_w)
    audits["ori"] = edge_audit(ori_tris_w)
    glb_weld, _ = weld_by_position(gpos)
    audits["glb"] = edge_audit(glb_weld[gidx])
    b_weld, _ = weld_by_position(bpos.astype("<f4"))
    b_tris_w = np.array([[b_weld[v] for v in p["vertices"]] for p in b_polys],
                        dtype=np.int64).reshape(-1, 3) if b_polys else np.zeros((0, 3), dtype=np.int64)
    audits["blender"] = edge_audit(b_tris_w)
    bad_ori_faces = audits["ori"]["badFacesProduction"]
    for rep in audits:
        audits[rep] = {k: (sorted(v)[:20] if k == "badFacesProduction" and len(v) > 20 else
                           (len(v) if k == "badFacesProduction" else v))
                       for k, v in audits[rep].items()}
        if isinstance(audits[rep].get("badFacesProduction"), list):
            audits[rep]["badFacesProductionCount"] = len(bad_ori_faces) if rep == "ori" else None
    summary["edgeAuditsWelded"] = audits

    for r in common:
        sensitive = False
        if r["glb"]["dots"] is not None:
            sensitive = (min(abs(x) for x in r["glb"]["dots"]) <= 1e-6
                         or abs(r["glb"]["sumDots"]) <= 1e-6)
        # Material loop divergence: a Blender corner dot (Blender polygon
        # normal x loop normal) has a different sign than the same corner
        # dot computed from the packed GLB data. Component-wise loop
        # differences below this are Blender's INT16 custom-normal storage
        # quantization (reported separately as diff tiers) and cannot by
        # themselves flip a predicate outcome.
        blender_dots = r["blender"]["polyNormalDots"]
        glb_dots = r["glb"]["dots"]
        material_flip = any((bd > 0.0) != (gd > 0.0)
                            for bd, gd in zip(blender_dots, glb_dots))
        flags = {
            "blenderMajPass": bool(r["blender"]["polyNormalAgree"] >= 2),
            "glbMajPass": bool(r["glb"]["majorityPass"]),
            "glbSumPass": bool(r["glb"]["sumPass"]),
            "oriMajPass": bool(r["ori"]["majorityPass"]),
            "loopDivergent": bool(material_flip),
            "geoFlip": bool(r.get("blenderGeoDotExpected", 1.0) <= 0.0),
            "sensitive": bool(sensitive),
        }
        r["_flags"] = flags
        r["_edgeConflictOri"] = r["face"] in bad_ori_faces
        if not flags["blenderMajPass"]:
            primaries[classify_primary(flags)] += 1
        is_interesting = (
            not flags["blenderMajPass"] or not flags["glbMajPass"]
            or not flags["glbSumPass"] or not flags["oriMajPass"]
            or not r["ori"]["sumPass"] or sensitive
            or flags["loopDivergent"] or flags["geoFlip"]
            or r["_edgeConflictOri"] or r["retainedNormalCorners"])
        if is_interesting and len(interesting) < 5000:
            entry = {
                "face": r["face"], "slot": r.get("slot"),
                "blenderPoly": r.get("blenderPoly"),
                "flipped": r["flipped"],
                "rawTri": r["rawTri"], "oriTri": r["oriTri"],
                "rawDots": r["raw"]["dots"], "oriDots": r["ori"]["dots"],
                "glbDots": r["glb"]["dots"],
                "blenderDots": r["blender"]["polyNormalDots"],
                "oriSum": r["ori"]["sumDots"], "glbSum": r["glb"]["sumDots"],
                "blenderSum": float(sum(r["blender"]["polyNormalDots"])),
                "glbArea": r["glb"]["area"], "blenderArea": r["blender"]["polyNormalArea"],
                "loopMaxAbsDiff": r.get("loopMaxAbsDiff"),
                "blenderGeoDotExpected": r.get("blenderGeoDotExpected"),
                "uvMaxAbsDiff": r.get("uvMaxAbsDiff"),
                "retainedNormalCorners": r["retainedNormalCorners"],
                "seamCorners": r["seamCorners"],
                "edgeConflictOri": r["_edgeConflictOri"],
                "sensitiveMargin": bool(sensitive),
                "flags": flags,
                "primary": (classify_primary(flags)
                            if not flags["blenderMajPass"] else None),
            }
            interesting.append(entry)
    summary["blenderMajorityFailPrimary"] = dict(primaries)
    summary["loopDivergentCommonFaces"] = sum(
        1 for r in common if r["_flags"]["loopDivergent"])
    summary["loopDiffTierCountsCommon"] = {
        f">{t:g}": sum(1 for r in common if r.get("loopMaxAbsDiff", 0.0) > t)
        for t in (1e-4, 1e-3, 1e-2)}
    summary["maxLoopAbsDiffCommon"] = (
        max((r.get("loopMaxAbsDiff", 0.0) for r in common), default=0.0))
    summary["maxUvAbsDiffCommon"] = (
        max((r.get("uvMaxAbsDiff", 0.0) for r in common
             if r.get("uvMaxAbsDiff") is not None), default=None))
    summary["sensitiveMarginCommonFaces"] = sum(
        1 for r in common if r["_flags"]["sensitive"])
    summary["edgeConflictOriCommonFaces"] = sum(
        1 for r in common if r["_edgeConflictOri"])
    summary["retainedNormalCommonFaces"] = sum(
        1 for r in common if r["retainedNormalCorners"])
    summary["interestingFaces"] = interesting
    summary["interestingFacesTruncated"] = (
        sum(1 for r in common) - len(interesting)
        if len(interesting) >= 5000 else 0)
    summary["blenderObject"] = {
        "name": bobj.get("name"), "vertices": bobj.get("vertices"),
        "polygons": bobj.get("polygons"), "loops": bobj.get("loops"),
        "uvLayers": bobj.get("uv_layers"),
        "hasCustomNormals": bobj.get("has_custom_normals"),
        "attributes": bobj.get("attributes"),
    }
    # strip private flags from any accidental leakage (records are not dumped)
    for r in records:
        r.pop("_flags", None)
        r.pop("_edgeConflictOri", None)
    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--probe", required=True)
    ap.add_argument("--glb", required=True)
    ap.add_argument("--blender", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    result = analyze(args.label, args.ply, args.probe, args.glb, args.blender)
    out = Path(args.json)
    out.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(result, indent=1, sort_keys=True, allow_nan=False) + "\n"
    out.write_text(text, encoding="utf-8", newline="\n")
    den = result["denominators"]
    pc = result["predicateCounts"]
    print(f"W91ANALYZE {args.label} common={den['commonNondegenerate']} "
          f"blenderMajFailCommon={pc.get('blenderCommon', {}).get('majorityFail')} "
          f"glbMajFailCommon={pc.get('glbCommon', {}).get('majorityFail')} "
          f"glbSumFailCommon={pc.get('glbCommon', {}).get('sumFail')} "
          f"errors={result['errors']}")
    return 1 if result["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
