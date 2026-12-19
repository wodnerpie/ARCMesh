"""W72 independent strict GLB parser (evaluation only).

Parses a GLB container from scratch (no production code), welds prim0 by
exact float32 position bytes, re-derives topology, and compares it against
an independently parsed production PLY. Also decodes the embedded PNG and
reports per-welded-component vertex-sampled black fractions.

Usage:
  python tools/w72_glb_strict.py --glb PATH --ply PATH --json OUT.json
"""

import argparse
import hashlib
import io
import json
import struct
import sys
from collections import Counter, defaultdict

import numpy as np
from PIL import Image


def parse_glb(path):
    data = open(path, "rb").read()
    if len(data) < 20 or data[:4] != b"glTF":
        raise ValueError("not a GLB")
    version, total = struct.unpack_from("<II", data, 4)
    if version != 2 or total != len(data):
        raise ValueError(f"bad GLB header version={version} total={total} len={len(data)}")
    off = 12
    js = None
    bin_chunk = None
    while off < len(data):
        clen, ctype = struct.unpack_from("<I4s", data, off)
        off += 8
        payload = data[off:off + clen]
        if ctype == b"JSON":
            js = json.loads(payload.decode("utf-8"))
        elif ctype == b"BIN\x00":
            bin_chunk = payload
        off += clen
    if js is None or bin_chunk is None:
        raise ValueError("missing JSON or BIN chunk")

    def accessor_array(index):
        acc = js["accessors"][index]
        bv = js["bufferViews"][acc["bufferView"]]
        start = bv.get("byteOffset", 0) + acc.get("byteOffset", 0)
        count = acc["count"]
        ctype = acc["componentType"]
        atype = acc["type"]
        ncomp = {"SCALAR": 1, "VEC2": 2, "VEC3": 3, "VEC4": 4}[atype]
        dtype = {5126: np.float32, 5123: np.uint16, 5125: np.uint32, 5121: np.uint8}[ctype]
        itemsize = np.dtype(dtype).itemsize * ncomp
        stride = bv.get("byteStride", itemsize)
        raw = np.frombuffer(bin_chunk, dtype=np.uint8, count=stride * (count - 1) + itemsize,
                            offset=start) if count else np.zeros(0, dtype=np.uint8)
        if stride == itemsize:
            arr = np.frombuffer(bin_chunk, dtype=dtype, count=count * ncomp, offset=start)
            return arr.reshape(count, ncomp) if ncomp > 1 else arr.reshape(count)
        rows = [np.frombuffer(bin_chunk, dtype=dtype, count=ncomp,
                               offset=start + i * stride) for i in range(count)]
        arr = np.stack(rows) if rows else np.zeros((0, ncomp), dtype=dtype)
        return arr if ncomp > 1 else arr.reshape(count)

    prims = []
    for mesh in js.get("meshes", []):
        for prim in mesh.get("primitives", []):
            entry = {"attributes": {}}
            for key, ai in prim.get("attributes", {}).items():
                entry["attributes"][key] = accessor_array(ai)
            if "indices" in prim:
                entry["indices"] = accessor_array(prim["indices"]).astype(np.int64)
            entry["material"] = prim.get("material")
            entry["mode"] = prim.get("mode", 4)
            prims.append(entry)
    images = []
    for img in js.get("images", []):
        bv = js["bufferViews"][img["bufferView"]]
        start = bv.get("byteOffset", 0)
        payload = bin_chunk[start:start + bv["byteLength"]]
        images.append({"mimeType": img.get("mimeType"), "bytes": payload,
                       "sha256": hashlib.sha256(payload).hexdigest()})
    return {"bytes": len(data), "json": js, "prims": prims, "images": images}


def parse_ply(path):
    data = open(path, "rb").read()
    end = data.find(b"end_header") + len(b"end_header") + 1
    header = data[:end].decode()
    nv = nf = None
    for line in header.splitlines():
        if line.startswith("element vertex"):
            nv = int(line.split()[-1])
        if line.startswith("element face"):
            nf = int(line.split()[-1])
    off = end
    verts = np.frombuffer(data, dtype="<f4", count=nv * 7, offset=off).reshape(nv, 7)
    off += nv * 28
    faces = []
    for _ in range(nf):
        c = data[off]
        off += 1
        f = struct.unpack_from("<%dI" % c, data, off)
        off += 4 * c
        faces.append(f)
    return verts[:, :3].copy(), faces


def topology(welded_tris):
    """welded_tris: (n,3) int array. Returns edge/component census."""
    edge_count = Counter()
    directed = Counter()
    for a, b, c in welded_tris:
        for x, y in ((a, b), (b, c), (c, a)):
            edge_count[(min(x, y), max(x, y))] += 1
            directed[(x, y)] += 1
    boundary = sum(1 for v in edge_count.values() if v == 1)
    nonmanifold = sum(1 for v in edge_count.values() if v > 2)
    misoriented = 0
    for (x, y), cnt in directed.items():
        if x < y and cnt > 1:
            misoriented += cnt - 1
    return edge_count, boundary, nonmanifold, misoriented


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glb", required=True)
    ap.add_argument("--ply", required=True)
    ap.add_argument("--json", required=True)
    args = ap.parse_args()
    report = {"glb": args.glb, "ply": args.ply, "errors": []}
    try:
        glb = parse_glb(args.glb)
    except Exception as exc:  # noqa: BLE001
        report["errors"].append(f"glb parse: {exc}")
        with open(args.json, "w", newline="\n") as fh:
            json.dump(report, fh, indent=1, sort_keys=True)
            fh.write("\n")
        return 1
    js = glb["json"]
    report["bytes"] = glb["bytes"]
    report["generator"] = js.get("asset", {}).get("generator")
    report["extras"] = js.get("asset", {}).get("extras")
    report["primitive_count"] = len(glb["prims"])
    report["materials"] = js.get("materials", [])
    if not glb["prims"]:
        report["errors"].append("no primitives")
    prim = glb["prims"][0] if glb["prims"] else {"attributes": {}, "indices": []}
    pos = prim["attributes"].get("POSITION")
    nor = prim["attributes"].get("NORMAL")
    uv = prim["attributes"].get("TEXCOORD_0")
    idx = prim["indices"]
    report["prim0_vertices"] = int(len(pos)) if pos is not None else 0
    report["prim0_triangles"] = int(len(idx) // 3) if len(idx) else 0
    report["index_min"] = int(idx.min()) if len(idx) else 0
    report["index_max"] = int(idx.max()) if len(idx) else 0
    report["indices_in_range"] = bool(len(idx) and idx.max() < len(pos))

    ply_pos, ply_faces = parse_ply(args.ply)
    report["ply_vertices"] = int(len(ply_pos))
    report["ply_triangles"] = len(ply_faces)

    # Weld by exact float32 position bytes.
    pos_bytes = pos.tobytes()
    n = len(pos)
    keys = np.frombuffer(pos_bytes, dtype=np.uint8).reshape(n, 12)
    uniq_bytes, weld_id = np.unique(keys, axis=0, return_inverse=True)
    welded_pos = np.frombuffer(uniq_bytes.tobytes(), dtype="<f4").reshape(-1, 3)
    report["welded_vertices"] = int(len(welded_pos))
    tris = idx.reshape(-1, 3)
    wtris = weld_id[tris]
    degenerate = int(np.sum((wtris[:, 0] == wtris[:, 1]) | (wtris[:, 1] == wtris[:, 2])
                            | (wtris[:, 2] == wtris[:, 0])))
    report["degenerate_welded_triangles"] = degenerate
    edge_count, boundary, nonmanifold, misoriented = topology(wtris.tolist())
    report["glb_boundary_edges"] = boundary
    report["glb_nonmanifold_edges"] = nonmanifold
    report["glb_misoriented_edges"] = misoriented
    report["glb_edges"] = len(edge_count)
    report["glb_euler"] = int(len(welded_pos) - len(edge_count) + len(wtris))

    # Vertex-connected components over welded vertices.
    parent = list(range(len(welded_pos)))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb

    for a, b, c in wtris.tolist():
        union(int(a), int(b))
        union(int(b), int(c))
    comp_faces = Counter()
    comp_of_welded = {}
    for wi in range(len(welded_pos)):
        comp_of_welded[wi] = find(wi)
    for a, _b, _c in wtris.tolist():
        comp_faces[find(int(a))] += 1
    face_counts = sorted(comp_faces.values(), reverse=True)
    report["glb_vertex_components"] = len(face_counts)
    report["glb_component_face_counts"] = face_counts
    report["glb_largest_component_fraction"] = (
        face_counts[0] / len(wtris) if face_counts else 0.0)

    # PLY topology census (same definitions).
    p_edge, p_boundary, p_nonmanifold, p_misoriented = topology(
        [tuple(f) for f in ply_faces])
    report["ply_boundary_edges"] = p_boundary
    report["ply_nonmanifold_edges"] = p_nonmanifold
    report["ply_misoriented_edges"] = p_misoriented
    ply_parent = list(range(len(ply_pos)))

    def pfind(a):
        while ply_parent[a] != a:
            ply_parent[a] = ply_parent[ply_parent[a]]
            a = ply_parent[a]
        return a

    for a, b, c in ply_faces:
        ra, rb, rc = pfind(a), pfind(b), pfind(c)
        ply_parent[ra] = rb
        ply_parent[rc] = rb
    p_comp = Counter(pfind(int(f[0])) for f in ply_faces)
    report["ply_vertex_components"] = len(p_comp)
    report["ply_component_face_counts"] = sorted(p_comp.values(), reverse=True)

    # Position set/multiset agreement.
    glb_pos_set = set(map(bytes, keys))
    ply_keys = ply_pos.astype("<f4").tobytes()
    ply_keys = np.frombuffer(ply_keys, dtype=np.uint8).reshape(len(ply_pos), 12)
    ply_pos_set = set(map(bytes, ply_keys))
    report["position_set_equal"] = glb_pos_set == ply_pos_set
    # Triangle identity agreement: unordered welded-position triples.
    def tri_key(pa, pb, pc):
        return frozenset((pa, pb, pc))

    glb_unordered = Counter()
    for a, b, c in tris.tolist():
        glb_unordered[tri_key(bytes(keys[a]), bytes(keys[b]), bytes(keys[c]))] += 1
    ply_unordered = Counter()
    for a, b, c in ply_faces:
        ply_unordered[tri_key(bytes(ply_keys[a]), bytes(ply_keys[b]),
                              bytes(ply_keys[c]))] += 1
    report["triangles_unordered_equal"] = glb_unordered == ply_unordered
    glb_directed = Counter()
    for a, b, c in tris.tolist():
        glb_directed[(bytes(keys[a]), bytes(keys[b]), bytes(keys[c]))] += 1
    ply_directed = Counter()
    for a, b, c in ply_faces:
        ply_directed[(bytes(ply_keys[a]), bytes(ply_keys[b]), bytes(ply_keys[c]))] += 1
    report["triangles_directed_equal"] = glb_directed == ply_directed

    # Normals / UVs.
    if nor is not None:
        lengths = np.linalg.norm(nor.astype(np.float64), axis=1)
        report["normal_length_max_error"] = float(np.max(np.abs(lengths - 1.0))) if len(lengths) else 0.0
        report["normal_nonfinite"] = int(np.sum(~np.isfinite(nor)))
        # winding agreement: geometric normal vs mean vertex normal
        p0 = pos[tris[:, 0]].astype(np.float64)
        p1 = pos[tris[:, 1]].astype(np.float64)
        p2 = pos[tris[:, 2]].astype(np.float64)
        gn = np.cross(p1 - p0, p2 - p0)
        mn = (nor[tris[:, 0]].astype(np.float64) + nor[tris[:, 1]].astype(np.float64)
              + nor[tris[:, 2]].astype(np.float64))
        dot = np.einsum("ij,ij->i", gn, mn)
        area = np.linalg.norm(gn, axis=1)
        ok = (dot > 0) | (area == 0)
        report["winding_agreement"] = float(np.mean(ok)) if len(ok) else 0.0
        report["signed_volume"] = float(np.einsum("ij,ij->i", p0, np.cross(p1, p2)).sum() / 6.0)
    if uv is not None:
        report["uv_min"] = [float(uv[:, 0].min()), float(uv[:, 1].min())]
        report["uv_max"] = [float(uv[:, 0].max()), float(uv[:, 1].max())]
        report["uv_out_of_range"] = int(np.sum((uv < 0) | (uv > 1)))
        report["uv_nonfinite"] = int(np.sum(~np.isfinite(uv)))
    report["position_nonfinite"] = int(np.sum(~np.isfinite(pos))) if pos is not None else -1
    ext = np.ptp(pos.astype(np.float64), axis=0) if pos is not None else [0, 0, 0]
    report["sorted_extents"] = [float(v) for v in sorted(ext.tolist())]

    # PNG.
    if glb["images"]:
        payload = glb["images"][0]["bytes"]
        report["png_bytes"] = len(payload)
        report["png_sha256"] = glb["images"][0]["sha256"]
        img = Image.open(io.BytesIO(payload)).convert("RGB")
        arr = np.asarray(img)
        report["png_width"] = int(arr.shape[1])
        report["png_height"] = int(arr.shape[0])
        black = np.all(arr == 0, axis=2)
        report["png_black_fraction"] = float(np.mean(black))
        report["png_unique_colours"] = int(len(np.unique(
            arr.reshape(-1, 3), axis=0))) if arr.size else 0
        report["png_channel_std"] = [float(arr[:, :, c].std()) for c in range(3)]
        # Per-component vertex-sampled black fraction.
        if uv is not None:
            W, H = arr.shape[1], arr.shape[0]
            xs = np.clip((uv[:, 0].astype(np.float64) * W).astype(int), 0, W - 1)
            ys = np.clip((uv[:, 1].astype(np.float64) * H).astype(int), 0, H - 1)
            sampled_black = black[ys, xs]
            per_comp = defaultdict(lambda: [0, 0])
            comp_of_prim = {}
            for i, wi in enumerate(weld_id.tolist()):
                comp_of_prim[i] = find(int(wi))
            for i in range(len(pos)):
                cell = per_comp[comp_of_prim[i]]
                cell[0] += 1
                cell[1] += int(sampled_black[i])
            comp_list = []
            face_by_root = comp_faces
            for root, (total, blk) in per_comp.items():
                comp_list.append({
                    "faces": int(face_by_root.get(root, 0)),
                    "prim_vertices": int(total),
                    "black_samples": int(blk),
                    "black_fraction": float(blk / total) if total else 0.0,
                })
            comp_list.sort(key=lambda e: (-e["faces"], -e["prim_vertices"]))
            report["components_vertex_black"] = comp_list
    report["passed"] = (
        not report["errors"]
        and report["position_set_equal"]
        and report["triangles_unordered_equal"]
        and boundary == p_boundary
        and nonmanifold == p_nonmanifold
        and misoriented == p_misoriented
        and report["glb_vertex_components"] == report["ply_vertex_components"]
        and report["glb_component_face_counts"] == report["ply_component_face_counts"]
    )
    with open(args.json, "w", newline="\n") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
        fh.write("\n")
    print("W72STRICT passed=%s errors=%s" % (report["passed"],
          "; ".join(report["errors"]) if report["errors"] else "none"))
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
