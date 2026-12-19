#!/usr/bin/env python3
"""W57 independent PLY auditor (stdlib only; no ARCMesh code imported).

Fresh implementation for W57 (topology definitions as frozen in
W52/W53/W54): binary_little_endian PLY, float32 vertex properties,
uchar/uint32 triangle lists. Recomputes edge incidence (boundary /
non-manifold / misoriented), duplicate/repeated/degenerate censuses
(exact integer zero-area on the float32 values), vertex- and
edge-components with size multisets, pinched vertices, boundary-edge
set identity, and header/vertex-block SHA-256 for byte-preservation
gates. Used only by w57_evaluate.py (frozen prospective run).
"""
import hashlib
import math
import struct
from collections import Counter, defaultdict


def read_ply(path):
    data = open(path, "rb").read()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii")
    props = []
    nv = nf = 0
    in_v = in_f = False
    face_count_bytes = 1
    for line in header.splitlines():
        t = line.split()
        if not t:
            continue
        if t[0] == "element":
            in_v = t[1] == "vertex"
            in_f = t[1] == "face"
            if in_v:
                nv = int(t[2])
            if in_f:
                nf = int(t[2])
        elif t[0] == "property" and in_v:
            props.append(t[2])
        elif t[0] == "property" and in_f:
            face_count_bytes = 1 if t[2] in ("uchar", "uint8") else 4
    assert props[:3] == ["x", "y", "z"], props
    stride = 4 * len(props)
    verts = []
    off = end
    fmt = "<" + "f" * len(props)
    for _ in range(nv):
        vals = struct.unpack_from(fmt, data, off)
        off += stride
        verts.append(vals)
    vertex_block_sha256 = hashlib.sha256(data[end:end + nv * stride]).hexdigest()
    tris = []
    for _ in range(nf):
        c = data[off] if face_count_bytes == 1 else struct.unpack_from("<I", data, off)[0]
        off += face_count_bytes
        assert c == 3
        tris.append(struct.unpack_from("<III", data, off))
        off += 12
    assert off == len(data), (off, len(data))
    info = {
        "header_sha256": hashlib.sha256(data[:end]).hexdigest(),
        "vertex_block_sha256": vertex_block_sha256,
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
        "props": props,
    }
    return verts, tris, info


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        p = self.p
        while p[x] != x:
            p[x] = p[p[x]]
            x = p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def _scaled_ints(values):
    """Exact scaled integers for float32 values on one axis.

    float.as_integer_ratio() gives num/2^k exactly; scaling by the max
    k over the axis yields integers with the same ordering/differences
    up to the common positive factor 2^kmax, so cross-product zero tests
    on scaled ints are exact."""
    ratios = [v.as_integer_ratio() for v in values]
    kmax = 0
    for num, den in ratios:
        k = den.bit_length() - 1
        assert den == (1 << k)
        kmax = max(kmax, k)
    out = []
    for num, den in ratios:
        k = den.bit_length() - 1
        out.append(num << (kmax - k))
    return out


def _exact_zero_area(pa, pb, pc):
    xs = _scaled_ints([pa[0], pb[0], pc[0]])
    ys = _scaled_ints([pa[1], pb[1], pc[1]])
    zs = _scaled_ints([pa[2], pb[2], pc[2]])
    ux, uy, uz = xs[1] - xs[0], ys[1] - ys[0], zs[1] - zs[0]
    vx, vy, vz = xs[2] - xs[0], ys[2] - ys[0], zs[2] - zs[0]
    return (uy * vz - uz * vy == 0 and uz * vx - ux * vz == 0
            and ux * vy - uy * vx == 0)


def _sha_of_sorted_ints(items):
    h = hashlib.sha256()
    for a, b in items:
        h.update(struct.pack("<II", a, b))
    return h.hexdigest()


def _multiset_sha(counter):
    h = hashlib.sha256()
    for size in sorted(counter.elements()):
        h.update(struct.pack("<q", size))
    return h.hexdigest()


def audit(verts, tris):
    V, F = len(verts), len(tris)
    pos = [(v[0], v[1], v[2]) for v in verts]
    repeated = 0
    degenerate = 0
    edge_inc = defaultdict(list)  # (min,max) -> list of forward bools
    edge_faces = defaultdict(list)
    dsu_v = DSU(V)
    dsu_f = DSU(F)
    unoriented = Counter()
    total_area = 0.0
    for fi, t in enumerate(tris):
        unoriented[tuple(sorted(t))] += 1
        if t[0] == t[1] or t[1] == t[2] or t[0] == t[2]:
            repeated += 1
            continue
        a, b, c = pos[t[0]], pos[t[1]], pos[t[2]]
        if _exact_zero_area(a, b, c):
            degenerate += 1
        ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
        vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
        cx, cy, cz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        total_area += 0.5 * math.sqrt(cx * cx + cy * cy + cz * cz)
        for k in range(3):
            x, y = t[k], t[(k + 1) % 3]
            e = (x, y) if x < y else (y, x)
            edge_inc[e].append(x < y)
            edge_faces[e].append(fi)
            dsu_v.union(x, y)
    boundary = sorted(e for e, l in edge_inc.items() if len(l) == 1)
    nonmanifold = sum(1 for l in edge_inc.values() if len(l) > 2)
    misoriented = sorted(e for e, l in edge_inc.items()
                          if len(l) == 2 and l[0] == l[1])
    dup_extra = sum(n - 1 for n in unoriented.values() if n > 1)
    # duplicate float32 positions (exact tuples; -0.0 == 0.0 in Python)
    pos_counts = Counter(pos)
    dup_groups = sum(1 for n in pos_counts.values() if n > 1)
    dup_extra_v = sum(n - 1 for n in pos_counts.values() if n > 1)
    # vertex components: faces grouped by the vertex-component of their
    # vertices (largest_vertex_faces counts FACES, as in W52/W53).
    face_roots_v = Counter()
    comp_roots = set()
    for t in tris:
        r = dsu_v.find(t[0])
        comp_roots.add(r)
        face_roots_v[r] += 1
    v_sizes = Counter(face_roots_v.values())
    # edge components (faces joined by shared undirected edge)
    for _e, faces in edge_faces.items():
        for other in faces[1:]:
            dsu_f.union(faces[0], other)
    f_roots = Counter(dsu_f.find(f) for f in range(F))
    e_sizes = Counter(f_roots.values())
    # pinched vertices: incident faces span >1 edge-component
    v_comps = defaultdict(set)
    for fi, t in enumerate(tris):
        cid = dsu_f.find(fi)
        for v in t:
            v_comps[v].add(cid)
    pinched = sum(1 for s in v_comps.values() if len(s) > 1)

    def largest(counter):
        return max(counter.elements(), default=0)

    def rank2(counter):
        sizes = sorted(counter.elements(), reverse=True)
        return sizes[1] if len(sizes) > 1 else 0

    return {
        "vertices": V,
        "triangles": F,
        "edges": len(edge_inc),
        "boundary_edges": len(boundary),
        "boundary_set_sha256": _sha_of_sorted_ints(boundary),
        "non_manifold_edges": nonmanifold,
        "misoriented_edges": len(misoriented),
        "repeated_index_triangles": repeated,
        "degenerate_zero_area_triangles": degenerate,
        "duplicate_triangles_extra": dup_extra,
        "duplicate_position_groups": dup_groups,
        "duplicate_extra_vertices": dup_extra_v,
        "vertex_components": len(comp_roots),
        "edge_component_count": sum(e_sizes.values()),
        "pinched_vertices": pinched,
        "largest_vertex_faces": largest(v_sizes),
        "largest_edge_faces": largest(e_sizes),
        "rank2_vertex_faces": rank2(v_sizes),
        "rank2_edge_faces": rank2(e_sizes),
        "vertex_sizes_sha256": _multiset_sha(v_sizes),
        "edge_sizes_sha256": _multiset_sha(e_sizes),
        "unoriented_multiset_sha256": hashlib.sha256(
            b"".join(struct.pack("<III", *t) for t in sorted(unoriented.elements()))).hexdigest(),
        "total_area": total_area,
    }
