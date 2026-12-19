#!/usr/bin/env python3
"""W54 independent mesh auditor (stdlib only, does not import ARCMesh code).

Reads binary_little_endian PLY with float32 vertex properties and
uchar-count uint32 triangle faces. Recomputes edge incidence / winding /
components / pinches / areas, directed-edge sets, raw header+vertex-block
byte hashes for preservation checks, and analytic-gradient sign checks for
the W54 fixtures (fields reimplemented here from the frozen definitions;
see w54_fixtures.cpp comments). Vertex-component: union by triangle edges.
Edge-component: faces joined by a shared undirected edge. Pinched vertex:
incident faces span >1 edge-component.
"""
import hashlib
import math
import struct
from collections import Counter, defaultdict

TYPE_SIZE = {
    "char": 1, "int8": 1, "uchar": 1, "uint8": 1,
    "short": 2, "int16": 2, "ushort": 2, "uint16": 2,
    "int": 4, "int32": 4, "uint": 4, "uint32": 4, "float": 4, "float32": 4,
    "double": 8, "float64": 8, "longlong": 8, "int64": 8, "ulonglong": 8, "uint64": 8,
}


def read_ply(path):
    data = open(path, "rb").read()
    marker = data.index(b"end_header")
    nl = data.index(b"\n", marker)
    header_end = nl + 1
    header = data[:header_end].decode("ascii")
    nv = nf = 0
    in_v = in_f = False
    props = []  # (name, type, offset, size)
    off = 0
    face_stride = None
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
            elif in_f:
                nf = int(t[2])
        elif t[0] == "property" and in_v:
            size = TYPE_SIZE[t[1]]
            props.append((t[2], t[1], off, size))
            off += size
        elif t[0] == "property" and in_f and len(t) >= 5 and t[1] == "list":
            face_count_bytes = TYPE_SIZE[t[2]]
            face_stride = face_count_bytes + 3 * TYPE_SIZE[t[3]]
    stride = off
    assert face_stride is not None
    by_name = {p[0]: p for p in props}
    for need in ("x", "y", "z"):
        assert need in by_name and by_name[need][1] in ("float", "float32"), need
    has_n = all(k in by_name for k in ("nx", "ny", "nz"))

    def fval(rec_off, name):
        o = rec_off + by_name[name][2]
        return struct.unpack_from("<f", data, o)[0]

    verts = []
    for i in range(nv):
        base = header_end + i * stride
        rec = [fval(base, n) if sz == 4 else None for (n, _t, _o, sz) in props]
        verts.append(tuple(rec))
    name_idx = {p[0]: i for i, p in enumerate(props)}
    xi, yi, zi = name_idx["x"], name_idx["y"], name_idx["z"]
    tris = []
    foff = header_end + nv * stride
    for i in range(nf):
        base = foff + i * face_stride
        if face_count_bytes == 1:
            cnt = data[base]
            ioff = base + 1
        else:
            cnt = struct.unpack_from("<I", data, base)[0]
            ioff = base + 4
        assert cnt == 3, (i, cnt)
        tris.append(struct.unpack_from("<III", data, ioff))
    assert header_end + nv * stride + nf * face_stride == len(data)
    info = {
        "header_bytes": data[:header_end],
        "vertex_block": data[header_end:header_end + nv * stride],
        "props": [p[0] for p in props],
        "has_normals": has_n,
        "xi": xi, "yi": yi, "zi": zi,
        "ni": (name_idx.get("nx"), name_idx.get("ny"), name_idx.get("nz")),
        "sha256": hashlib.sha256(data).hexdigest(),
        "size": len(data),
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
        a, b = self.find(a), self.find(b)
        if a != b:
            self.p[b] = a


def audit(verts, tris, info):
    V, F = len(verts), len(tris)
    xi, yi, zi = info["xi"], info["yi"], info["zi"]
    pos = [(v[xi], v[yi], v[zi]) for v in verts]
    repeated = 0
    edge_inc = defaultdict(list)
    dsu_v = DSU(V)
    used = [False] * V
    areas = []
    dup_counter = Counter()
    for fi, t in enumerate(tris):
        dup_counter[tuple(sorted(t))] += 1
        if t[0] == t[1] or t[1] == t[2] or t[0] == t[2]:
            repeated += 1
            areas.append(0.0)
            continue
        a, b, c = pos[t[0]], pos[t[1]], pos[t[2]]
        ux, uy, uz = b[0]-a[0], b[1]-a[1], b[2]-a[2]
        vx, vy, vz = c[0]-a[0], c[1]-a[1], c[2]-a[2]
        cx, cy, cz = uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx
        areas.append(0.5 * math.sqrt(cx*cx+cy*cy+cz*cz))
        for k in range(3):
            x, y = t[k], t[(k + 1) % 3]
            edge_inc[(x, y) if x < y else (y, x)].append((fi, x < y))
            dsu_v.union(x, y)
            used[x] = True
    boundary_edges = set()
    misoriented_edges = set()
    nonmanifold = 0
    hist = Counter()
    for key, inc in edge_inc.items():
        hist[len(inc)] += 1
        if len(inc) == 1:
            boundary_edges.add(key)
        elif len(inc) == 2:
            if inc[0][1] == inc[1][1]:
                misoriented_edges.add(key)
        else:
            nonmanifold += 1
    comp_faces_v = Counter()
    for fi, t in enumerate(tris):
        if t[0] == t[1] or t[1] == t[2] or t[0] == t[2]:
            continue
        comp_faces_v[dsu_v.find(t[0])] += 1
    dsu_f = DSU(F)
    edge_to_faces = defaultdict(list)
    for fi, t in enumerate(tris):
        if t[0] == t[1] or t[1] == t[2] or t[0] == t[2]:
            continue
        for k in range(3):
            x, y = t[k], t[(k + 1) % 3]
            edge_to_faces[(x, y) if x < y else (y, x)].append(fi)
    for fl in edge_to_faces.values():
        for fi in fl[1:]:
            dsu_f.union(fl[0], fi)
    comp_faces_e = Counter()
    for fi, t in enumerate(tris):
        if t[0] == t[1] or t[1] == t[2] or t[0] == t[2]:
            continue
        comp_faces_e[dsu_f.find(fi)] += 1
    vert_ec = defaultdict(set)
    for fi, t in enumerate(tris):
        if t[0] == t[1] or t[1] == t[2] or t[0] == t[2]:
            continue
        ec = dsu_f.find(fi)
        for x in t:
            vert_ec[x].add(ec)
    pinched = {v for v, s in vert_ec.items() if len(s) > 1}
    degenerate = sum(1 for fi, t in enumerate(tris)
                     if not (t[0] == t[1] or t[1] == t[2] or t[0] == t[2]) and areas[fi] == 0.0)
    dup_tris = sum(c - 1 for c in dup_counter.values() if c > 1)
    lv = max(comp_faces_v.values()) if comp_faces_v else 0
    le = max(comp_faces_e.values()) if comp_faces_e else 0
    return {
        "vertices": V, "triangles": F, "edges": len(edge_inc),
        "boundary_edges": len(boundary_edges),
        "boundary_edge_set": boundary_edges,
        "non_manifold_edges": nonmanifold,
        "misoriented_edges": len(misoriented_edges),
        "misoriented_edge_set": misoriented_edges,
        "repeated_index_triangles": repeated,
        "degenerate_zero_area_triangles": degenerate,
        "duplicate_triangles_extra": dup_tris,
        "incidence_histogram": {str(k): hist[k] for k in sorted(hist)},
        "vertex_components": len(comp_faces_v),
        "largest_vertex_faces": lv,
        "edge_components": len(comp_faces_e),
        "largest_edge_faces": le,
        "pinched_vertices": len(pinched),
        "pinched_vertex_set": pinched,
        "total_area": sum(areas),
        "unoriented_multiset": Counter(tuple(sorted(t)) for t in tris),
        "header_sha256": hashlib.sha256(info["header_bytes"]).hexdigest(),
        "vertex_block_sha256": hashlib.sha256(info["vertex_block"]).hexdigest(),
        "sha256": info["sha256"],
        "size": info["size"],
        "positions": pos,
    }


def geom_normal(pos, t):
    a, b, c = pos[t[0]], pos[t[1]], pos[t[2]]
    ux, uy, uz = b[0]-a[0], b[1]-a[1], b[2]-a[2]
    vx, vy, vz = c[0]-a[0], c[1]-a[1], c[2]-a[2]
    return (uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx)


def _centroid(pos, t):
    return tuple(sum(pos[t[i]][k] for i in range(3)) / 3.0 for k in range(3))


def _dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def analytic_gradients(name, verts, tris, info):
    """Expected outward gradient direction at each face centroid, or None.

    Independent reimplementation of the frozen fixture fields.
    """
    pos = [(v[info["xi"]], v[info["yi"]], v[info["zi"]]) for v in verts]
    out = []
    for t in tris:
        cen = _centroid(pos, t)
        if name in ("f1_sphere", "f9_mixed_sphere"):
            g = cen
        elif name == "f2_two_spheres":
            cands = [((-1.3, 0.0, 0.0), 0.7), ((1.2, 0.2, 0.0), 0.35)]
            best = min(cands, key=lambda cr: abs(math.dist(cen, cr[0]) - cr[1]))
            c = best[0]
            g = tuple(cen[k] - c[k] for k in range(3))
        elif name == "f3_cavity":
            rad = math.sqrt(_dot(cen, cen))
            s = 1.0 if rad > 0.9 else -1.0
            g = tuple(s * cen[k] for k in range(3))
        elif name == "f4_open_sheet":
            g = (-0.5 * cen[0], -0.5 * cen[1], 1.0)
        elif name == "f5_torus":
            R = 0.8
            u = math.atan2(cen[1], cen[0])
            cc = (R * math.cos(u), R * math.sin(u), 0.0)
            g = tuple(cen[k] - cc[k] for k in range(3))
        elif name == "f10_pinch":
            cands = [((-1.5, 0.0, 0.0), 1.5), ((1.5, 0.0, 0.0), 1.5)]
            best = min(cands, key=lambda cr: abs(math.dist(cen, cr[0]) - cr[1]))
            c = best[0]
            g = tuple(cen[k] - c[k] for k in range(3))
        else:
            return None
        out.append(g)
    return out


def analytic_sign_ok(name, verts, tris, info):
    grads = analytic_gradients(name, verts, tris, info)
    if grads is None:
        return None
    pos = [(v[info["xi"]], v[info["yi"]], v[info["zi"]]) for v in verts]
    bad = 0
    for t, g in zip(tris, grads):
        n = geom_normal(pos, t)
        if not (_dot(n, g) > 0):
            bad += 1
    return {"bad_faces": bad, "total_faces": len(tris), "all_correct": bad == 0}
