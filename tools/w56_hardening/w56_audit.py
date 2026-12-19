#!/usr/bin/env python3
"""W56 independent mesh auditor (stdlib only, does not import ARCMesh code).

Adapted from the frozen W55 auditor with three corrections:
  * Torus gradient is Y-AXIS, matching production torusField
    (src/geometry/analytic_field.cpp: radial = sqrt(dx^2+dz^2)-R,
    f = sqrt(radial^2+dy^2)-r). The W55 auditor assumed a Z-axis torus;
    that bug is regression-tested by w56_fd_tests.py (finite differences
    of the Y-axis field) which also proves the Z-axis formula disagrees.
  * Degenerate (zero-area) counting is EXACT in serialized float32
    precision: cross products are evaluated with Fraction (exact dyadic
    arithmetic on the float32 PLY values), never with an epsilon.
  * Duplicate float32 position groups are counted exactly.

Analytic gradient definitions mirror w56_prospective.cpp field-for-field.
Vertex-component: union by triangle edges. Edge-component: faces joined by
a shared undirected edge. Pinched vertex: incident faces span >1
edge-component.
"""
import hashlib
import math
import struct
from collections import Counter, defaultdict
from fractions import Fraction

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
    props = []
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


def exact_cross_zero(a, b, c):
    """True iff float32 points a,b,c are exactly collinear/coincident.

    Fraction(float32_value) is the exact dyadic value; the cross product
    is computed over the rationals, so zero means exactly zero area."""
    A = [Fraction(x) for x in a]
    B = [Fraction(x) for x in b]
    C = [Fraction(x) for x in c]
    u = [B[k] - A[k] for k in range(3)]
    v = [C[k] - A[k] for k in range(3)]
    return (u[1] * v[2] - u[2] * v[1] == 0 and
            u[2] * v[0] - u[0] * v[2] == 0 and
            u[0] * v[1] - u[1] * v[0] == 0)


def audit(verts, tris, info):
    V, F = len(verts), len(tris)
    xi, yi, zi = info["xi"], info["yi"], info["zi"]
    pos = [(v[xi], v[yi], v[zi]) for v in verts]
    # Exact duplicate float32 positions (Python floats here are exact
    # float32 values; tuple equality is bit equality up to -0.0==0.0,
    # which Fraction cross also treats as coincident -- consistent).
    pos_counter = Counter(pos)
    dup_groups = sum(1 for n in pos_counter.values() if n > 1)
    dup_extra = sum(n - 1 for n in pos_counter.values() if n > 1)
    repeated = 0
    edge_inc = defaultdict(list)
    dsu_v = DSU(V)
    areas = []
    dup_counter = Counter()
    zero_area_faces = []
    for fi, t in enumerate(tris):
        dup_counter[tuple(sorted(t))] += 1
        if t[0] == t[1] or t[1] == t[2] or t[0] == t[2]:
            repeated += 1
            areas.append(0.0)
            zero_area_faces.append(fi)
            continue
        a, b, c = pos[t[0]], pos[t[1]], pos[t[2]]
        ux, uy, uz = b[0]-a[0], b[1]-a[1], b[2]-a[2]
        vx, vy, vz = c[0]-a[0], c[1]-a[1], c[2]-a[2]
        cx, cy, cz = uy*vz-uz*vy, uz*vx-ux*vz, ux*vy-uy*vx
        areas.append(0.5 * math.sqrt(cx*cx+cy*cy+cz*cz))
        if exact_cross_zero(a, b, c):
            zero_area_faces.append(fi)
        for k in range(3):
            x, y = t[k], t[(k + 1) % 3]
            edge_inc[(x, y) if x < y else (y, x)].append((fi, x < y))
            dsu_v.union(x, y)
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
        "degenerate_zero_area_triangles": len(zero_area_faces),
        "zero_area_face_indices": zero_area_faces,
        "duplicate_position_groups": dup_groups,
        "duplicate_extra_vertices": dup_extra,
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


# --- Analytic field definitions (mirror w56_prospective.cpp exactly) -------
# Each entry: (kind, params). Gradient formulas are closed-form outward
# directions; correctness is finite-difference-tested in w56_fd_tests.py
# against independent reimplementations of the scalar fields below.

FIELDS = {
    "p1_sphere": ("sphere", ((0.23, -0.11, 0.07), 0.74)),
    "p2_torus_y": ("torus_y", ((0.09, 0.13, -0.06), 0.52, 0.21)),
    "p3_cavity": ("cavity", ((-0.08, 0.04, 0.11), 0.84, 0.40)),
    "p4_open_sheet": ("sheet", ()),
    "p5_gap_sheet": ("sheet", ()),
    "p6_small_piece": ("two_spheres", (((0.5, 0.12, -0.2), 0.55), ((-0.62, -0.3, 0.25), 0.12))),
    "p7_blockperm": ("sphere", ((-0.17, 0.09, 0.04), 0.69)),
    "p8_flip_sphere": ("sphere", ((0.31, 0.18, -0.09), 0.62)),
}


def field_value(name, p):
    """Independent Python reimplementation of each prospective scalar field."""
    kind, prm = FIELDS[name]
    x, y, z = p
    if kind == "sphere":
        c, r = prm
        return math.dist(p, c) - r
    if kind == "torus_y":
        c, R, r = prm
        rho = math.hypot(x - c[0], z - c[2]) - R
        return math.hypot(rho, y - c[1]) - r
    if kind == "cavity":
        c, ro, ri = prm
        rad = math.dist(p, c)
        return max(rad - ro, ri - rad)
    if kind == "sheet":
        return z - 0.3 * (x * x + y * y)
    if kind == "two_spheres":
        return min(math.dist(p, prm[0][0]) - prm[0][1],
                   math.dist(p, prm[1][0]) - prm[1][1])
    raise KeyError(name)


def analytic_gradient(name, cen):
    """Closed-form outward gradient direction at `cen` (or None if undefined).

    Torus (Y-axis, matching production torusField): with dx=x-cx, dz=z-cz,
    rho_ring = sqrt(dx^2+dz^2), ring point = c + R*(dx,0,dz)/rho_ring with
    the ring lying in the XZ plane at height cy; gradient direction is
    cen - ring_point. Undefined on the axis rho_ring == 0.
    """
    kind, prm = FIELDS[name]
    if kind == "sphere":
        c, _r = prm
        return tuple(cen[k] - c[k] for k in range(3))
    if kind == "torus_y":
        c, R, _r = prm
        dx, dz = cen[0] - c[0], cen[2] - c[2]
        rho = math.hypot(dx, dz)
        if rho == 0.0:
            return None
        ring = (c[0] + R * dx / rho, c[1], c[2] + R * dz / rho)
        return tuple(cen[k] - ring[k] for k in range(3))
    if kind == "cavity":
        c, ro, ri = prm
        d = tuple(cen[k] - c[k] for k in range(3))
        rad = math.sqrt(_dot(d, d))
        s = 1.0 if rad > 0.5 * (ro + ri) else -1.0
        return tuple(s * d[k] for k in range(3))
    if kind == "sheet":
        return (-0.6 * cen[0], -0.6 * cen[1], 1.0)
    if kind == "two_spheres":
        best = min(prm, key=lambda cr: abs(math.dist(cen, cr[0]) - cr[1]))
        c = best[0]
        return tuple(cen[k] - c[k] for k in range(3))
    raise KeyError(name)


def analytic_gradients(name, verts, tris, info):
    if name not in FIELDS:
        return None
    pos = [(v[info["xi"]], v[info["yi"]], v[info["zi"]]) for v in verts]
    out = []
    for t in tris:
        cen = _centroid(pos, t)
        out.append(analytic_gradient(name, cen))
    return out


def analytic_sign_ok(name, verts, tris, info):
    grads = analytic_gradients(name, verts, tris, info)
    if grads is None:
        return None
    pos = [(v[info["xi"]], v[info["yi"]], v[info["zi"]]) for v in verts]
    bad = 0
    bad_faces = []
    for fi, (t, g) in enumerate(zip(tris, grads)):
        if g is None:
            bad += 1
            bad_faces.append(fi)
            continue
        n = geom_normal(pos, t)
        if not (_dot(n, g) > 0):
            bad += 1
            bad_faces.append(fi)
    return {"bad_faces": bad, "bad_face_indices": bad_faces[:16],
            "total_faces": len(tris), "all_correct": bad == 0}
