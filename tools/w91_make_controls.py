#!/usr/bin/env python3
"""W91 synthetic control meshes (evaluation only).

Generates small deterministic binary PLYs in the exact production format
(float32 x/y/z/nx/ny/nz/confidence, uchar+uint32 faces) for the W91 GLB
normal-attribution analysis. Two disjoint parameter sets exist:

  dev          --set dev          (used before the freeze, with the retained
                                   W66-diag synthetic PLYs, to form hypotheses)
  prospective  --set prospective  (recipes frozen in
                                   Docs/07_validation/w91_preregistration.md;
                                   generated fresh under the prospective root
                                   by the single prospective run)

A design-time mini-orient (mirroring production orientMeshConsistent for
orientable meshes: edge-consistent BFS, component flip by vote against the
written vertex normals, area-weighted normal recomputation, zero-sum
retention) predicts corner dots from the float32-rounded inputs. It is a
construction aid only -- every reported verdict number comes from the
production probe / independent parsers. --assert-design fails generation if
a control misses its frozen dot-pattern range.

Run:
  python tools/w91_make_controls.py --out DIR --set dev [--assert-design]
  python tools/w91_make_controls.py --out DIR --set prospective --assert-design
"""

import argparse
import json
import math
import struct
import sys
from collections import Counter, defaultdict, deque
from pathlib import Path


def f32(x):
    return struct.unpack("<f", struct.pack("<f", float(x)))[0]


def vsub(a, b):
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def vadd(a, b):
    return (a[0] + b[0], a[1] + b[1], a[2] + b[2])


def vmul(a, s):
    return (a[0] * s, a[1] * s, a[2] * s)


def vdot(a, b):
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def vcross(a, b):
    return (a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
            a[0] * b[1] - a[1] * b[0])


def vlen(a):
    return math.sqrt(vdot(a, a))


def vunit(a):
    n = vlen(a)
    if n == 0.0:
        return (0.0, 0.0, 0.0)
    return (a[0] / n, a[1] / n, a[2] / n)


def rot_y(vec, deg):
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    # Right-handed rotation about +Y: x' = x cos + z sin; z' = -x sin + z cos.
    return (vec[0] * c + vec[2] * s, vec[1], -vec[0] * s + vec[2] * c)


def rot_axis(vec, axis, deg):
    k = vunit(axis)
    t = math.radians(deg)
    c, s = math.cos(t), math.sin(t)
    return vadd(vadd(vmul(vec, c), vmul(vcross(k, vec), s)),
                vmul(k, vdot(k, vec) * (1.0 - c)))


class Mesh:
    def __init__(self):
        self.pos = []
        self.nor = []
        self.tris = []

    def v(self, p, n):
        self.pos.append(tuple(float(c) for c in p))
        self.nor.append(tuple(float(c) for c in n))
        return len(self.pos) - 1

    def t(self, a, b, c):
        self.tris.append((a, b, c))

    def rounded(self):
        m = Mesh()
        m.pos = [tuple(f32(c) for c in p) for p in self.pos]
        m.nor = [tuple(f32(c) for c in n) for n in self.nor]
        m.tris = list(self.tris)
        return m


def geo_of(mesh, tri):
    a, b, c = (mesh.pos[tri[0]], mesh.pos[tri[1]], mesh.pos[tri[2]])
    return vcross(vsub(b, a), vsub(c, a))


def mini_orient(mesh):
    """Mirror of production orientMeshConsistent for orientable inputs."""
    faces = [tuple(t) for t in mesh.tris]
    edge_faces = defaultdict(list)
    for fi, t in enumerate(faces):
        for e in range(3):
            a, b = t[e], t[(e + 1) % 3]
            edge_faces[(min(a, b), max(a, b))].append((fi, a < b))
    sign = [0] * len(faces)
    comps = []
    mis_before = sum(1 for inc in edge_faces.values()
                     if len(inc) == 2 and inc[0][1] == inc[1][1])
    for seed in range(len(faces)):
        if sign[seed]:
            continue
        sign[seed] = 1
        comp = [seed]
        queue = deque([seed])
        while queue:
            f = queue.popleft()
            t = faces[f]
            for e in range(3):
                a, b = t[e], t[(e + 1) % 3]
                for (g, fwd_g) in edge_faces[(min(a, b), max(a, b))]:
                    if sign[g] == 0 and g != f:
                        fwd_f = a < b
                        sign[g] = sign[f] * (-1 if fwd_g == fwd_f else 1)
                        comp.append(g)
                        queue.append(g)
        comps.append(comp)
    flipped = [0] * len(faces)
    for comp in comps:
        agreement = 0.0
        for f in comp:
            t = faces[f]
            g = geo_of(mesh, t)
            vote = tuple(sum(mesh.nor[t[k]][i] for k in range(3)) for i in range(3))
            agreement += vdot(g, vote)
        flip = agreement < 0.0
        for f in comp:
            eff = sign[f] * (-1 if flip else 1)
            if eff < 0:
                t = faces[f]
                faces[f] = (t[0], t[2], t[1])
                flipped[f] = 1
    normals = [(0.0, 0.0, 0.0)] * len(mesh.pos)
    acc = [[0.0, 0.0, 0.0] for _ in mesh.pos]
    for t in faces:
        g = geo_of(mesh, t)
        for vi in t:
            for i in range(3):
                acc[vi][i] += g[i]
    out_nor = []
    for vi in range(len(mesh.pos)):
        a = tuple(acc[vi])
        if vlen(a) > 0.0:
            out_nor.append(vunit(a))
        else:
            out_nor.append(mesh.nor[vi])
    # misoriented after (2-face edges only, production definition)
    ef2 = defaultdict(list)
    for fi, t in enumerate(faces):
        for e in range(3):
            a, b = t[e], t[(e + 1) % 3]
            ef2[(min(a, b), max(a, b))].append(a < b)
    mis_after = sum(1 for inc in ef2.values() if len(inc) == 2 and inc[0] == inc[1])
    dots = []
    for fi, t in enumerate(faces):
        g = geo_of(mesh, t)
        gu = vunit(g)
        if vlen(g) == 0.0:
            dots.append((0.0, 0.0, 0.0))
        else:
            dots.append(tuple(vdot(gu, out_nor[vi]) for vi in t))
    return {"faces": faces, "flipped": flipped, "normals": out_nor,
            "misBefore": mis_before, "misAfter": mis_after,
            "components": len(comps), "dots": dots,
            "nonManifold": sum(1 for inc in edge_faces.values() if len(inc) > 2)}


def set_normals_area_weighted(mesh):
    """Set written normals to the area-weighted sums of the as-built tris
    (so production vote does not flip orientable components)."""
    acc = [[0.0, 0.0, 0.0] for _ in mesh.pos]
    for t in mesh.tris:
        g = geo_of(mesh, t)
        for vi in t:
            for i in range(3):
                acc[vi][i] += g[i]
    for vi in range(len(mesh.pos)):
        a = tuple(acc[vi])
        mesh.nor[vi] = vunit(a) if vlen(a) > 0.0 else mesh.nor[vi]


def design_report(mesh):
    rm = mesh.rounded()
    mo = mini_orient(rm)
    per_face = []
    for fi, t in enumerate(rm.tris):
        d = mo["dots"][fi]
        per_face.append({
            "face": fi,
            "rawTri": list(t),
            "oriTri": list(mo["faces"][fi]),
            "flipped": mo["flipped"][fi],
            "dots": [round(float(x), 9) for x in d],
            "sumDot": round(float(sum(d)), 9),
            "agree": int(sum(1 for x in d if x > 0.0)),
            "area2": vlen(geo_of(rm, t)),
        })
    return {"vertices": len(rm.pos), "triangles": len(rm.tris),
            "misBefore": mo["misBefore"], "misAfter": mo["misAfter"],
            "nonManifoldEdges": mo["nonManifold"],
            "components": mo["components"],
            "flipped": sum(mo["flipped"]), "faces": per_face}, rm


def write_ply(path, mesh):
    """Write the float32-rounded mesh in exact production PLY format."""
    rm = mesh.rounded()
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment W91 synthetic control (tools/w91_make_controls.py)\n"
        f"element vertex {len(rm.pos)}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property float nx\nproperty float ny\nproperty float nz\n"
        "property float confidence\n"
        f"element face {len(rm.tris)}\n"
        "property list uchar uint vertex_indices\n"
        "end_header\n"
    )
    body = bytearray()
    for p, n in zip(rm.pos, rm.nor):
        body += struct.pack("<7f", p[0], p[1], p[2], n[0], n[1], n[2], 0.0)
    for t in rm.tris:
        body += struct.pack("<B3I", 3, t[0], t[1], t[2])
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_bytes(header.encode("ascii") + bytes(body))
    return rm


# ------------------------------------------------------------------ builders

def b_flat_quad(p):
    m = Mesh()
    z = (0, 0, 1)
    v = [m.v(pt, z) for pt in [(-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0)]]
    m.t(v[0], v[1], v[2])
    m.t(v[0], v[2], v[3])
    return m


def b_opposed_single(p):
    m = Mesh()
    nz = (0, 0, -1)
    v = [m.v(pt, nz) for pt in [(0, 0, 0), (1, 0, 0), (0, 1, 0)]]
    m.t(v[0], v[1], v[2])
    return m


def b_reversed_fan(p):
    m = Mesh()
    z = (0, 0, 1)
    v = [m.v(pt, z) for pt in [(-.5, -.5, 0), (.5, -.5, 0), (.5, .5, 0), (-.5, .5, 0)]]
    m.t(v[0], v[1], v[2])
    m.t(v[0], v[3], v[2])  # reversed: shares edge 0-2 in same direction
    return m


def _book(p, foldback_deg, big_extent, small_kind, small_extent, ridge_half=1.0):
    """Open-book two-wing mesh. Oriented wing normals differ by
    180-foldback_deg degrees. Triangulation is continuum-consistent."""
    m = Mesh()
    d_big = (-1.0, 0.0, 0.0)
    d_small = rot_y(d_big, foldback_deg)
    A = (0.0, -ridge_half, 0.0)
    B = (0.0, ridge_half, 0.0)
    C = vadd(B, vmul(d_big, big_extent))
    D = vadd(A, vmul(d_big, big_extent))
    ia = m.v(A, (0, 0, 1))
    ib = m.v(B, (0, 0, 1))
    ic = m.v(C, (0, 0, 1))
    idd = m.v(D, (0, 0, 1))
    m.t(ia, ib, ic)
    m.t(ia, ic, idd)
    if small_kind == "quad":
        e = vadd(B, vmul(d_small, small_extent))
        f = vadd(A, vmul(d_small, small_extent))
        ie = m.v(e, (0, 0, 1))
        iff = m.v(f, (0, 0, 1))
        m.t(ib, ia, iff)
        m.t(ib, iff, ie)
    elif small_kind == "ridge_tri":
        mid = (0.0, 0.0, 0.0)
        apex = vadd(mid, vmul(d_small, small_extent))
        ip = m.v(apex, (0, 0, 1))
        m.t(ib, ia, ip)
    else:
        raise ValueError(small_kind)
    set_normals_area_weighted(m)
    return m


def b_gentle_fold(p):
    return _book(p, p["foldback"], 1.0, "quad", 1.0)


def b_fold_both_fail(p):
    return _book(p, p["foldback"], p["big"], "ridge_tri", p["small_h"])


def _strip_grid(points_rows):
    """points_rows: list of rows; each row a list of points (same length).
    Regular grid triangulation, continuum-consistent."""
    m = Mesh()
    idx = []
    for row in points_rows:
        idx.append([m.v(pt, (0, 0, 1)) for pt in row])
    for i in range(len(points_rows) - 1):
        for j in range(len(points_rows[0]) - 1):
            a, b = idx[i][j], idx[i + 1][j]
            c, d = idx[i + 1][j + 1], idx[i][j + 1]
            m.t(a, b, c)
            m.t(a, c, d)
    return m


def b_seam_sharp(p):
    # Continuum strip: s=-3..0 on big plane, 0..3 on small plane (foldback
    # rotation), y in 4 segments. Ridge vertices at s=0 are chart seams
    # when the oriented normal angle exceeds the production chart cone.
    d_big = (-1.0, 0.0, 0.0)
    d_small = rot_y(d_big, p["foldback"])
    rows = []
    ss = [-3, -2, -1, 0, 1, 2, 3]
    ys = [-1.5, -0.5, 0.5, 1.5]
    for y in ys:
        row = []
        for s in ss:
            base = (0.0, y, 0.0)
            if s < 0:
                row.append(vadd(base, vmul(d_big, -s * 0.5)))
            elif s > 0:
                row.append(vadd(base, vmul(d_small, s * 0.5)))
            else:
                row.append(base)
        rows.append(row)
    m = _strip_grid(rows)
    # Ensure outward (consistent with written normals set below): check the
    # first face of the big side; flip all tris if it points -Z-ish wrong.
    # Written normals are set area-weighted from the as-built tris, and the
    # design report asserts edge consistency, which is what matters here.
    set_normals_area_weighted(m)
    return m


def b_seam_arc(p):
    rows = []
    thetas = [math.radians(a) for a in p["angles"]]
    for y in (-1.0, 0.0, 1.0):
        row = []
        for th in thetas:
            row.append((math.sin(th), y, math.cos(th)))
        rows.append(row)
    m = _strip_grid(rows)
    # Force outward winding: flip every tri if the centroid face points inward.
    t0 = m.tris[0]
    g = geo_of(m, t0)
    cen = tuple(sum(m.pos[t0[k]][i] for k in range(3)) / 3.0 for i in range(3))
    radial = (cen[0], 0.0, cen[2])
    if vdot(g, radial) < 0.0:
        m.tris = [(a, c, b) for (a, b, c) in m.tris]
    # Written normals: radial (outward) -- the smooth field normals.
    for i, pt in enumerate(m.pos):
        m.nor[i] = vunit((pt[0], 0.0, pt[2]))
    return m


def _basis_from_normal(mvec):
    # Pick the coordinate axis least aligned with mvec as the arb vector.
    k = min(range(3), key=lambda i: abs(mvec[i]))
    arb = tuple(1.0 if i == k else 0.0 for i in range(3))
    u = vunit(vcross(mvec, arb))
    w = vcross(mvec, u)
    return u, w


def _solve_weight(target_dot, cos_phi, mag_t):
    """Solve W>=0 for dot((mag_t*Z + W*m)/|..|, Z) given m.Z = cos_phi."""
    lo, hi = 0.0, 1.0
    def dot_at(w):
        rz = mag_t + w * cos_phi
        rx2 = max(w * w - (w * cos_phi) ** 2, 0.0)
        return rz / math.sqrt(rz * rz + rx2)
    if target_dot >= dot_at(0.0):
        return 0.0
    while dot_at(hi) > target_dot:
        hi *= 2.0
        if hi > 1e9:
            break
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if dot_at(mid) > target_dot:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _pinch_target(p, specs, tri_leg=2.0):
    """One target triangle in z=0 plus, at chosen corners, a single pinch
    fan triangle through that corner whose cross vector is W*m. specs maps
    corner index -> (angle_deg_from_+Z_of_m, target_resultant_dot)."""
    m = Mesh()
    L = tri_leg
    corners = [(0.0, 0.0, 0.0), (L, 0.0, 0.0), (0.0, L, 0.0)]
    zplus = (0.0, 0.0, 1.0)
    vi = [m.v(pt, zplus) for pt in corners]
    m.t(vi[0], vi[1], vi[2])
    mag_t = L * L  # |cross| of target
    for corner, (ang_deg, target_dot) in specs.items():
        phi = math.radians(ang_deg)
        mdir = (math.sin(phi), 0.0, math.cos(phi))
        # Rotate mdir azimuthally per corner for variety (deterministic).
        mdir = rot_axis(mdir, zplus, p.get("fan_azimuth", 0.0) + 37.0 * corner)
        w = _solve_weight(target_dot, math.cos(phi), mag_t)
        u, wvec = _basis_from_normal(mdir)
        a_leg = math.sqrt(w) * 1.3
        b_leg = math.sqrt(w) / 1.3 if w > 0 else 0.0
        base = corners[corner]
        p1 = vadd(base, vmul(u, a_leg))
        p2 = vadd(base, vmul(wvec, b_leg))
        i1 = m.v(p1, mdir)
        i2 = m.v(p2, mdir)
        m.t(vi[corner], i1, i2)
    return m


def b_pinch_majority_only(p):
    return _pinch_target(p, {0: (p["m_angle"], p["dot_neg"]),
                             1: (p["m_angle"], p["dot_neg"])})


def b_pinch_sum_only(p):
    return _pinch_target(p, {0: (p["m_angle0"], p["dot_neg"]),
                             1: (p["m_angle1"], p["dot_pos"]),
                             2: (p["m_angle1"], p["dot_pos"])})


def b_pinch_both_fail(p):
    return _pinch_target(p, {0: (p["m_angle"], p["dot_neg"]),
                             1: (p["m_angle"], p["dot_neg"])})


def b_opposed_zero_sum(p):
    """Integer design (dev): quad tris T (small) + T2 (large) share edge
    V0-V2; pinch fans at V0 and V1 have cross vectors exactly cancelling
    their incident quad crosses, so production orient keeps the written
    (opposed, -Z) normals at V0/V1. Prospective: the same integer design
    under a proper axis permutation and power-of-two scale (both exact in
    float32), via p['perm'] = (axis signs/permutation matrix rows)."""
    m = Mesh()
    scale = p.get("scale", 1.0)
    perm = p.get("perm")  # list of 3 rows, each a signed axis unit vector image
    def xf(pt):
        if perm is None:
            q = pt
        else:
            q = tuple(sum(perm[i][k] * pt[k] for k in range(3)) for i in range(3))
        return vmul(q, scale)
    def xn(n):
        if perm is None:
            return n
        return tuple(sum(perm[i][k] * n[k] for k in range(3)) for i in range(3))
    zp = xn((0, 0, 1))
    zn = xn((0, 0, -1))
    V0 = m.v(xf((0, 0, 0)), zn)
    V1 = m.v(xf((1, 0, 0)), zn)
    V2 = m.v(xf((0, 1, 0)), zp)
    V3 = m.v(xf((-2, 3, 0)), zp)
    m.t(V0, V1, V2)   # cross (0,0,1)*scale^2 (permuted), vote -1 below
    m.t(V0, V2, V3)   # cross (0,0,2)*scale^2, vote +2 -> component no flip
    # Fan at V0: cross (0,0,-3): (3,0,0) x (0,-1,0)
    f1 = m.v(xf((3, 0, 0)), zn)
    f2 = m.v(xf((0, -1, 0)), zn)
    m.t(V0, f1, f2)
    # Fan at V1: cross (0,0,-1): rel (1,0,0) x (0,-1,0)
    f3 = m.v(xf((2, 0, 0)), zn)
    f4 = m.v(xf((1, -1, 0)), zn)
    m.t(V1, f3, f4)
    return m


def _nearzero_component(m, offset, mode, target_sign):
    """Target tri + fans tuned so a corner dot (mode='corner') or the sum
    of corner dots (mode='sum') is within ~2e-7 of zero after float32
    rounding. Returns the component's vertex offset handling externally."""
    L = 2.0
    corners = [vadd(offset, pt) for pt in [(0, 0, 0), (L, 0, 0), (0, L, 0)]]
    zplus = (0.0, 0.0, 1.0)
    base_idx = len(m.pos)
    vi = [m.v(pt, zplus) for pt in corners]
    m.t(vi[0], vi[1], vi[2])
    mag_t = L * L
    if mode == "corner":
        # V0/V1 fans: resultant dots +/- tiny; V2 clean (+1).
        cfgs = {0: target_sign * 2e-7, 1: -target_sign * 2e-7}
    else:
        # V0: -0.3, V1: +0.3, V2: tiny -> sum tiny.
        cfgs = {0: -0.3, 1: 0.3, 2: target_sign * 2e-7}
    fan_verts = {}
    for corner, target_dot in cfgs.items():
        # m at 100 deg from +Z for tiny targets, 110 deg for +/-0.3 targets.
        phi_deg = 100.0 if abs(target_dot) < 0.01 else 110.0
        phi = math.radians(phi_deg)
        mdir = rot_axis((math.sin(phi), 0.0, math.cos(phi)), zplus, 37.0 * corner)
        w = _solve_weight(target_dot, math.cos(phi), mag_t)
        u, wvec = _basis_from_normal(mdir)
        fan_verts[corner] = (mdir, u, wvec, math.sqrt(w) * 1.3, math.sqrt(w) / 1.3)
    # Place fans, then grid-search leg b over float32 ulps after rounding.
    corner_fan_tris = {}
    for corner, (mdir, u, wvec, a_leg, b_leg) in fan_verts.items():
        base = corners[corner]
        i1 = m.v(vadd(base, vmul(u, a_leg)), mdir)
        i2 = m.v(vadd(base, vmul(wvec, b_leg)), mdir)
        ti = len(m.tris)
        m.t(vi[corner], i1, i2)
        corner_fan_tris[corner] = (ti, i1, i2, u, wvec, a_leg)

    # The target tri index: the tri whose vertices are vi (appended just
    # before this component's fan tris).
    target_tri_index = None
    for fi, t in enumerate(m.tris):
        if tuple(t) == (vi[0], vi[1], vi[2]):
            target_tri_index = fi

    def component_dots():
        rm = m.rounded()
        mo = mini_orient(rm)
        return mo["dots"][target_tri_index]

    def objective():
        d = component_dots()
        if mode == "corner":
            return abs(d[0]) + abs(d[1])
        return abs(sum(d))

    def f32_step(x, step_sign):
        bits = struct.unpack("<I", struct.pack("<f", float(x)))[0]
        bits += step_sign
        return struct.unpack("<f", struct.pack("<I", bits))[0]

    tiny_corners = [c for c, td in cfgs.items() if abs(td) < 0.01]
    best = objective()
    for corner in tiny_corners:
        ti, i1, i2, u, wvec, a_leg = corner_fan_tris[corner]
        base = corners[corner]
        cur_leg = vdot(vsub(m.pos[i2], base), wvec)
        best_leg = cur_leg
        for step_sign in (1, -1):
            leg = cur_leg
            for _ in range(6000):
                leg = f32_step(leg, step_sign)
                m.pos[i2] = vadd(base, vmul(wvec, leg))
                val = objective()
                if val < best:
                    best = val
                    best_leg = leg
                if val <= 2e-7:
                    break
        m.pos[i2] = vadd(base, vmul(wvec, best_leg))
    return m


def b_nearzero(p):
    m = Mesh()
    _nearzero_component(m, (0.0, 0.0, 0.0), "corner", p["sign_corner"])
    _nearzero_component(m, (0.0, 0.0, 10.0), "sum", p["sign_sum"])
    return m


def b_sliver_mix(p):
    m = Mesh()
    z = (0, 0, 1)
    comps = [
        ((0.0, 0.0, 0.0), p["h_origin"]),
        ((10.0, 0.0, 0.0), p["h_below"]),
        ((100000.0, 100000.0, 0.0), p["h_far_collapse"]),
        ((200000.0, 100000.0, 5.0), p["h_far_visible"]),
    ]
    for (ox, oy, oz), h in comps:
        a = m.v((ox, oy, oz), z)
        b = m.v((ox + 2.0, oy, oz), z)
        c = m.v((ox + 1.0, oy + h, oz), z)
        m.t(a, b, c)
    return m


def b_degenerate_mix(p):
    m = Mesh()
    z = (0, 0, 1)
    a = m.v((0, 0, 0), z)
    b = m.v((1, 0, 0), z)
    c = m.v((2, 0, 0), z)
    m.t(a, b, c)  # collinear, zero area
    d = m.v((0, 1, 0), z)
    e = m.v((1, 0, 1), z)
    m.t(a, d, e)
    return m


def b_nonmanifold_spine(p):
    m = Mesh()
    A = (0.0, -1.0, 0.0)
    B = (0.0, 1.0, 0.0)
    ia = m.v(A, (0, 0, 1))
    ib = m.v(B, (0, 0, 1))
    for k, (ang, ext) in enumerate(p["wings"]):
        d = rot_y((1.0, 0.0, 0.0), ang)
        ic = m.v(vadd(B, vmul(d, ext)), (0, 0, 1))
        idd = m.v(vadd(A, vmul(d, ext)), (0, 0, 1))
        m.t(ia, ib, ic)
        m.t(ia, ic, idd)
    set_normals_area_weighted(m)
    return m


BUILDERS = {
    "flat_quad": b_flat_quad,
    "opposed_single": b_opposed_single,
    "reversed_fan": b_reversed_fan,
    "gentle_fold": b_gentle_fold,
    "fold_both_fail": b_fold_both_fail,
    "seam_arc": b_seam_arc,
    "seam_sharp": b_seam_sharp,
    "pinch_majority_only": b_pinch_majority_only,
    "pinch_sum_only": b_pinch_sum_only,
    "pinch_both_fail": b_pinch_both_fail,
    "opposed_zero_sum": b_opposed_zero_sum,
    "nearzero": b_nearzero,
    "sliver_mix": b_sliver_mix,
    "degenerate_mix": b_degenerate_mix,
    "nonmanifold_spine": b_nonmanifold_spine,
}

# Target-face assertions: (control, face_index, checks) where checks is a
# list of (kind, lo, hi) evaluated on mini-orient dots of the target face.
# kind: dot0/dot1/dot2, sum, agree
DEV_PARAMS = {
    "flat_quad": ({}, []),
    "opposed_single": ({}, [("flipped0", 1, 1), ("agree", 3, 3)]),
    "reversed_fan": ({}, [("misBefore", 1, 1), ("misAfter", 0, 0), ("agree", 3, 3)]),
    "gentle_fold": ({"foldback": 130.0}, [("agree", 3, 3)]),  # oriented angle 50 deg
    "fold_both_fail": (
        {"foldback": 30.0, "big": 3.0, "small_h": 0.3},
        [("agree", 0, 1), ("sum", -3.0, -0.2)]),  # oriented angle 150 deg
    "seam_arc": ({"angles": list(range(-80, 81, 20))}, [("agree", 3, 3)]),
    "seam_sharp": ({"foldback": 80.0}, [("agree", 3, 3)]),  # oriented angle 100 deg
    "pinch_majority_only": (
        {"m_angle": 105.0, "dot_neg": -0.20, "fan_azimuth": 0.0},
        [("agree", 1, 1), ("sum", 0.2, 2.0)]),
    "pinch_sum_only": (
        {"m_angle0": 165.0, "dot_neg": -0.90, "m_angle1": 85.0, "dot_pos": 0.20,
         "fan_azimuth": 0.0},
        [("agree", 2, 2), ("sum", -2.0, -0.1)]),
    "pinch_both_fail": (
        {"m_angle": 150.0, "dot_neg": -0.85, "fan_azimuth": 0.0},
        [("agree", 1, 1), ("sum", -2.0, -0.2)]),
    "opposed_zero_sum": ({}, [("dot0", -1.01, -0.99), ("dot1", -1.01, -0.99),
                              ("dot2", 0.99, 1.01), ("agree", 1, 1),
                              ("sum", -2.0, -0.2)]),
    "nearzero": ({"sign_corner": 1.0, "sign_sum": 1.0},
                 [("nearzero", 0.0, 1.0)]),
    "sliver_mix": ({"h_origin": 1e-3, "h_below": 1e-13,
                    "h_far_collapse": 1e-3, "h_far_visible": 0.02}, []),
    "degenerate_mix": ({}, []),
    "nonmanifold_spine": (
        {"wings": [(0.0, 2.0), (130.0, 0.4), (260.0, 0.4)]}, []),
}

# Prospective: disjoint parameters (different angles / weights / scales /
# offsets / a proper rotation for the pinch family via fan azimuth, and an
# exact axis permutation + power-of-two scale for the zero-sum integer
# design). Recipes are frozen in the preregistration before generation.
PROSPECTIVE_PARAMS = {
    "flat_quad": ({}, []),
    "opposed_single": ({}, [("flipped0", 1, 1), ("agree", 3, 3)]),
    "reversed_fan": ({}, [("misBefore", 1, 1), ("misAfter", 0, 0), ("agree", 3, 3)]),
    "gentle_fold": ({"foldback": 115.0}, [("agree", 3, 3)]),  # oriented angle 65 deg
    "fold_both_fail": (
        {"foldback": 22.0, "big": 4.0, "small_h": 0.22},
        [("agree", 0, 1), ("sum", -3.0, -0.2)]),  # oriented angle 158 deg
    "seam_arc": ({"angles": list(range(-75, 76, 15))}, [("agree", 3, 3)]),
    "seam_sharp": ({"foldback": 65.0}, [("agree", 3, 3)]),  # oriented angle 115 deg
    "pinch_majority_only": (
        {"m_angle": 112.0, "dot_neg": -0.18, "fan_azimuth": 63.0},
        [("agree", 1, 1), ("sum", 0.2, 2.0)]),
    "pinch_sum_only": (
        {"m_angle0": 158.0, "dot_neg": -0.93, "m_angle1": 82.0, "dot_pos": 0.22,
         "fan_azimuth": 63.0},
        [("agree", 2, 2), ("sum", -2.0, -0.1)]),
    "pinch_both_fail": (
        {"m_angle": 143.0, "dot_neg": -0.82, "fan_azimuth": 63.0},
        [("agree", 1, 1), ("sum", -2.0, -0.2)]),
    "opposed_zero_sum": (
        {"scale": 4.0,
         # proper rotation: cyclic axis permutation (x,y,z)->(y,z,x), det +1
         "perm": [[0, 1, 0], [0, 0, 1], [1, 0, 0]]},
        [("dot0", -1.01, -0.99), ("dot1", -1.01, -0.99),
         ("dot2", 0.99, 1.01), ("agree", 1, 1), ("sum", -2.0, -0.2)]),
    "nearzero": ({"sign_corner": -1.0, "sign_sum": -1.0},
                 [("nearzero", 0.0, 1.0)]),
    "sliver_mix": ({"h_origin": 2e-3, "h_below": 5e-13,
                    "h_far_collapse": 2e-3, "h_far_visible": 0.03}, []),
    "degenerate_mix": ({}, []),
    "nonmanifold_spine": (
        {"wings": [(20.0, 2.5), (150.0, 0.35), (285.0, 0.5)]}, []),
}


TARGET_FACE = {"fold_both_fail": 2}


def check_design(name, mesh, checks, target_face=0):
    rep, _rm = design_report(mesh)
    problems = []
    face0 = rep["faces"][target_face] if rep["faces"] else None
    for kind, lo, hi in checks:
        if kind == "agree":
            val = face0["agree"]
        elif kind == "sum":
            val = face0["sumDot"]
        elif kind.startswith("dot"):
            val = face0["dots"][int(kind[3:])]
        elif kind == "flipped0":
            val = rep["faces"][0]["flipped"]
        elif kind == "misBefore":
            val = rep["misBefore"]
        elif kind == "misAfter":
            val = rep["misAfter"]
        elif kind == "nearzero":
            continue  # checked in the builder-specific report below
        else:
            raise ValueError(kind)
        if not (lo <= val <= hi):
            problems.append(f"{name}: check {kind}={val} outside [{lo},{hi}]")
    return rep, problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", choices=["dev", "prospective"], required=True)
    ap.add_argument("--assert-design", action="store_true")
    args = ap.parse_args()
    params = DEV_PARAMS if args.set == "dev" else PROSPECTIVE_PARAMS
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    all_problems = []
    for name in BUILDERS:
        p, checks = params[name]
        mesh = BUILDERS[name](p)
        rep, _rm = design_report(mesh)
        problems = []
        if checks:
            _rep, problems = check_design(name, mesh, checks,
                                          target_face=TARGET_FACE.get(name, 0))
        if name == "nearzero":
            # faces 0 and (1 + its fan count) are the two target tris; the
            # report faces are in build order: corner-mode target is face 0,
            # sum-mode target is the first tri of the second component.
            # Find targets as tris whose dots are near the engineered values
            # by re-deriving from the report: face0 corners 0/1 tiny; the
            # sum-mode target is identified in the manifest by index stored
            # during build (recomputed here as the tri after the corner-mode
            # component: 1 target + 2 fans = 3 tris).
            d0 = rep["faces"][0]["dots"]
            d1 = rep["faces"][3]["dots"]
            tiny0 = max(abs(d0[0]), abs(d0[1]))
            tinys = abs(sum(d1))
            rep["nearzeroCornerTiny"] = tiny0
            rep["nearzeroSumTiny"] = tinys
            rep["nearzeroCornerSigns"] = [1 if d0[0] > 0 else -1 if d0[0] < 0 else 0,
                                          1 if d0[1] > 0 else -1 if d0[1] < 0 else 0]
            rep["nearzeroSumSign"] = 1 if sum(d1) > 0 else -1 if sum(d1) < 0 else 0
            if args.assert_design:
                if tiny0 > 1e-6:
                    problems.append(f"nearzero: corner tiny {tiny0} > 1e-6")
                if tinys > 1e-6:
                    problems.append(f"nearzero: sum tiny {tinys} > 1e-6")
        path = out / f"{name}.ply"
        write_ply(path, mesh)
        manifest[name] = {"params": {k: v for k, v in p.items()
                                     if k != "perm"},
                          "perm": p.get("perm"),
                          "design": rep,
                          "designProblems": problems}
        all_problems += problems
        print(f"{name}: V={rep['vertices']} F={rep['triangles']} "
              f"mis {rep['misBefore']}->{rep['misAfter']} "
              f"nonmanifold={rep['nonManifoldEdges']} flipped={rep['flipped']} "
              f"problems={len(problems)}")
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if all_problems and args.assert_design:
        for pr in all_problems:
            print("DESIGN FAIL:", pr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
