#!/usr/bin/env python3
"""W92 synthetic control meshes (evaluation only).

Generates small deterministic binary PLYs in the exact production format
for the W92 baseline-vs-candidate export-overlay evaluation. Builders are
reused BY REFERENCE from tools/w91_make_controls.py where practical
(_book folds, _pinch_target pinches, seam_arc/seam_sharp, nearzero,
degenerate_mix, nonmanifold_spine, mini-orient/design helpers); new W92
builders add closed curved/closed pinch meshes, duplicated-seam patches,
scaled repair controls and placed-anomaly meshes (anomalous component
before/after a 90-face filler strip) for the native validator's
first-64 blind spot.

Two disjoint parameter sets exist:
  dev          --set dev          (run through production before freeze)
  prospective  --set prospective  (frozen; generated fresh in the single
                                   prospective run)

--assert-design checks every target face's mini-orient (double) predicate
pattern; nearzero targets are checked only for the sensitive tier.

Run:
  python tools/w92_make_controls.py --out DIR --set dev --assert-design
  python tools/w92_make_controls.py --out DIR --set prospective --assert-design
"""

import argparse
import json
import struct
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w91_make_controls import (  # noqa: E402  (reused by reference, unedited)
    Mesh, _book, _pinch_target, _strip_grid, b_degenerate_mix, b_nearzero,
    b_nonmanifold_spine, b_seam_arc, b_seam_sharp, check_design, design_report,
    rot_y, set_normals_area_weighted, vadd, vcross, vdot, vlen, vmul, vsub,
    vunit,
)

FILLER_FACES = 90  # 9 x 5 grid segments x 2 triangles


def write_ply_w92(path, mesh):
    """Write the float32-rounded mesh in exact production PLY format."""
    rm = mesh.rounded()
    header = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        "comment W92 synthetic control (tools/w92_make_controls.py)\n"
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


def append_mesh(dst, src, offset=(0.0, 0.0, 0.0)):
    base = len(dst.pos)
    for p, n in zip(src.pos, src.nor):
        dst.pos.append(vadd(p, offset))
        dst.nor.append(tuple(n))
    for t in src.tris:
        dst.t(base + t[0], base + t[1], base + t[2])
    return dst


def shifted(mesh, offset):
    out = Mesh()
    return append_mesh(out, mesh, offset)


# --------------------------------------------------------------------- builders

def b_flat_quad_scaled(p):
    m = Mesh()
    s = p.get("scale", 2.0)
    ox, oy, oz = p.get("offset", (0.0, 0.0, 0.0))
    z = (0, 0, 1)
    pts = [(-.5 * s + ox, -.5 * s + oy, oz), (.5 * s + ox, -.5 * s + oy, oz),
           (.5 * s + ox, .5 * s + oy, oz), (-.5 * s + ox, .5 * s + oy, oz)]
    v = [m.v(pt, z) for pt in pts]
    m.t(v[0], v[1], v[2])
    m.t(v[0], v[2], v[3])
    return m


def b_opposed_single_scaled(p):
    m = Mesh()
    s = p.get("scale", 3.0)
    ox, oy, oz = p.get("offset", (7.0, 0.0, 0.0))
    nz = (0, 0, -1)
    v = [m.v(pt, nz) for pt in [(ox, oy, oz), (ox + s, oy, oz), (ox, oy + s, oz)]]
    m.t(v[0], v[1], v[2])
    return m


def b_reversed_fan_scaled(p):
    m = Mesh()
    s = p.get("scale", 3.0)
    ox, oy, oz = p.get("offset", (0.0, 9.0, 0.0))
    z = (0, 0, 1)
    pts = [(ox - .5 * s, oy - .5 * s, oz), (ox + .5 * s, oy - .5 * s, oz),
           (ox + .5 * s, oy + .5 * s, oz), (ox - .5 * s, oy + .5 * s, oz)]
    v = [m.v(pt, z) for pt in pts]
    m.t(v[0], v[1], v[2])
    m.t(v[0], v[3], v[2])  # reversed: shares edge 0-2 in same direction
    return m


def b_gentle_fold(p):
    return _book(p, p["foldback"], 1.0, "quad", 1.0)


def b_fold_both_fail(p):
    return _book(p, p["foldback"], p["big"], "ridge_tri", p["small_h"])


def b_pinch_majority_only(p):
    return _pinch_target(p, {0: (p["m_angle"], p["dot_neg"]),
                              1: (p["m_angle"], p["dot_neg"])})


def b_pinch_both_fail(p):
    return _pinch_target(p, {0: (p["m_angle"], p["dot_neg"]),
                              1: (p["m_angle"], p["dot_neg"])})


def b_pinch_sum_only(p):
    return _pinch_target(p, {0: (p["m_angle0"], p["dot_neg"]),
                              1: (p["m_angle1"], p["dot_pos"]),
                              2: (p["m_angle1"], p["dot_pos"])})


def b_opposed_zero_sum(p):
    # Same integer design family as W91 (exact float32 under permutation and
    # power-of-two scale), reimplemented here with W92 parameters.
    m = Mesh()
    scale = p.get("scale", 1.0)
    perm = p.get("perm")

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
    V0 = m.v(xf((5, 0, 0)), zn)
    V1 = m.v(xf((6, 0, 0)), zn)
    V2 = m.v(xf((5, 1, 0)), zp)
    V3 = m.v(xf((3, 3, 0)), zp)
    m.t(V0, V1, V2)
    m.t(V0, V2, V3)
    f1 = m.v(xf((8, 0, 0)), zn)
    f2 = m.v(xf((5, -1, 0)), zn)
    m.t(V0, f1, f2)
    f3 = m.v(xf((7, 0, 0)), zn)
    f4 = m.v(xf((5, -1, 0)), zn)
    m.t(V1, f3, f4)
    return m


def b_seam_dup(p):
    # Two patches meeting at a geometrically shared ridge with DUPLICATED
    # ridge vertices (topologically disconnected), folded sharply.
    offset = p.get("offset", (0.0, 0.0, 0.0))
    d_b = rot_y((1.0, 0.0, 0.0), p["fold_deg"])

    def pt_a(s, y):
        return vadd(offset, (s * 0.7, y, 0.0))

    def pt_b(s, y):
        return vadd(vadd(offset, (0.0, y, 0.0)), vmul(d_b, s * 0.7))

    rows_a = [[pt_a(s, y) for s in (-3, -2, -1, 0)] for y in (-1.5, -0.5, 0.5, 1.5)]
    rows_b = [[pt_b(s, y) for s in (0, 1, 2, 3)] for y in (-1.5, -0.5, 0.5, 1.5)]
    ma = _strip_grid(rows_a)
    mb = _strip_grid(rows_b)
    m = Mesh()
    append_mesh(m, ma)
    append_mesh(m, mb)
    set_normals_area_weighted(m)
    return m


def _subdiv_sphere(radius, levels, offset):
    center = tuple(offset)
    idx = {}

    def vid(pt):
        key = tuple(round(float(c), 9) for c in pt)
        if key not in idx:
            n = vunit(vsub(pt, center))
            idx[key] = (len(m.pos), vadd(center, vmul(n, radius)))
            m.pos.append(idx[key][1])
            m.nor.append(n)
        return idx[key][0]

    m = Mesh()
    base = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
    tris = [(4, 0, 2), (4, 2, 1), (4, 1, 3), (4, 3, 0),
            (5, 2, 0), (5, 1, 2), (5, 3, 1), (5, 0, 3)]
    pts = [vadd(center, vmul(vunit(tuple(float(c) for c in b)), radius)) for b in base]
    faces = [(pts[a], pts[b], pts[c]) for a, b, c in tris]
    for _ in range(levels):
        new_faces = []
        for a, b, c in faces:
            ab = vadd(center, vmul(vunit(vsub(vmul(vadd(a, b), 0.5), center)), radius))
            bc = vadd(center, vmul(vunit(vsub(vmul(vadd(b, c), 0.5), center)), radius))
            ca = vadd(center, vmul(vunit(vsub(vmul(vadd(c, a), 0.5), center)), radius))
            new_faces += [(a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca)]
        faces = new_faces
    for a, b, c in faces:
        ia, ib, ic = vid(a), vid(b), vid(c)
        g = vcross(vsub(b, a), vsub(c, a))
        cen = tuple((a[i] + b[i] + c[i]) / 3.0 - center[i] for i in range(3))
        if vdot(g, cen) < 0.0:
            ib, ic = ic, ib
        m.t(ia, ib, ic)
    return m


def b_sphere_closed(p):
    return _subdiv_sphere(p.get("radius", 2.0), p.get("levels", 2),
                          p.get("offset", (20.0, 0.0, 0.0)))


def b_closed_pinch(p):
    """Closed variant of the unequal-area book: the open book's boundary
    pentagon (B-C-D-A-E) is fan-closed to an apex point, giving a closed
    orientable surface (no boundary edges) whose small ridge face (face 2)
    still fails both predicates under area-weighted normals."""
    m = _book(p, p["foldback"], p["big"], "ridge_tri", p["small_h"])
    boundary = [1, 2, 3, 0, 4]  # B, C, D, A, E in _book vertex order
    ip = m.v(tuple(p["close_point"]), (0, 0, 1))
    for i in range(len(boundary)):
        m.t(ip, boundary[i], boundary[(i + 1) % len(boundary)])
    set_normals_area_weighted(m)
    off = p.get("offset", (0.0, 0.0, 30.0))
    return shifted(m, off)


def b_sliver_w92(p):
    m = Mesh()
    z = (0, 0, 1)
    comps = [
        ((0.0, 0.0, 0.0), p["h_origin"]),
        (tuple(p["off_below"]), p["h_below"]),
        (tuple(p["off_far_collapse"]), p["h_far_collapse"]),
        (tuple(p["off_far_visible"]), p["h_far_visible"]),
    ]
    for (ox, oy, oz), h in comps:
        a = m.v((ox, oy, oz), z)
        b = m.v((ox + 2.0, oy, oz), z)
        c = m.v((ox + 1.0, oy + h, oz), z)
        m.t(a, b, c)
    return m


def b_filler_strip(p):
    cols = p.get("cols", 9)
    rows = p.get("rows", 5)
    off = p.get("offset", (50.0, 0.0, 0.0))
    pts = [[(off[0] + i * 1.0, off[1] + j * 1.0, off[2]) for i in range(cols + 1)]
           for j in range(rows + 1)]
    return _strip_grid(pts)


def _place(p, anomaly_mesh):
    filler = b_filler_strip(p.get("filler", {}))
    m = Mesh()
    if p.get("anomaly_first", True):
        append_mesh(m, anomaly_mesh)
        append_mesh(m, filler)
    else:
        append_mesh(m, filler)
        append_mesh(m, anomaly_mesh)
    return m


def b_place_before64_bothfail(p):
    anom = _book(p["anom"], p["anom"]["foldback"], p["anom"]["big"], "ridge_tri",
                 p["anom"]["small_h"])
    return _place(p, anom)


def b_place_after64_bothfail(p):
    anom = _book(p["anom"], p["anom"]["foldback"], p["anom"]["big"], "ridge_tri",
                 p["anom"]["small_h"])
    return _place(p, anom)


def b_place_before64_majority(p):
    anom = _pinch_target(p["anom"], {0: (p["anom"]["m_angle"], p["anom"]["dot_neg"]),
                                     1: (p["anom"]["m_angle"], p["anom"]["dot_neg"])})
    return _place(p, anom)


def b_place_after64_sumonly(p):
    ap = p["anom"]
    anom = _pinch_target(ap, {0: (ap["m_angle0"], ap["dot_neg"]),
                               1: (ap["m_angle1"], ap["dot_pos"]),
                               2: (ap["m_angle1"], ap["dot_pos"])})
    return _place(p, anom)


BUILDERS = {
    "flat_quad": b_flat_quad_scaled,
    "opposed_single": b_opposed_single_scaled,
    "reversed_fan": b_reversed_fan_scaled,
    "gentle_fold": b_gentle_fold,
    "fold_both_fail": b_fold_both_fail,
    "pinch_both_fail": b_pinch_both_fail,
    "pinch_majority_only": b_pinch_majority_only,
    "pinch_sum_only": b_pinch_sum_only,
    "opposed_zero_sum": b_opposed_zero_sum,
    "seam_arc": b_seam_arc,
    "seam_sharp": b_seam_sharp,
    "seam_dup": b_seam_dup,
    "sphere_closed": b_sphere_closed,
    "closed_pinch": b_closed_pinch,
    "sliver_mix": b_sliver_w92,
    "degenerate_mix": lambda p: b_degenerate_mix(p),
    "nearzero": lambda p: b_nearzero(p),
    "nonmanifold_spine": lambda p: b_nonmanifold_spine(p),
    "place_before64_bothfail": b_place_before64_bothfail,
    "place_after64_bothfail": b_place_after64_bothfail,
    "place_before64_majority": b_place_before64_majority,
    "place_after64_sumonly": b_place_after64_sumonly,
}


def _t(face, maj_fail, sum_fail, blender_maj_fail=None, primary=None, slot_region=None,
       sensitive=False):
    return {"face": face, "majFail": maj_fail, "sumFail": sum_fail,
            "blenderMajFail": blender_maj_fail, "primary": primary,
            "slotRegion": slot_region, "sensitive": sensitive}


DEV_TARGETS = {
    "fold_both_fail": [_t(2, True, True, True, "both_fail_genuine")],
    "pinch_both_fail": [_t(0, True, True, True, "both_fail_genuine")],
    "pinch_majority_only": [_t(0, True, False, True, "definition_only")],
    "pinch_sum_only": [_t(0, False, True, False, None)],
    "opposed_zero_sum": [_t(0, True, True, True, "both_fail_genuine")],
    "closed_pinch": [_t(2, True, True, True, "both_fail_genuine")],
    "nearzero": [_t(0, None, None, None, None, sensitive=True),
                 _t(3, None, None, None, None, sensitive=True)],
    "place_before64_bothfail": [_t(2, True, True, True, "both_fail_genuine", "<64")],
    "place_after64_bothfail": [_t(FILLER_FACES + 2, True, True, True,
                                  "both_fail_genuine", ">=64")],
    "place_before64_majority": [_t(0, True, False, True, "definition_only", "<64")],
    "place_after64_sumonly": [_t(FILLER_FACES, False, True, False, None, ">=64")],
}
PROSPECTIVE_TARGETS = DEV_TARGETS

DEV_PARAMS = {
    "flat_quad": {"scale": 2.0, "offset": (0.0, 0.0, 0.0)},
    "opposed_single": {"scale": 3.0, "offset": (7.0, 0.0, 0.0)},
    "reversed_fan": {"scale": 3.0, "offset": (0.0, 9.0, 0.0)},
    "gentle_fold": {"foldback": 125.0},
    "fold_both_fail": {"foldback": 28.0, "big": 3.4, "small_h": 0.28},
    "pinch_both_fail": {"m_angle": 148.0, "dot_neg": -0.84, "fan_azimuth": 17.0},
    "pinch_majority_only": {"m_angle": 108.0, "dot_neg": -0.22, "fan_azimuth": 17.0},
    "pinch_sum_only": {"m_angle0": 162.0, "dot_neg": -0.88, "m_angle1": 88.0,
                       "dot_pos": 0.25, "fan_azimuth": 17.0},
    "opposed_zero_sum": {"scale": 2.0},
    "seam_arc": {"angles": list(range(-70, 71, 14))},
    "seam_sharp": {"foldback": 75.0},
    "seam_dup": {"fold_deg": 100.0, "offset": (0.0, 0.0, 40.0)},
    "sphere_closed": {"radius": 2.0, "levels": 2, "offset": (20.0, 0.0, 0.0)},
    "closed_pinch": {"foldback": 28.0, "big": 3.4, "small_h": 0.28,
                     "close_point": (0.0, 0.0, -2.0), "offset": (0.0, 0.0, 30.0)},
    "sliver_mix": {"h_origin": 3e-3, "h_below": 4e-13, "h_far_collapse": 3e-3,
                   "h_far_visible": 0.025, "off_below": (8.0, 0.0, 0.0),
                   "off_far_collapse": (200000.0, 200000.0, 0.0),
                   "off_far_visible": (300000.0, 100000.0, 7.0)},
    "degenerate_mix": {},
    "nearzero": {"sign_corner": 1.0, "sign_sum": -1.0},
    "nonmanifold_spine": {"wings": [(10.0, 2.2), (140.0, 0.42), (270.0, 0.46)]},
    "place_before64_bothfail": {
        "anomaly_first": True,
        "anom": {"foldback": 35.0, "big": 2.8, "small_h": 0.30},
        "filler": {"cols": 9, "rows": 5, "offset": (50.0, 0.0, 0.0)}},
    "place_after64_bothfail": {
        "anomaly_first": False,
        "anom": {"foldback": 25.0, "big": 3.2, "small_h": 0.25},
        "filler": {"cols": 9, "rows": 5, "offset": (50.0, 0.0, 0.0)}},
    "place_before64_majority": {
        "anomaly_first": True,
        "anom": {"m_angle": 100.0, "dot_neg": -0.25, "fan_azimuth": 17.0},
        "filler": {"cols": 9, "rows": 5, "offset": (50.0, 0.0, 0.0)}},
    "place_after64_sumonly": {
        "anomaly_first": False,
        "anom": {"m_angle0": 155.0, "dot_neg": -0.90, "m_angle1": 85.0,
                 "dot_pos": 0.24, "fan_azimuth": 17.0},
        "filler": {"cols": 9, "rows": 5, "offset": (50.0, 0.0, 0.0)}},
}

PROSPECTIVE_PARAMS = {
    "flat_quad": {"scale": 3.0, "offset": (4.0, -2.0, 6.0)},
    "opposed_single": {"scale": 2.5, "offset": (-9.0, 3.0, 0.0)},
    "reversed_fan": {"scale": 2.0, "offset": (11.0, -8.0, 2.0)},
    "gentle_fold": {"foldback": 118.0},
    "fold_both_fail": {"foldback": 18.0, "big": 4.5, "small_h": 0.18},
    "pinch_both_fail": {"m_angle": 146.0, "dot_neg": -0.80, "fan_azimuth": 71.0},
    "pinch_majority_only": {"m_angle": 115.0, "dot_neg": -0.16, "fan_azimuth": 71.0},
    "pinch_sum_only": {"m_angle0": 160.0, "dot_neg": -0.91, "m_angle1": 79.0,
                       "dot_pos": 0.21, "fan_azimuth": 71.0},
    "opposed_zero_sum": {"scale": 8.0,
                         "perm": [[0, 0, 1], [1, 0, 0], [0, 1, 0]]},
    "seam_arc": {"angles": list(range(-66, 67, 12))},
    "seam_sharp": {"foldback": 58.0},
    "seam_dup": {"fold_deg": 128.0, "offset": (15.0, 0.0, 40.0)},
    "sphere_closed": {"radius": 2.75, "levels": 2, "offset": (24.0, 5.0, 0.0)},
    "closed_pinch": {"foldback": 16.0, "big": 4.2, "small_h": 0.20,
                     "close_point": (0.4, 0.0, -2.6), "offset": (6.0, 0.0, 30.0)},
    "sliver_mix": {"h_origin": 2.5e-3, "h_below": 6e-13, "h_far_collapse": 2.5e-3,
                   "h_far_visible": 0.028, "off_below": (12.0, 3.0, 0.0),
                   "off_far_collapse": (250000.0, 150000.0, 0.0),
                   "off_far_visible": (350000.0, 120000.0, 9.0)},
    "degenerate_mix": {},
    "nearzero": {"sign_corner": -1.0, "sign_sum": 1.0},
    "nonmanifold_spine": {"wings": [(35.0, 2.6), (162.0, 0.33), (298.0, 0.52)]},
    "place_before64_bothfail": {
        "anomaly_first": True,
        "anom": {"foldback": 20.0, "big": 4.0, "small_h": 0.20},
        "filler": {"cols": 9, "rows": 5, "offset": (60.0, 0.0, 0.0)}},
    "place_after64_bothfail": {
        "anomaly_first": False,
        "anom": {"foldback": 32.0, "big": 2.6, "small_h": 0.34},
        "filler": {"cols": 9, "rows": 5, "offset": (60.0, 0.0, 0.0)}},
    "place_before64_majority": {
        "anomaly_first": True,
        "anom": {"m_angle": 118.0, "dot_neg": -0.19, "fan_azimuth": 71.0},
        "filler": {"cols": 9, "rows": 5, "offset": (60.0, 0.0, 0.0)}},
    "place_after64_sumonly": {
        "anomaly_first": False,
        "anom": {"m_angle0": 166.0, "dot_neg": -0.94, "m_angle1": 90.0,
                 "dot_pos": 0.26, "fan_azimuth": 71.0},
        "filler": {"cols": 9, "rows": 5, "offset": (60.0, 0.0, 0.0)}},
}


def target_problems(name, rep, targets):
    problems = []
    for t in targets:
        face = rep["faces"][t["face"]]
        dots = face["dots"]
        if t.get("sensitive"):
            if t["face"] == 0:
                tiny = max(abs(dots[0]), abs(dots[1]))
                if tiny > 1e-6:
                    problems.append(f"{name}: nearzero corner tiny {tiny} > 1e-6")
            elif t["face"] == 3:
                if abs(face["sumDot"]) > 1e-6:
                    problems.append(f"{name}: nearzero sum tiny {abs(face['sumDot'])} > 1e-6")
            continue
        maj_fail = face["agree"] < 2
        sum_fail = face["sumDot"] <= 0.0
        if maj_fail != t["majFail"] or sum_fail != t["sumFail"]:
            problems.append(
                f"{name}: face {t['face']} mini majFail={maj_fail} sumFail={sum_fail} "
                f"dots={dots} expected majFail={t['majFail']} sumFail={t['sumFail']}")
    return problems


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", choices=["dev", "prospective"], required=True)
    ap.add_argument("--assert-design", action="store_true")
    args = ap.parse_args()
    params = DEV_PARAMS if args.set == "dev" else PROSPECTIVE_PARAMS
    targets_table = DEV_TARGETS
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    all_problems = []
    for name in BUILDERS:
        p = params[name]
        mesh = BUILDERS[name](p)
        rep, _rm = design_report(mesh)
        targets = targets_table.get(name, [])
        problems = target_problems(name, rep, targets)
        if name == "nearzero":
            rep["nearzeroCornerTiny"] = max(abs(rep["faces"][0]["dots"][0]),
                                            abs(rep["faces"][0]["dots"][1]))
            rep["nearzeroSumTiny"] = abs(rep["faces"][3]["sumDot"])
        path = out / f"{name}.ply"
        rm = write_ply_w92(path, mesh)
        manifest[name] = {"params": p, "targets": targets, "design": rep,
                          "designProblems": problems,
                          "roundedVertices": len(rm.pos),
                          "roundedTriangles": len(rm.tris)}
        all_problems += problems
        print(f"{name}: V={rep['vertices']} F={rep['triangles']} "
              f"mis {rep['misBefore']}->{rep['misAfter']} "
              f"nonmanifold={rep['nonManifoldEdges']} flipped={rep['flipped']} "
              f"problems={len(problems)}")
        for pr in problems:
            print("  DESIGN:", pr)
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if all_problems and args.assert_design:
        print("W92CONTROLS DESIGN FAIL", len(all_problems))
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
