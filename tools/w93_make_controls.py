#!/usr/bin/env python3
"""W93 synthetic fixture generator (evaluation only).

Writes deterministic binary spec files (``<label>.w93spec``) consumed by
tools/w93_integration/w93_probe.cpp, plus manifest.json. A spec carries,
in order: mesh vertices (position/normal double + confidence float),
mesh triangles, atlas vertices (source index + UV float), atlas
triangles and chartTriangles (one source-face index per atlas slot).
The probe builds the production Mesh/AtlasLayout/Texture objects from
the spec and drives the real production export path (baseline through
exportGlbChecked, candidate through the replicated orient/swap/fill
steps + the unchanged W92 overlay + the generated W93 glb overlay).

Small failing/passing components are reused BY REFERENCE from
tools/w92_make_controls.py / tools/w91_make_controls.py (fold/pinch/
nearzero/place builders and the mini-orient design check). Boundary
fixtures pad the mesh with isolated (unreferenced) vertices and/or a
single high-index triangle so the atlas vertex count and the maximum
referenced atlas index are exact, independent values.

Float32 preflight (run here, and re-run by the evaluator before any
probe launch): every vertex position is rounded to float32 and every
atlas slot's packed area is computed. Sliver expectations are derived
from that rounding -- representable slivers stay nondegenerate,
deliberately collapsed slivers (height below half a float32 ULP at
their coordinate magnitude) become exactly degenerate -- never from
the double-precision design heights alone.

Run:
  python tools/w93_make_controls.py --out DIR --set dev --assert-design
  python tools/w93_make_controls.py --out DIR --set prospective --assert-design
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w91_make_controls import (  # noqa: E402
    Mesh, design_report, f32, set_normals_area_weighted, vadd, vmul, vunit,
)
from w92_make_controls import (  # noqa: E402  (reused by reference, unedited)
    BUILDERS as W92_BUILDERS,
    FILLER_FACES,
    append_mesh,
    b_filler_strip,
    target_problems,
)

SPEC_MAGIC = b"W93SPEC1"
_HEADER = struct.Struct("<8s7I")
_MVERT = struct.Struct("<6df")
_ATVERT = struct.Struct("<I2f")


# ---------------------------------------------------------------- spec io

def uv_for(index):
    return (((index * 37) % 251) / 250.0, ((index * 91) % 251) / 250.0)


def identity_atlas(mesh):
    return [(i, uv_for(i)) for i in range(len(mesh.pos))]


def write_spec(path, mesh, atlas_vertices, atlas_tris, chart_tris, tex_size=16):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    body = bytearray()
    body += _HEADER.pack(SPEC_MAGIC, 1, len(mesh.pos), len(mesh.tris),
                         len(atlas_vertices), len(atlas_tris), tex_size, tex_size)
    for p, n in zip(mesh.pos, mesh.nor):
        body += _MVERT.pack(p[0], p[1], p[2], n[0], n[1], n[2], 0.0)
    for t in mesh.tris:
        body += struct.pack("<3I", *[int(x) for x in t])
    for src, uv in atlas_vertices:
        body += _ATVERT.pack(int(src), float(uv[0]), float(uv[1]))
    for t in atlas_tris:
        body += struct.pack("<3I", *[int(x) for x in t])
    for c in chart_tris:
        body += struct.pack("<I", int(c))
    out.write_bytes(bytes(body))
    return out


def load_spec(path):
    data = Path(path).read_bytes()
    if len(data) < _HEADER.size:
        raise ValueError(f"{path}: spec too small")
    magic, version, nv, nt, nav, nat, tw, th = _HEADER.unpack_from(data, 0)
    if magic != SPEC_MAGIC or version != 1:
        raise ValueError(f"{path}: bad spec magic/version")
    off = _HEADER.size
    mv = np.frombuffer(data, dtype="<f8", count=nv * 6, offset=off).reshape(nv, 6) \
        if nv else np.zeros((0, 6))
    # confidence floats are interleaved: re-read precisely with struct view
    pos = np.zeros((nv, 3))
    nor = np.zeros((nv, 3))
    for i in range(nv):
        vals = _MVERT.unpack_from(data, off + i * _MVERT.size)
        pos[i] = vals[0:3]
        nor[i] = vals[3:6]
    off += nv * _MVERT.size
    tris = np.frombuffer(data, dtype="<u4", count=nt * 3, offset=off).reshape(nt, 3) \
        if nt else np.zeros((0, 3), dtype=np.uint32)
    off += nt * 12
    # Atlas vertices are interleaved (u32 source, f32 u, f32 v) at 12-byte stride.
    av_dtype = np.dtype([("src", "<u4"), ("u", "<f4"), ("v", "<f4")])
    assert av_dtype.itemsize == _ATVERT.size
    avrec = np.frombuffer(data, dtype=av_dtype, count=nav, offset=off) if nav \
        else np.zeros(0, dtype=av_dtype)
    av = avrec["src"]
    auv = np.stack([avrec["u"], avrec["v"]], axis=1) if nav else np.zeros((0, 2), dtype=np.float32)
    off += nav * _ATVERT.size
    atris = np.frombuffer(data, dtype="<u4", count=nat * 3, offset=off).reshape(nat, 3) \
        if nat else np.zeros((0, 3), dtype=np.uint32)
    off += nat * 12
    chart = np.frombuffer(data, dtype="<u4", count=nat, offset=off)
    off += nat * 4
    if off != len(data):
        raise ValueError(f"{path}: spec trailing bytes {len(data) - off}")
    return {"meshPos": pos, "meshNor": nor, "meshTris": tris.astype(np.int64),
            "atlasSource": av.astype(np.int64), "atlasUV": auv,
            "atlasTris": atris.astype(np.int64), "chart": chart.astype(np.int64),
            "texW": int(tw), "texH": int(th)}


def float32_slot_areas(spec):
    """Packed (float32) slot areas from a loaded spec. Returns (area2, nondeg)."""
    pos32 = spec["meshPos"].astype("<f4").astype(np.float64)
    slot_pos = pos32[spec["atlasSource"][spec["atlasTris"]]] if len(spec["atlasTris"]) \
        else np.zeros((0, 3, 3))
    if len(slot_pos) == 0:
        return np.zeros(0), np.zeros(0, bool)
    cross = np.cross(slot_pos[:, 1] - slot_pos[:, 0], slot_pos[:, 2] - slot_pos[:, 0])
    area2 = np.linalg.norm(cross, axis=1)
    return area2, area2 > 0.0


def float32_denominators(spec):
    _area, nondeg = float32_slot_areas(spec)
    return {"slots": int(len(nondeg)), "nondegenerate": int(np.sum(nondeg)),
            "degenerate": int(np.sum(~nondeg))}


# ---------------------------------------------------------------- builders

def append_component(mesh, comp, offset=(0.0, 0.0, 0.0)):
    return append_mesh(mesh, comp, offset)


def pad_isolated(mesh, count):
    """Append unreferenced vertices (valid unit +Z normals) on a far grid."""
    for _ in range(count):
        idx = len(mesh.pos)
        mesh.v((10000.0 + (idx % 256), 10000.0 + (idx // 256), -50.0), (0, 0, 1))
    return mesh


def pad_to(mesh, target):
    if len(mesh.pos) > target:
        raise ValueError(f"pad_to overshoot {len(mesh.pos)} > {target}")
    return pad_isolated(mesh, target - len(mesh.pos))


def append_high_triangle(mesh, max_ref, z=60.0):
    """Append a +Z triangle whose vertices are exactly max_ref-2,-1,max_ref."""
    need = (max_ref - 2) - len(mesh.pos)
    if need < 0:
        raise ValueError("high triangle would overshoot existing vertices")
    pad_isolated(mesh, need)
    a = mesh.v((20000.0, 20000.0, z), (0, 0, 1))
    b = mesh.v((20002.0, 20000.0, z), (0, 0, 1))
    c = mesh.v((20001.0, 20002.0, z), (0, 0, 1))
    assert (a, b, c) == (max_ref - 2, max_ref - 1, max_ref), (a, b, c, max_ref)
    mesh.t(a, b, c)
    return mesh


def sliver_mix(params):
    """4 sliver components: representable, collapsed, far-collapsed, far-visible.

    Positions are built in double; the packed float32 pattern is whatever
    the roundtrip produces and is asserted by the preflight caller.
    """
    m = Mesh()
    z = (0, 0, 1)
    comps = [
        (tuple(params["off_origin"]), params["h_origin"]),
        (tuple(params["off_collapsed"]), params["h_collapsed"]),
        (tuple(params["off_far_collapse"]), params["h_far_collapse"]),
        (tuple(params["off_far_visible"]), params["h_far_visible"]),
    ]
    for (ox, oy, oz), h in comps:
        a = m.v((ox, oy, oz), z)
        b = m.v((ox + 2.0, oy, oz), z)
        c = m.v((ox + 1.0, oy + h, oz), z)
        m.t(a, b, c)
    return m


def bipyramid(p):
    """Closed embedded bipyramid (no boundary, no self-intersection).

    A convex ring in z=0, a low top apex displaced sideways outside the
    ring, and a far bottom apex. Ring-vertex area-weighted normals are
    dominated by the large bottom faces, so exactly one top face fails
    the strict sum predicate (one strongly negative corner) -- verified
    by the mini-orient design check (exactly 1 failing face, 1 split).
    This replaces a fan-closed book, whose cap faces cross the book
    pages and are correctly refused by fillBoundaryLoops.
    """
    n = int(p["n"])
    radius = float(p["radius"])
    cx, cy, cz = (float(c) for c in p["center"])
    top = (cx + float(p["top_dx"]), cy + float(p["top_dy"]), cz + float(p["top_h"]))
    bot = (cx, cy, cz - float(p["bot_h"]))
    m = Mesh()
    ring = []
    for i in range(n):
        a = 2.0 * math.pi * i / n
        ring.append(m.v((cx + radius * math.cos(a), cy + radius * math.sin(a), cz),
                        (0, 0, 1)))
    it = m.v(top, (0, 0, 1))
    ib = m.v(bot, (0, 0, -1))
    for i in range(n):
        m.t(it, ring[i], ring[(i + 1) % n])
    for i in range(n):
        m.t(ib, ring[(i + 1) % n], ring[i])
    set_normals_area_weighted(m)
    return m


def dense_strip(cols, xscale=1.0, offset=(0.0, 0.0, 0.0), z=0.0):
    """Two-row strip: 2*cols vertices, 2*(cols-1) triangles, maxRef=2*cols-1."""
    m = Mesh()
    zaxis = (0, 0, 1)
    for row in (0, 1):
        for col in range(cols):
            m.v((offset[0] + col * xscale, offset[1] + row * 1.0, offset[2] + z), zaxis)
    for col in range(cols - 1):
        a = col
        b = col + 1
        c = cols + col + 1
        d = cols + col
        m.t(a, b, c)
        m.t(a, c, d)
    # area-weighted normals (all +Z for this planar CCW strip)
    return m


CUBE_FACES = [
    (0, 2, 1), (0, 3, 2),      # bottom -Z
    (0, 1, 5), (0, 5, 4),      # front -Y
    (1, 2, 6), (1, 6, 5),      # right +X
    (2, 3, 7), (2, 7, 6),      # back +Y
    (3, 0, 4), (3, 4, 7),      # left -X
    # top (+Z) intentionally missing: boundary loop 4-5-6-7 fills watertight
]


def open_cube(scale=1.0, offset=(0.0, 0.0, 0.0), rotz_deg=0.0):
    import math as _math
    corners = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
               (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
    t = _math.radians(rotz_deg)
    ct, st = _math.cos(t), _math.sin(t)

    def xf(p):
        q = (p[0] * ct - p[1] * st, p[0] * st + p[1] * ct, p[2])
        return vadd(offset, vmul(q, scale))

    def xn(p):
        q = (p[0] * ct - p[1] * st, p[0] * st + p[1] * ct, p[2])
        return vunit(q)

    m = Mesh()
    for c in corners:
        m.v(xf(c), xn(c))
    for a, b, cc in CUBE_FACES:
        m.t(a, b, cc)
    return m


# ---------------------------------------------------------------- case tables

# Component targets are the frozen W92 patterns (reused by reference).
def comp_targets():
    from w92_make_controls import DEV_TARGETS
    return DEV_TARGETS


DEV = {
    "flat_pass": {},
    "fold_bothfail": {"foldback": 28.0, "big": 3.4, "small_h": 0.28},
    "pinch_majority": {"m_angle": 108.0, "dot_neg": -0.22, "fan_azimuth": 17.0},
    "pinch_sumonly": {"m_angle0": 162.0, "dot_neg": -0.88, "m_angle1": 88.0,
                      "dot_pos": 0.25, "fan_azimuth": 17.0},
    "nearzero": {"sign_corner": 1.0, "sign_sum": -1.0},
    "place_after64": {
        "anomaly_first": False,
        "anom": {"foldback": 25.0, "big": 3.2, "small_h": 0.25},
        "filler": {"cols": 9, "rows": 5, "offset": (50.0, 0.0, 0.0)}},
    "sliver": {"h_origin": 2.5e-3, "h_collapsed": 6e-13,
               "off_origin": (0.0, 0.0, 0.0), "off_collapsed": (12.0, 3.0, 0.0),
               "h_far_collapse": 2.5e-3, "off_far_collapse": (250000.0, 150000.0, 0.0),
               "h_far_visible": 0.028, "off_far_visible": (350000.0, 120000.0, 9.0)},
    "bipyramid": {"n": 5, "radius": 1.0, "center": (0.0, 0.0, 0.0),
                  "top_dx": -2.5, "top_dy": 0.0, "top_h": 0.3, "bot_h": 12.0},
    "cube": {"scale": 1.5, "offset": (0.0, 0.0, 0.0), "rotz_deg": 0.0},
    "bnd_unusedbig_total": 65540,
    "wt_cross_total": 65535,
    "dense": {"cols": 32768, "xscale": 1.0, "offset": (0.0, 0.0, 0.0)},
}

PROSPECTIVE = {
    "flat_pass": {},
    "fold_bothfail": {"foldback": 18.0, "big": 4.5, "small_h": 0.18},
    "pinch_majority": {"m_angle": 115.0, "dot_neg": -0.16, "fan_azimuth": 71.0},
    "pinch_sumonly": {"m_angle0": 160.0, "dot_neg": -0.91, "m_angle1": 79.0,
                      "dot_pos": 0.21, "fan_azimuth": 71.0},
    "nearzero": {"sign_corner": -1.0, "sign_sum": 1.0},
    "place_after64": {
        "anomaly_first": False,
        "anom": {"foldback": 32.0, "big": 2.6, "small_h": 0.34},
        "filler": {"cols": 9, "rows": 5, "offset": (60.0, 0.0, 0.0)}},
    "sliver": {"h_origin": 3.5e-3, "h_collapsed": 9e-13,
               "off_origin": (-5.0, 2.0, 1.0), "off_collapsed": (17.0, 5.0, 0.0),
               "h_far_collapse": 3.5e-3, "off_far_collapse": (280000.0, 170000.0, 4.0),
               "h_far_visible": 0.022, "off_far_visible": (320000.0, 90000.0, -3.0)},
    "bipyramid": {"n": 5, "radius": 1.3, "center": (1.0, -1.0, 2.0),
                  "top_dx": -2.9, "top_dy": 0.35, "top_h": 0.45, "bot_h": 18.0},
    "cube": {"scale": 2.25, "offset": (4.0, -2.0, 6.0), "rotz_deg": 24.0},
    "bnd_unusedbig_total": 65548,
    "wt_cross_total": 65535,
    "dense": {"cols": 32768, "xscale": 0.5, "offset": (500.0, -300.0, 7.0)},
}


def component_mesh(kind, p):
    """Small component builders reused by reference from W92/W91."""
    if kind == "flat_pass":
        return W92_BUILDERS["flat_quad"]({"scale": 2.0, "offset": (0.0, 0.0, 0.0)})
    if kind == "fold_bothfail":
        return W92_BUILDERS["fold_both_fail"](p)
    if kind == "pinch_majority":
        return W92_BUILDERS["pinch_majority_only"](p)
    if kind == "pinch_sumonly":
        return W92_BUILDERS["pinch_sum_only"](p)
    if kind == "nearzero":
        return W92_BUILDERS["nearzero"](p)
    if kind == "place_after64":
        return W92_BUILDERS["place_after64_bothfail"](p)
    if kind == "closed_pinch":
        return W92_BUILDERS["closed_pinch"](p)
    if kind == "bipyramid":
        return bipyramid(p)
    if kind == "nonmanifold":
        return W92_BUILDERS["nonmanifold_spine"](p)
    if kind == "degenerate":
        return W92_BUILDERS["degenerate_mix"](p)
    raise ValueError(kind)


# W92 target-face patterns per component kind (face index, majFail, sumFail).
COMPONENT_TARGETS = {
    "fold_bothfail": ("fold_both_fail", 2),
    "pinch_majority": ("pinch_majority_only", 0),
    "pinch_sumonly": ("pinch_sum_only", 0),
    "nearzero": ("nearzero", None),
    "place_after64": ("place_after64_bothfail", FILLER_FACES + 2),
    "closed_pinch": ("closed_pinch", 2),
}
COMPONENT_SPLITS = {
    "flat_pass": 0, "fold_bothfail": 2, "pinch_majority": 2, "pinch_sumonly": 1,
    "nearzero": None, "place_after64": 2, "closed_pinch": 3, "sliver": 0,
    "bipyramid": 1,
}


def check_component(kind, comp):
    """Mini-orient design check on the isolated component (assert-design)."""
    if kind == "sliver":
        return []
    if kind in ("flat_pass", "nonmanifold", "degenerate"):
        return []
    if kind == "bipyramid":
        rep, _rm = design_report(comp)
        failing = []
        splits = 0
        for f in rep["faces"]:
            dots = f["dots"]
            if dots is None or f.get("degenerate"):
                continue
            maj = sum(1 for d in dots if d > 0) < 2
            summ = sum(dots) <= 0
            if maj or summ:
                failing.append(f["face"])
                splits += sum(1 for d in dots if d <= 0)
        if len(failing) != 1 or splits != 1 or rep["misAfter"] != 0 or rep["nonManifoldEdges"] != 0:
            return [f"bipyramid design failing={failing} splits={splits} "
                    f"misAfter={rep['misAfter']} nonManifold={rep['nonManifoldEdges']}"]
        return []
    entry = COMPONENT_TARGETS.get(kind)
    if entry is None:
        return []
    w92_name, _face = entry
    targets = comp_targets().get(w92_name, [])
    if not targets:
        return []
    rep, _rm = design_report(comp)
    return target_problems(kind, rep, targets)


def build_cases(P):
    """Returns ordered dict label -> case dict (mesh in memory)."""
    cases = {}

    def add(label, mesh, kind="preserve", splits=None, comp_kind=None, note=""):
        cases[label] = {"mesh": mesh, "kind": kind, "splitsExpected": splits,
                        "compKind": comp_kind, "note": note}

    def small(label, comp_kind, params_key=None):
        comp = component_mesh(comp_kind, P[params_key or comp_kind]
                              if params_key or comp_kind in P else {})
        m = Mesh()
        append_component(m, comp)
        add(label, m, splits=COMPONENT_SPLITS.get(comp_kind), comp_kind=comp_kind)

    small("flat_pass", "flat_pass")
    small("fold_bothfail", "fold_bothfail")
    small("pinch_majority", "pinch_majority")
    small("pinch_sumonly", "pinch_sumonly")
    small("nearzero", "nearzero")
    small("place_after64", "place_after64")
    add("sliver_mix", sliver_mix(P["sliver"]), splits=0, comp_kind="sliver")

    # ---- boundary no-op sparse cases (flat base + isolated pad + high tri)
    def sparse_noop(label, total, max_ref, base="flat", dup_slot=None):
        m = Mesh()
        if base == "flat":
            append_component(m, component_mesh("flat_pass", {}))
        elif base == "strip90":
            append_component(m, b_filler_strip({"cols": 9, "rows": 5,
                                                "offset": (50.0, 0.0, 0.0)}))
        else:
            raise ValueError(base)
        append_high_triangle(m, max_ref)
        pad_to(m, total)
        if dup_slot is not None:
            # Last vertex duplicates the position/normal of dup_slot corner 0,
            # so patching that corner to the last atlas index changes no
            # geometry (validator reserved-value isolation case).
            src = m.tris[dup_slot][0]
            m.pos[-1] = tuple(m.pos[src])
            m.nor[-1] = tuple(m.nor[src])
        add(label, m, splits=0)

    sparse_noop("bnd_65535_65534", 65535, 65534)
    sparse_noop("bnd_65536_65534_unused", 65536, 65534, dup_slot=0)
    sparse_noop("bnd_65536_65535_reserved", 65536, 65535)
    sparse_noop("bnd_65537_65535", 65537, 65535)
    sparse_noop("bnd_65537_65536", 65537, 65536)
    sparse_noop("bnd_unusedbig", int(P["bnd_unusedbig_total"]), 65534)
    sparse_noop("bnd_patch_post64", 65536, 65534, base="strip90", dup_slot=89)

    # ---- dense strip (realistic sequential referencing, Blender representative)
    d = P["dense"]
    add("dense_strip_65536", dense_strip(d["cols"], d["xscale"], d["offset"]), splits=0)

    # ---- split crossings (failing component + isolated pad, no high triangle)
    def split_case(label, comp_kind, total):
        comp = component_mesh(comp_kind, P[comp_kind])
        m = Mesh()
        append_component(m, comp)
        pad_to(m, total)
        add(label, m, splits=COMPONENT_SPLITS[comp_kind], comp_kind=comp_kind)

    split_case("split_stay_65535", "fold_bothfail", 65533)       # +2 -> 65535, maxRef 65534
    split_case("split_cross_65536", "fold_bothfail", 65534)      # +2 -> 65536, maxRef 65535
    split_case("split_single_cross", "pinch_sumonly", 65535)     # +1 -> 65536, maxRef 65535
    split_case("split_from_unused636", "fold_bothfail", 65536)   # +2 -> 65538
    split_case("split_at_65537", "fold_bothfail", 65537)         # +2 -> 65539, both uint32

    # ---- watertight
    cube = dict(P["cube"])
    add("wt_noop_fill", open_cube(**cube), kind="watertight", splits=0)
    m = open_cube(**cube)
    append_component(m, bipyramid(P["bipyramid"]), offset=(30.0, 0.0, 0.0))
    add("wt_split_fill", m, kind="watertight", splits=1, comp_kind="bipyramid")
    m2 = open_cube(**cube)
    append_component(m2, bipyramid(P["bipyramid"]), offset=(30.0, 0.0, 0.0))
    pad_to(m2, int(P["wt_cross_total"]))
    add("wt_split_fill_cross", m2, kind="watertight", splits=1, comp_kind="bipyramid")

    # ---- watertight refusals
    m3 = Mesh()
    append_component(m3, component_mesh("nonmanifold", {"wings": [(10.0, 2.2), (140.0, 0.42), (270.0, 0.46)]}))
    add("wt_refuse_nonmanifold", m3, kind="watertight_refusal", splits=None)
    m4 = Mesh()
    append_component(m4, component_mesh("degenerate", {}))
    add("wt_refuse_degenerate", m4, kind="watertight_refusal", splits=None)

    return cases


def sliver_preflight_problems(spec, dens):
    """Float32 pattern must be [nondeg, deg, deg, nondeg] for sliver_mix."""
    _area, nondeg = float32_slot_areas(spec)
    expected = [True, False, False, True]
    got = [bool(x) for x in nondeg]
    if got != expected:
        return [f"sliver float32 pattern got={got} expected={expected} dens={dens}"]
    return []


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", choices=["dev", "prospective"], required=True)
    ap.add_argument("--assert-design", action="store_true")
    args = ap.parse_args()
    P = DEV if args.set == "dev" else PROSPECTIVE
    cases = build_cases(P)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    problems_all = []
    for label, case in cases.items():
        mesh = case["mesh"]
        atlas_vertices = identity_atlas(mesh)
        atlas_tris = [tuple(t) for t in mesh.tris]
        chart = list(range(len(mesh.tris)))
        spec_path = out / f"{label}.w93spec"
        write_spec(spec_path, mesh, atlas_vertices, atlas_tris, chart)
        spec = load_spec(spec_path)
        dens = float32_denominators(spec)
        max_ref = int(spec["atlasTris"].max()) if len(spec["atlasTris"]) else -1
        # design check applies to the isolated component, not the padded mesh
        design_problems = []
        if case["compKind"] == "sliver":
            design_problems = sliver_preflight_problems(spec, dens)
        elif case["compKind"] in COMPONENT_TARGETS or case["compKind"] == "bipyramid":
            comp = component_mesh(case["compKind"], P.get(case["compKind"], {}))
            design_problems = check_component(case["compKind"], comp)
        problems_all += [f"{label}: {p}" for p in design_problems]
        manifest[label] = {
            "kind": case["kind"],
            "specFile": spec_path.name,
            "meshVertices": int(len(mesh.pos)), "meshTriangles": int(len(mesh.tris)),
            "atlasVertices": int(len(atlas_vertices)),
            "atlasTriangles": int(len(atlas_tris)),
            "baselineMaxReferenced": max_ref,
            "unusedAtlasVertices": int(len(atlas_vertices) - 1 - max_ref),
            "splitsExpected": case["splitsExpected"],
            "compKind": case["compKind"],
            "denominatorsFloat32": dens,
            "designProblems": design_problems,
            "note": case["note"],
        }
        print(f"{label}: kind={case['kind']} meshV={len(mesh.pos)} meshT={len(mesh.tris)} "
              f"atlasV={len(atlas_vertices)} maxRef={max_ref} splitsExp={case['splitsExpected']} "
              f"nondeg={dens['nondegenerate']}/{dens['slots']} problems={len(design_problems)}")
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    if problems_all and args.assert_design:
        print("W93CONTROLS DESIGN FAIL")
        for p in problems_all:
            print(" ", p)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
