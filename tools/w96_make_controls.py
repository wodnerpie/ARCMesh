#!/usr/bin/env python3
"""W96 synthetic fixture generator (evaluation only).

Writes deterministic binary spec files (``<label>.w96spec``, magic
W96SPEC1, same record layout as W95) consumed by
tools/w96_integration/w96_probe.cpp, plus manifest.json.

Seam fixtures use component builders reused BY REFERENCE from
tools/w93_make_controls.py (unedited) with fresh W96 parameter sets,
disjoint from the W92/W93/W94/W95 dev and prospective sets.
Raw validator fixtures are disjoint-triangle strips built here: each
slot owns its three vertices, so one special slot (summed failure,
majority-only, degenerate-opposed, passing one-negative) cannot leak
into its neighbours. Raw specs are exported through writeGlb directly
(probe --raw), bypassing the production repair, so the validator and
reader under test see exactly the stored winding/normals.

Run:
  python tools/w96_make_controls.py --out DIR --set dev --assert-design
  python tools/w96_make_controls.py --out DIR --set prospective --assert-design
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w93_make_controls import (  # noqa: E402  (reused by reference, unedited)
    COMPONENT_SPLITS,
    Mesh,
    append_component,
    bipyramid,
    check_component,
    component_mesh,
    float32_denominators,
    identity_atlas,
    open_cube,
    pad_to,
    sliver_mix,
    sliver_preflight_problems,
)

SPEC_MAGIC = b"W96SPEC1"
_HEADER = struct.Struct("<8s7I")
_MVERT = struct.Struct("<6df")
_ATVERT = struct.Struct("<I2f")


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
    mv_dtype = np.dtype([("p", "<f8", (3,)), ("n", "<f8", (3,)), ("c", "<f4")])
    assert mv_dtype.itemsize == _MVERT.size
    mv = np.frombuffer(data, dtype=mv_dtype, count=nv, offset=off) if nv else \
        np.zeros(0, dtype=mv_dtype)
    pos = np.array(mv["p"], dtype=np.float64)
    nor = np.array(mv["n"], dtype=np.float64)
    off += nv * _MVERT.size
    tris = np.frombuffer(data, dtype="<u4", count=nt * 3, offset=off).reshape(nt, 3) \
        if nt else np.zeros((0, 3), dtype=np.uint32)
    off += nt * 12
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


# Fresh parameter sets, disjoint from W92/W93/W94/W95 dev and prospective.
DEV = {
    "fold_bothfail": {"foldback": 27.0, "big": 3.4, "small_h": 0.27},
    "pinch_majority": {"m_angle": 109.0, "dot_neg": -0.17, "fan_azimuth": 51.0},
    "pinch_sumonly": {"m_angle0": 155.0, "dot_neg": -0.87, "m_angle1": 81.0,
                      "dot_pos": 0.19, "fan_azimuth": 51.0},
    "place_after64": {
        "anomaly_first": False,
        "anom": {"foldback": 33.0, "big": 2.6, "small_h": 0.33},
        "filler": {"cols": 9, "rows": 5, "offset": (66.0, 0.0, 0.0)}},
    "sliver": {"h_origin": 3.8e-3, "h_collapsed": 9.0e-13,
               "off_origin": (-7.0, 2.0, 0.0), "off_collapsed": (17.0, 5.0, 1.0),
               "h_far_collapse": 3.8e-3, "off_far_collapse": (275000.0, 170000.0, 4.0),
               "h_far_visible": 0.035, "off_far_visible": (335000.0, 125000.0, -3.0)},
    "bipyramid": {"n": 5, "radius": 1.3, "center": (0.0, 3.0, -1.0),
                  "top_dx": -2.9, "top_dy": 0.15, "top_h": 0.42, "bot_h": 17.0},
    "cube": {"scale": 1.9, "offset": (-2.0, 2.0, -1.0), "rotz_deg": 18.0},
}

PROSPECTIVE = {
    "fold_bothfail": {"foldback": 23.0, "big": 3.8, "small_h": 0.24},
    "pinch_majority": {"m_angle": 121.0, "dot_neg": -0.12, "fan_azimuth": 97.0},
    "pinch_sumonly": {"m_angle0": 167.0, "dot_neg": -0.91, "m_angle1": 79.0,
                      "dot_pos": 0.27, "fan_azimuth": 97.0},
    "place_after64": {
        "anomaly_first": False,
        "anom": {"foldback": 39.0, "big": 2.2, "small_h": 0.4},
        "filler": {"cols": 9, "rows": 5, "offset": (84.0, 0.0, 0.0)}},
    "sliver": {"h_origin": 5.2e-3, "h_collapsed": 1.4e-12,
               "off_origin": (-11.0, 7.0, -2.0), "off_collapsed": (25.0, 9.0, 2.0),
               "h_far_collapse": 5.2e-3, "off_far_collapse": (310000.0, 190000.0, 6.0),
               "h_far_visible": 0.027, "off_far_visible": (355000.0, 115000.0, -5.0)},
    "bipyramid": {"n": 5, "radius": 1.55, "center": (3.0, -3.0, 4.0),
                  "top_dx": -3.3, "top_dy": -0.35, "top_h": 0.6, "bot_h": 24.0},
    "cube": {"scale": 2.9, "offset": (7.0, -5.0, 9.0), "rotz_deg": -27.0},
}


def _dotz(z):
    x = math.sqrt(max(0.0, 1.0 - z * z))
    return (0.0 if z in (1.0, -1.0) else x, 0.0, z)


def raw_strip(triangles, specials):
    """Disjoint-triangle strip; specials maps slot -> kind string."""
    m = Mesh()
    for slot in range(triangles):
        x = slot * 4.0
        pos = [(x, 0.0, 0.0), (x + 1.0, 0.0, 0.0), (x, 1.0, 0.0)]
        nor = [(0.0, 0.0, 1.0)] * 3
        kind = specials.get(slot)
        if kind == "sumfail":
            nor = [(0.0, 0.0, -1.0)] * 3
        elif kind == "majority":
            nor = [_dotz(-0.1), _dotz(-0.1), (0.0, 0.0, 1.0)]
        elif kind == "degenerate":
            pos = [(x, 0.0, 0.0), (x + 1.0, 0.0, 0.0), (x + 2.0, 0.0, 0.0)]
            nor = [(0.0, 0.0, -1.0)] * 3
        elif kind == "passing1neg":
            nor = [_dotz(-0.2), _dotz(0.2), (0.0, 0.0, 1.0)]
        elif kind is not None:
            raise ValueError(kind)
        base = len(m.pos)
        for p, n in zip(pos, nor):
            m.v(p, n)
        m.tris.append((base, base + 1, base + 2))
    return m


def build_cases(P):
    cases = {}

    def add(label, mesh, kind="preserve", splits=None, comp_kind=None, note=""):
        cases[label] = {"mesh": mesh, "kind": kind, "splitsExpected": splits,
                        "compKind": comp_kind, "note": note}

    def small(label, comp_kind):
        comp = component_mesh(comp_kind, P.get(comp_kind, {}))
        m = Mesh()
        append_component(m, comp)
        add(label, m, splits=COMPONENT_SPLITS.get(comp_kind), comp_kind=comp_kind)

    small("flat_pass", "flat_pass")
    small("fold_bothfail", "fold_bothfail")
    small("pinch_majority", "pinch_majority")
    small("pinch_sumonly", "pinch_sumonly")
    small("place_after64", "place_after64")
    add("sliver_mix", sliver_mix(P["sliver"]), splits=0, comp_kind="sliver")

    comp = component_mesh("fold_bothfail", P["fold_bothfail"])
    m = Mesh()
    append_component(m, comp)
    pad_to(m, 65534)
    add("split_cross_65536", m, splits=COMPONENT_SPLITS["fold_bothfail"],
        comp_kind="fold_bothfail")

    cube = dict(P["cube"])
    add("wt_noop_fill", open_cube(**cube), kind="watertight", splits=0)
    m2 = open_cube(**cube)
    append_component(m2, bipyramid(P["bipyramid"]), offset=(30.0, 0.0, 0.0))
    add("wt_split_fill", m2, kind="watertight", splits=1, comp_kind="bipyramid")

    raw_defs = [
        ("raw_pass", 5, {}),
        ("raw_slot63_sum", 70, {63: "sumfail"}),
        ("raw_slot64_sum", 70, {64: "sumfail"}),
        ("raw_last_sum", 93, {92: "sumfail"}),
        ("raw_majority_slot1", 3, {1: "majority"}),
        ("raw_majority_late", 75, {70: "majority"}),
        ("raw_degenerate_late", 70, {69: "degenerate"}),
        ("raw_passing_negative", 5, {2: "passing1neg"}),
        ("raw_sum_and_majority", 5, {0: "sumfail", 2: "majority"}),
    ]
    for label, count, specials in raw_defs:
        add(label, raw_strip(count, specials), kind="raw", splits=None)

    return cases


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
        if not hasattr(mesh, "tris") or len(mesh.tris) == 0:
            raise ValueError(f"{label}: mesh has no tris attribute/entries")
        atlas_vertices = identity_atlas(mesh)
        atlas_tris = [tuple(t) for t in mesh.tris]
        chart = list(range(len(mesh.tris)))
        spec_path = out / f"{label}.w96spec"
        write_spec(spec_path, mesh, atlas_vertices, atlas_tris, chart)
        spec = load_spec(spec_path)
        dens = float32_denominators(spec)
        max_ref = int(spec["atlasTris"].max()) if len(spec["atlasTris"]) else -1
        design_problems = []
        if case["compKind"] == "sliver":
            design_problems = sliver_preflight_problems(spec, dens)
        elif case["compKind"] in ("fold_bothfail", "pinch_majority", "pinch_sumonly",
                                  "place_after64", "bipyramid"):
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
        print("W96CONTROLS DESIGN FAIL")
        for p in problems_all:
            print(" ", p)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
