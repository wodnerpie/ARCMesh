#!/usr/bin/env python3
"""W95 synthetic fixture generator (evaluation only).

Writes deterministic binary spec files (``<label>.w95spec``, magic
W95SPEC1, same record layout as W93/W94) consumed by
tools/w95_integration/w95_probe.cpp, plus manifest.json. Component
builders and design checks are reused BY REFERENCE from
tools/w93_make_controls.py / tools/w92_make_controls.py (unedited);
parameter sets below are fresh and disjoint from the W92/W93/W94 dev and
prospective sets (structural 65535/65536 counts are the subject of the
test). Float32 sliver denominators are derived from float32 rounding of
the written spec, never from double design heights alone (the corrected
W92 gate definition).

Run:
  python tools/w95_make_controls.py --out DIR --set dev --assert-design
  python tools/w95_make_controls.py --out DIR --set prospective --assert-design
"""

import argparse
import json
import struct
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w93_make_controls import (  # noqa: E402  (reused by reference, unedited)
    COMPONENT_SPLITS,
    Mesh,
    append_component,
    append_high_triangle,
    bipyramid,
    check_component,
    component_mesh,
    dense_strip,
    float32_denominators,
    float32_slot_areas,
    identity_atlas,
    open_cube,
    pad_to,
    sliver_mix,
    sliver_preflight_problems,
)

SPEC_MAGIC = b"W95SPEC1"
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


# Fresh parameter sets, disjoint from W92/W93/W94 dev and prospective.
DEV = {
    "fold_bothfail": {"foldback": 24.0, "big": 3.0, "small_h": 0.31},
    "pinch_majority": {"m_angle": 112.0, "dot_neg": -0.19, "fan_azimuth": 43.0},
    "pinch_sumonly": {"m_angle0": 158.0, "dot_neg": -0.90, "m_angle1": 84.0,
                      "dot_pos": 0.23, "fan_azimuth": 43.0},
    "nearzero": {"sign_corner": -1.0, "sign_sum": -1.0},
    "place_after64": {
        "anomaly_first": False,
        "anom": {"foldback": 29.0, "big": 2.9, "small_h": 0.29},
        "filler": {"cols": 9, "rows": 5, "offset": (70.0, 0.0, 0.0)}},
    "sliver": {"h_origin": 3.0e-3, "h_collapsed": 7.0e-13,
               "off_origin": (-6.0, 3.0, 1.0), "off_collapsed": (15.0, 4.0, 0.0),
               "h_far_collapse": 3.0e-3, "off_far_collapse": (265000.0, 160000.0, 2.0),
               "h_far_visible": 0.04, "off_far_visible": (345000.0, 130000.0, -2.0)},
    "bipyramid": {"n": 5, "radius": 1.15, "center": (-1.0, 2.0, 0.0),
                  "top_dx": -2.7, "top_dy": 0.2, "top_h": 0.38, "bot_h": 15.0},
    "cube": {"scale": 1.75, "offset": (-3.0, 1.0, -2.0), "rotz_deg": 12.0},
    "bnd_unusedbig_total": 65544,
    "wt_cross_total": 65535,
    "dense": {"cols": 32768, "xscale": 0.75, "offset": (700.0, -400.0, 3.0)},
}

PROSPECTIVE = {
    "fold_bothfail": {"foldback": 21.0, "big": 4.1, "small_h": 0.22},
    "pinch_majority": {"m_angle": 118.0, "dot_neg": -0.14, "fan_azimuth": 83.0},
    "pinch_sumonly": {"m_angle0": 164.0, "dot_neg": -0.89, "m_angle1": 76.0,
                      "dot_pos": 0.20, "fan_azimuth": 83.0},
    "nearzero": {"sign_corner": 1.0, "sign_sum": 1.0},
    "place_after64": {
        "anomaly_first": False,
        "anom": {"foldback": 36.0, "big": 2.4, "small_h": 0.38},
        "filler": {"cols": 9, "rows": 5, "offset": (80.0, 0.0, 0.0)}},
    "sliver": {"h_origin": 4.5e-3, "h_collapsed": 1.1e-12,
               "off_origin": (-9.0, 6.0, -1.0), "off_collapsed": (21.0, 7.0, 1.0),
               "h_far_collapse": 4.5e-3, "off_far_collapse": (290000.0, 180000.0, 5.0),
               "h_far_visible": 0.03, "off_far_visible": (330000.0, 105000.0, -6.0)},
    "bipyramid": {"n": 5, "radius": 1.45, "center": (2.0, -2.0, 3.0),
                  "top_dx": -3.1, "top_dy": -0.25, "top_h": 0.55, "bot_h": 21.0},
    "cube": {"scale": 2.6, "offset": (6.0, -4.0, 8.0), "rotz_deg": -31.0},
    "bnd_unusedbig_total": 65560,
    "wt_cross_total": 65535,
    "dense": {"cols": 32768, "xscale": 0.35, "offset": (900.0, 500.0, -4.0)},
}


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
    small("nearzero", "nearzero")
    small("place_after64", "place_after64")
    add("sliver_mix", sliver_mix(P["sliver"]), splits=0, comp_kind="sliver")

    def sparse_noop(label, total, max_ref):
        m = Mesh()
        append_component(m, component_mesh("flat_pass", {}))
        append_high_triangle(m, max_ref)
        pad_to(m, total)
        add(label, m, splits=0)

    sparse_noop("bnd_65535_65534", 65535, 65534)
    sparse_noop("bnd_65536_65534_unused", 65536, 65534)
    sparse_noop("bnd_65536_65535_reserved", 65536, 65535)
    sparse_noop("bnd_65537_65536", 65537, 65536)
    sparse_noop("bnd_unusedbig", int(P["bnd_unusedbig_total"]), 65534)

    d = P["dense"]
    add("dense_strip_65536", dense_strip(d["cols"], d["xscale"], d["offset"]), splits=0)

    def split_case(label, comp_kind, total):
        comp = component_mesh(comp_kind, P[comp_kind])
        m = Mesh()
        append_component(m, comp)
        pad_to(m, total)
        add(label, m, splits=COMPONENT_SPLITS[comp_kind], comp_kind=comp_kind)

    split_case("split_stay_65535", "fold_bothfail", 65533)       # +2 -> 65535, maxRef 65534
    split_case("split_cross_65536", "fold_bothfail", 65534)      # +2 -> 65536, maxRef 65535
    split_case("split_single_cross", "pinch_sumonly", 65535)     # +1 -> 65536, maxRef 65535
    split_case("split_at_65537", "fold_bothfail", 65537)         # +2 -> 65539, both uint32

    cube = dict(P["cube"])
    add("wt_noop_fill", open_cube(**cube), kind="watertight", splits=0)
    m = open_cube(**cube)
    append_component(m, bipyramid(P["bipyramid"]), offset=(30.0, 0.0, 0.0))
    add("wt_split_fill", m, kind="watertight", splits=1, comp_kind="bipyramid")
    m2 = open_cube(**cube)
    append_component(m2, bipyramid(P["bipyramid"]), offset=(30.0, 0.0, 0.0))
    pad_to(m2, int(P["wt_cross_total"]))
    add("wt_split_fill_cross", m2, kind="watertight", splits=1, comp_kind="bipyramid")

    m3 = Mesh()
    append_component(m3, component_mesh("nonmanifold", {"wings": [(10.0, 2.2), (140.0, 0.42), (270.0, 0.46)]}))
    add("wt_refuse_nonmanifold", m3, kind="watertight_refusal", splits=None)
    m4 = Mesh()
    append_component(m4, component_mesh("degenerate", {}))
    add("wt_refuse_degenerate", m4, kind="watertight_refusal", splits=None)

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
        atlas_vertices = identity_atlas(mesh)
        atlas_tris = [tuple(t) for t in mesh.tris]
        chart = list(range(len(mesh.tris)))
        spec_path = out / f"{label}.w95spec"
        write_spec(spec_path, mesh, atlas_vertices, atlas_tris, chart)
        spec = load_spec(spec_path)
        dens = float32_denominators(spec)
        max_ref = int(spec["atlasTris"].max()) if len(spec["atlasTris"]) else -1
        design_problems = []
        if case["compKind"] == "sliver":
            design_problems = sliver_preflight_problems(spec, dens)
        elif case["compKind"] == "nearzero":
            design_problems = []  # packed outcome derived by the evaluator; sensitive-tier gate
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
        print("W95CONTROLS DESIGN FAIL")
        for p in problems_all:
            print(" ", p)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
