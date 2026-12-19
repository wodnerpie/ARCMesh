#!/usr/bin/env python3
"""W94 synthetic fixture generator (evaluation only).

Writes deterministic binary spec files (``<label>.w94spec``) consumed by
tools/w94_integration/w94_probe.cpp, plus manifest.json. The spec layout is
the W93 binary layout (magic W94SPEC1): header, mesh vertices
(position/normal double + confidence float), mesh triangles, atlas vertices
(source index + UV float), atlas triangles, chartTriangles.

Fixtures are fresh and disjoint from the W93 dev/prospective sets: different
offsets, scales, rotations, high-triangle height and unused-capacity totals,
while the structural counts at the 65535/65536 boundary are the subject of
the test. Boundary fixtures pad the mesh with isolated (unreferenced)
vertices and/or a single high-index triangle so the atlas vertex count and
the maximum referenced atlas index are exact, independent values.

Run:
  python tools/w94_make_controls.py --out DIR --set dev
  python tools/w94_make_controls.py --out DIR --set prospective
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

SPEC_MAGIC = b"W94SPEC1"
_HEADER = struct.Struct("<8s7I")
_MVERT = struct.Struct("<6df")
_ATVERT = struct.Struct("<I2f")


class Mesh:
    def __init__(self):
        self.pos = []
        self.nor = []
        self.tris = []

    def v(self, pos, nor):
        self.pos.append(tuple(float(x) for x in pos))
        self.nor.append(tuple(float(x) for x in nor))
        return len(self.pos) - 1

    def t(self, a, b, c):
        self.tris.append((int(a), int(b), int(c)))


def uv_for(index):
    return (((index * 53) % 257) / 256.0, ((index * 97) % 251) / 250.0)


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
    """Strict-enough spec reader used for the evaluator preflight."""
    data = Path(path).read_bytes()
    if len(data) < _HEADER.size:
        raise ValueError(f"{path}: spec too small")
    magic, version, nv, nt, nav, nat, tw, th = _HEADER.unpack_from(data, 0)
    if magic != SPEC_MAGIC or version != 1:
        raise ValueError(f"{path}: bad spec magic/version")
    off = _HEADER.size
    verts = []
    for i in range(nv):
        vals = _MVERT.unpack_from(data, off + i * _MVERT.size)
        verts.append(vals)
    off += nv * _MVERT.size
    tris = [struct.unpack_from("<3I", data, off + i * 12) for i in range(nt)]
    off += nt * 12
    atlas_src = []
    for i in range(nav):
        src, u, v = _ATVERT.unpack_from(data, off + i * _ATVERT.size)
        atlas_src.append(src)
    off += nav * _ATVERT.size
    atlas_tris = [struct.unpack_from("<3I", data, off + i * 12) for i in range(nat)]
    off += nat * 12
    chart = [struct.unpack_from("<I", data, off + i * 4)[0] for i in range(nat)]
    off += nat * 4
    if off != len(data):
        raise ValueError(f"{path}: spec trailing bytes {len(data) - off}")
    return {"meshPos": verts, "meshTris": tris, "atlasSource": atlas_src,
            "atlasTris": atlas_tris, "chart": chart, "texW": int(tw), "texH": int(th)}


def flat_quad(mesh, offset=(0.0, 0.0, 0.0), scale=2.0):
    ox, oy, oz = offset
    z = (0, 0, 1)
    a = mesh.v((ox, oy, oz), z)
    b = mesh.v((ox + scale, oy, oz), z)
    c = mesh.v((ox + scale, oy + scale, oz), z)
    d = mesh.v((ox, oy + scale, oz), z)
    mesh.t(a, b, c)
    mesh.t(a, c, d)
    return mesh


def pad_isolated(mesh, count, base=(31000.0, 27000.0, -80.0)):
    for k in range(count):
        idx = len(mesh.pos)
        mesh.v((base[0] + (idx % 512), base[1] + (idx // 512), base[2]), (0, 0, 1))
    return mesh


def pad_to(mesh, target):
    if len(mesh.pos) > target:
        raise ValueError(f"pad_to overshoot {len(mesh.pos)} > {target}")
    return pad_isolated(mesh, target - len(mesh.pos))


def append_high_triangle(mesh, max_ref, z):
    need = (max_ref - 2) - len(mesh.pos)
    if need < 0:
        raise ValueError("high triangle would overshoot existing vertices")
    pad_isolated(mesh, need)
    a = mesh.v((41000.0, 39000.0, z), (0, 0, 1))
    b = mesh.v((41003.0, 39000.0, z), (0, 0, 1))
    c = mesh.v((41001.0, 39004.0, z), (0, 0, 1))
    assert (a, b, c) == (max_ref - 2, max_ref - 1, max_ref), (a, b, c, max_ref)
    mesh.t(a, b, c)
    return mesh


def dense_strip(cols, xscale, offset):
    m = Mesh()
    z = (0, 0, 1)
    for row in (0, 1):
        for col in range(cols):
            m.v((offset[0] + col * xscale, offset[1] + row * 1.5, offset[2]), z)
    for col in range(cols - 1):
        a = col
        b = col + 1
        c = cols + col + 1
        d = cols + col
        m.t(a, b, c)
        m.t(a, c, d)
    return m


def strip90(params, total):
    """90 disjoint low triangles + one high triangle at maxRef 65534."""
    m = Mesh()
    z = (0, 0, 1)
    ox, oy, oz = params["strip_offset"]
    for t in range(90):
        bx = ox + t * params["strip_dx"]
        a = m.v((bx, oy, oz), z)
        b = m.v((bx + 1.0, oy, oz), z)
        c = m.v((bx, oy + 1.0, oz), z)
        m.t(a, b, c)
    append_high_triangle(m, 65534, params["high_z"])
    pad_to(m, total)
    # Last vertex duplicates slot 89 corner 0 (patch base for element 267).
    src = m.tris[89][0]
    m.pos[-1] = tuple(m.pos[src])
    m.nor[-1] = tuple(m.nor[src])
    return m


CUBE_CORNERS = [(-1, -1, -1), (1, -1, -1), (1, 1, -1), (-1, 1, -1),
                (-1, -1, 1), (1, -1, 1), (1, 1, 1), (-1, 1, 1)]
# Top (+Z) faces intentionally missing: the boundary loop is the watertight fill.
CUBE_FACES = [
    (0, 2, 1), (0, 3, 2),
    (0, 1, 5), (0, 5, 4),
    (1, 2, 6), (1, 6, 5),
    (2, 3, 7), (2, 7, 6),
    (3, 0, 4), (3, 4, 7),
]


def open_cube(params):
    scale = float(params["cube_scale"])
    ox, oy, oz = params["cube_offset"]
    t = math.radians(float(params["cube_rotz_deg"]))
    ct, st = math.cos(t), math.sin(t)

    def xf(p):
        return (ox + (p[0] * ct - p[1] * st) * scale,
                oy + (p[0] * st + p[1] * ct) * scale,
                oz + p[2] * scale)

    def xn(p):
        n = math.sqrt(p[0] * p[0] + p[1] * p[1] + p[2] * p[2])
        return (p[0] / n, p[1] / n, p[2] / n)

    m = Mesh()
    for c in CUBE_CORNERS:
        m.v(xf(c), xn(c))
    for a, b, cc in CUBE_FACES:
        m.t(a, b, cc)
    return m


DEV = {
    "high_z": 55.0,
    "strip_offset": (77.0, -20.0, 4.0),
    "strip_dx": 5.0,
    "dense": {"cols": 32768, "xscale": 1.25, "offset": (100.0, 200.0, 3.0)},
    "bnd_unusedbig_total": 65544,
    "wt_padded_total": 65530,
    "wt_unusedbig_total": 70044,
    "cube": {"cube_scale": 1.25, "cube_offset": (2.0, 3.0, 4.0), "cube_rotz_deg": 10.0},
}

PROSPECTIVE = {
    "high_z": 77.0,
    "strip_offset": (123.0, 40.0, -6.0),
    "strip_dx": 6.5,
    "dense": {"cols": 32768, "xscale": 0.75, "offset": (900.0, -700.0, 11.0)},
    "bnd_unusedbig_total": 65552,
    "wt_padded_total": 65535,
    "wt_unusedbig_total": 70052,
    "cube": {"cube_scale": 1.75, "cube_offset": (-8.0, 5.0, -3.0), "cube_rotz_deg": 41.0},
}


def build_cases(P):
    cases = {}

    def add(label, mesh, kind="preserve"):
        cases[label] = {"mesh": mesh, "kind": kind}

    def sparse(label, total, max_ref, dup_last_with_first=False):
        m = Mesh()
        flat_quad(m, offset=(P["strip_offset"][0], P["strip_offset"][1], P["strip_offset"][2]))
        append_high_triangle(m, max_ref, P["high_z"])
        pad_to(m, total)
        if dup_last_with_first:
            m.pos[-1] = tuple(m.pos[0])
            m.nor[-1] = tuple(m.nor[0])
        add(label, m)

    add("flat_small", flat_quad(Mesh()))
    sparse("bnd_65535_65534", 65535, 65534)
    sparse("bnd_65536_65534_unused", 65536, 65534, dup_last_with_first=True)
    sparse("bnd_65536_65535_reserved", 65536, 65535)
    sparse("bnd_65537_65536", 65537, 65536)
    sparse("bnd_unusedbig", int(P["bnd_unusedbig_total"]), 65534)
    d = P["dense"]
    add("dense_strip_65536", dense_strip(d["cols"], d["xscale"], d["offset"]))
    add("strip_patch60", strip90(P, 65536))

    m = open_cube(P["cube"])
    pad_to(m, int(P["wt_padded_total"]))
    add("wt_fill_padded65535", m, kind="watertight")

    m = open_cube(P["cube"])
    pad_to(m, int(P["wt_unusedbig_total"]))
    add("wt_fill_unusedlarge", m, kind="watertight")
    return cases


def build_manifest(out, P):
    cases = build_cases(P)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for label, case in cases.items():
        mesh = case["mesh"]
        atlas_vertices = identity_atlas(mesh)
        atlas_tris = [tuple(t) for t in mesh.tris]
        chart = list(range(len(mesh.tris)))
        spec_path = out / f"{label}.w94spec"
        write_spec(spec_path, mesh, atlas_vertices, atlas_tris, chart)
        spec = load_spec(spec_path)
        max_ref = max((max(t) for t in spec["atlasTris"]), default=-1)
        manifest[label] = {
            "kind": case["kind"],
            "specFile": spec_path.name,
            "meshVertices": int(len(mesh.pos)),
            "meshTriangles": int(len(mesh.tris)),
            "atlasVertices": int(len(atlas_vertices)),
            "atlasTriangles": int(len(atlas_tris)),
            "maxReferenced": int(max_ref),
            "expectUint16": bool(max_ref < 65535),
        }
        print(f"{label}: kind={case['kind']} atlasV={len(atlas_vertices)} "
              f"atlasT={len(atlas_tris)} maxRef={max_ref} expectUint16={max_ref < 65535}")
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return manifest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--set", choices=["dev", "prospective"], required=True)
    args = ap.parse_args()
    P = DEV if args.set == "dev" else PROSPECTIVE
    build_manifest(args.out, P)
    return 0


if __name__ == "__main__":
    sys.exit(main())
