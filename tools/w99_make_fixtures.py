#!/usr/bin/env python3
"""W99 fresh analytic fixture generator (evaluation only, deterministic).

Writes binary-little-endian PLYs (x y z nx ny nz confidence; faces as
uchar-count uint32 triples) under the given output directory, plus a
manifest.json describing each fixture and its known-answer expectation
(see Docs/07_validation/w99_preregistration.md). No input data is read;
every vertex position/normal is constructed here. Nothing is deleted.
"""

import argparse
import json
import math
import struct
import sys
from pathlib import Path

import numpy as np


def normalize(v):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n == 0:
        return v
    return v / n


class Builder:
    def __init__(self):
        self.pos = []
        self.nor = []
        self.tris = []

    def v(self, p, n):
        self.pos.append(tuple(float(x) for x in p))
        self.nor.append(tuple(float(x) for x in n))
        return len(self.pos) - 1

    def t(self, a, b, c):
        self.tris.append((int(a), int(b), int(c)))


def plate(builder, x0, x1, y0, y1, z, n, normal_sign=1.0):
    """Grid plate in plane z=const, CCW winding seen from +Z (geometric
    normal +Z); stored vertex normals are +Z * normal_sign."""
    start = len(builder.pos)
    for iy in range(n + 1):
        y = y0 + (y1 - y0) * iy / n
        for ix in range(n + 1):
            x = x0 + (x1 - x0) * ix / n
            builder.v((x, y, z), (0.0, 0.0, normal_sign))
    cols = n + 1
    for iy in range(n):
        for ix in range(n):
            a = start + iy * cols + ix
            b = a + 1
            c = a + cols + 1
            d = a + cols
            builder.t(a, b, c)
            builder.t(a, c, d)
    return start


def plate_general(builder, origin, uvec, vvec, normal, nu, nv):
    """Grid plate on origin + iu/nu*uvec + jv/nv*vvec. Winding is chosen so
    cross(uvec, vvec) is the geometric normal, which the caller aligns
    with `normal` (stored vertex normals are `normal`)."""
    origin = np.asarray(origin, dtype=np.float64)
    u = np.asarray(uvec, dtype=np.float64)
    v = np.asarray(vvec, dtype=np.float64)
    if float(np.dot(np.cross(u, v), np.asarray(normal, dtype=np.float64))) <= 0:
        raise ValueError("plate_general: cross(u,v) must align with normal")
    start = len(builder.pos)
    for jv in range(nv + 1):
        for iu in range(nu + 1):
            p = origin + u * (iu / nu) + v * (jv / nv)
            builder.v(tuple(p), tuple(float(x) for x in normal))
    cols = nu + 1
    for jv in range(nv):
        for iu in range(nu):
            a = start + jv * cols + iu
            b = a + 1
            c = a + cols + 1
            d = a + cols
            builder.t(a, b, c)
            builder.t(a, c, d)
    return start


def open_cup(builder):
    """Open box (cup) opening toward +Z, built back-wall first so the back
    wall is vertex component 0 in vertex order. Half-width 1 in x/y, back
    wall at z=-0.5 facing +Z, rim at z=+1; four side walls face inward.
    The centre of the back wall is geometrically facing every Z-ring
    camera but ray-blocked by a side wall from all of them (the +40deg
    cone ray crosses the rim square outside it), while near-pole sphere
    views see it through the opening. Walls are separate vertex sets,
    as in the plate fixtures."""
    plate_general(builder, (-1, -1, -0.5), (2, 0, 0), (0, 2, 0), (0, 0, 1), 8, 8)   # back  (+Z)
    plate_general(builder, (-1, -1, -0.5), (0, 2, 0), (0, 0, 1.5), (1, 0, 0), 8, 6)  # left  (+X)
    plate_general(builder, (1, -1, -0.5), (0, 0, 1.5), (0, 2, 0), (-1, 0, 0), 6, 8)  # right (-X)
    plate_general(builder, (-1, -1, -0.5), (0, 0, 1.5), (2, 0, 0), (0, 1, 0), 6, 8)  # bottom(+Y)
    plate_general(builder, (-1, 1, -0.5), (2, 0, 0), (0, 0, 1.5), (0, -1, 0), 8, 6)  # top   (-Y)


def icosphere(builder, radius, subdiv, normal_sign=1.0):
    """Closed icosphere, outward winding; stored normals are radial *
    normal_sign (normal_sign=-1 gives the flipped-normals control)."""
    t = (1.0 + math.sqrt(5.0)) / 2.0
    verts = [
        (-1, t, 0), (1, t, 0), (-1, -t, 0), (1, -t, 0),
        (0, -1, t), (0, 1, t), (0, -1, -t), (0, 1, -t),
        (t, 0, -1), (t, 0, 1), (-t, 0, -1), (-t, 0, 1),
    ]
    faces = [
        (0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11),
        (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8),
        (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9),
        (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1),
    ]
    pts = [normalize(np.array(p, dtype=np.float64)) * radius for p in verts]
    # Orient outward (centroid . face normal > 0), then subdivide.
    oriented = []
    for a, b, c in faces:
        nrm = np.cross(pts[b] - pts[a], pts[c] - pts[a])
        cen = (pts[a] + pts[b] + pts[c]) / 3.0
        oriented.append((a, c, b) if float(np.dot(nrm, cen)) < 0 else (a, b, c))
    for _ in range(subdiv):
        cache = {}
        new_faces = []

        def mid(i, j):
            key = (min(i, j), max(i, j))
            if key not in cache:
                m = normalize((pts[i] + pts[j]) * 0.5) * radius
                pts.append(m)
                cache[key] = len(pts) - 1
            return cache[key]

        for a, b, c in oriented:
            ab = mid(a, b)
            bc = mid(b, c)
            ca = mid(c, a)
            new_faces += [(a, ab, ca), (b, bc, ab), (c, ca, bc), (ab, bc, ca)]
        oriented = new_faces
    start = len(builder.pos)
    for p in pts:
        builder.v(tuple(p), tuple(normalize(p) * normal_sign))
    for a, b, c in oriented:
        builder.t(start + a, start + b, start + c)
    return start


def write_ply(path, builder):
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "wb") as fh:
        fh.write(b"ply\nformat binary_little_endian 1.0\n")
        fh.write(b"comment W99 fresh analytic fixture\n")
        fh.write(f"element vertex {len(builder.pos)}\n".encode())
        for prop in ("x", "y", "z", "nx", "ny", "nz", "confidence"):
            fh.write(f"property float {prop}\n".encode())
        fh.write(f"element face {len(builder.tris)}\n".encode())
        fh.write(b"property list uchar uint vertex_indices\nend_header\n")
        for p, n in zip(builder.pos, builder.nor):
            fh.write(struct.pack("<7f", p[0], p[1], p[2], n[0], n[1], n[2], 0.0))
        for a, b, c in builder.tris:
            fh.write(struct.pack("<B3I", 3, a, b, c))
    return out


def build_fixtures():
    fixtures = {}

    b = Builder()
    plate(b, -1.0, 1.0, -1.0, 1.0, 0.0, 8)
    fixtures["front_plate"] = (b, {
        "mode": "paired", "views": 24,
        "expect": "every paired rig painted fraction >= 0.98 of covered; FN_* total == 0 per rig; paired atlas keys identical"})

    b = Builder()
    plate(b, -1.0, 1.0, -1.0, 1.0, -1.0, 8)          # back plate (component 0)
    plate(b, -0.6, 0.6, -0.6, 0.6, 1.0, 6)          # occluder (component 1)
    # Single front view: a sphere rig sees around a finite occluder
    # obliquely (W98 dev attempt 1 painted everything), so the known
    # occlusion is pinned with the front view only.
    fixtures["occluded_plate"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "unpainted > 0; G_occluded_all_facing is the plurality bucket of unpainted; occluder component unpainted fraction == 0"})

    b = Builder()
    plate(b, -1.0, 1.0, -1.0, 1.0, 0.0, 8, normal_sign=-1.0)
    fixtures["flipped_normal_plate"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "painted == 0; FN_normal == all not-valid covered texels"})

    b = Builder()
    icosphere(b, 1.0, 2, normal_sign=1.0)
    fixtures["closed_sphere"] = (b, {
        "mode": "paired", "views": 24,
        "expect": "sphere painted fraction >= 0.99 of covered; sphere FN_* total == 0; ring losses vs sphere > 10% of covered and >= 95% G_facing_geom_all with G_occluded losses == 0 (convex: orientation, not occlusion)"})

    b = Builder()
    icosphere(b, 1.0, 2, normal_sign=-1.0)
    fixtures["closed_sphere_flipped_normals"] = (b, {
        "mode": "paired", "views": 24,
        "expect": "every paired rig painted <= 2% of covered (grazing limb views may paint a few); sphere FN_normal >= 95% of not-valid; each ring FN_normal >= 60% of not-valid and > G_facing_geom_all"})

    b = Builder()
    open_cup(b)
    fixtures["open_cup"] = (b, {
        "mode": "paired", "views": 24,
        "expect": "back-wall component (vertex order 0) is sphere-painted > 20% of its covered texels; Z-ring losses vs sphere on that component > 0 and >= 95% G_occluded_all_facing (true ray occlusion of a facing wall, not orientation)"})

    return fixtures


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    manifest = {}
    for label, (builder, meta) in build_fixtures().items():
        path = write_ply(out / f"{label}.ply", builder)
        entry = dict(meta)
        entry.update({
            "file": path.name,
            "vertices": len(builder.pos),
            "triangles": len(builder.tris),
        })
        manifest[label] = entry
        print(f"{label}: V={len(builder.pos)} F={len(builder.tris)} mode={meta['mode']}")
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
