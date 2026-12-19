"""W73 fresh synthetic bundle generator (evaluation only).

Builds a two-component lat-long sphere scene with a known continuous
world-space albedo (smooth RGB field blended with a deterministic 3D hash
cell texture at comparable high frequency), RADIAL COLMAP cameras in the
production convention, ray-cast RGB views at bake pixel centres, a binary
PLY mesh, and a hand-built GLB whose atlas texels sample the same analytic
albedo at texel centres through spherical UV charts. No retained input is
read. Deterministic for a given seed.

Usage:
  python tools/w73_make_synthetic.py --out <dir> --seed N --cells-per-unit F
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

import w73_diag as D


def latlong_sphere(centre, radius, lat_bands, lon_segs, u_range, v_range):
    """UV sphere grid. Vertex (i,j): theta=i*pi/L, phi=j*2pi/S (seam duplicated).
    v increases with theta (v downwards in atlas row order)."""
    verts, uvs = [], []
    for i in range(lat_bands + 1):
        theta = math.pi * i / lat_bands
        v = v_range[0] + (v_range[1] - v_range[0]) * i / lat_bands
        for j in range(lon_segs + 1):
            phi = 2.0 * math.pi * j / lon_segs
            u = u_range[0] + (u_range[1] - u_range[0]) * j / lon_segs
            d = np.array([math.sin(theta) * math.cos(phi), math.cos(theta),
                          math.sin(theta) * math.sin(phi)])
            verts.append(np.array(centre) + radius * d)
            uvs.append((u, v))
    faces = []
    stride = lon_segs + 1
    for i in range(lat_bands):
        for j in range(lon_segs):
            a = i * stride + j
            b = a + 1
            c = a + stride
            d2 = c + 1
            faces.append((a, b, c))
            faces.append((b, d2, c))
    return np.array(verts), np.array(uvs), np.array(faces, dtype=np.int64)


def splitmix64(z):
    z = (z + np.uint64(0x9E3779B97F4A7C15)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    z = ((z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)) & np.uint64(0xFFFFFFFFFFFFFFFF)
    return z ^ (z >> np.uint64(31))


def albedo(world, cells_per_unit, seed):
    """Continuous analytic albedo, sRGB float in [0,1]. world: Nx3."""
    x, y, z = world[:, 0], world[:, 1], world[:, 2]
    smooth = np.stack([
        0.55 + 0.30 * np.sin(2.1 * x + 1.3) * np.cos(1.7 * z - 0.4),
        0.50 + 0.32 * np.sin(1.9 * y - 0.7) * np.cos(2.3 * x + 0.9),
        0.52 + 0.30 * np.sin(1.5 * z + 2.0) * np.cos(2.0 * y + 0.2)], axis=1)
    cell = np.floor(world * cells_per_unit).astype(np.int64)
    base = (np.uint64(seed & 0xFFFFFFFF) << np.uint64(32)) \
        | np.uint64(0x573733)
    h_in = base ^ ((cell[:, 0].astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15))
                   + (cell[:, 1].astype(np.uint64) * np.uint64(0xC2B2AE3D27D4EB4F))
                   + (cell[:, 2].astype(np.uint64) * np.uint64(0x165667B19E3779F9)))
    h = splitmix64(h_in)
    cols = []
    for ch in range(3):
        hc = splitmix64(h ^ np.uint64(0x9E3779B9 * (ch + 1)))
        cols.append(0.12 + 0.76 * (hc >> np.uint64(11)).astype(np.float64)
                    / 9007199254740992.0)
    hashed = np.stack(cols, axis=1)
    return np.clip(0.45 * smooth + 0.55 * hashed, 0.0, 1.0)


def look_at(eye, centre):
    fwd = np.array(centre) - np.array(eye)
    fwd = fwd / np.linalg.norm(fwd)
    down0 = np.array([0.0, -1.0, 0.0])
    xc = np.cross(down0, fwd)
    if np.linalg.norm(xc) < 1e-9:
        xc = np.cross(np.array([1.0, 0.0, 0.0]), fwd)
    xc = xc / np.linalg.norm(xc)
    yc = np.cross(fwd, xc)
    R = np.stack([xc, yc, fwd])
    t = -R @ np.array(eye)
    return R, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--cells-per-unit", type=float, required=True)
    ap.add_argument("--views", type=int, default=12)
    ap.add_argument("--size", type=int, default=512)
    args = ap.parse_args()
    out = Path(args.out)
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "model").mkdir(parents=True, exist_ok=True)

    P1, UV1, F1 = latlong_sphere((0.0, 0.0, 0.0), 1.0, 48, 96,
                                 (0.02, 0.74), (0.02, 0.98))
    P2, UV2, F2 = latlong_sphere((1.45, 0.20, 0.10), 0.35, 24, 48,
                                 (0.76, 0.98), (0.02, 0.98))
    P = np.concatenate([P1, P2])
    UV = np.concatenate([UV1, UV2])
    F = np.concatenate([F1, F2 + len(P1)])
    N = P.copy()
    # radial normals about each component centre
    N[:len(P1)] = P1 - np.array([0.0, 0.0, 0.0])
    N[len(P1):] = P2 - np.array([1.45, 0.20, 0.10])
    N = N / np.linalg.norm(N, axis=1, keepdims=True)
    D.write_ply(out / "mesh.ply", P, N, F)

    # atlas texture: texel centres -> world via inverse spherical charts
    TW = TH = 512
    tex = np.zeros((TH, TW, 3), dtype=np.float64)
    xs = (np.arange(TW) + 0.5) / TW
    ys = (np.arange(TH) + 0.5) / TH
    charts = [((0.02, 0.74), (0.02, 0.98), (0.0, 0.0, 0.0), 1.0),
              ((0.76, 0.98), (0.02, 0.98), (1.45, 0.20, 0.10), 0.35)]
    for (ur, vr, centre, radius) in charts:
        mx = (xs >= ur[0]) & (xs <= ur[1])
        my = (ys >= vr[0]) & (ys <= vr[1])
        xi = np.nonzero(mx)[0]
        yi = np.nonzero(my)[0]
        if len(xi) == 0 or len(yi) == 0:
            continue
        gu, gv = np.meshgrid(xs[xi], ys[yi])
        theta = math.pi * (gv - vr[0]) / (vr[1] - vr[0])
        phi = 2.0 * math.pi * (gu - ur[0]) / (ur[1] - ur[0])
        dirs = np.stack([np.sin(theta) * np.cos(phi), np.cos(theta),
                         np.sin(theta) * np.sin(phi)], axis=-1).reshape(-1, 3)
        world = np.array(centre) + radius * dirs
        alb = albedo(world, args.cells_per_unit, args.seed)
        tex[np.ix_(yi, xi)] = alb.reshape(len(yi), len(xi), 3)
    tex_u8 = np.clip(tex * 255.0 + 0.5, 0, 255).astype(np.uint8)
    D.write_glb(out / "synthetic.glb", P, UV, F, tex_u8)

    # cameras (production intrinsics; COLMAP file gets cx+0.5)
    size = args.size
    fx = 340.0 * size / 256.0
    cx_prod = (size - 1) / 2.0
    sprods = []
    centre_all = np.array([0.35, 0.05, 0.03])
    for i in range(args.views):
        az = math.radians(i * 360.0 / args.views)
        el = math.radians(20.0 if i % 2 == 0 else -12.0)
        eye = centre_all + 4.2 * np.array([
            math.cos(el) * math.cos(az), math.sin(el), math.cos(el) * math.sin(az)])
        R, t = look_at(eye, centre_all)
        name = f"view-{i + 1:03d}.png"
        sprods.append(D.Camera(i + 1, size, size, fx, fx, cx_prod, cx_prod,
                               0.02, 0.0, R=R, t=t, name=name))
    D.write_colmap_model(out / "model", sprods)

    # render views at bake centres (offset 0), analytic albedo at hits
    for cam in sprods:
        raster = D.Rasterizer(P, F, cam)
        gx, gy = np.meshgrid(np.arange(size), np.arange(size))
        cxp, cyp, cok = D.centres_pinhole(cam, gx.ravel(), gy.ravel(), 0.0)
        h = raster.query(cxp, cyp, cull=False)
        img = np.zeros((size, size, 3), dtype=np.float64)
        if h["hit"].any():
            world = h["world"]
            alb = albedo(world, args.cells_per_unit, args.seed)
            flat = img.reshape(-1, 3)
            flat[h["world_hit_idx"]] = alb
            img = flat.reshape(size, size, 3)
        u8 = np.clip(img * 255.0 + 0.5, 0, 255).astype(np.uint8)
        Image.fromarray(u8, mode="RGB").save(out / "images" / cam.name)

    manifest = {
        "generator": "w73_make_synthetic",
        "seed": args.seed,
        "cells_per_unit": args.cells_per_unit,
        "views": args.views,
        "image_size": size,
        "fx": fx, "cx_prod": cx_prod, "k1": 0.02,
        "vertices": int(len(P)), "triangles": int(len(F)),
        "components": [{"faces": int(len(F1)), "radius": 1.0,
                        "centre": [0.0, 0.0, 0.0]},
                       {"faces": int(len(F2)), "radius": 0.35,
                        "centre": [1.45, 0.20, 0.10]}],
        "names": [c.name for c in sprods],
    }
    with open(out / "manifest.json", "w", encoding="utf-8", newline="\n") as fh:
        json.dump(manifest, fh, indent=1, sort_keys=True); fh.write("\n")
    print(f"synthetic -> {out}: {len(P)}V {len(F)}F views={args.views}")


if __name__ == "__main__":
    main()
