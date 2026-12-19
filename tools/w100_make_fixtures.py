#!/usr/bin/env python3
"""W100 fresh analytic fixture generator (evaluation only, deterministic).

Reuses the W99 builders by reference (tools/w99_make_fixtures.py,
unedited) and adds the minimized W100 controls: fold flap (welded
fold-back sheet) and occluded inverted plate. Writes
binary-little-endian PLYs (x y z nx ny nz confidence; faces as
uchar-count uint32 triples) plus a manifest.json. No input data is
read; nothing is deleted.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w99_make_fixtures import Builder, icosphere, plate, write_ply  # noqa: E402


def fold_flap(builder):
    """Welded sheet folded back on itself in the z=0 plane.

    Grid columns 0..12 along x: bottom segment columns 0..6 from
    x=-1 to the fold line x=+0.5 (winding +Z), flap segment columns
    6..12 back from x=+0.5 to x=-1 (winding -Z, lying over the bottom
    segment). Vertices are shared along the fold line (column 6).
    Stored normals: bottom interior +Z, fold-line and flap vertices
    -Z (flap side). Bottom-segment texels near the fold therefore
    interpolate between +Z and -Z corner normals while their faces
    are geometric +Z: fold-induced FN_normal candidates whose
    area-weighted vertex normals cancel at the fold line.
    """
    nx = 13
    ny = 9
    xs = [-1.0 + 0.25 * i for i in range(7)] + [0.25 - 0.25 * i for i in range(6)]
    assert len(xs) == 13 and xs[6] == 0.5
    cols = nx
    for iy in range(ny):
        y = -1.0 + 0.25 * iy
        for ix in range(nx):
            nz = 1.0 if ix <= 5 else -1.0
            builder.v((xs[ix], y, 0.0), (0.0, 0.0, nz))
    for iy in range(ny - 1):
        for ix in range(nx - 1):
            a = iy * cols + ix
            b = a + 1
            c = a + cols + 1
            d = a + cols
            # Same index pattern everywhere: with x decreasing along the
            # flap columns this gives bottom faces geometric +Z and flap
            # faces geometric -Z (a true fold-back in world winding).
            builder.t(a, b, c)
            builder.t(a, c, d)
    return 0


def occluded_inverted_plate(builder):
    """Back plate (z=-1, +Z normals) with a central inverted-normal
    patch, plus a front occluder plate (z=+1) covering part of the
    patch in the single front view. Patch vertices are back-grid
    indices ix, iy in 6..9 (coordinates 0, 1/6, 1/3, 1/2); the
    occluder spans x/y in [-0.6, 0.2], so the patch's high-x/high-y
    part is uncovered (FN_normal) and its low part is ray-occluded
    (G_occluded_all_facing) from the front view.
    """
    n = 12
    start = len(builder.pos)
    for iy in range(n + 1):
        y = -1.0 + 2.0 * iy / n
        for ix in range(n + 1):
            x = -1.0 + 2.0 * ix / n
            nz = -1.0 if (6 <= ix <= 9 and 6 <= iy <= 9) else 1.0
            builder.v((x, y, -1.0), (0.0, 0.0, nz))
    cols = n + 1
    for iy in range(n):
        for ix in range(n):
            a = start + iy * cols + ix
            b = a + 1
            c = a + cols + 1
            d = a + cols
            builder.t(a, b, c)
            builder.t(a, c, d)
    # Occluder plate (its own vertex set, component 1).
    ostart = len(builder.pos)
    on = 6
    for iy in range(on + 1):
        y = -0.6 + 0.8 * iy / on
        for ix in range(on + 1):
            x = -0.6 + 0.8 * ix / on
            builder.v((x, y, 1.0), (0.0, 0.0, 1.0))
    ocols = on + 1
    for iy in range(on):
        for ix in range(on):
            a = ostart + iy * ocols + ix
            b = a + 1
            c = a + ocols + 1
            d = a + ocols
            builder.t(a, b, c)
            builder.t(a, c, d)
    return start


def build_fixtures():
    fixtures = {}

    b = Builder()
    plate(b, -1.0, 1.0, -1.0, 1.0, 0.0, 8)
    fixtures["front_plate"] = (b, {
        "mode": "paired", "views": 24,
        "expect": "every paired rig (sphere, doublecone) painted fraction >= 0.98 of covered; FN_* total == 0 per rig; paired atlas keys identical"})

    b = Builder()
    icosphere(b, 1.0, 2, normal_sign=1.0)
    fixtures["closed_sphere"] = (b, {
        "mode": "paired", "views": 24,
        "expect": "sphere painted fraction >= 0.99 of covered; sphere FN_* total == 0; doublecone losses vs sphere > 1% of covered and >= 90% G_facing_geom_all with G_occluded losses == 0 (convex: orientation, not occlusion; the 12+12 cone union leaves a limb band, unlike a single cone)"})

    b = Builder()
    plate(b, -1.0, 1.0, -1.0, 1.0, 0.0, 8, normal_sign=-1.0)
    fixtures["inverted_plate"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "painted == 0; FN_normal == all not-valid covered texels; median FN aw_len > 0.9 and dot_aw_geom > 0.99; T_loose == all FN texels at the single view (depth/mesh/sample pass) and T_defensible >= 99% of FN texels (edge texels may lose majority tap support outside the plate)"})

    b = Builder()
    fold_flap(b)
    fixtures["fold_flap"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "painted > 0; FN_normal > 0; G_facing_geom_all > 0 (flap segment); >= 90% of FN texels have vertex_spread_min_dot < 0 and median FN aw_len < 0.75 (fold-contaminated AW cancellation)"})

    b = Builder()
    occluded_inverted_plate(b)
    fixtures["occluded_inverted_plate"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "occluder component (1) painted > 0.98; FN_normal > 0 (uncovered inverted patch); G_occluded_all_facing > 0 (inverted patch behind occluder); back component (0) painted > 0"})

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
