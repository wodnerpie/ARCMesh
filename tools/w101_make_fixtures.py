#!/usr/bin/env python3
"""W101 fresh analytic fixture generator (evaluation only, deterministic).

Reuses the W99 builders by reference (tools/w99_make_fixtures.py,
unedited) and the W100 fold/occluded builders by reference
(tools/w100_make_fixtures.py, unedited), and adds the W101 controls:
orthogonal normals, zero normals, reversed winding (bad and good
stored normals), a shared-vertex reversed patch (AW/geometry
opposition), and close parallel surfaces. Writes binary-little-endian
PLYs plus a manifest.json. No input data is read; nothing is deleted.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from w99_make_fixtures import Builder, icosphere, plate, write_ply  # noqa: E402
from w100_make_fixtures import fold_flap, occluded_inverted_plate  # noqa: E402


def plate_custom(builder, z, n, winding_sign, normal):
    """Grid plate on [-1,1]^2 at height z. winding_sign +1 gives +Z
    geometric normals, -1 gives -Z. Stored normal is `normal`."""
    start = len(builder.pos)
    for iy in range(n + 1):
        y = -1.0 + 2.0 * iy / n
        for ix in range(n + 1):
            x = -1.0 + 2.0 * ix / n
            builder.v((x, y, z), normal)
    cols = n + 1
    for iy in range(n):
        for ix in range(n):
            a = start + iy * cols + ix
            b = a + 1
            c = a + cols + 1
            d = a + cols
            if winding_sign > 0:
                builder.t(a, b, c)
                builder.t(a, c, d)
            else:
                builder.t(a, c, b)
                builder.t(a, d, c)
    return start


def orthogonal_plate(builder):
    plate_custom(builder, 0.0, 8, +1, (1.0, 0.0, 0.0))
    return 0


def zero_normal_plate(builder):
    plate_custom(builder, 0.0, 8, +1, (0.0, 0.0, 0.0))
    return 0


def reversed_winding_plate(builder):
    plate_custom(builder, 0.0, 8, -1, (0.0, 0.0, -1.0))
    return 0


def reversed_goodnormals_plate(builder):
    plate_custom(builder, 0.0, 8, -1, (0.0, 0.0, 1.0))
    return 0


def shared_reversed_patch(builder):
    """One grid vertex set shared by three triangle layers: one
    reversed-winding (-Z) copy listed first, then two +Z copies.
    Stored normals are -Z everywhere. Per-vertex AW sums therefore
    net +Z (two +Z layers outweigh one -Z layer) while the reversed
    layer's slot geometric normal is -Z: dot(AW, slotGeom) < 0 on
    reversed-layer texels, so the overlay must fail closed there,
    while +Z-layer texels (dot > 0) are recoverable."""
    n = 8
    start = len(builder.pos)
    for iy in range(n + 1):
        y = -1.0 + 2.0 * iy / n
        for ix in range(n + 1):
            x = -1.0 + 2.0 * ix / n
            builder.v((x, y, 0.0), (0.0, 0.0, -1.0))
    cols = n + 1
    quads = []
    for iy in range(n):
        for ix in range(n):
            a = start + iy * cols + ix
            b = a + 1
            c = a + cols + 1
            d = a + cols
            quads.append((a, b, c, d))
    for a, b, c, d in quads:  # reversed layer first (-Z)
        builder.t(a, c, b)
        builder.t(a, d, c)
    for _ in range(2):  # two +Z layers
        for a, b, c, d in quads:
            builder.t(a, b, c)
            builder.t(a, c, d)
    return start


def close_surfaces(builder):
    """Front plate z=+0.5 (correct +Z normals) over a larger back
    plate z=+0.48 whose stored normals are inverted (-Z). Front
    plate spans [-0.6,0.6]^2; the exposed back ring outside it is
    the only recoverable back region from a single front view."""
    n = 8
    start = len(builder.pos)
    for iy in range(n + 1):
        y = -1.0 + 2.0 * iy / n
        for ix in range(n + 1):
            x = -1.0 + 2.0 * ix / n
            builder.v((x, y, 0.48), (0.0, 0.0, -1.0))
    cols = n + 1
    for iy in range(n):
        for ix in range(n):
            a = start + iy * cols + ix
            b = a + 1
            c = a + cols + 1
            d = a + cols
            builder.t(a, b, c)
            builder.t(a, c, d)
    fstart = len(builder.pos)
    fn = 6
    for iy in range(fn + 1):
        y = -0.6 + 1.2 * iy / fn
        for ix in range(fn + 1):
            x = -0.6 + 1.2 * ix / fn
            builder.v((x, y, 0.5), (0.0, 0.0, 1.0))
    fcols = fn + 1
    for iy in range(fn):
        for ix in range(fn):
            a = fstart + iy * fcols + ix
            b = a + 1
            c = a + fcols + 1
            d = a + fcols
            builder.t(a, b, c)
            builder.t(a, c, d)
    return fstart


def build_fixtures():
    fixtures = {}

    b = Builder()
    plate(b, -1.0, 1.0, -1.0, 1.0, 0.0, 8)
    fixtures["front_plate"] = (b, {
        "mode": "paired", "views": 24,
        "expect": "every paired rig painted fraction >= 0.98 in both variants; changed == 0 per rig; paired atlas keys identical"})

    b = Builder()
    icosphere(b, 1.0, 2, normal_sign=1.0)
    fixtures["closed_sphere"] = (b, {
        "mode": "paired", "views": 24,
        "expect": "sphere baseline painted >= 0.99 of covered and sphere changed == 0; doublecone overlay valid >= baseline valid (no loss) and no foreign-dominant or colour-harm false paints among changed (limb grazing-incidence taps allowed)"})

    b = Builder()
    plate(b, -1.0, 1.0, -1.0, 1.0, 0.0, 8, normal_sign=-1.0)
    fixtures["inverted_plate"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "baseline painted == 0; overlay painted >= 0.99 of covered; false paints confined to the plate-edge band (footprint extends outside the plate) with zero interior false paints"})

    b = Builder()
    orthogonal_plate(b)
    fixtures["orthogonal_plate"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "baseline painted > 0 but < 0.5 of covered (stored +X normals face the front camera obliquely only on the -X part of the plate); overlay painted >= 0.99 of covered; false paints confined to the plate-edge band"})

    b = Builder()
    zero_normal_plate(b)
    fixtures["zero_normal_plate"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "baseline painted >= 0.98 of covered (production geometric fallback for a zero interpolated normal); overlay changed == 0"})

    b = Builder()
    reversed_winding_plate(b)
    fixtures["reversed_winding_plate"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "baseline painted == 0 and overlay painted == 0 (winding, AW and stored normals all face -Z away from the front view); changed == 0"})

    b = Builder()
    reversed_goodnormals_plate(b)
    fixtures["reversed_goodnormals_plate"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "baseline painted >= 0.98 of covered (stored +Z normals pass production facing); overlay changed == 0 and no baseline-valid texel lost"})

    b = Builder()
    shared_reversed_patch(b)
    fixtures["shared_reversed_patch"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "texels with dot_aw_geom < -0.5 painted == 0 in both variants (orientation fail-closed); overlay painted > 0 from the +Z layers"})

    b = Builder()
    occluded_inverted_plate(b)
    fixtures["occluded_inverted_plate"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "occluder component (1) painted > 0.98 in both variants and unchanged; overlay recovers > 0 uncovered inverted-patch texels with false paints confined to the occluder silhouette band on the back plane; ray-covered patch texels remain invalid in overlay (overlay not-valid on component 0 > 0)"})

    b = Builder()
    close_surfaces(b)
    fixtures["close_surfaces"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "front component (1) painted >= 0.98 unchanged in both variants; overlay recovers > 0 exposed back-ring texels; changed back texels with |x|<=0.6 and |y|<=0.6 == 0; false paints == 0"})

    b = Builder()
    fold_flap(b)
    fixtures["fold_flap"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "baseline painted > 0; overlay valid >= baseline valid; some FN_normal texels are AW-unusable (fold fail-closed count > 0); changed false paints == 0"})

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
