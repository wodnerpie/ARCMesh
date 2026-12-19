#!/usr/bin/env python3
"""W102 fresh analytic fixture generator (evaluation only, deterministic).

Reuses the W99/W100/W101 builders by reference (unedited) and emits
only the six miniature controls preregistered for W102: front plate,
closed sphere, inverted plate, occluded inverted plate, bent sheet,
close surfaces. Writes binary-little-endian PLYs plus manifest.json.
No input data is read; nothing is deleted.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402

from w99_make_fixtures import Builder, icosphere, plate, write_ply  # noqa: E402
from w100_make_fixtures import occluded_inverted_plate  # noqa: E402
from w101_make_fixtures import close_surfaces  # noqa: E402


def bent_sheet(builder):
    """Two wings welded along a spine (shared source vertices), a tent
    ridge along Y at z=0.5, wings descending outward at 35 degrees.
    Left wing stored normals are its geometric normal; right wing stored
    normals are inverted (right-wing texels are FN_normal for the front
    view and recoverable by the AW retry). The dihedral crease splits
    the atlas into >= 2 charts sharing the spine vertices, so seam
    pairs exist exactly where the recovered wing meets the spine."""
    ny = 12
    nx = 10
    width = 1.2
    ang = np.radians(35.0)
    ca, sa = float(np.cos(ang)), float(np.sin(ang))
    left_dir = np.array([-ca, 0.0, -sa])
    right_dir = np.array([ca, 0.0, -sa])
    n_left = np.array([-sa, 0.0, ca])
    n_right = np.array([sa, 0.0, ca])
    spine_z = 0.5

    def add_quad(a, b, c, d, desired):
        pa = np.array(builder.pos[a])
        pb = np.array(builder.pos[b])
        pc = np.array(builder.pos[c])
        if float(np.dot(np.cross(pb - pa, pc - pa), desired)) >= 0:
            builder.t(a, b, c)
            builder.t(a, c, d)
        else:
            builder.t(a, c, b)
            builder.t(a, d, c)

    spine = []
    for j in range(ny + 1):
        y = -1.0 + 2.0 * j / ny
        spine.append(builder.v((0.0, y, spine_z), (0.0, 0.0, 1.0)))
    left = [[0] * (ny + 1) for _ in range(nx + 1)]
    right = [[0] * (ny + 1) for _ in range(nx + 1)]
    for i in range(nx + 1):
        for j in range(ny + 1):
            y = -1.0 + 2.0 * j / ny
            if i == 0:
                left[i][j] = spine[j]
                right[i][j] = spine[j]
                continue
            step = width * i / nx
            pl = np.array([0.0, y, spine_z]) + step * left_dir
            left[i][j] = builder.v(tuple(pl), tuple(n_left))
            pr = np.array([0.0, y, spine_z]) + step * right_dir
            right[i][j] = builder.v(tuple(pr), tuple(-n_right))
    for i in range(nx):
        for j in range(ny):
            add_quad(left[i][j], left[i + 1][j], left[i + 1][j + 1], left[i][j + 1], n_left)
            add_quad(right[i][j], right[i + 1][j], right[i + 1][j + 1], right[i][j + 1], n_right)
    return spine[0]


def build_fixtures():
    fixtures = {}

    b = Builder()
    plate(b, -1.0, 1.0, -1.0, 1.0, 0.0, 8)
    fixtures["front_plate"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "baseline and overlay painted >= 0.98 of covered; additions == 0"})

    b = Builder()
    icosphere(b, 1.0, 2, normal_sign=1.0)
    fixtures["closed_sphere"] = (b, {
        "mode": "control", "rig": "doublecone", "views": 24,
        "expect": "doublecone overlay valid >= baseline (no loss), additions > 0 with at least one grazing level tap; gain-only propagation detected (covered gain-only changed > 0 or gutter gain_only_same_source > 0)"})

    b = Builder()
    plate(b, -1.0, 1.0, -1.0, 1.0, 0.0, 8, normal_sign=-1.0)
    fixtures["inverted_plate"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "baseline painted == 0; overlay painted >= 0.99 of covered; at least one addition carries a none (empty) level tap at the plate edge"})

    b = Builder()
    occluded_inverted_plate(b)
    fixtures["occluded_inverted_plate"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "occluder component (1) painted > 0.98 in both variants and unchanged; additions > 0 with at least one addition carrying a foreign level tap (occluder silhouette band); ray-covered patch texels remain invalid in overlay"})

    b = Builder()
    bent_sheet(b)
    fixtures["bent_sheet"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "atlas has >= 2 charts; additions > 0 on the inverted-normal right wing; seam pairs > 0 in both variants (spine boundary texels are baseline-valid through the shared spine normal); same-source colour propagation detected at the gutter; generic integrity gates pass"})

    b = Builder()
    close_surfaces(b)
    fixtures["close_surfaces"] = (b, {
        "mode": "single", "rig": "single", "views": 1, "dir": "0,0,1",
        "expect": "front component (1) painted >= 0.98 unchanged in both variants; additions > 0 outside the front footprint and 0 changed back texels with |x|<=0.6 and |y|<=0.6; at least one addition is strictExpandedTri"})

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
