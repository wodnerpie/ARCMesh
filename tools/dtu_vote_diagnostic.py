#!/usr/bin/env python3
"""dtu_vote_diagnostic.py: offline, replayable depth-agreement diagnostic for a W2 run
directory (stdlib only). Reports (a) the local inverse-depth plane spacing of the sweep
for the frozen settings, showing why a fixed 2x-voxel tolerance can sit under the sampling
resolution, and (b) the cross-view vote distribution (agreement / possible occlusion /
visible mismatch / no observation) of the raw depth maps under the corrected v2 semantics,
subsampled deterministically. Reads AMDP artifacts via score_w2_mesh.read_depth_artifact.

Usage: python tools/dtu_vote_diagnostic.py --run runs/w2-dtu-rect-1612 --planes 64 \
          [--tol-mm 3.4760938241] [--stride 4] [--out benchmarks/w2/x.json]
"""
import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score_w2_mesh import read_depth_artifact  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--planes", type=int, default=64)
    ap.add_argument("--tol-mm", type=float, default=3.4760938241)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--out")
    args = ap.parse_args()

    ddir = os.path.join(args.run, "depth")
    arts = []
    for name in sorted(os.listdir(ddir), key=lambda s: int(s.split(".")[0])):
        if name.endswith(".depth"):
            arts.append(read_depth_artifact(os.path.join(ddir, name)))
    zmin = min(a["min_depth"] for a in arts)
    zmax = max(a["max_depth"] for a in arts)
    # planes are uniform in INVERSE depth (the sweep's hypothesis parameter)
    dinv = (1.0 / zmin - 1.0 / zmax) / (args.planes - 1)
    # local camera-z spacing between adjacent planes at depth z: dz = z^2 * d(1/z)
    spacing = {z: z * z * dinv for z in (zmin, 500.0, 600.0, 700.0, zmax)}
    print("depth range [%.3f, %.3f] mm, planes %d uniform in 1/z: d(1/z)=%.9f" %
          (zmin, zmax, args.planes, dinv))
    for z, dz in spacing.items():
        print("  plane spacing at z=%.0f mm: %.3f mm%s" %
              (z, dz, "  <-- tol %.3f mm is UNDER one plane step here" % args.tol_mm
               if args.tol_mm < dz else ""))

    tol = args.tol_mm
    votes = {"agreement": 0, "possible_occlusion": 0, "visible_mismatch": 0, "no_observation": 0}
    valid = 0
    stride = args.stride
    for i, a in enumerate(arts):
        R = a["R"]
        t = a["t"]
        w, h = a["width"], a["height"]
        fx, fy, cx, cy = a["fx"], a["fy"], a["cx"], a["cy"]
        for y in range(0, h, stride):
            for x in range(0, w, stride):
                d, val = a["pixels"][y * w + x]
                if not val or d <= 0:
                    continue
                valid += 1
                # unproject with the sweep's integer-pixel convention
                dx = (x - cx) / fx
                dy = (y - cy) / fy
                Xc = (dx * d, dy * d, d)
                world = [R[0][0] * (Xc[0] - t[0]) + R[1][0] * (Xc[1] - t[1]) + R[2][0] * (Xc[2] - t[2]),
                         R[0][1] * (Xc[0] - t[0]) + R[1][1] * (Xc[1] - t[1]) + R[2][1] * (Xc[2] - t[2]),
                         R[0][2] * (Xc[0] - t[0]) + R[1][2] * (Xc[1] - t[1]) + R[2][2] * (Xc[2] - t[2])]
                for j, b in enumerate(arts):
                    if j == i:
                        continue
                    Rb, tb = b["R"], b["t"]
                    Xb = [Rb[r][0] * world[0] + Rb[r][1] * world[1] + Rb[r][2] * world[2] + tb[r]
                          for r in range(3)]
                    if Xb[2] <= 0:
                        votes["no_observation"] += 1
                        continue
                    u = b["fx"] * Xb[0] / Xb[2] + b["cx"]
                    v = b["fy"] * Xb[1] / Xb[2] + b["cy"]
                    if u < 0 or u > b["width"] - 1 or v < 0 or v > b["height"] - 1:
                        votes["no_observation"] += 1
                        continue
                    x0 = min(int(u), b["width"] - 1)
                    y0 = min(int(v), b["height"] - 1)
                    x1 = min(x0 + 1, b["width"] - 1)
                    y1 = min(y0 + 1, b["height"] - 1)
                    wfx = u - x0
                    wfy = v - y0
                    s = 0.0
                    wsum = 0.0
                    zmin_c = zmax_c = 0.0
                    first = True
                    for (aa, wa) in ((x0, 1 - wfx), (x1, wfx)):
                        for (bb, wb) in ((y0, 1 - wfy), (y1, wfy)):
                            dd, vv = b["pixels"][bb * b["width"] + aa]
                            if vv and dd > 0:
                                s += wa * wb * dd
                                wsum += wa * wb
                                if first:
                                    zmin_c = zmax_c = dd
                                    first = False
                                else:
                                    zmin_c = min(zmin_c, dd)
                                    zmax_c = max(zmax_c, dd)
                    if wsum <= 0:
                        votes["no_observation"] += 1
                        continue
                    if zmax_c - zmin_c > tol:
                        votes["no_observation"] += 1  # discontinuity: abstain
                        continue
                    nb = s / wsum
                    if abs(Xb[2] - nb) <= tol:
                        votes["agreement"] += 1
                    elif nb < Xb[2]:
                        votes["possible_occlusion"] += 1
                    else:
                        votes["visible_mismatch"] += 1
    out = {
        "run": args.run, "planes": args.planes, "tol_mm": tol, "stride": stride,
        "depth_range_mm": [zmin, zmax], "inv_depth_step": dinv,
        "local_plane_spacing_mm": {str(k): v for k, v in spacing.items()},
        "note": "tol = 2x derived voxel (1.7380469120604543 mm); planes uniform in inverse "
                "depth, so camera-z plane spacing grows as z^2 - the fixed tol is under one "
                "plane step for most of the range, which is why near-misses were counted as "
                "contradictions in v1",
        "subsampled_valid_pixels": valid, "votes": votes,
    }
    if args.out:
        json.dump(out, open(args.out, "w"), indent=1)
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
