#!/usr/bin/env python3
"""Depth error vs surface tilt (evaluation only) for a finished run dir.

Tilt = angle between the analytic sphere normal at the true point and
the reference camera's viewing direction toward the point's centre.
Usage: diag_tilt.py <run-dir> [more run dirs...]
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "cpu_reconstruction_usability"))
from run_cpu_usability import read_depth_artifact, true_depths  # noqa: E402


def analyse(run: Path):
    sub = run / "depth-refined"
    if not sub.is_dir():
        sub = run / "depth"
    files = sorted(sub.glob("*.depth"))
    bands = [(0, 20), (20, 35), (35, 50), (50, 65), (65, 90)]
    agg = {b: [] for b in bands}
    costs = []
    for path in files:
        cam = read_depth_artifact(path)
        w, h = cam["width"], cam["height"]
        true = true_depths("sphere", cam, w, h)
        R, t = cam["R"], cam["t"]
        centre = -R.T @ t
        uu, vv = np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64))
        rays = np.stack([(uu - cam["cx"]) / cam["fx"], (vv - cam["cy"]) / cam["fy"],
                         np.ones_like(uu)], axis=-1).reshape(-1, 3) @ R
        pts = centre[None, :] + rays * np.where(np.isfinite(true), true, 0.0)[:, None]
        n = pts / np.maximum(np.linalg.norm(pts, axis=1, keepdims=True), 1e-12)
        view = centre[None, :] - pts
        view /= np.linalg.norm(view, axis=1, keepdims=True)
        tilt = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", n, view), -1, 1)))
        arr = cam["arr"]
        sel = arr["valid"].astype(bool) & np.isfinite(true)
        err = np.abs(arr["depth"][sel] - true[sel])
        tt = tilt[sel]
        costs.append(arr["cost"][sel])
        for b in bands:
            m = (tt >= b[0]) & (tt < b[1])
            if m.any():
                agg[b].append(err[m])
    print(f"{run}  ({sub.name}, {len(files)} maps)")
    for b in bands:
        if not agg[b]:
            continue
        e = np.concatenate(agg[b])
        print(f"  tilt {b[0]:2d}-{b[1]:2d}deg: n={len(e):6d} frac<=0.1={np.mean(e <= 0.1):.3f} "
              f"med={np.median(e):.3f}")
    if costs:
        c = np.concatenate(costs)
        print(f"  cost: median={np.median(c):.3f} mean={c.mean():.3f}")


for r in sys.argv[1:]:
    analyse(Path(r))
